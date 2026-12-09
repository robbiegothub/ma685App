"""Copy what serving dx_check needs from a training run into deploy/model/ (committed; read by the Streamlit app).

    .venv\\Scripts\\python.exe scripts\\build_deploy_bundle.py                 # run in runs/latest.txt
    .venv\\Scripts\\python.exe scripts\\build_deploy_bundle.py --run runs\\<run_id> [--model lgbm] [--extra-model logreg]

The bundle holds ONLY aggregate, non-row-level files:
  models/dx_check__<default>.joblib   (+ one optional extra model if small)
  manifest.json                       (default_model set to the bundled default)
  decision_support.json               (agreement thresholds derived on OOF data)
  thresholds.json                     (dx_check entries only)
  metrics.json                        (dx_check metric point estimates for the bundled models)
  dx_targets.json                     (if the run has it)
  BUNDLE.md                           (provenance: run id, git commit, data source, file hashes)

Anything with row-level data (predictions, features, class_probs, shap, pdp, review queues, provenance,
quarantine tables, any .parquet/.csv) is refused. Only runs with data_source = synthetic or synthetic_external
(declared with `train --synthetic`) are accepted.
The bundle must stay under --max-mb (default 25 MB). Research prototype, synthetic data only.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DX_TASK = "dx_check"
DEFAULT_OUT = ROOT / "deploy" / "model"
CLOUD_REQUIREMENTS = ROOT / "frontend" / "requirements.txt"

#: Files a bundle may contain (relative paths, fnmatch patterns). Everything else is refused.
#: Run labels that mean "no real patient data": our generator, or an outside synthetic file the trainer declared
#: with `train --source raw --synthetic` (label synthetic_external). Real data is never bundled.
SYNTHETIC_SOURCES = ("synthetic", "synthetic_external")
ALLOWED = ("manifest.json", "decision_support.json", "thresholds.json", "dx_targets.json", "metrics.json",
           "BUNDLE.md", f"models/{DX_TASK}__*.joblib")
#: Known row-level outputs (docs/run_outputs.md). Named explicitly so the refusal message is clear.
ROW_LEVEL = ("predictions*", "features*", "features/*", "class_probs*", "shap*", "pdp*", "review_queue*",
             "provenance*", "*quarantine*", "normalization_report*", "clean_vs_messy*", "global_importance*",
             "leak_screen*", "*.parquet", "*.csv", "*.feather", "*.tsv", "messy/*", "models_messy/*")
#: JSON keys that would indicate row-level content in an otherwise aggregate file.
ROW_KEYS = ("patient_id", "encounter_id", "index_id", "subject_id", "hadm_id", "mrn", "birth_date")
#: Model family -> the Python distribution unpickling/serving it needs (beyond the core stack).
MODEL_PACKAGES = {"lgbm": "lightgbm", "ebm": "interpret-core", "rf": "shap", "logreg": None}
MODEL_WARN_MB = 15.0
EXTRA_MAX_MB = 5.0


class BundleError(Exception):
    """The bundle cannot be built safely."""


class RowLevelDataError(BundleError):
    """A file that holds (or may hold) row-level data was about to be bundled."""


def check_allowed(rel: str) -> None:
    rel = rel.replace("\\", "/")
    for pat in ROW_LEVEL:
        if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(Path(rel).name, pat):
            raise RowLevelDataError(f"refusing to bundle {rel!r}: row-level run output (matches {pat!r})")
    if not any(fnmatch.fnmatch(rel, pat) for pat in ALLOWED):
        raise RowLevelDataError(f"refusing to bundle {rel!r}: not on the bundle allowlist {ALLOWED}")


def check_json(rel: str, obj) -> None:
    """Refuse JSON that carries row identifiers anywhere (keys at any depth)."""
    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                if str(k).lower() in ROW_KEYS:
                    raise RowLevelDataError(f"refusing to bundle {rel!r}: key {k!r} at {path or '/'} looks row-level")
                walk(v, f"{path}/{k}")
        elif isinstance(o, list):
            if len(o) > 5000:
                raise RowLevelDataError(f"refusing to bundle {rel!r}: list of {len(o)} items at {path} looks row-level")
            for i, v in enumerate(o):
                walk(v, f"{path}/{i}")
    walk(obj, "")


def check_model_object(path: Path) -> str | None:
    """Load the model and refuse if it carries a multi-row table (e.g. a stored training sample).
    Returns a warning string if the model cannot be loaded here (missing package), else None."""
    try:
        import joblib
        import numpy as np
        import pandas as pd

        model = joblib.load(path)
    except Exception as exc:  # noqa: BLE001
        return f"could not load {path.name} to inspect it ({type(exc).__name__}: {exc})"
    for k, v in vars(model).items():
        if isinstance(v, pd.DataFrame) and len(v) > 1:
            raise RowLevelDataError(f"refusing to bundle {path.name}: attribute {k!r} is a {len(v)}-row table")
        if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] > 50:
            raise RowLevelDataError(f"refusing to bundle {path.name}: attribute {k!r} is a {v.shape} array")
    return None


def mb(n: int) -> float:
    return n / 1_048_576


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit(cwd: Path = ROOT) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10)
        sha = out.stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=cwd,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return (sha + ("-dirty" if dirty else "")) if sha else "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def resolve_run(run: str | None, runs_dir: Path = ROOT / "runs") -> Path:
    if run:
        d = Path(run)
        if not d.is_absolute() and not d.exists():
            d = runs_dir / run
        if not d.is_dir():
            raise BundleError(f"run folder not found: {run}")
        return d
    latest = runs_dir / "latest.txt"
    if not latest.exists():
        raise BundleError(f"no {latest}: train first (python -m ma685 train) or pass --run <dir>")
    d = runs_dir / latest.read_text().strip()
    if not any((d / "models").glob(f"{DX_TASK}__*.joblib")):
        cands = sorted((p for p in runs_dir.iterdir() if p.is_dir() and any((p / "models").glob(f"{DX_TASK}__*.joblib"))),
                       key=lambda p: p.name, reverse=True)
        if not cands:
            raise BundleError(f"{d.name} (runs/latest.txt) has no {DX_TASK} models and no other run does; "
                              f"train dx_check first or pass --run <dir>")
        print(f"note: {d.name} (runs/latest.txt) has no {DX_TASK} models; using the newest run that does: "
              f"{cands[0].name}")
        d = cands[0]
    return d


def default_model(run: Path, manifest: dict, available: list[str]) -> str:
    cands = [manifest.get("default_model"), (manifest.get("default_models") or {}).get(DX_TASK)]
    ds = run / "decision_support.json"
    if ds.exists():
        cands.append(json.loads(ds.read_text(encoding="utf-8")).get("default_model"))
    for c in cands:
        if isinstance(c, dict):
            c = c.get(DX_TASK)
        if isinstance(c, str) and c in available:
            return c
    for c in ("lgbm", "ebm", "logreg", "rf"):  # same fixed preference as the API when nothing is declared
        if c in available:
            return c
    return sorted(available)[0]


def metrics_records(run: Path, models: list[str]) -> list[dict]:
    p = run / "metrics.parquet"
    if not p.exists():
        return []
    import pandas as pd

    m = pd.read_parquet(p)
    keep = [c for c in ("task", "model", "split", "metric", "value", "train_variant", "data_variant") if c in m]
    m = m.loc[(m["task"] == DX_TASK) & m["model"].isin(models), keep]
    recs = json.loads(m.to_json(orient="records"))
    return recs


def backfill_confirmation_rates(run: Path, ds: dict) -> dict:
    """Runs made before decision.confirmation_rates existed lack achieved_on_oof.confirmation_rate. Recompute it
    from the run's OOF predictions (training rows only; stored agreement levels) as aggregates per model."""
    import pandas as pd
    pred = run / "predictions.parquet"
    if not pred.exists():
        return ds
    sys.path.insert(0, str(ROOT / "src"))
    from ma685.decision import confirmation_rates
    import pyarrow.parquet as pq
    cols = ["task", "model", "split", "train_variant", "data_variant", "proposed_class", "agreement_level",
            "initial_correct"]
    if not set(cols) <= set(pq.read_schema(pred).names):
        return ds
    p = pd.read_parquet(pred, columns=cols)
    p = p[(p["task"] == DX_TASK) & (p["split"] == "oof") & (p["proposed_class"] != "out_of_scope")
          & (p["train_variant"] == p["data_variant"])]

    def fill(d: dict, g) -> None:
        if isinstance(d, dict) and len(g):
            d.setdefault("achieved_on_oof", {}).setdefault(
                "confirmation_rate", confirmation_rates(g["agreement_level"].to_numpy(), g["initial_correct"].to_numpy()))

    for name, d in (ds.get("per_model") or {}).items():
        fill(d, p[(p["model"] == name) & (p["data_variant"] == "clean")])
    for variant, per in (ds.get("per_variant") or {}).items():
        for name, d in (per or {}).items():
            fill(d, p[(p["model"] == name) & (p["data_variant"] == variant)])
    fill(ds, p[(p["model"] == ds.get("model")) & (p["data_variant"] == "clean")])
    return ds


def build_bundle(run: Path, out: Path = DEFAULT_OUT, model: str | None = None, extra_model: str | None = None,
                 max_mb: float = 25.0, extra_files: tuple[str, ...] = (), quiet: bool = False) -> dict:
    """Build the bundle; returns a summary dict. Raises BundleError / RowLevelDataError (nothing written then)."""
    say = (lambda *a: None) if quiet else print
    run = Path(run)
    mp = run / "manifest.json"
    if not mp.exists():
        raise BundleError(f"{run} has no manifest.json: not a training run folder")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    source = str(manifest.get("data_source", "")).lower()
    if source not in SYNTHETIC_SOURCES:
        raise BundleError(f"run {run.name} has data_source={manifest.get('data_source')!r}; only synthetic runs may "
                          "be bundled for deployment (DATA_HANDLING.md rule 5: models can memorize patients)")
    for rel in extra_files:  # callers may ask for more files; each must pass the same checks
        check_allowed(rel)

    available = sorted(p.stem.split("__", 1)[1] for p in (run / "models").glob(f"{DX_TASK}__*.joblib"))
    if not available:
        raise BundleError(f"run {run.name} has no models/{DX_TASK}__*.joblib")
    chosen = model or default_model(run, manifest, available)
    if chosen not in available:
        raise BundleError(f"model {chosen!r} not in run {run.name}; available: {available}")
    models = [chosen]
    warnings: list[str] = []
    if extra_model and extra_model != chosen:
        p = run / "models" / f"{DX_TASK}__{extra_model}.joblib"
        if not p.exists():
            raise BundleError(f"extra model {extra_model!r} not in run {run.name}; available: {available}")
        if mb(p.stat().st_size) > EXTRA_MAX_MB:
            warnings.append(f"extra model {extra_model} is {mb(p.stat().st_size):.1f} MB (> {EXTRA_MAX_MB} MB): skipped")
        else:
            models.append(extra_model)

    with tempfile.TemporaryDirectory(prefix="ma685-bundle-") as tmp:
        stage = Path(tmp) / "model"
        (stage / "models").mkdir(parents=True)
        files: dict[str, Path] = {}

        def put_json(rel: str, obj) -> None:
            check_allowed(rel)
            check_json(rel, obj)
            (stage / rel).write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
            files[rel] = stage / rel

        # models
        for name in models:
            rel = f"models/{DX_TASK}__{name}.joblib"
            check_allowed(rel)
            src = run / rel
            size = mb(src.stat().st_size)
            if size > MODEL_WARN_MB:
                warnings.append(f"model {name} is {size:.1f} MB (> {MODEL_WARN_MB} MB): consider a smaller model")
            w = check_model_object(src)
            if w:
                warnings.append(w)
            shutil.copyfile(src, stage / rel)
            files[rel] = stage / rel

        # json files
        bundle_manifest = dict(manifest)
        dm = bundle_manifest.get("default_model")
        bundle_manifest["default_model"] = ({**dm, DX_TASK: chosen} if isinstance(dm, dict) else chosen)
        bundle_manifest["bundle"] = {"source_run_id": manifest.get("run_id") or run.name, "models": models,
                                     "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        bundle_manifest.setdefault("run_id", run.name)
        bundle_manifest.setdefault("created_utc", bundle_manifest["bundle"]["built_utc"])
        put_json("manifest.json", bundle_manifest)
        ds = run / "decision_support.json"
        if ds.exists():
            put_json("decision_support.json", backfill_confirmation_rates(run, json.loads(ds.read_text(encoding="utf-8"))))
        else:
            warnings.append("run has no decision_support.json: the API will use config default thresholds")
        th = run / "thresholds.json"
        if th.exists():
            t = json.loads(th.read_text(encoding="utf-8"))
            if DX_TASK in t:
                put_json("thresholds.json", {DX_TASK: t[DX_TASK]})
        recs = metrics_records(run, models)
        if recs:
            put_json("metrics.json", recs)
        tg = run / "dx_targets.json"
        if tg.exists():
            put_json("dx_targets.json", json.loads(tg.read_text(encoding="utf-8")))
        for rel in extra_files:
            src = run / rel
            if rel.endswith(".json"):
                put_json(rel, json.loads(src.read_text(encoding="utf-8")))

        # packages the bundled models need on Streamlit Cloud
        needed = sorted({MODEL_PACKAGES.get(n) for n in models} - {None})
        req_text = CLOUD_REQUIREMENTS.read_text(encoding="utf-8").lower() if CLOUD_REQUIREMENTS.exists() else ""
        for pkg in needed:
            if pkg not in req_text:
                warnings.append(f"bundled model needs {pkg!r}, which is not in frontend/requirements.txt: add it "
                                "(pinned as in requirements.txt) or the deployed app will fall back to demo mode")

        # BUNDLE.md
        total = sum(p.stat().st_size for p in files.values())
        rid = manifest.get("run_id") or run.name
        lines = [
            "# Deployment model bundle (dx_check)",
            "",
            "Built by `scripts/build_deploy_bundle.py`. Read by the Streamlit app (frontend/api_client.py) through",
            "`ModelService(run_dir=deploy/model)`. Research prototype, not for clinical use.",
            "",
            f"- Source run: `{rid}` (created {manifest.get('created_utc', 'unknown')})",
            f"- Git commit of the training run: `{manifest.get('git_commit', 'unknown')}`",
            f"- Git commit when bundled: `{git_commit()}`",
            f"- Bundled: {bundle_manifest['bundle']['built_utc']}",
            f"- Data source: **{manifest.get('data_source')}** (synthetic data only)",
            f"- Default model: `{chosen}`" + (f"; also bundled: {', '.join(models[1:])}" if len(models) > 1 else ""),
            f"- Extra packages the models need: {', '.join(needed) or 'none'}",
            "",
            "**This bundle contains no patient data.** It holds trained model files fitted on synthetic data and",
            "aggregate metadata only (thresholds, metric point estimates, the manifest). Row-level outputs",
            "(predictions, features, class probabilities, SHAP values, review queues) are refused by the build script.",
            "",
            "| file | bytes | sha256 |",
            "|---|---:|---|",
        ]
        lines += [f"| `{rel}` | {p.stat().st_size} | `{sha256(p)[:16]}` |" for rel, p in sorted(files.items())]
        lines += ["", f"Total: {mb(total):.2f} MB (limit {max_mb:g} MB).", ""]
        (stage / "BUNDLE.md").write_text("\n".join(lines), encoding="utf-8")
        total += (stage / "BUNDLE.md").stat().st_size

        if mb(total) > max_mb:
            raise BundleError(f"bundle is {mb(total):.1f} MB, over the {max_mb:g} MB limit: bundle a smaller default "
                              "model (--model) or drop --extra-model")
        for p in stage.rglob("*"):  # final allowlist pass over everything staged
            if p.is_file():
                check_allowed(p.relative_to(stage).as_posix())

        # replace the output folder only now that every check has passed
        out = Path(out)
        if out.exists():
            shutil.rmtree(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(stage, out)

    summary = {"run_id": rid, "out": str(out), "models": models, "default_model": chosen,
               "total_mb": round(mb(total), 3), "warnings": warnings,
               "files": sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())}
    say(f"Bundle written to {out}  ({mb(total):.2f} MB, limit {max_mb:g} MB)")
    say(f"  source run {rid}; default model {chosen}; models {models}")
    for f in summary["files"]:
        say(f"  {f}  ({(out / f).stat().st_size:,} bytes)")
    for w in warnings:
        say(f"WARNING: {w}")
    say("Next: git add deploy/model && git commit -m 'Update deploy model bundle' && git push")
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", help="training run folder or run id (default: runs/latest.txt)")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="bundle folder (default deploy/model)")
    p.add_argument("--model", help="dx_check model to serve (default: the run's declared default)")
    p.add_argument("--extra-model", help=f"one more dx_check model, only if <= {EXTRA_MAX_MB} MB")
    p.add_argument("--max-mb", type=float, default=25.0, help="refuse bundles larger than this (default 25)")
    args = p.parse_args(argv)
    try:
        run = resolve_run(args.run)
        build_bundle(run, Path(args.out), args.model, args.extra_model, args.max_mb)
    except BundleError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
