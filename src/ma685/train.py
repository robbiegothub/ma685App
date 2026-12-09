"""End-to-end training run: load -> clean -> features -> split -> leak screen -> nested CV -> final
fit -> threshold -> test metrics -> explanations -> run folder (docs/run_outputs.md, v1 + v2).

Tasks: ed_admit_triage and readmit30_discharge (binary, secondary) and dx_check (multi-class, primary).
Data variants (v2): ``variants=["clean", "messy"]`` also trains/evaluates on the messy source
(``load_raw("synthetic_messy", path=messy_source)``) for the tasks in ``variant_tasks`` (default dx_check),
giving the clean->clean, messy->messy and clean->messy grid (clean_vs_messy.parquet). Both variants use the
SAME patient split (hashed on patient_id) and the same temporal cutoff, and dx_check uses the target classes
fitted on the CLEAN training split, so the comparison is like-for-like.
"""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from . import REPO_ROOT
from . import decision as D
from .cohort.tasks import (assign_dx_classes, build_index_events, class_list, fit_target_classes, get_task,
                           load_dx_targets, load_task_configs, out_of_scope_share, prevalence)
from .evaluate import choose_threshold, compute_dx_metrics, compute_metrics
from .features.build import SUBGROUP_COLUMNS, align_columns, build_features, numeric_columns
from .models.registry import MODELS, make_model
from .split import (default_temporal_cutoff, hashed_test_patients, leak_screen, make_splits,
                    split_keys_from_truth)

MODEL_CONFIG_PATH = REPO_ROOT / "config" / "models.yaml"
DEFAULT_MESSY_PATH = REPO_ROOT / "data" / "synthetic" / "output_messy"
RUNS_DIR = REPO_ROOT / "runs"
MIN_INDEX_EVENTS = 50
TEST_FRAC = 0.25
warnings.filterwarnings("ignore", message="Missing values detected")  # EBM: NaN is handled natively
warnings.filterwarnings("ignore", message="The least populated class in y has only")  # rare dx classes
warnings.filterwarnings("ignore", message="X does not have valid feature names")

PRED_COLUMNS = ["task", "model", "split", "fold", "patient_id", "encounter_id", "index_time", "y_true", "y_prob",
                *SUBGROUP_COLUMNS, "true_class", "proposed_class", "pred_class", "support_prob", "initial_correct",
                "agreement_level", "top3", "completeness", "data_variant", "train_variant", "split_key"]


def _split_keys(patient_ids, key_map: pd.Series | None) -> pd.Series:
    """split_key per row: the clean patient id (through the synthetic truth key for messy extracts), else
    the patient_id itself."""
    pid = pd.Series(patient_ids).astype(object)
    if key_map is None:
        return pid
    return pid.map(key_map).fillna(pid).astype(object)


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _is_dx(cfg) -> bool:
    return cfg.label["kind"] == "final_diagnosis_group"


def load_model_config(quick: bool = False) -> tuple[dict, dict]:
    mcfg = yaml.safe_load(open(MODEL_CONFIG_PATH, encoding="utf-8"))
    cv = {**mcfg["cv"], **(mcfg["quick"] if quick else {}), "_quick": bool(quick)}
    return mcfg, cv


def _model_spec(mcfg: dict, task: str, name: str, cv: dict) -> tuple[dict, int, dict]:
    """(search_space, n_iter, fixed params) for a model, with per-task overrides (models.yaml task_overrides)."""
    spec = dict(mcfg["models"][name])
    over = mcfg.get("task_overrides", {}).get(task, {}).get("models", {}).get(name, {})
    spec.update(over)
    n_iter = 0 if int(spec["n_iter"]) <= 0 else cv.get("n_iter", spec["n_iter"])
    return spec["search_space"], n_iter, dict(spec.get("fixed_params") or {})


# ==================================================================================== run
def run(source: str = "synthetic", tasks: list[str] | None = None, models: list[str] | None = None,
        quick: bool = False, tag: str | None = None, runs_dir: Path = RUNS_DIR, load_kwargs: dict | None = None,
        tables: dict | None = None, variants: list[str] | None = None, messy_source: str | Path | None = None,
        messy_tables: dict | None = None, messy_kwargs: dict | None = None,
        variant_tasks: list[str] | None = None, leak_screen_overrides: dict | None = None,
        messy_truth_dir: str | Path | None = None, data_label: str | None = None) -> Path:
    """Train and evaluate; returns the run folder.

    tasks: default = every task in config/tasks.yaml (dx_check, ed_admit_triage, readmit30_discharge).
    variants: ["clean"] (default) or ["clean", "messy"]. Messy data come from ``messy_tables`` or
      ``load_raw("synthetic_messy", path=messy_source, **messy_kwargs)``.
    variant_tasks: tasks that get the clean-vs-messy grid (default ["dx_check"]).
    leak_screen_overrides: {task: {auroc: float, allowlist: [...]}} on top of config/tasks.yaml (tests).
    data_label: recorded as the manifest's data_source instead of ``source`` (e.g. "synthetic_external" for an
      outside synthetic file loaded with source="raw"; scripts/build_deploy_bundle.py accepts that label).
    messy_truth_dir: synthetic truth key folder (default <messy path>/truth when loaded from a path). Used
      ONLY to map messy patient ids to clean ids for the split (split_key); never for features.
    """
    from .io.adapter import load_raw

    mcfg, cv = load_model_config(quick)
    tasks = tasks or list(load_task_configs())
    models = models or list(MODELS)
    variants = list(variants or ["clean"])
    unknown = set(variants) - {"clean", "messy"}
    if unknown or "clean" not in variants:
        raise ValueError(f"variants must include 'clean' and may add 'messy'; got {variants}")
    variant_tasks = list(variant_tasks or ["dx_check"])
    dcfg = D.load_config()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{tag}" if tag else "")
    out = Path(runs_dir) / run_id
    for sub in ("models", "features"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    t_run = time.time()
    qreport = None
    if tables is None:
        log(f"loading source={source}")
        tables, qreport = load_raw(source, **(load_kwargs or {}))
    if qreport is not None:
        qreport.write(out)
    data = {"clean": tables}
    key_maps: dict[str, pd.Series | None] = {"clean": None}
    if "messy" in variants:
        if messy_tables is None:
            kw = dict(messy_kwargs or {})
            if messy_source is not None:
                kw["path"] = messy_source
            log(f"loading messy source synthetic_messy {kw}")
            messy_tables, mreport = load_raw("synthetic_messy", **kw)
            _write_messy_reports(mreport, out)
            if messy_truth_dir is None:
                messy_truth_dir = Path(messy_source or DEFAULT_MESSY_PATH) / "truth"
        data["messy"] = messy_tables
        # synthetic only: raw site ids -> clean ids, for the split and pairing (never features)
        key_maps["messy"] = split_keys_from_truth(messy_tables, messy_truth_dir) if messy_truth_dir else None
    split_key_source = "synthetic_truth_key" if key_maps.get("messy") is not None else "patient_id"

    all_keys = set()
    for v, t in data.items():
        all_keys |= set(_split_keys(t["patients"]["patient_id"], key_maps.get(v)).dropna())
    test_patients = hashed_test_patients(sorted(all_keys), TEST_FRAC, seed=cv["seed"])

    R = _Results()
    manifest = {"run_id": run_id, "created_utc": datetime.now(timezone.utc).isoformat(), "data_source": data_label or source,
                "git_commit": _git_commit(), "python_version": platform.python_version(), "quick": quick,
                "tasks": [], "models": models, "variants": variants, "variant_tasks": [],
                "n_index_events": {}, "prevalence": {}, "exclusions": {}, "temporal_cutoff": {}, "split_sizes": {},
                "asof_audit": {}, "skipped_tasks": {}, "default_model": None, "default_models": {},
                "dx_classes": None, "test_frac": TEST_FRAC, "split_key_source": split_key_source,
                "split_method": "hashed split_key (same test patients for every task and data variant)",
                "timings_s": {}}
    params: dict = {}
    thresholds: dict = {}
    decision_support: dict = {}

    for task in tasks:
        cfg = get_task(task)
        is_dx = _is_dx(cfg)
        task_variants = [v for v in variants if v == "clean" or task in variant_tasks]
        t0 = time.time()
        prepared = {}
        for v in task_variants:
            ie = build_index_events(data[v], cfg)
            if len(ie) < MIN_INDEX_EVENTS:
                prepared[v] = None
                log(f"{task}[{v}]: only {len(ie)} index events -> skipped")
                continue
            X, meta, view = build_features(data[v], cfg, ie)
            prepared[v] = (ie, X, meta, view)
        if prepared.get("clean") is None:
            manifest["skipped_tasks"][task] = (f"fewer than {MIN_INDEX_EVENTS} index events (task needs data the "
                                               f"source does not have yet, e.g. dx_role='initial' rows)")
            continue
        task_variants = [v for v in task_variants if prepared.get(v) is not None]
        T = pd.Timestamp(default_temporal_cutoff(prepared["clean"][2]))

        classes = None
        for v in task_variants:
            ie, X, meta, view = prepared[v]
            meta["split_key"] = _split_keys(meta["patient_id"], key_maps.get(v)).to_numpy()
            split = make_splits(meta, temporal_cutoff=T, buffer_days=cfg.split_buffer_days, seed=cv["seed"],
                                test_patients=test_patients, key_col="split_key")
            meta = meta.set_index("index_id")
            meta["split"] = split.values
            if is_dx:
                if classes is None:   # target classes from the CLEAN training split only
                    tr_groups = meta.loc[meta["split"] == "train", "true_group"]
                    targets = fit_target_classes(tr_groups)
                    classes = class_list(targets)
                    manifest.setdefault("dx_targets", {})
                    manifest["dx_targets"] = {"target_classes": targets, "classes": classes,
                                              "n_targets": load_dx_targets().get("n_targets"),
                                              "fitted_on": "train split (clean)",
                                              "train_final_group_counts": tr_groups.value_counts().to_dict()}
                meta = assign_dx_classes(meta, classes[:-1])
            prepared[v] = (ie, X, meta, view)
        if is_dx and len(classes) < 3:
            manifest["skipped_tasks"][task] = f"fewer than 2 target groups in the training data ({classes})"
            continue

        manifest["tasks"].append(task)
        if len(task_variants) > 1:
            manifest["variant_tasks"].append(task)
        thresholds[task], params[task] = {}, {}
        for v in task_variants:
            ie, X, meta, view = prepared[v]
            key = task if v == "clean" else f"{task}@{v}"
            manifest["temporal_cutoff"][key] = str(T.date())
            manifest["n_index_events"][key] = int(len(meta))
            manifest["prevalence"][key] = prevalence(meta)
            if is_dx:
                manifest.setdefault("initial_correct_in_scope", {})[key] = prevalence(meta)
                manifest.setdefault("out_of_scope_share", {})[key] = out_of_scope_share(meta)
            manifest["exclusions"][key] = ie.attrs.get("exclusions", {})
            manifest["split_sizes"][key] = meta["split"].value_counts().to_dict()
            manifest["asof_audit"][key] = view.audit
            fname = f"{task}.parquet" if v == "clean" else f"{task}__{v}.parquet"
            X.join(meta, rsuffix="__meta").to_parquet(out / "features" / fname)
            log(f"{key}: {X.shape[0]} index events x {X.shape[1]} features, "
                + (f"in-scope initial dx confirmed {prevalence(meta):.3f}, out of scope "
                   f"{out_of_scope_share(meta):.3f}, " if is_dx else f"prevalence {prevalence(meta):.3f}, ") +
                f"splits {manifest['split_sizes'][key]} ({time.time() - t0:.0f}s)")
            if v != "clean":
                ck = set(prepared["clean"][2].loc[lambda d: d["split"].str.startswith("test"), "split_key"])
                mk = set(meta.loc[meta["split"].str.startswith("test"), "split_key"])
                trk = set(prepared["clean"][2].loc[lambda d: d["split"] == "train", "split_key"])
                manifest.setdefault("cross_variant_split_check", {})[key] = {
                    "messy_test_keys_in_clean_train": len(mk & trk),
                    "messy_test_keys_also_clean_test": len(mk & ck), "messy_test_keys": len(mk)}
            tr = meta["split"] == "train"
            thr_ls, allow_ls = cfg.leak_screen_settings()
            over = (leak_screen_overrides or {}).get(task, {})
            thr_ls = float(over.get("auroc", thr_ls))
            allow_ls = allow_ls + list(over.get("allowlist") or [])
            screen = leak_screen(X[tr], meta.loc[tr, "label"], threshold=thr_ls, allowlist=allow_ls)
            manifest.setdefault("leak_screen", {})[key] = {"auroc_threshold": thr_ls, "allowlist": allow_ls}
            screen.to_csv(out / (f"leak_screen_{task}.csv" if v == "clean" else f"leak_screen_{task}__{v}.csv"),
                          index=False)
            top = screen.iloc[0] if len(screen) else None
            log(f"{key}: leak screen passed (max univariate AUROC "
                f"{(top['auroc'] if top is not None else float('nan')):.3f}: "
                f"{top['feature'] if top is not None else '-'}"
                f"{' / ' + str(top['class']) if top is not None and 'class' in screen else ''})")

        dx_th: dict = {"clean": {}, **{v: {} for v in task_variants if v != "clean"}}
        for name in models:
            t1 = time.time()
            fitted = {}
            for v in task_variants:
                ie, X, meta, view = prepared[v]
                res = _train_one(task, name, X, meta, cfg, cv, mcfg, classes, out, v)
                fitted[v] = res
                if v == "clean":
                    params[task][name] = res["params"]
                    thresholds[task][name] = res["threshold_entry"]
                else:
                    params.setdefault(v, {}).setdefault(task, {})[name] = res["params"]
                if is_dx:
                    dx_th[v][name] = res["decision_thresholds"]
                R.preds.append(res["preds"])
                R.class_probs.append(res.get("class_probs"))
                for row in res["metrics"]:
                    R.metrics.append({**row, "data_variant": v, "train_variant": v})
                    if row["split"] != "oof":
                        R.grid.append({"task": task, "model": name, "train_variant": v, "test_variant": v,
                                       "split": row["split"], "metric": row["metric"], "value": row["value"]})
                if v == "clean":
                    imp, shp, pdp = _explain(res["model"], X, meta, task, name, quick, cv["seed"], is_dx)
                    R.importances.append(imp), R.shap.append(shp), R.pdp.append(pdp)
            # clean -> messy: the clean model applied to the messy test patients
            if "messy" in fitted:
                ie, Xm, mm, _ = prepared["messy"]
                for s in ("test_random", "test_temporal"):
                    idx = mm.index[mm["split"] == s]
                    if not len(idx):
                        continue
                    mt, fr, cp = _score_split(fitted["clean"], Xm.loc[idx], mm.loc[idx], is_dx, classes, dcfg,
                                              task, name, s)
                    R.preds.append(fr), R.class_probs.append(cp)
                    for k_, val in mt.items():
                        R.metrics.append({"task": task, "model": name, "split": s, "metric": k_, "value": val,
                                          "data_variant": "messy", "train_variant": "clean"})
                        R.grid.append({"task": task, "model": name, "train_variant": "clean",
                                       "test_variant": "messy", "split": s, "metric": k_, "value": val})
            log(f"{task}/{name}: {fitted['clean']['summary']} ({time.time() - t1:.0f}s)")

        if is_dx:
            ds = _decision_support_payload(R.metrics, task, dx_th, classes, dcfg)
            decision_support = ds
            manifest["default_model"] = ds["model"]            # dx_check default (R reads this)
            manifest["default_models"][task] = ds["model"]
            manifest["dx_classes"] = classes                   # ordered, `other` last
        manifest["timings_s"][task] = round(time.time() - t0, 1)

    _write_outputs(out, R, params, thresholds, decision_support, manifest, cv, mcfg)
    (Path(runs_dir) / "latest.txt").write_text(run_id)
    log(f"run written to {out} ({time.time() - t_run:.0f}s)")
    return out


class _Results:
    def __init__(self):
        self.preds, self.metrics, self.importances, self.shap, self.pdp = [], [], [], [], []
        self.class_probs, self.grid = [], []


# ==================================================================================== one model
def _tune(m, X, y, g, space, n_iter, inner_folds, scoring, classes) -> dict:
    """Randomized search, or none when n_iter is 0 / the space is empty (fixed params only)."""
    if n_iter <= 0 or not space:
        return {"best_params": {}, "best_inner_score": None, "search_space": space or {}, "n_iter": 0,
                "inner_folds": 0, "scoring": scoring, "tuned": False}
    return m.tune(X, y, g, space, n_iter=n_iter, inner_folds=inner_folds, scoring=scoring, classes=classes)


def _train_one(task, name, X, meta, cfg, cv, mcfg, classes, out, variant) -> dict:
    is_dx = classes is not None
    dcfg = D.load_config()
    if not cv.get("_quick"):
        cv = {**cv, **(mcfg.get("task_overrides", {}).get(task, {}).get("cv") or {})}
    space, n_iter, fixed = _model_spec(mcfg, task, name, cv)
    kw = dict(calibration=mcfg["calibration"], calibration_folds=cv["calibration_folds"], random_state=cv["seed"])
    scoring = cv.get("scoring_multiclass", "neg_log_loss") if is_dx else cv["scoring"]
    tr = meta["split"] == "train"
    Xtr = X[tr]
    ytr = meta.loc[tr, "label"].to_numpy() if is_dx else meta.loc[tr, "label"].to_numpy().astype(int)
    gtr = meta.loc[tr, "split_key"].to_numpy()   # patient groups (one person = one key across sites)
    K = len(classes) if is_dx else 2

    # ---- nested CV on training patients: honest out-of-fold predictions
    oof = np.full((len(ytr), K), np.nan)
    fold = np.full(len(ytr), -1)
    outer = StratifiedGroupKFold(cv["outer_folds"], shuffle=True, random_state=cv["seed"])
    outer_params = []
    for k, (a, b) in enumerate(outer.split(Xtr, ytr, gtr)):
        m = make_model(name, params=fixed, **kw)
        info = _tune(m, Xtr.iloc[a], ytr[a], gtr[a], space, n_iter, cv["inner_folds"], scoring, classes)
        outer_params.append(info["best_params"])
        m.fit(Xtr.iloc[a], ytr[a], gtr[a], classes=classes)
        oof[b], fold[b] = m.predict_proba(Xtr.iloc[b]), k

    # ---- final model: tune + fit on all training patients
    m = make_model(name, params=fixed, **kw)
    info = _tune(m, Xtr, ytr, gtr, space, n_iter, cv["inner_folds"], scoring, classes)
    m.fit(Xtr, ytr, gtr, classes=classes)
    mdir = out / ("models" if variant == "clean" else f"models_{variant}")
    m.save(mdir / f"{task}__{name}.joblib")
    res = {"model": m, "params": {**info, "fixed_params": fixed, "outer_cv_folds": cv["outer_folds"],
                                  "outer_fold_best_params": outer_params}}

    split_idx = {"oof": (Xtr.index, fold)}
    for s in ("test_random", "test_temporal"):
        idx = meta.index[meta["split"] == s]
        if len(idx):
            split_idx[s] = (idx, np.full(len(idx), -1))

    if not is_dx:
        policy = mcfg["threshold_policy"][task]
        thr = choose_threshold(ytr, oof[:, 1], policy)
        res["threshold_entry"] = {"threshold": thr, "policy": json.dumps(policy), "chosen_on": "oof"}
        frames, metrics = [], []
        for s, (idx, f) in split_idx.items():
            p = oof[:, 1] if s == "oof" else m.predict(X.loc[idx])
            y = meta.loc[idx, "label"].to_numpy().astype(int)
            frames.append(_pred_frame(task, name, s, f, idx, meta, variant, y_true=y, y_prob=p))
            metrics += [{"task": task, "model": name, "split": s, "metric": k_, "value": v}
                        for k_, v in compute_metrics(y, p, thr).items()]
        mt = {r["metric"]: r["value"] for r in metrics if r["split"] == "test_random"}
        res["summary"] = (f"oof AUROC {roc_auc_score(ytr, oof[:, 1]):.3f} | test_random AUROC "
                          f"{mt.get('auroc', np.nan):.3f} AUPRC {mt.get('auprc', np.nan):.3f} "
                          f"Brier {mt.get('brier', np.nan):.3f}")
        res.update(preds=pd.concat(frames, ignore_index=True), metrics=metrics, threshold_entry=res["threshold_entry"])
        res["threshold"] = thr
        return res

    # ---- dx_check: agreement thresholds from OOF support probabilities (in-scope training cases)
    meta_tr = meta.loc[Xtr.index]
    support_oof = _support(oof, meta_tr["proposed_class"], classes)
    th = D.derive_thresholds(support_oof, meta_tr["initial_correct"].to_numpy(), dcfg)
    res["decision_thresholds"] = th
    res["threshold"] = th
    res["threshold_entry"] = {"threshold": th["well_supported"], "uncertain": th["uncertain"],
                              "policy": "decision_support", "chosen_on": "oof"}
    frames, probs, metrics = [], [], []
    for s, (idx, f) in split_idx.items():
        P = oof if s == "oof" else m.predict_proba(X.loc[idx])
        fr, cp, mt = _dx_outputs(task, name, s, f, idx, X.loc[idx], meta.loc[idx], P, classes, th, dcfg, variant)
        frames.append(fr), probs.append(cp)
        metrics += [{"task": task, "model": name, "split": s, "metric": k_, "value": v} for k_, v in mt.items()]
    mt = {r["metric"]: r["value"] for r in metrics if r["split"] == "test_random"}
    mo = {r["metric"]: r["value"] for r in metrics if r["split"] == "oof"}
    res["summary"] = (f"[{variant}] oof top1 {mo['top1_acc']:.3f} agreement AUROC {mo['agreement_auroc']:.3f} | "
                      f"test_random macro AUROC {mt.get('macro_auroc', np.nan):.3f} top1 "
                      f"{mt.get('top1_acc', np.nan):.3f} top3 {mt.get('top3_acc', np.nan):.3f} agreement AUROC "
                      f"{mt.get('agreement_auroc', np.nan):.3f} | cutoffs well {th['well_supported']:.3f} "
                      f"uncertain {th['uncertain']:.3f}")
    res.update(preds=pd.concat(frames, ignore_index=True), class_probs=pd.concat(probs, ignore_index=True),
               metrics=metrics)
    return res


def _support(P: np.ndarray, proposed, classes: list[str]) -> np.ndarray:
    pos = {c: i for i, c in enumerate(classes)}
    j = np.array([pos.get(c, -1) for c in pd.Series(proposed).tolist()])
    s = np.full(len(j), np.nan)
    ok = j >= 0
    s[ok] = P[np.where(ok)[0], j[ok]]
    return s


def completeness_scores(X: pd.DataFrame, dcfg: dict) -> np.ndarray:
    """Vectorized decision.completeness(...)['score'] for many rows."""
    keys = dcfg.get("completeness", {}).get("key_fields", {})
    present, total = np.zeros(len(X)), 0
    for group, fields in keys.items():
        for f in fields:
            total += 1
            if group in ("vitals", "labs"):
                pre = "vital" if group == "vitals" else "lab"
                cols = [c for c in (f"{pre}_{f}_{s}" for s in ("last", "first", "max", "min")) if c in X]
                ok = X[cols].notna().any(axis=1).to_numpy() if cols else np.zeros(len(X), bool)
            elif f in X:
                col = X[f]
                ok = col.notna().to_numpy(dtype=bool).copy()
                if col.dtype == object or isinstance(col.dtype, pd.StringDtype):
                    bad = col.astype(str).str.strip().str.lower().isin(["", "unknown", "missing"])
                    ok &= ~bad.to_numpy(dtype=bool)
            else:
                ok = np.zeros(len(X), bool)
            present += ok
    return present / total if total else np.ones(len(X))


def agreement_levels(support: np.ndarray, comp: np.ndarray, th: dict, dcfg: dict) -> np.ndarray:
    """Vectorized decision.agreement(...) level (None where out of scope)."""
    warn_below = float(dcfg.get("completeness", {}).get("warn_below", 0.6))
    lv = np.where(support >= th["well_supported"], "well_supported",
                  np.where(support >= th["uncertain"], "uncertain", "not_well_supported")).astype(object)
    lv[(comp < warn_below) & ~np.isnan(support)] = "uncertain"
    lv[np.isnan(support)] = None
    return lv


def _dx_outputs(task, name, split, fold, idx, X, meta, P, classes, th, dcfg, variant, train_variant=None):
    train_variant = train_variant or variant
    support = _support(P, meta["proposed_class"], classes)
    comp = completeness_scores(X, dcfg)
    levels = agreement_levels(support, comp, th, dcfg)
    order = np.argsort(-P, axis=1)
    cls = np.array(classes, dtype=object)
    frame = _pred_frame(task, name, split, fold, idx, meta, variant, train_variant=train_variant,
                        true_class=meta["label"].to_numpy(), proposed_class=meta["proposed_class"].to_numpy(),
                        pred_class=cls[order[:, 0]], support_prob=support,
                        initial_correct=meta["initial_correct"].to_numpy(), agreement_level=levels,
                        top3=[";".join(r) for r in cls[order[:, :3]]], completeness=comp)
    probs = pd.DataFrame({"task": task, "model": name, "split": split, "data_variant": variant,
                          "train_variant": train_variant,
                          "encounter_id": np.repeat(np.asarray(idx).astype(str), len(classes)),
                          "split_key": np.repeat(meta["split_key"].astype(str).to_numpy(), len(classes)),
                          "class": np.tile(cls, len(idx)), "prob": P.ravel()})
    metrics = compute_dx_metrics(meta["label"].to_numpy(), P, classes, support, meta["initial_correct"].to_numpy(),
                                 levels)
    return frame, probs, metrics


def _score_split(res, X, meta, is_dx, classes, dcfg, task, name, split):
    """An already fitted (clean) model on another variant's rows (clean -> messy): metrics, prediction rows
    (data_variant messy, train_variant clean) and class probabilities (dx_check)."""
    m = res["model"]
    Xa = align_columns(X, m.feature_names_in_)
    fold = np.full(len(X), -1)
    if not is_dx:
        y = meta["label"].to_numpy().astype(int)
        p = m.predict(Xa)
        frame = _pred_frame(task, name, split, fold, X.index, meta, "messy", train_variant="clean", y_true=y,
                            y_prob=p)
        return compute_metrics(y, p, res["threshold"]), frame, None
    P = m.predict_proba(Xa)
    frame, probs, metrics = _dx_outputs(task, name, split, fold, X.index, X, meta, P, classes,
                                        res["decision_thresholds"], dcfg, "messy", train_variant="clean")
    return metrics, frame, probs


def _pred_frame(task, name, split, fold, idx, meta, variant, train_variant=None, **cols) -> pd.DataFrame:
    n = len(idx)
    m = meta.loc[idx]
    base = {"task": task, "model": name, "split": split, "fold": np.asarray(fold, dtype=int),
            "patient_id": m["patient_id"].astype(str).values, "encounter_id": np.asarray(idx).astype(str),
            "index_time": m["cutoff"].values}
    df = pd.DataFrame(base)
    df["y_true"] = pd.array(cols.get("y_true", [pd.NA] * n), dtype="Int64")
    df["y_prob"] = np.asarray(cols.get("y_prob", np.full(n, np.nan)), dtype=float)
    for c in SUBGROUP_COLUMNS:
        df[c] = m[c].astype(str).values
    for c in ("true_class", "proposed_class", "pred_class", "agreement_level", "top3"):
        v = cols.get(c)
        df[c] = pd.array([None] * n if v is None else [None if x is None else str(x) for x in v], dtype="string")
    df["support_prob"] = np.asarray(cols.get("support_prob", np.full(n, np.nan)), dtype=float)
    df["initial_correct"] = pd.array(cols.get("initial_correct", [pd.NA] * n), dtype="Int64")
    df["completeness"] = np.asarray(cols.get("completeness", np.full(n, np.nan)), dtype=float)
    df["data_variant"] = variant
    df["train_variant"] = train_variant or variant
    df["split_key"] = (m["split_key"] if "split_key" in m else m["patient_id"]).astype(str).values
    return df[PRED_COLUMNS]


def _decision_support_payload(metrics, task, dx_th, classes, dcfg) -> dict:
    """decision_support.json: default model's thresholds at top level (+ per model, per variant)."""
    oof = pd.DataFrame([r for r in metrics if r["task"] == task and r["split"] == "oof"
                        and r["data_variant"] == "clean" and r["train_variant"] == "clean"])
    piv = oof.pivot_table(index="model", columns="metric", values="value")
    piv = piv.reindex(columns=["top1_acc", "agreement_auroc"]).fillna(-np.inf)
    best = piv.sort_values(["top1_acc", "agreement_auroc"], ascending=False).index[0]
    payload = {**dx_th["clean"][best], "task": task, "model": best, "default_model": best,
               "selection": "best OOF top1_acc, tie-break OOF agreement_auroc (never a test metric)",
               "per_model": dx_th["clean"], "classes": classes,
               "out_of_scope_message": dcfg.get("out_of_scope_message"),
               "alternatives_top_k": dcfg.get("alternatives_top_k"), "evidence_top_k": dcfg.get("evidence_top_k")}
    others = {v: th for v, th in dx_th.items() if v != "clean"}
    if others:
        payload["per_variant"] = others
    return payload


# ==================================================================================== outputs
def _write_messy_reports(report, out: Path) -> None:
    """Messy load reports -> <run>/messy/ (quality + normalization outputs), and normalization_report.json
    copied to the run root (docs/run_outputs.md)."""
    if report is None:
        return
    mdir = out / "messy"
    if hasattr(report, "write"):
        try:
            report.write(mdir)
        except Exception as e:  # never fail a run on a report
            log(f"messy quality report not written: {e}")
    if (mdir / "normalization_report.json").exists():
        shutil.copy(mdir / "normalization_report.json", out / "normalization_report.json")
    elif hasattr(report, "to_dict") and report.to_dict().get("normalization") is not None:
        (out / "normalization_report.json").write_text(
            json.dumps(report.to_dict()["normalization"], indent=2, default=str))


def _concat(frames, columns=None) -> pd.DataFrame:
    frames = [f for f in frames if f is not None and len(f)]
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame(columns=columns or [])


def _write_outputs(out, R, params, thresholds, decision_support, manifest, cv, mcfg) -> None:
    _concat(R.preds, PRED_COLUMNS).to_parquet(out / "predictions.parquet", index=False)
    _concat([pd.DataFrame(R.metrics)], ["task", "model", "split", "metric", "value", "data_variant",
                                        "train_variant"]).to_parquet(out / "metrics.parquet", index=False)
    _concat(R.importances, ["task", "model", "method", "feature", "importance", "importance_sd"]).to_parquet(
        out / "global_importance.parquet", index=False)
    _concat(R.shap, ["task", "model", "encounter_id", "feature", "contribution", "feature_value", "scale"]).to_parquet(
        out / "shap.parquet", index=False)
    _concat(R.pdp, ["task", "model", "feature", "grid_value", "mean_prob"]).to_parquet(out / "pdp.parquet", index=False)
    cp = _concat(R.class_probs)
    if len(cp):
        cp.to_parquet(out / "class_probs.parquet", index=False)
    if decision_support:
        (out / "decision_support.json").write_text(json.dumps(decision_support, indent=2, default=str))
    if len(manifest.get("variants", [])) > 1:
        _concat([pd.DataFrame(R.grid)], ["task", "model", "train_variant", "test_variant", "split", "metric",
                                         "value"]).to_parquet(out / "clean_vs_messy.parquet", index=False)
    if manifest.get("dx_targets"):
        (out / "dx_targets.json").write_text(json.dumps(manifest["dx_targets"], indent=2, default=str))
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2, default=str))
    (out / "params.json").write_text(json.dumps({"cv": cv, "calibration": mcfg["calibration"],
                                                 "multiclass_calibration": "temperature", **params},
                                                indent=2, default=str))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    if not (out / "quality_report.json").exists():
        (out / "quality_report.json").write_text("{}")


# ==================================================================================== explanations
def _macro_auroc(P, y, classes) -> float:
    vals = []
    for j, c in enumerate(classes):
        yy = (y == c).astype(int)
        if 0 < yy.sum() < len(yy):
            vals.append(roc_auc_score(yy, P[:, j]))
    return float(np.mean(vals)) if vals else float("nan")


def _explain(m, X, meta, task, name, quick, seed, is_dx=False):
    rng = np.random.default_rng(seed)
    test_idx = meta.index[meta["split"] == "test_random"]
    if len(test_idx) == 0:
        test_idx = meta.index[meta["split"] == "train"]

    # native global importance
    imp = m.global_explanation().assign(importance_sd=np.nan)

    # permutation importance on held-out patients (AUROC drop; dx_check: macro one-vs-rest AUROC drop)
    n_perm = min(len(test_idx), 800 if quick else (2000 if is_dx else 3000))
    pi_idx = rng.choice(test_idx, size=n_perm, replace=False)
    y_pi = meta.loc[pi_idx, "label"].to_numpy()
    if is_dx:
        scorer = lambda est, Xs, ys: _macro_auroc(est.predict_proba(Xs), ys, est.classes_)  # noqa: E731
    else:
        y_pi = y_pi.astype(int)
        scorer = lambda est, Xs, ys: roc_auc_score(ys, est.predict(Xs))  # noqa: E731
    pi = permutation_importance(m, X.loc[pi_idx], y_pi, scoring=scorer,
                                n_repeats=1 if (quick or is_dx) else 3, random_state=seed, n_jobs=1)
    perm = pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean,
                         "importance_sd": pi.importances_std, "method": "permutation"})

    # local contributions on a sample -> long table + mean |contribution|
    n_shap = min(len(test_idx), 200 if quick else 1000)
    s_idx = rng.choice(test_idx, size=n_shap, replace=False)
    Xs = X.loc[s_idx]
    if is_dx:
        # toward the proposed class when it is modeled, else toward the predicted class
        target = meta.loc[s_idx, "proposed_class"].where(meta.loc[s_idx, "proposed_class"].isin(m.classes_))
        pred = pd.Series(np.array(m.classes_, dtype=object)[m.predict_proba(Xs).argmax(axis=1)], index=s_idx)
        target = target.fillna(pred).astype(object)
        parts, bases, xts = [], [], []
        for tc in pd.unique(target):
            rows = target.index[target == tc]
            c, b, xt = m.contributions(Xs.loc[rows], target_class=tc)
            parts.append(c), xts.append(xt)
        contrib = pd.concat(parts).loc[s_idx]
        Xt = pd.concat(xts).loc[s_idx]
    else:
        contrib, base, Xt = m.contributions(Xs)
        target = None
    mean_abs = contrib.abs().mean().sort_values(ascending=False)
    shap_imp = pd.DataFrame({"feature": mean_abs.index, "importance": mean_abs.values, "importance_sd": np.nan,
                             "method": "mean_abs_contribution"})
    keep = mean_abs.index[:40]
    long = contrib[keep].stack().rename("contribution").reset_index()
    long.columns = ["encounter_id", "feature", "contribution"]
    vals = Xt.reindex(columns=keep).apply(pd.to_numeric, errors="coerce").stack(future_stack=True)
    vals = vals.rename("feature_value").reset_index()
    vals.columns = ["encounter_id", "feature", "feature_value"]
    long = long.merge(vals, on=["encounter_id", "feature"], how="left")
    long.insert(0, "model", name), long.insert(0, "task", task)
    long["scale"] = m.explain_scale
    if target is not None:
        long["target_class"] = long["encounter_id"].map(target).astype(object)

    # partial dependence (calibrated probability) for the top numeric raw features by permutation importance
    num = set(numeric_columns(X))
    top = [f for f in perm.sort_values("importance", ascending=False)["feature"] if f in num][:8]
    pdp_idx = rng.choice(test_idx, size=min(len(test_idx), 300), replace=False)
    base_X = X.loc[pdp_idx].copy()
    pdp = []
    for f in top:
        col = X[f].dropna()
        if col.nunique() < 2:
            continue
        grid = np.unique(np.quantile(col, np.linspace(0.02, 0.98, 20)))
        for g in grid:
            Xg = base_X.copy()
            Xg[f] = g
            if is_dx:
                mp = m.predict_proba(Xg).mean(axis=0)
                pdp += [{"task": task, "model": name, "feature": f, "grid_value": float(g), "mean_prob": float(p),
                         "class": c} for c, p in zip(m.classes_, mp)]
            else:
                pdp.append({"task": task, "model": name, "feature": f, "grid_value": float(g),
                            "mean_prob": float(m.predict(Xg).mean())})

    imp_all = pd.concat([imp, perm, shap_imp], ignore_index=True)
    imp_all.insert(0, "model", name), imp_all.insert(0, "task", task)
    return imp_all, long, pd.DataFrame(pdp)
