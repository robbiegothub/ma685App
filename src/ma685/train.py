"""End-to-end training run: load -> clean -> features -> split -> leak screen -> nested CV -> final
fit -> threshold -> test metrics -> explanations -> run folder (docs/run_outputs.md).
"""
from __future__ import annotations

import json
import platform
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
from .cohort.tasks import build_index_events, get_task, load_task_configs, prevalence
from .evaluate import choose_threshold, compute_metrics
from .features.build import SUBGROUP_COLUMNS, build_features, numeric_columns
from .models.registry import MODELS, make_model
from .split import leak_screen, make_splits

MODEL_CONFIG_PATH = REPO_ROOT / "config" / "models.yaml"
RUNS_DIR = REPO_ROOT / "runs"
warnings.filterwarnings("ignore", message="Missing values detected")  # EBM: NaN is handled natively


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return None


def run(source: str = "synthetic", tasks: list[str] | None = None, models: list[str] | None = None,
        quick: bool = False, tag: str | None = None, runs_dir: Path = RUNS_DIR, load_kwargs: dict | None = None,
        tables: dict | None = None) -> Path:
    from .io.adapter import load_raw

    mcfg = yaml.safe_load(open(MODEL_CONFIG_PATH, encoding="utf-8"))
    cv = {**mcfg["cv"], **(mcfg["quick"] if quick else {})}
    tasks = tasks or list(load_task_configs())
    models = models or list(MODELS)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{tag}" if tag else "")
    out = Path(runs_dir) / run_id
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "features").mkdir(parents=True, exist_ok=True)

    qreport = None
    if tables is None:
        log(f"loading source={source}")
        tables, qreport = load_raw(source, **(load_kwargs or {}))
    if qreport is not None:
        qreport.write(out)

    preds, metrics, params, thresholds, importances, shap_rows, pdp_rows = [], [], {}, {}, [], [], []
    manifest = {"run_id": run_id, "created_utc": datetime.now(timezone.utc).isoformat(), "data_source": source,
                "git_commit": _git_commit(), "python_version": platform.python_version(), "quick": quick,
                "tasks": tasks, "models": models, "n_index_events": {}, "prevalence": {}, "exclusions": {},
                "temporal_cutoff": {}, "split_sizes": {}, "asof_audit": {}}

    for task in tasks:
        cfg = get_task(task)
        t0 = time.time()
        index_events = build_index_events(tables, cfg)
        X, meta, view = build_features(tables, cfg, index_events)
        split = make_splits(meta, buffer_days=cfg.split_buffer_days, seed=cv["seed"])
        meta = meta.set_index("index_id")
        meta["split"] = split.values
        manifest["temporal_cutoff"][task] = split.attrs["temporal_cutoff"]
        manifest["n_index_events"][task] = int(len(meta))
        manifest["prevalence"][task] = prevalence(meta)
        manifest["exclusions"][task] = index_events.attrs.get("exclusions", {})
        manifest["split_sizes"][task] = meta["split"].value_counts().to_dict()
        manifest["asof_audit"][task] = view.audit
        log(f"{task}: {X.shape[0]} index events x {X.shape[1]} features, prevalence {prevalence(meta):.3f}, "
            f"splits {manifest['split_sizes'][task]} ({time.time() - t0:.0f}s)")
        X.join(meta, rsuffix="__meta").to_parquet(out / "features" / f"{task}.parquet")

        tr = meta["split"] == "train"
        Xtr, ytr, gtr = X[tr], meta.loc[tr, "label"].to_numpy(), meta.loc[tr, "patient_id"].to_numpy()
        screen = leak_screen(Xtr, pd.Series(ytr, index=Xtr.index), threshold=cfg.defaults["leak_screen_auroc"],
                             allowlist=cfg.defaults.get("leak_screen_allowlist"))
        screen.to_csv(out / f"leak_screen_{task}.csv", index=False)
        log(f"{task}: leak screen passed (max univariate AUROC {screen['auroc'].max():.3f}: "
            f"{screen.iloc[0]['feature']})")

        policy = mcfg["threshold_policy"][task]
        thresholds[task], params[task] = {}, {}
        for name in models:
            t1 = time.time()
            space = mcfg["models"][name]["search_space"]
            n_iter = cv.get("n_iter", mcfg["models"][name]["n_iter"])
            kw = dict(calibration=mcfg["calibration"], calibration_folds=cv["calibration_folds"],
                      random_state=cv["seed"])

            # ---- nested CV on training patients: honest out-of-fold predictions
            oof, fold = np.full(len(ytr), np.nan), np.full(len(ytr), -1)
            outer = StratifiedGroupKFold(cv["outer_folds"], shuffle=True, random_state=cv["seed"])
            outer_params = []
            for k, (a, b) in enumerate(outer.split(Xtr, ytr, gtr)):
                m = make_model(name, **kw)
                info = m.tune(Xtr.iloc[a], ytr[a], gtr[a], space, n_iter=n_iter, inner_folds=cv["inner_folds"],
                              scoring=cv["scoring"])
                outer_params.append(info["best_params"])
                m.fit(Xtr.iloc[a], ytr[a], gtr[a])
                oof[b], fold[b] = m.predict(Xtr.iloc[b]), k

            # ---- final model: tune + fit on all training patients
            m = make_model(name, **kw)
            info = m.tune(Xtr, ytr, gtr, space, n_iter=n_iter, inner_folds=cv["inner_folds"], scoring=cv["scoring"])
            m.fit(Xtr, ytr, gtr)
            m.save(out / "models" / f"{task}__{name}.joblib")
            thr = choose_threshold(ytr, oof, policy)
            thresholds[task][name] = {"threshold": thr, "policy": json.dumps(policy), "chosen_on": "oof"}
            params[task][name] = {**info, "outer_cv_folds": cv["outer_folds"], "outer_fold_best_params": outer_params}

            split_preds = {"oof": (Xtr.index, oof, fold)}
            for s in ("test_random", "test_temporal"):
                idx = meta.index[meta["split"] == s]
                if len(idx):
                    split_preds[s] = (idx, m.predict(X.loc[idx]), np.full(len(idx), -1))
            for s, (idx, p, f) in split_preds.items():
                y = meta.loc[idx, "label"].to_numpy()
                preds.append(pd.DataFrame({
                    "task": task, "model": name, "split": s, "fold": f, "patient_id": meta.loc[idx, "patient_id"].values,
                    "encounter_id": np.asarray(idx), "index_time": meta.loc[idx, "cutoff"].values, "y_true": y,
                    "y_prob": p, **{c: meta.loc[idx, c].astype(str).values for c in SUBGROUP_COLUMNS}}))
                for k_, v in compute_metrics(y, p, thr).items():
                    metrics.append({"task": task, "model": name, "split": s, "metric": k_, "value": v})

            # ---- explanations
            imp, shp, pdp = _explain(m, X, meta, task, name, quick, cv["seed"])
            importances.append(imp), shap_rows.append(shp), pdp_rows.append(pdp)
            mt = {r["metric"]: r["value"] for r in metrics if r["task"] == task and r["model"] == name
                  and r["split"] == "test_random"}
            log(f"{task}/{name}: oof AUROC {roc_auc_score(ytr, oof):.3f} | test_random AUROC {mt.get('auroc', np.nan):.3f} "
                f"AUPRC {mt.get('auprc', np.nan):.3f} Brier {mt.get('brier', np.nan):.3f} ({time.time() - t1:.0f}s)")

    pd.concat(preds).to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame(metrics).to_parquet(out / "metrics.parquet", index=False)
    pd.concat(importances).to_parquet(out / "global_importance.parquet", index=False)
    pd.concat(shap_rows).to_parquet(out / "shap.parquet", index=False)
    pd.concat(pdp_rows).to_parquet(out / "pdp.parquet", index=False)
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    (out / "params.json").write_text(json.dumps({"cv": cv, "calibration": mcfg["calibration"], **params},
                                                indent=2, default=str))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    if not (out / "quality_report.json").exists():
        (out / "quality_report.json").write_text("{}")
    (Path(runs_dir) / "latest.txt").write_text(run_id)
    log(f"run written to {out}")
    return out


def _explain(m, X, meta, task, name, quick, seed):
    rng = np.random.default_rng(seed)
    test_idx = meta.index[meta["split"] == "test_random"]
    if len(test_idx) == 0:
        test_idx = meta.index[meta["split"] == "train"]
    y_test = meta.loc[test_idx, "label"].to_numpy()

    # native global importance
    imp = m.global_explanation().assign(importance_sd=np.nan)

    # permutation importance on held-out patients (AUROC drop), raw input features
    n_perm = min(len(test_idx), 800 if quick else 3000)
    pi_idx = rng.choice(test_idx, size=n_perm, replace=False)
    pi = permutation_importance(m, X.loc[pi_idx], meta.loc[pi_idx, "label"].to_numpy(),
                                scoring=lambda est, Xs, ys: roc_auc_score(ys, est.predict(Xs)),
                                n_repeats=1 if quick else 3, random_state=seed, n_jobs=1)
    perm = pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean,
                         "importance_sd": pi.importances_std, "method": "permutation"})

    # local contributions on a sample -> long table + mean |contribution|
    n_shap = min(len(test_idx), 200 if quick else 1000)
    s_idx = rng.choice(test_idx, size=n_shap, replace=False)
    contrib, base, Xt = m.contributions(X.loc[s_idx])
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
            pdp.append({"task": task, "model": name, "feature": f, "grid_value": float(g),
                        "mean_prob": float(m.predict(Xg).mean())})

    imp_all = pd.concat([imp, perm, shap_imp], ignore_index=True)
    imp_all.insert(0, "model", name), imp_all.insert(0, "task", task)
    return imp_all, long, pd.DataFrame(pdp)
