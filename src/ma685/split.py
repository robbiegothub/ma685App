"""Patient-level split plus temporal holdout, and the automated leak screen.

Group A patients (train) and group B patients (test) never overlap.
  train         = A, index cutoff < T - buffer
  test_random   = B, index cutoff < T - buffer    (same era, unseen patients)
  test_temporal = B, index cutoff >= T           (later era, unseen patients: tests dataset shift)
A's events after T and everyone's events inside the buffer are not used.
ASSUMPTION: patient_id is stable (duplicate patients under different IDs would leak across groups;
the quality module flags likely duplicates).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def make_splits(meta: pd.DataFrame, test_frac: float = 0.25, temporal_cutoff: str | pd.Timestamp | None = None,
                buffer_days: int = 0, seed: int = 685) -> pd.Series:
    """Returns a Series aligned with meta: 'train', 'test_random', 'test_temporal' or 'unused'."""
    T = pd.Timestamp(temporal_cutoff) if temporal_cutoff is not None else default_temporal_cutoff(meta)
    rng = np.random.default_rng(seed)
    patients = np.array(sorted(meta["patient_id"].unique()))
    test_patients = set(rng.choice(patients, size=int(round(test_frac * len(patients))), replace=False))
    in_b = meta["patient_id"].isin(test_patients)
    early = meta["cutoff"] < T - pd.Timedelta(days=buffer_days)
    late = meta["cutoff"] >= T
    split = pd.Series("unused", index=meta.index, dtype=object)
    split[~in_b & early] = "train"
    split[in_b & early] = "test_random"
    split[in_b & late] = "test_temporal"
    split.attrs["temporal_cutoff"] = str(T.date())
    return split


def default_temporal_cutoff(meta: pd.DataFrame) -> pd.Timestamp:
    """Last ~20% of the time range becomes the temporal holdout, rounded to a month start."""
    q = meta["cutoff"].quantile(0.8)
    return pd.Timestamp(year=q.year, month=q.month, day=1)


class LeakSuspected(RuntimeError):
    pass


def leak_screen(X: pd.DataFrame, y: pd.Series, threshold: float = 0.85, allowlist: list[dict] | None = None,
                raise_on_hit: bool = True) -> pd.DataFrame:
    """Univariate AUROC of every numeric feature on TRAINING data. Too-good-to-be-true features fail.

    A single feature with AUROC > threshold (either direction) is usually a label proxy
    (e.g. a lab only drawn after the admission decision). Allowlist entries need a reason.
    """
    allowed = {a["feature"] for a in (allowlist or [])}
    rows = []
    for c in X.columns:
        x = pd.to_numeric(X[c], errors="coerce")
        # Missingness itself can leak (e.g. a lab drawn only once admission was decided).
        miss = x.isna().astype(int)
        if 0 < miss.sum() < len(miss):
            auc = roc_auc_score(y, miss)
            rows.append({"feature": f"{c}__missing", "auroc": max(auc, 1 - auc), "coverage": 1.0})
        if x.notna().sum() < 20 or x.nunique() < 2:
            continue
        auc = roc_auc_score(y[x.notna()], x[x.notna()])
        rows.append({"feature": c, "auroc": max(auc, 1 - auc), "coverage": float(x.notna().mean())})
    res = pd.DataFrame(rows, columns=["feature", "auroc", "coverage"]).sort_values("auroc", ascending=False)
    hits = res[(res["auroc"] > threshold) & ~res["feature"].isin(allowed)]
    if raise_on_hit and len(hits):
        raise LeakSuspected("possible label leakage, features too predictive on their own:\n" + hits.to_string())
    return res
