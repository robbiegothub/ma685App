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

import fnmatch
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def hashed_test_patients(patient_ids, test_frac: float = 0.25, seed: int = 685) -> set:
    """Patients in the test group, decided per patient_id by a seeded hash. The assignment of a patient does
    not depend on which other patients are present, so every task and every data variant (clean / messy)
    gets the SAME patient split (like-for-like comparison)."""
    out = set()
    for pid in pd.unique(pd.Series(list(patient_ids), dtype=object).dropna()):
        h = hashlib.sha256(f"{seed}:{pid}".encode()).digest()
        if int.from_bytes(h[:8], "big") / 2 ** 64 < test_frac:
            out.add(pid)
    return out


def split_keys_from_truth(tables: dict, truth_dir) -> pd.Series | None:
    """SYNTHETIC ONLY. Map the raw patient ids of a normalized messy extract to the clean generator ids, using
    the truth key (``<extract>/truth/values.parquet``: field patient_id of each patients.csv line; the
    normalized row_id is "<site>:patients:<line>"). Used ONLY to assign the train/test split and to pair
    clean/messy rows; never for features. Returns a Series raw patient_id -> clean patient_id (patients
    without a truth entry are absent), or None if there is no truth key.
    """
    path = Path(truth_dir) / "values.parquet"
    if not path.exists():
        return None
    v = pd.read_parquet(path, columns=["site", "file", "line", "field", "true_value"])
    v = v[(v["file"].astype(str) == "patients") & (v["field"].astype(str) == "patient_id")]
    key = v["site"].astype(str) + ":patients:" + v["line"].astype(int).astype(str)
    truth = pd.Series(v["true_value"].astype(str).to_numpy(), index=key.to_numpy())
    pats = tables["patients"][["row_id", "patient_id"]].dropna()
    clean_id = pats["row_id"].astype(str).map(truth)
    out = pd.Series(clean_id.to_numpy(), index=pats["patient_id"].astype(str).to_numpy()).dropna()
    return out[~out.index.duplicated()]


def make_splits(meta: pd.DataFrame, test_frac: float = 0.25, temporal_cutoff: str | pd.Timestamp | None = None,
                buffer_days: int = 0, seed: int = 685, test_patients: set | None = None,
                key_col: str = "patient_id") -> pd.Series:
    """Returns a Series aligned with meta: 'train', 'test_random', 'test_temporal' or 'unused'.
    ``test_patients`` (e.g. from ``hashed_test_patients``) fixes group B; default: a seeded random draw.
    ``key_col``: the patient key column of meta (``split_key`` for cross-variant runs)."""
    T = pd.Timestamp(temporal_cutoff) if temporal_cutoff is not None else default_temporal_cutoff(meta)
    if test_patients is None:
        rng = np.random.default_rng(seed)
        patients = np.array(sorted(meta[key_col].unique()))
        test_patients = set(rng.choice(patients, size=int(round(test_frac * len(patients))), replace=False))
    in_b = meta[key_col].isin(test_patients)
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


def _allowed(feature: str, cls, allowlist: list[dict]) -> bool:
    """Allowlist entry: {feature: name or glob (e.g. 'lab_lipase_*'), reason: str, class: optional}.
    ``<feature>__missing`` rows match the entry of their feature."""
    base = feature[:-len("__missing")] if feature.endswith("__missing") else feature
    base = base.split("=", 1)[0]   # categorical level indicator "<col>=<level>"
    for a in allowlist:
        pat = a["feature"]
        if (fnmatch.fnmatchcase(feature, pat) or fnmatch.fnmatchcase(base, pat)) and (
                a.get("class") is None or a.get("class") == cls):
            return True
    return False


def leak_screen(X: pd.DataFrame, y: pd.Series, threshold: float = 0.85, allowlist: list[dict] | None = None,
                raise_on_hit: bool = True, min_per_side: int = 30, min_level_count: int = 20) -> pd.DataFrame:
    """Univariate AUROC of every numeric feature on TRAINING data. Too-good-to-be-true features fail.

    A single feature with AUROC > threshold (either direction) is usually a label proxy
    (e.g. a lab only drawn after the admission decision). Allowlist entries need a reason.
    Multi-class labels: one-vs-rest per class; a hit for ANY class fails, and the class is reported
    (column ``class``; absent for binary labels). For a value (not missingness) AUROC, at least
    ``min_per_side`` rows of the class and of the rest must have the value. Categorical columns are screened
    one level at a time (indicator ``<col>=<level>``). Every allowlist entry needs a non-empty ``reason``;
    an entry matches by feature name or glob, optionally only for one ``class``, and also covers the
    feature's ``__missing`` row and its categorical levels.
    """
    for a in allowlist or []:
        if not str(a.get("reason") or "").strip():
            raise ValueError(f"leak-screen allowlist entry {a!r} needs a non-empty 'reason'")
    y = pd.Series(np.asarray(y), index=X.index)
    vals = sorted(pd.unique(y).tolist(), key=str)
    binary = set(vals) <= {0, 1}
    targets = [(None, y.astype(int))] if binary else [(c, (y == c).astype(int)) for c in vals]
    rows = []
    cols = {}
    for c in X.columns:
        col = X[c]
        if col.dtype == object or isinstance(col.dtype, (pd.StringDtype, pd.CategoricalDtype)):
            # categoricals: one indicator per level seen at least min_level_count times ("<col>=<level>")
            counts = col.astype(object).fillna("missing").value_counts()
            for level in counts.index[counts >= min_level_count]:
                cols[f"{c}={level}"] = (col.astype(object).fillna("missing") == level).astype(float)
        else:
            cols[c] = pd.to_numeric(col, errors="coerce")
    for c, x in cols.items():
        miss = x.isna().astype(int)
        ok = x.notna()
        for cls, yy in targets:
            if yy.nunique() < 2:
                continue
            # Missingness itself can leak (e.g. a lab drawn only once admission was decided).
            if 0 < miss.sum() < len(miss):
                auc = roc_auc_score(yy, miss)
                rows.append({"feature": f"{c}__missing", "auroc": max(auc, 1 - auc), "coverage": 1.0,
                             "class": cls})
            if ok.sum() < 20 or x.nunique() < 2 or yy[ok].nunique() < 2:
                continue
            # one-vs-rest on a sparse lab: the AUROC among the few rows that HAVE the value says little about
            # leakage (the missingness check above covers the feature as a whole); require enough of both
            if cls is not None and min(int(yy[ok].sum()), int((1 - yy[ok]).sum())) < min_per_side:
                continue
            auc = roc_auc_score(yy[ok], x[ok])
            rows.append({"feature": c, "auroc": max(auc, 1 - auc), "coverage": float(ok.mean()), "class": cls})
    res = pd.DataFrame(rows, columns=["feature", "auroc", "coverage", "class"]).sort_values("auroc", ascending=False)
    res = res.reset_index(drop=True)
    if binary:
        res = res.drop(columns="class")
    res["allowlisted"] = [_allowed(f, (r.get("class") if not binary else None), allowlist or [])
                          for f, r in zip(res["feature"], res.to_dict("records"))]
    hits = res[(res["auroc"] > threshold) & ~res["allowlisted"]]
    if raise_on_hit and len(hits):
        raise LeakSuspected("possible label leakage, features too predictive on their own:\n" + hits.to_string())
    return res
