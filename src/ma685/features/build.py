"""Build one feature row per index event, using ONLY an AsOfView (never raw tables).

Feature building here is row-local: each value is computed from that index event's own visible
history. No statistic is pooled across patients (no imputation, scaling or target encoding), so it is
safe to run before the train/test split. Everything fitted (imputation, scaling, encoding) happens
inside the model pipelines, per CV fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..cohort.asof import AsOfView
from ..cohort.tasks import TaskConfig, build_index_events
from ..contract.spec import DRUG_CLASSES, LAB_CODES, VITAL_MEASURES
from .comorbidity import charlson_score, flag_codes

LOOKBACKS = (30, 90, 365)
HIGH_RISK_CLASSES = ("anticoagulant", "insulin", "opioid", "benzodiazepine", "antipsychotic", "immunosuppressant")

# Default reference ranges, used when a lab row has no ref_low/ref_high (contract units).
LAB_REF = {
    "wbc": (4.0, 11.0), "hgb": (12.0, 17.5), "plt": (150, 400), "sodium": (135, 145),
    "potassium": (3.5, 5.1), "bicarbonate": (22, 29), "bun": (7, 20), "creatinine": (0.6, 1.3),
    "glucose": (70, 140), "lactate": (0.5, 2.0), "troponin": (0, 14), "albumin": (3.5, 5.0),
}
VITAL_REF = {"hr": (50, 100), "sbp": (90, 160), "dbp": (50, 100), "rr": (10, 22), "spo2": (92, 100),
             "temp": (36.0, 38.0), "pain": (0, 6)}

DEMOGRAPHIC_CATEGORICALS = ["sex", "language", "insurance", "marital_status"]
RACE_ETHNICITY = ["race", "ethnicity"]
# Kept alongside features for subgroup/fairness analysis; never model inputs unless configured.
SUBGROUP_COLUMNS = ["sex", "race", "ethnicity", "insurance", "age_band"]


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, [0, 45, 65, 80, 200], right=False,
                  labels=["18-44", "45-64", "65-79", "80+"]).astype("object").fillna("unknown")


def build_features(tables: dict[str, pd.DataFrame], cfg: TaskConfig,
                   index_events: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, AsOfView]:
    """Returns (X, meta, view).

    X: one row per index event (index = index_id), model input columns only.
    meta: index_id, patient_id, cutoff, label and subgroup columns (never model inputs).
    """
    if index_events is None:
        index_events = build_index_events(tables, cfg)
    view = AsOfView(tables, index_events, cfg)
    base = view.index[["index_id"]].set_index("index_id")

    demo, subgroups = _demographics(view, cfg)
    parts = [
        demo,
        _current_encounter(view, cfg),
        _comorbidities(view),
        _measurements(view, "labs", "lab_code", LAB_CODES, LAB_REF),
        _measurements(view, "vitals", "measure", VITAL_MEASURES, VITAL_REF),
        _medications(view),
        _allergies(view),
        _complications(view),
        _utilization(view),
    ]
    X = pd.concat([base] + [p for p in parts if p.shape[1]], axis=1)
    meta = index_events.set_index("index_id")[["patient_id", "cutoff", "label"]].join(subgroups)
    X = X.reindex(meta.index)
    X.index.name = "index_id"
    # Count-type features: absent rows mean zero, not missing.
    count_cols = [c for c in X.columns if is_count_feature(c)]
    X[count_cols] = X[count_cols].fillna(0)
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(int)
    return X, meta.reset_index(), view


# --------------------------------------------------------------------------- blocks
def _demographics(view: AsOfView, cfg: TaskConfig):
    p = view.patients().set_index("index_id")
    age = (p["cutoff"] - p["birth_date"]).dt.days / 365.25
    out = pd.DataFrame({"age": age}, index=p.index)
    cats = DEMOGRAPHIC_CATEGORICALS + (RACE_ETHNICITY if cfg.defaults.get("use_race_ethnicity_as_features") else [])
    for c in cats:
        out[c] = p[c].astype("object")
    sub = pd.DataFrame({c: p[c].astype("object") for c in ["sex", "race", "ethnicity", "insurance"]}, index=p.index)
    sub["age_band"] = age_band(age)
    return out, sub


def _current_encounter(view: AsOfView, cfg: TaskConfig) -> pd.DataFrame:
    e = view.index_encounter().set_index("index_id")
    out = pd.DataFrame(index=e.index)
    if "acuity" in e:
        out["acuity"] = e["acuity"].astype("float")
    if "chief_complaint" in e:
        out["chief_complaint"] = e["chief_complaint"].astype("object")
    if "triage_time" in e:  # ED task
        t = e["triage_time"].fillna(e["start_time"])
        out["arrival_hour"] = e["start_time"].dt.hour.astype(float)
        out["arrival_weekend"] = (e["start_time"].dt.day_of_week >= 5).astype(int)
        out["door_to_triage_min"] = (t - e["start_time"]).dt.total_seconds() / 60
    if "end_time" in e:  # readmission task
        out["los_days"] = (e["end_time"] - e["start_time"]).dt.total_seconds() / 86400
        out["admission_type"] = e["admission_type"].astype("object")
        out["discharge_disposition"] = e["discharge_disposition"].astype("object")
        out["came_from_ed"] = e["linked_ed_encounter_id"].notna().astype(int)
        out["discharge_weekend"] = (e["end_time"].dt.day_of_week >= 5).astype(int)
    return out


def _comorbidities(view: AsOfView) -> pd.DataFrame:
    dx = view.rows("diagnoses")
    if dx.empty:
        return pd.DataFrame()
    dx = dx[dx["icd_version"] == 10]
    flags = flag_codes(dx["icd_code"])
    flags["index_id"] = dx["index_id"].values
    per = flags.groupby("index_id").max().astype(int)
    out = per.add_prefix("dx_").rename(columns=lambda c: c.replace("dx_elix_", "elix_"))
    out["charlson_score"] = charlson_score(per)
    out["n_dx_codes_365d"] = dx[dx["age_at_known"] <= pd.Timedelta(days=365)].groupby("index_id").size()
    return out


def _measurements(view: AsOfView, table: str, code_col: str, codes, ref: dict) -> pd.DataFrame:
    rows = view.rows(table)
    prefix = "lab" if table == "labs" else "vital"
    time_col = "known_time"
    rows = rows[rows["value"].notna()]
    cur = rows[rows["is_current"]].sort_values(time_col)
    feats = []
    if not cur.empty:
        g = cur.groupby(["index_id", code_col])["value"]
        agg = pd.concat({"first": g.first(), "last": g.last(), "min": g.min(), "max": g.max(), "n": g.size()},
                        axis=1).unstack(code_col)
        agg.columns = [f"{prefix}_{code}_{stat}" for stat, code in agg.columns]
        feats.append(agg)
        lo = cur[code_col].map({k: v[0] for k, v in ref.items()})
        hi = cur[code_col].map({k: v[1] for k, v in ref.items()})
        if "ref_low" in cur:
            lo = cur["ref_low"].fillna(lo)
            hi = cur["ref_high"].fillna(hi)
        abn = ((cur["value"] < lo) | (cur["value"] > hi)).astype(int)
        a = abn.groupby([cur["index_id"], cur[code_col]]).max().unstack(code_col)
        a.columns = [f"{prefix}_{c}_abnormal" for c in a.columns]
        feats.append(a)
        n_abn = abn.groupby(cur["index_id"]).sum().rename(f"n_{prefix}_abnormal_current")
        feats.append(n_abn.to_frame())
    prior = rows[~rows["is_current"] & (rows["age_at_known"] <= pd.Timedelta(days=365))]
    if not prior.empty and table == "labs":
        last = prior.sort_values(time_col).groupby(["index_id", code_col])["value"].last().unstack(code_col)
        last.columns = [f"{prefix}_{c}_prior_last" for c in last.columns]
        feats.append(last)
    out = pd.concat(feats, axis=1) if feats else pd.DataFrame()
    # Make the column set stable regardless of which codes happen to appear.
    stats = ["first", "last", "min", "max", "n", "abnormal"] + (["prior_last"] if table == "labs" else [])
    wanted = [f"{prefix}_{c}_{s}" for c in codes for s in stats]
    for col in wanted:
        if col not in out:
            out[col] = np.nan
    n_cols = [f"{prefix}_{c}_n" for c in codes]
    out[n_cols] = out[n_cols].fillna(0)
    return out


def _medications(view: AsOfView) -> pd.DataFrame:
    m = view.rows("medications")
    # Active list at cutoff: home meds documented within 365 d + meds from the current episode.
    m = m[(m["is_current"]) | ((m["source"] == "home") & (m["age_at_known"] <= pd.Timedelta(days=365)))]
    out = pd.DataFrame(index=view.index["index_id"])
    if m.empty:
        return out
    g = m.groupby("index_id")
    out["med_n_distinct"] = g["drug_name"].nunique()
    out["home_med_count"] = m[m["source"] == "home"].groupby("index_id")["drug_name"].nunique()
    out["med_n_discharge"] = m[m["source"] == "discharge"].groupby("index_id")["drug_name"].nunique()
    cls = pd.crosstab(m["index_id"], m["drug_class"]).clip(upper=1)
    for c in DRUG_CLASSES:
        out[f"med_class_{c}"] = cls[c] if c in cls else 0
    out["med_n_high_risk"] = sum(out[f"med_class_{c}"].fillna(0) for c in HIGH_RISK_CLASSES)
    out["polypharmacy"] = (out["med_n_distinct"].fillna(0) >= 5).astype(int)
    prior = view.rows("medications")
    prior = prior[~prior["is_current"] & (prior["age_at_known"] <= pd.Timedelta(days=365))]
    out["n_prior_meds_365d"] = prior.groupby("index_id")["drug_name"].nunique()
    return out


def _allergies(view: AsOfView) -> pd.DataFrame:
    a = view.rows("allergies")
    out = pd.DataFrame(index=view.index["index_id"])
    if a.empty:
        return out
    g = a.groupby("index_id")
    out["allergy_n"] = g.size()
    out["allergy_drug_any"] = a[a["allergen_type"] == "drug"].groupby("index_id").size().clip(upper=1)
    out["allergy_severe_any"] = a[a["severity"] == "severe"].groupby("index_id").size().clip(upper=1)
    return out


def _complications(view: AsOfView) -> pd.DataFrame:
    c = view.rows("complications")
    out = pd.DataFrame(index=view.index["index_id"])
    if c.empty:
        return out
    prior = c[~c["is_current"] & (c["age_at_known"] <= pd.Timedelta(days=365))]
    out["comp_prior_n_365d"] = prior.groupby("index_id").size()
    cur = c[c["is_current"]]
    if not cur.empty:
        ct = pd.crosstab(cur["index_id"], cur["complication"]).clip(upper=1).add_prefix("comp_current_")
        out = out.join(ct)
    return out


def _utilization(view: AsOfView) -> pd.DataFrame:
    e = view.rows("encounters")  # prior encounters only (finished before cutoff, index excluded)
    e = e[~e["is_current"]]
    out = pd.DataFrame(index=view.index["index_id"])
    for days in LOOKBACKS:
        w = e[e["age_at_known"] <= pd.Timedelta(days=days)]
        for t in ("ed", "inpatient"):
            out[f"n_prior_{t}_{days}d"] = w[w["encounter_type"] == t].groupby("index_id").size()
    w = e[e["age_at_known"] <= pd.Timedelta(days=365)]
    out["n_prior_outpatient_365d"] = w[w["encounter_type"] == "outpatient"].groupby("index_id").size()
    inp = e[e["encounter_type"] == "inpatient"]
    out["days_since_last_discharge"] = inp.groupby("index_id")["age_at_known"].min().dt.total_seconds() / 86400
    los = (w["end_time"] - w["start_time"]).dt.total_seconds() / 86400
    out["n_prior_inpatient_days_365d"] = los[w["encounter_type"] == "inpatient"].groupby(
        w.loc[w["encounter_type"] == "inpatient", "index_id"]).sum()
    return out


def is_count_feature(name: str) -> bool:
    """Count/flag features: no visible rows means 0, not missing."""
    return (name.startswith(("n_", "dx_", "elix_", "med_class_", "allergy_", "comp_"))
            or (name.startswith(("lab_", "vital_")) and name.endswith("_n"))
            or name in ("charlson_score", "med_n_distinct", "med_n_high_risk", "polypharmacy", "home_med_count",
                        "med_n_discharge"))


def align_columns(X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Reindex to a trained model's input columns (absent count features become 0, others missing)."""
    X = X.reindex(columns=columns)
    counts = [c for c in columns if is_count_feature(c)]
    X[counts] = X[counts].fillna(0)
    return X


def categorical_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if X[c].dtype == object or isinstance(X[c].dtype, pd.StringDtype)]


def numeric_columns(X: pd.DataFrame) -> list[str]:
    cats = set(categorical_columns(X))
    return [c for c in X.columns if c not in cats]
