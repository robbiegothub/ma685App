"""30-day readmission at admission: data cleaning, leakage guard, four models, patient analysis.

Pure logic (no Streamlit) for the MA685 Assessment 5 app. Works on the flat file
HospitalAdmissions_2026.csv (one row per hospital stay), uploaded through the UI.

Leakage rule: a column is used only if it is on the admission-time allow-list below. Everything else
(discharge-time facts, outcomes, identifiers, any unknown extra column) is dropped and reported.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")

TARGET = "readmit_30"
RANDOM_STATE = 42

# ------------------------------------------------------------------ admission-time allow-list
CATEGORICAL = ["sex", "insurance", "language", "marital_status", "admission_type", "admission_source",
               "chief_complaint", "smoking_status"]
BINARY = ["lives_alone", "hx_diabetes", "hx_hypertension", "hx_heart_failure", "hx_copd", "hx_ckd",
          "hx_cancer", "hx_dementia", "on_anticoagulant", "on_insulin", "on_opioid"]
NUMERIC = ["age", "bmi", "prior_admissions_12m", "prior_ed_visits_6m", "days_since_last_discharge",
           "home_med_count", "heart_rate", "systolic_bp", "diastolic_bp", "resp_rate", "temperature", "spo2",
           "sodium", "potassium", "creatinine", "bun", "glucose", "hemoglobin", "wbc", "albumin", "bnp",
           "lactate"]
FEATURES = CATEGORICAL + BINARY + NUMERIC

# Reasons for every column we know is NOT a predictor. Unknown columns get a generic reason.
DROP_REASONS: dict[str, tuple[str, str]] = {
    "stay_id": ("Identifier", "Row ID for the stay; carries no clinical information."),
    "patient_id": ("Identifier", "Used only to split train/test by patient and to find previous stays; "
                                 "never a model input."),
    "admit_date": ("Identifier / calendar", "Known at admission but a calendar date, not a patient trait; "
                                            "used only to order a patient's stays."),
    "discharge_date": ("Known later", "Only known at discharge."),
    "length_of_stay": ("Known later", "Only known at discharge."),
    "icu_transfer": ("Known later", "Happens during the stay, after admission."),
    "discharge_disposition": ("Known later", "Decided at discharge."),
    "creatinine_discharge": ("Known later", "Lab drawn at discharge."),
    "hemoglobin_discharge": ("Known later", "Lab drawn at discharge."),
    "final_diagnosis_code": ("Known later", "Final diagnosis is coded at or after discharge."),
    "followup_within_7d": ("Known later", "Follow-up visit happens after discharge."),
    "days_to_readmission": ("Outcome (target leak)", "Only filled in when the patient was readmitted: "
                                                     "it encodes the answer."),
    TARGET: ("Target", "The outcome we predict."),
}

LABELS = {
    "age": "Age", "bmi": "BMI", "prior_admissions_12m": "Admissions in past 12 months",
    "prior_ed_visits_6m": "ED visits in past 6 months", "days_since_last_discharge": "Days since last discharge",
    "home_med_count": "Number of home medications", "heart_rate": "Heart rate", "systolic_bp": "Systolic BP",
    "diastolic_bp": "Diastolic BP", "resp_rate": "Respiratory rate", "temperature": "Temperature (°C)",
    "spo2": "SpO2 (%)", "sodium": "Sodium", "potassium": "Potassium", "creatinine": "Creatinine", "bun": "BUN",
    "glucose": "Glucose (mg/dL)", "hemoglobin": "Hemoglobin", "wbc": "WBC", "albumin": "Albumin", "bnp": "BNP",
    "lactate": "Lactate", "sex": "Sex", "insurance": "Insurance", "language": "Language",
    "marital_status": "Marital status", "admission_type": "Admission type", "admission_source": "Admission source",
    "chief_complaint": "Chief complaint", "smoking_status": "Smoking status", "lives_alone": "Lives alone",
    "hx_diabetes": "History: diabetes", "hx_hypertension": "History: hypertension",
    "hx_heart_failure": "History: heart failure", "hx_copd": "History: COPD", "hx_ckd": "History: CKD",
    "hx_cancer": "History: cancer", "hx_dementia": "History: dementia", "on_anticoagulant": "On anticoagulant",
    "on_insulin": "On insulin", "on_opioid": "On opioid",
}

# Physically impossible / implausible limits (outside = impossible; set to missing for modeling).
PLAUSIBLE: dict[str, tuple[float, float]] = {
    "age": (18, 110),  # adult inpatient cohort: every non-error age in the file is >= 18
    "bmi": (10, 90), "prior_admissions_12m": (0, 60), "prior_ed_visits_6m": (0, 100),
    "days_since_last_discharge": (0, 20000), "home_med_count": (0, 60),
    "heart_rate": (20, 250), "systolic_bp": (40, 300), "diastolic_bp": (20, 200), "resp_rate": (4, 70),
    "temperature": (30, 45), "spo2": (50, 100), "sodium": (100, 180), "potassium": (1.5, 10),
    "creatinine": (0.1, 25), "bun": (1, 250), "glucose": (20, 2000), "hemoglobin": (2, 25), "wbc": (0.1, 200),
    "albumin": (0.5, 7), "bnp": (0, 50000), "lactate": (0.1, 30), "length_of_stay": (0, 365),
}

# Adult reference ranges used in the patient analysis.
NORMAL: dict[str, tuple[float, float]] = {
    "heart_rate": (60, 100), "systolic_bp": (90, 140), "diastolic_bp": (60, 90), "resp_rate": (12, 20),
    "temperature": (36.1, 38.0), "spo2": (95, 100), "sodium": (135, 145), "potassium": (3.5, 5.0),
    "creatinine": (0.6, 1.3), "bun": (7, 20), "glucose": (70, 140), "hemoglobin": (12, 17.5), "wbc": (4, 11),
    "albumin": (3.5, 5.0), "bnp": (0, 100), "lactate": (0.5, 2.0), "bmi": (18.5, 30),
}

CAT_FIX: dict[str, dict[str, str]] = {
    "sex": {"male": "Male", "m": "Male", "female": "Female", "f": "Female", "u": "Unknown", "unknown": "Unknown"},
    "insurance": {"medicare": "Medicare", "medicaid": "Medicaid", "private": "Private", "self-pay": "Self-pay",
                  "self pay": "Self-pay", "selfpay": "Self-pay"},
    "admission_type": {"emergency": "Emergency", "emer.": "Emergency", "emer": "Emergency", "urgent": "Urgent",
                       "elective": "Elective"},
    "smoking_status": {"never": "Never", "former": "Former", "ex-smoker": "Former", "current": "Current"},
}


# ------------------------------------------------------------------ cleaning
@dataclass
class CleanReport:
    duplicates_removed: int = 0
    unit_fixes: dict[str, int] = field(default_factory=dict)
    label_fixes: dict[str, int] = field(default_factory=dict)
    impossible: dict[str, int] = field(default_factory=dict)


def clean(df: pd.DataFrame, drop_duplicates: bool = True) -> tuple[pd.DataFrame, CleanReport]:
    """Harmonize labels, fix obvious unit errors, blank impossible values. Never invents values."""
    rep = CleanReport()
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    if drop_duplicates:
        n = len(out)
        out = out.drop_duplicates()
        if "stay_id" in out:
            out = out.drop_duplicates(subset="stay_id", keep="first")
        rep.duplicates_removed = n - len(out)
    for c in CATEGORICAL:
        if c in out:
            s = out[c].astype("string").str.strip()
            s = s.mask(s.isin(["", "nan", "NaN", "None"]))
            fixed = s.map(lambda v: CAT_FIX.get(c, {}).get(v.lower(), v) if isinstance(v, str) else v)
            rep.label_fixes[c] = int(((fixed != s) & s.notna()).sum())
            out[c] = fixed.astype(object).where(fixed.notna(), np.nan)
    for c in NUMERIC + BINARY + ["length_of_stay"]:
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    if "temperature" in out:  # Fahrenheit entries (90-110) -> Celsius
        m = out["temperature"].between(90, 110)
        out.loc[m, "temperature"] = ((out.loc[m, "temperature"] - 32) * 5 / 9).round(1)
        rep.unit_fixes["temperature (°F → °C)"] = int(m.sum())
    if "glucose" in out:  # mmol/L entries (<30 is impossible in mg/dL) -> mg/dL
        m = out["glucose"].between(1, 30, inclusive="left")
        out.loc[m, "glucose"] = (out.loc[m, "glucose"] * 18.0).round(0)
        rep.unit_fixes["glucose (mmol/L → mg/dL)"] = int(m.sum())
    for c, (lo, hi) in PLAUSIBLE.items():
        if c in out:
            bad = out[c].notna() & ~out[c].between(lo, hi)
            rep.impossible[c] = int(bad.sum())
            out.loc[bad, c] = np.nan
    for c in BINARY:
        if c in out:
            bad = out[c].notna() & ~out[c].isin([0, 1])
            rep.impossible[c] = rep.impossible.get(c, 0) + int(bad.sum())
            out.loc[bad, c] = np.nan
    return out, rep


def data_summary(raw: pd.DataFrame) -> dict[str, Any]:
    cleaned, rep = clean(raw)
    miss = raw.isna().sum()
    imp = pd.Series(rep.impossible, dtype=int)
    per_col = pd.DataFrame({
        "dtype": raw.dtypes.astype(str),
        "missing": miss,
        "missing_%": (100 * miss / max(len(raw), 1)).round(1),
        "impossible": imp.reindex(raw.columns).fillna(0).astype(int),
    })
    y = pd.to_numeric(raw.get(TARGET), errors="coerce") if TARGET in raw else pd.Series(dtype=float)
    return {
        "rows": len(raw), "columns": raw.shape[1],
        "patients": int(raw["patient_id"].nunique()) if "patient_id" in raw else None,
        "missing_cells": int(miss.sum()),
        "impossible_cells": int(imp.sum()),
        "duplicates": rep.duplicates_removed,
        "readmissions": int((y == 1).sum()), "readmit_rate": float((y == 1).mean()) if len(y) else float("nan"),
        "per_column": per_col, "report": rep, "cleaned": cleaned,
    }


def dropped_columns(columns: list[str]) -> pd.DataFrame:
    rows = []
    for c in columns:
        if c in FEATURES:
            continue
        cat, why = DROP_REASONS.get(c, ("Not on admission allow-list",
                                        "Unknown column: not confirmed to be known at admission, so dropped."))
        rows.append({"column": c, "category": cat, "why dropped": why})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ models (one shared interface)
def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), NUMERIC),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL),
    ])


class RiskModel:
    """Shared interface: fit(X, y) and predict(X) / predict_proba(X) on raw admission columns."""

    def __init__(self, name: str, estimator: Any):
        self.name = name
        self.pipe = Pipeline([("prep", make_preprocessor()), ("clf", estimator)])
        self.threshold = 0.5

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RiskModel":
        self.pipe.fit(X[FEATURES], y)
        self.threshold = float(np.mean(y))  # flag patients above the base rate
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(X[FEATURES])[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)


def build_models() -> list[RiskModel]:
    models = [
        RiskModel("Elastic-net logistic regression",
                  LogisticRegression(solver="saga", l1_ratio=0.5, C=0.1, max_iter=5000)),
        RiskModel("Random forest", RandomForestClassifier(n_estimators=300, min_samples_leaf=10, n_jobs=-1,
                                                          random_state=RANDOM_STATE)),
    ]
    try:
        from lightgbm import LGBMClassifier
        models.append(RiskModel("LightGBM", LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                                           min_child_samples=30, subsample=0.8, subsample_freq=1,
                                                           colsample_bytree=0.8, random_state=RANDOM_STATE,
                                                           verbose=-1)))
    except Exception:  # pragma: no cover
        models.append(RiskModel("Gradient boosting (sklearn)",
                                HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                               random_state=RANDOM_STATE)))
    try:
        from interpret.glassbox import ExplainableBoostingClassifier
        models.append(RiskModel("Explainable boosting machine (EBM)",
                                ExplainableBoostingClassifier(interactions=3, outer_bags=4, n_jobs=-1,
                                                              random_state=RANDOM_STATE)))
    except Exception:  # pragma: no cover
        from sklearn.tree import DecisionTreeClassifier
        models.append(RiskModel("Decision tree", DecisionTreeClassifier(max_depth=5, min_samples_leaf=30,
                                                                        random_state=RANDOM_STATE)))
    return models


def _metrics(y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, float]:
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return {
        "AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
        "Sensitivity": tp / max(tp + fn, 1), "Specificity": tn / max(tn + fp, 1), "PPV": tp / max(tp + fp, 1),
        "Accuracy": (tp + tn) / max(len(y), 1), "Threshold": thr,
    }


@dataclass
class TrainResult:
    models: dict[str, RiskModel]
    table: pd.DataFrame
    best: str
    importance: pd.DataFrame
    reference: dict[str, Any]        # typical (median / mode) training values
    categories: dict[str, list[str]]
    n_train: int; n_test: int; train_patients: int; test_patients: int
    train_rate: float; test_rate: float
    history: pd.DataFrame            # cleaned stays, for previous-stay lookup


def train_all(raw: pd.DataFrame) -> TrainResult:
    df, _ = clean(raw)
    df = df[df[TARGET].isin([0, 1])].copy()
    for c in FEATURES:
        if c not in df:
            df[c] = np.nan
    y = df[TARGET].astype(int).to_numpy()
    groups = df["patient_id"] if "patient_id" in df else pd.Series(np.arange(len(df)), index=df.index)
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
                  .split(df, y, groups))
    Xtr, Xte, ytr, yte = df.iloc[tr], df.iloc[te], y[tr], y[te]
    assert not set(groups.iloc[tr]) & set(groups.iloc[te]), "patient overlap between train and test"

    rows, fitted = [], {}
    for m in build_models():
        m.fit(Xtr, ytr)
        fitted[m.name] = m
        rows.append({"Model": m.name, **_metrics(yte, m.predict_proba(Xte), m.threshold)})
    table = pd.DataFrame(rows).sort_values(["AUROC", "Brier"], ascending=[False, True]).reset_index(drop=True)
    best = table.loc[0, "Model"]

    bm = fitted[best]

    rng = np.random.default_rng(RANDOM_STATE)
    base = roc_auc_score(yte, bm.predict_proba(Xte))
    means, sds = [], []
    for c in FEATURES:  # permutation importance on raw columns: AUROC drop when the column is shuffled
        drops = []
        for _ in range(3):
            X2 = Xte.copy(); X2[c] = rng.permutation(X2[c].to_numpy())
            drops.append(base - roc_auc_score(yte, bm.predict_proba(X2)))
        means.append(float(np.mean(drops))); sds.append(float(np.std(drops)))
    imp = pd.DataFrame({"feature": FEATURES, "importance": means, "sd": sds})
    imp["label"] = imp["feature"].map(LABELS)
    imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)

    ref: dict[str, Any] = {}
    for c in NUMERIC:
        ref[c] = float(Xtr[c].median()) if Xtr[c].notna().any() else np.nan
    for c in BINARY + CATEGORICAL:
        mode = Xtr[c].mode(dropna=True)
        ref[c] = mode.iloc[0] if len(mode) else np.nan
    cats = {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL}

    return TrainResult(models=fitted, table=table, best=best, importance=imp, reference=ref, categories=cats,
                       n_train=len(tr), n_test=len(te), train_patients=int(groups.iloc[tr].nunique()),
                       test_patients=int(groups.iloc[te].nunique()), train_rate=float(ytr.mean()),
                       test_rate=float(yte.mean()), history=df)


# ------------------------------------------------------------------ new patient analysis
REC: dict[str, str] = {
    "prior_admissions_12m": "Frequent recent admissions: enroll in transitional-care / case management and book "
                            "a follow-up visit within 7 days of discharge.",
    "prior_ed_visits_6m": "Frequent ED use: case-management referral, clear plan for who to call before "
                          "returning to the ED.",
    "days_since_last_discharge": "Recent discharge: review why the last discharge plan failed; early follow-up "
                                 "call within 48 hours.",
    "hx_heart_failure": "Heart failure: daily weights, diuretic plan, low-salt teaching, cardiology / HF clinic "
                        "follow-up within 7 days.",
    "bnp": "Elevated BNP: optimize volume status before discharge; HF follow-up within 7 days.",
    "hx_copd": "COPD: inhaler technique check, written action plan, pulmonary follow-up; consider pulmonary rehab.",
    "spo2": "Low oxygen saturation: assess home oxygen need before discharge.",
    "resp_rate": "Abnormal breathing rate: make sure respiratory status is stable before discharge.",
    "hx_diabetes": "Diabetes: diabetes education and glucose-monitoring plan; review regimen.",
    "on_insulin": "Insulin: reconcile insulin doses and teach hypoglycemia recognition.",
    "glucose": "Abnormal glucose: adjust diabetes regimen; check glucose control before discharge.",
    "hx_ckd": "CKD: renal dosing review of medications; nephrology follow-up.",
    "creatinine": "Abnormal creatinine: repeat kidney function before discharge; renally dose medications.",
    "bun": "Abnormal BUN: assess hydration and kidney function; repeat labs.",
    "potassium": "Abnormal potassium: correct and recheck before discharge.",
    "sodium": "Abnormal sodium: correct and recheck before discharge.",
    "home_med_count": "Many home medications: pharmacist medication reconciliation and deprescribing review.",
    "on_anticoagulant": "Anticoagulant: bleeding-risk teaching and INR/level monitoring plan.",
    "on_opioid": "Opioid: opioid-safety teaching; review pain plan and naloxone.",
    "lives_alone": "Lives alone: social-work assessment, home-health services, confirm a support contact.",
    "hx_dementia": "Dementia: involve caregiver in discharge teaching; home-safety assessment.",
    "age": "Older age: geriatric / functional assessment and home-safety review.",
    "hemoglobin": "Abnormal hemoglobin: evaluate anemia; repeat CBC before discharge.",
    "albumin": "Low albumin: nutrition consult.",
    "bmi": "BMI outside healthy range: nutrition consult.",
    "wbc": "Abnormal WBC: confirm infection is treated and resolving before discharge.",
    "lactate": "Elevated lactate: confirm resolution of the acute illness before discharge.",
    "temperature": "Abnormal temperature: confirm fever / infection resolved before discharge.",
    "heart_rate": "Abnormal heart rate: confirm hemodynamic stability before discharge.",
    "systolic_bp": "Abnormal blood pressure: review antihypertensives; BP check at follow-up.",
    "diastolic_bp": "Abnormal blood pressure: review antihypertensives; BP check at follow-up.",
    "admission_source": "Admission source: coordinate a warm handoff with the referring facility.",
    "admission_type": "Unplanned admission: disease-specific discharge plan and early follow-up.",
    "chief_complaint": "Chief complaint: give a condition-specific discharge plan and warning signs.",
    "insurance": "Coverage: financial counseling / help getting discharge medications.",
    "language": "Language: interpreter for discharge teaching and teach-back.",
    "smoking_status": "Smoking: cessation counseling and nicotine replacement.",
    "hx_cancer": "Cancer: coordinate with oncology on follow-up and symptom plan.",
    "hx_hypertension": "Hypertension: review antihypertensives; BP check at follow-up.",
    "marital_status": "Social support: confirm who will help at home after discharge.",
    "sex": "Standard discharge planning; ensure follow-up appointment.",
}
COMMENT_FLAGS = {
    "homeless": "Comments mention housing instability: social-work referral for housing before discharge.",
    "no ride": "Comments mention transport: arrange transportation for follow-up visits.",
    "transport": "Comments mention transport: arrange transportation for follow-up visits.",
    "missed": "Comments mention missed doses/visits: adherence counseling and pill organizer / blister packs.",
    "non-adher": "Comments mention non-adherence: adherence counseling and simplified regimen.",
    "noncomplian": "Comments mention non-adherence: adherence counseling and simplified regimen.",
    "fall": "Comments mention falls: PT/OT evaluation and home-safety assessment.",
    "alone": "Comments mention living alone / little support: social-work assessment.",
    "alcohol": "Comments mention alcohol: screening and brief intervention; withdrawal plan.",
    "confus": "Comments mention confusion: delirium screen; involve caregiver.",
}


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, (float, np.floating)):
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return str(v)


def _display(c: str, v: Any) -> str:
    if c in BINARY and not pd.isna(v):
        return "Yes" if int(v) == 1 else "No"
    return _fmt(v)


def risk_band(p: float, base: float) -> str:
    if p >= 2 * base:
        return "High"
    if p >= base:
        return "Elevated"
    return "Low"


def analyze_patient(res: TrainResult, patient: dict[str, Any], model_name: Optional[str] = None,
                    patient_id: Optional[str] = None, admit_date: Optional[str] = None,
                    comments: str = "") -> dict[str, Any]:
    """Risk, top reasons, values vs normal ranges, change since previous stay, recommendations."""
    model = res.models[model_name or res.best]
    row = {c: patient.get(c, np.nan) for c in FEATURES}
    raw_row = pd.DataFrame([row])
    cleaned, rep = clean(raw_row, drop_duplicates=False)
    x = cleaned[FEATURES].iloc[[0]].copy()
    warn = [f"{LABELS[c]}: value outside plausible range, ignored" for c, n in rep.impossible.items() if n]
    warn += [f"{k}: converted" for k, n in rep.unit_fixes.items() if n]
    blanks = [LABELS[c] for c in FEATURES if pd.isna(x.iloc[0][c])]

    p = float(model.predict_proba(x)[0])

    # local reasons: change in risk when one entered value is replaced by the typical training value
    entered = [c for c in FEATURES if not pd.isna(x.iloc[0][c]) and x.iloc[0][c] != res.reference.get(c)]
    reasons = pd.DataFrame(columns=["feature", "factor", "patient value", "typical value", "risk change (pts)"])
    if entered:
        alt = pd.concat([x] * len(entered), ignore_index=True)
        for i, c in enumerate(entered):
            alt.loc[i, c] = res.reference.get(c)
        delta = p - model.predict_proba(alt)
        reasons = pd.DataFrame({
            "feature": entered, "factor": [LABELS[c] for c in entered],
            "patient value": [_display(c, x.iloc[0][c]) for c in entered],
            "typical value": [_display(c, res.reference.get(c)) for c in entered],
            "risk change (pts)": np.round(100 * delta, 1),
        }).sort_values("risk change (pts)", ascending=False)
    top = reasons[reasons["risk change (pts)"] > 0].head(5)

    ranges = []
    for c, (lo, hi) in NORMAL.items():
        v = x.iloc[0][c]
        status = "not entered" if pd.isna(v) else ("LOW" if v < lo else "HIGH" if v > hi else "normal")
        ranges.append({"measure": LABELS[c], "value": _fmt(v), "normal range": f"{_fmt(lo)}–{_fmt(hi)}",
                       "status": status})
    ranges = pd.DataFrame(ranges)

    # previous stay
    changes, prev_info = pd.DataFrame(), None
    if patient_id and "patient_id" in res.history:
        h = res.history[res.history["patient_id"].astype(str) == str(patient_id).strip()].copy()
        if "admit_date" in h and len(h):
            h["_d"] = pd.to_datetime(h["admit_date"], errors="coerce")
            if admit_date:
                h = h[h["_d"] < pd.to_datetime(admit_date)]
            h = h.sort_values("_d")
        if len(h):
            prev = h.iloc[-1]
            prev_info = {k: _fmt(prev.get(k)) for k in ["stay_id", "admit_date", "discharge_date",
                                                        "length_of_stay", "discharge_disposition"] if k in prev}
            prev_info["previous stays on file"] = len(h)
            rows = []
            for c in FEATURES:
                a, b = prev.get(c), x.iloc[0][c]
                if pd.isna(a) and pd.isna(b):
                    continue
                if c in NUMERIC and not pd.isna(a) and not pd.isna(b):
                    if abs(float(b) - float(a)) < 1e-9:
                        continue
                    d = float(b) - float(a)
                    rows.append({"variable": LABELS[c], "previous stay": _fmt(a), "now": _fmt(b),
                                 "change": f"{d:+.2f}".rstrip("0").rstrip(".")})
                elif str(a) != str(b):
                    rows.append({"variable": LABELS[c], "previous stay": _display(c, a), "now": _display(c, b),
                                 "change": "not entered now" if pd.isna(b) else
                                 ("new" if pd.isna(a) else "changed")})
            changes = pd.DataFrame(rows)
    elif not pd.isna(x.iloc[0]["days_since_last_discharge"]):
        prev_info = {"note": f"Previous discharge reported {_fmt(x.iloc[0]['days_since_last_discharge'])} days "
                             "ago; no matching record in the loaded data to compare."}

    recs, seen = [], set()
    for _, r in top.iterrows():
        t = REC.get(r["feature"], "Address this factor in the discharge plan.")
        f = r["feature"]
        if f in NORMAL and NORMAL[f][0] <= float(x.iloc[0][f]) <= NORMAL[f][1]:
            t = (f"{r['factor']} is within the normal range but adds risk versus a typical patient: "
                 "recheck before discharge.")
        if r["feature"] == "chief_complaint":
            t = f"Chief complaint ({r['patient value']}): condition-specific discharge plan and warning signs."
        if t not in seen:
            recs.append({"because": f"{r['factor']} = {r['patient value']}", "recommendation": t}); seen.add(t)
    low = (comments or "").lower()
    for k, t in COMMENT_FLAGS.items():
        if k in low and t not in seen:
            recs.append({"because": "Comments", "recommendation": t}); seen.add(t)
    if risk_band(p, res.train_rate) != "Low" and not any("7 days" in r["recommendation"] for r in recs):
        recs.append({"because": "Overall risk above average",
                     "recommendation": "Schedule a follow-up visit within 7 days and a phone call within 48 hours."})
    if not recs:
        recs.append({"because": "Low risk", "recommendation": "Standard discharge planning and routine follow-up."})

    return {"risk": p, "band": risk_band(p, res.train_rate), "base_rate": res.train_rate, "model": model.name,
            "threshold": model.threshold, "flag": p >= model.threshold, "top_reasons": top,
            "all_reasons": reasons, "ranges": ranges, "changes": changes, "previous": prev_info,
            "recommendations": pd.DataFrame(recs), "warnings": warn, "blanks": blanks, "comments": comments,
            "inputs": {LABELS[c]: _display(c, x.iloc[0][c]) for c in FEATURES}}


# ------------------------------------------------------------------ report + AI payload
def report_html(a: dict[str, Any], title: str) -> str:
    def t(df: pd.DataFrame) -> str:
        return "<p><i>None.</i></p>" if df is None or df.empty else df.to_html(index=False, border=0)
    prev = "".join(f"<li><b>{k}</b>: {v}</li>" for k, v in (a["previous"] or {}).items()) or "<li>No previous stay "\
           "found in the loaded data.</li>"
    inputs = pd.DataFrame([{"field": k, "value": v} for k, v in a["inputs"].items() if v != "—"])
    import html as _h
    return f"""<html><head><meta charset="utf-8"><title>{_h.escape(title)}</title>
<style>body{{font-family:Arial,sans-serif;margin:24px;font-size:13px}} table{{border-collapse:collapse;margin:6px 0}}
td,th{{border:1px solid #bbb;padding:3px 8px;text-align:left}} h1{{font-size:20px}} h2{{font-size:15px;margin-top:18px}}
</style></head><body>
<h1>{_h.escape(title)}</h1>
<p><b>30-day readmission risk: {100*a['risk']:.1f}% ({a['band']})</b> — model: {_h.escape(a['model'])};
average risk in training data {100*a['base_rate']:.1f}%; flagged as high risk: {'YES' if a['flag'] else 'no'}
(threshold {100*a['threshold']:.1f}%).</p>
<h2>Top reasons for this risk</h2>{t(a['top_reasons'].drop(columns=['feature']))}
<h2>Values against normal ranges</h2>{t(a['ranges'])}
<h2>What changed since the previous stay</h2><ul>{prev}</ul>{t(a['changes'])}
<h2>Recommendations</h2>{t(a['recommendations'])}
<h2>Comments</h2><p>{_h.escape(a['comments'] or '—')}</p>
<h2>Data notes</h2><p>{_h.escape('; '.join(a['warnings']) or 'None')}. Left blank: {_h.escape(', '.join(a['blanks']) or 'none')}.</p>
<h2>Inputs entered</h2>{t(inputs)}
<p style="color:#666">Research prototype for MA685. Not for clinical use.</p></body></html>"""


def ai_payload(summary: dict[str, Any], res: TrainResult) -> dict[str, Any]:
    """Aggregate output only: no patient rows, no identifiers."""
    tbl = res.table.copy()
    return {
        "task": "Predict 30-day readmission using only information known at hospital admission.",
        "dataset": {"stays": summary["rows"], "columns": summary["columns"], "patients": summary["patients"],
                    "readmission_rate": round(summary["readmit_rate"], 3),
                    "duplicate_rows_removed": summary["duplicates"],
                    "impossible_values_blanked": summary["impossible_cells"],
                    "most_missing_columns_%": summary["per_column"]["missing_%"].sort_values(ascending=False)
                    .head(5).to_dict()},
        "columns_dropped_for_leakage": dropped_columns(list(summary["per_column"].index))["column"].tolist(),
        "split": {"train_stays": res.n_train, "test_stays": res.n_test, "train_patients": res.train_patients,
                  "test_patients": res.test_patients, "note": "split by patient; no patient in both sets"},
        "model_metrics_on_test": tbl.round(3).to_dict(orient="records"),
        "best_model": res.best,
        "top_10_variable_importance_(AUROC_drop_when_shuffled)":
            {r.label: round(float(r.importance), 4) for r in res.importance.head(10).itertuples()},
    }
