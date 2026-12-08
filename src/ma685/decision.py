"""Decision support for dx_check: model output -> what the RN sees (config/decision_support.yaml).

Used by the API (/check-diagnosis, src/ma685/api/dx_schemas.py) and by train.py (agreement levels on
predictions, thresholds written to decision_support.json). Decision support, not a verdict: no text here
ever says a diagnosis is "wrong"; it says how well the entered chart supports it.

    thresholds = load_thresholds(run_dir)                       # derived on OOF predictions at train time
    comp = completeness(X_row, cfg)                             # Completeness shape
    level, label, reduced = agreement(p, thresholds, comp["score"], cfg)
    alts = alternatives(proba_row, model.classes_, exclude=proposed, k=3, displays=load_displays())
    ev = evidence(model, X_row, target_class=proposed, top_k=6)  # EvidenceItem shape
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import REPO_ROOT
from .cohort.tasks import load_dx_targets
from .features.reference import LAB_DISPLAY, LAB_REF, LAB_UNITS, VITAL_DISPLAY, VITAL_REF, VITAL_UNITS

DECISION_CONFIG_PATH = REPO_ROOT / "config" / "decision_support.yaml"
LEVELS = ("well_supported", "uncertain", "not_well_supported")
OTHER_DISPLAY = "Other diagnosis (not one of the modeled groups)"

# Administrative / operational inputs: still model inputs, but not shown to the RN as clinical evidence.
NON_CLINICAL = {"insurance", "language", "marital_status", "race", "ethnicity", "arrival_hour",
                "arrival_weekend", "door_to_triage_min"}

HISTORY_DISPLAY = {
    "pneumonia": "pneumonia", "heart_failure": "heart failure", "copd_asthma": "COPD or asthma",
    "pulmonary_embolism": "pulmonary embolism", "acs": "acute coronary syndrome", "sepsis": "sepsis",
    "uti": "urinary tract infection", "aki": "acute kidney injury", "gi_bleed": "GI bleeding",
    "dka": "DKA / hyperglycemic crisis", "liver_decompensation": "decompensated liver disease",
    "chronic_liver_disease": "chronic liver disease", "stroke_tia": "stroke or TIA", "cellulitis": "cellulitis",
    "pancreatitis": "pancreatitis", "syncope": "syncope",
}
CHARLSON_DISPLAY = {
    "mi": "myocardial infarction", "chf": "heart failure", "pvd": "peripheral vascular disease",
    "cerebrovascular": "cerebrovascular disease", "dementia": "dementia", "chronic_pulmonary": "chronic lung disease",
    "rheumatic": "rheumatic disease", "peptic_ulcer": "peptic ulcer disease", "mild_liver": "liver disease",
    "diabetes": "diabetes", "diabetes_complicated": "diabetes with complications", "hemiplegia": "hemiplegia",
    "renal": "chronic kidney disease", "cancer": "cancer", "severe_liver": "severe liver disease",
    "metastatic": "metastatic cancer", "hiv": "HIV/AIDS",
}
KEY_FIELD_DISPLAY = {"age": "age", "sex": "sex", "chief_complaint": "chief complaint", "acuity": "triage acuity",
                     **{k: v.lower() if k not in ("wbc", "bun", "inr", "bnp") else v for k, v in LAB_DISPLAY.items()},
                     **{k: v.lower() for k, v in VITAL_DISPLAY.items()}}
_STAT_WORD = {"first": "first ", "last": "", "min": "lowest ", "max": "highest "}
_MEAS_RE = re.compile(r"^(lab|vital)_(.+?)_(prior_last|first|last|min|max|abnormal|n)$")


# ================================================================================ config / files
def load_config(path=DECISION_CONFIG_PATH) -> dict:
    return yaml.safe_load(open(path, encoding="utf-8"))


def load_displays() -> dict:
    """Group id -> display text (config/diagnosis_targets.yaml), plus the ``other`` class."""
    t = load_dx_targets()
    out = {g["id"]: g.get("display", g["id"]) for g in t["pool"]}
    out[t.get("other_class", "other")] = OTHER_DISPLAY
    return out


def load_thresholds(run_dir, model: str | None = None) -> dict:
    """decision_support.json of a run. Top level = the default model's thresholds; ``model`` picks
    another model's thresholds (``per_model``) when available."""
    d = json.loads((Path(run_dir) / "decision_support.json").read_text(encoding="utf-8"))
    if model is not None and model in d.get("per_model", {}):
        return d["per_model"][model]
    return d


def _agreement_cfg(cfg: dict) -> dict:
    return cfg.get("agreement", cfg)


def _labels(cfg: dict) -> dict:
    levels = _agreement_cfg(cfg).get("levels", [])
    out = {lv["id"]: lv.get("label", lv["id"]) for lv in levels}
    defaults = {"well_supported": "Well supported by the chart",
                "uncertain": "Uncertain: the chart partly supports it",
                "not_well_supported": "Not well supported by the chart"}
    return {k: out.get(k, v) for k, v in defaults.items()}


def _default_cutoffs(cfg: dict) -> tuple[float, float]:
    mins = {lv["id"]: float(lv["min_probability"]) for lv in _agreement_cfg(cfg).get("levels", [])}
    return mins.get("well_supported", 0.55), mins.get("uncertain", 0.20)


# ================================================================================ thresholds
def derive_thresholds(support_prob_oof, initial_correct_oof, cfg: dict) -> dict:
    """Agreement cutoffs from OUT-OF-FOLD support probabilities of in-scope training cases.

    - ``uncertain`` (below it: not_well_supported) = the largest cutoff such that at most
      ``max_alert_rate_when_correct`` of CORRECT initial diagnoses fall below it (alert fatigue).
    - ``well_supported`` = the smallest cutoff such that cases at/above it were correct at least
      ``min_precision_well_supported`` of the time (with at least max(10, 1%) cases above it). If no cutoff
      reaches the target, the cutoff with the highest precision is used and a warning is recorded.
    - If well_supported <= uncertain, uncertain is set to well_supported (two levels in effect) + warning.
    Falls back to the config defaults when derive_from_oof is false or there are too few cases.
    """
    a = _agreement_cfg(cfg)
    max_alert = float(a.get("max_alert_rate_when_correct", 0.10))
    min_prec = float(a.get("min_precision_well_supported", 0.90))
    w_def, u_def = _default_cutoffs(cfg)
    s = np.asarray(support_prob_oof, dtype=float)
    c = np.asarray(initial_correct_oof, dtype=float)
    ok = ~np.isnan(s) & ~np.isnan(c)
    s, c = s[ok], c[ok].astype(int)
    out = {"derived_on": "oof", "max_alert_rate_when_correct": max_alert,
           "min_precision_well_supported": min_prec, "n": int(len(s)), "n_correct": int(c.sum()),
           "labels": _labels(cfg), "warnings": []}
    min_n = max(10, int(math.ceil(0.01 * len(s))))
    if not a.get("derive_from_oof", True) or len(s) < 20 or c.sum() < 5 or (c == 0).sum() < 5:
        out.update(well_supported=w_def, uncertain=u_def, derived_on="config_default")
        if a.get("derive_from_oof", True):
            out["warnings"].append(f"too few out-of-fold cases to derive thresholds (n={len(s)}); "
                                   "config defaults used")
        return _achieved(out, s, c)

    # uncertain: alert rate among correct initial diagnoses <= max_alert
    sc = np.sort(s[c == 1])
    m = int(math.floor(max_alert * len(sc)))
    u = float(sc[m]) if m < len(sc) else float(sc[-1]) + 1e-9

    # well_supported: smallest cutoff with precision >= min_prec among >= min_n cases
    order = np.argsort(-s, kind="stable")
    ss, cc = s[order], c[order]
    cum_n = np.arange(1, len(ss) + 1)
    prec = np.cumsum(cc) / cum_n
    last_of_value = np.r_[ss[1:] != ss[:-1], True]        # a cutoff includes all ties
    valid = last_of_value & (cum_n >= min_n)
    meets = valid & (prec >= min_prec)
    if meets.any():
        i = int(np.where(meets)[0].max())
        out["precision_target_met"] = True
    else:
        cand = np.where(valid)[0]
        i = int(cand[np.argmax(prec[cand])]) if len(cand) else len(ss) - 1
        out["precision_target_met"] = False
        out["warnings"].append(f"no cutoff reaches precision {min_prec:.2f} for 'well supported' on OOF data; "
                               f"best achievable {prec[i]:.3f} is used")
    w = float(ss[i])
    if w <= u:
        out["warnings"].append(f"derived well_supported cutoff ({w:.4f}) is at or below the uncertain cutoff "
                               f"({u:.4f}); uncertain set to well_supported (two levels in effect)")
        u = w
    out.update(well_supported=w, uncertain=u)
    return _achieved(out, s, c)


def _achieved(out: dict, s: np.ndarray, c: np.ndarray) -> dict:
    if len(s):
        lv = np.array([_level(p, out) for p in s])
        out["achieved_on_oof"] = {
            "alert_rate_when_correct": float((lv[c == 1] == "not_well_supported").mean()) if (c == 1).any() else None,
            "flag_rate_when_incorrect": float((lv[c == 0] == "not_well_supported").mean()) if (c == 0).any() else None,
            "precision_well_supported": float(c[lv == "well_supported"].mean()) if (lv == "well_supported").any()
            else None,
            "share": {k: float((lv == k).mean()) for k in LEVELS},
            "confirmation_rate": confirmation_rates(lv, c),
        }
    return out


def confirmation_rates(levels, initial_correct) -> dict:
    """Per agreement level: the share of OOF in-scope cases whose initial diagnosis was confirmed as the final
    group. This, not the raw support probability, is what a level means to the RN ('of past cases rated well
    supported, 91% were confirmed')."""
    lv = np.asarray(levels, dtype=object)
    c = np.asarray(initial_correct, dtype=float)
    return {k: (float(np.nanmean(c[lv == k])) if (lv == k).any() else None) for k in LEVELS}


def _level(p: float, thresholds: dict) -> str:
    if p >= thresholds["well_supported"]:
        return "well_supported"
    if p >= thresholds["uncertain"]:
        return "uncertain"
    return "not_well_supported"


def agreement(p: float, thresholds: dict, completeness_score: float | None, cfg: dict) -> tuple[str, str, bool]:
    """(level, label, confidence_reduced). Low completeness (< completeness.warn_below) moves the level one
    step toward 'uncertain' (well_supported -> uncertain, not_well_supported -> uncertain)."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        raise ValueError("agreement needs a support probability (out-of-scope diagnoses have none)")
    level = _level(float(p), thresholds)
    warn_below = float(cfg.get("completeness", {}).get("warn_below", 0.6))
    reduced = False
    if completeness_score is not None and completeness_score < warn_below and level != "uncertain":
        level, reduced = "uncertain", True
    labels = thresholds.get("labels") or _labels(cfg)
    return level, labels.get(level, _labels(cfg)[level]), reduced


# ================================================================================ completeness
def _present(row: pd.Series, cols) -> bool:
    for c in cols:
        if c in row.index:
            v = row[c]
            if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA:
                continue
            if isinstance(v, str) and v.strip().lower() in ("", "unknown", "missing"):
                continue
            return True
    return False


def completeness(X_row: pd.DataFrame, cfg: dict) -> dict:
    """Completeness shape: fraction of key fields (config completeness.key_fields) present in the feature row.
    Missing fields are listed as '<group>.<field>' (e.g. 'vitals.hr', 'labs.wbc'). ``confidence_reduced`` is a
    placeholder (False): ``agreement`` decides whether the level was moved."""
    row = X_row.iloc[0] if isinstance(X_row, pd.DataFrame) else X_row
    comp = cfg.get("completeness", cfg)
    keys = comp.get("key_fields", {})
    present, missing = 0, []
    total = 0
    for group, fields in keys.items():
        for f in fields:
            total += 1
            if group == "vitals":
                cols = [f"vital_{f}_{s}" for s in ("last", "first", "max", "min")]
            elif group == "labs":
                cols = [f"lab_{f}_{s}" for s in ("last", "first", "max", "min")]
            else:
                cols = [f]
            if _present(row, cols):
                present += 1
            else:
                missing.append(f"{group}.{f}")
    score = present / total if total else 1.0
    warn_below = float(comp.get("warn_below", 0.6))
    warning = None
    if score < warn_below:
        names = ", ".join(KEY_FIELD_DISPLAY.get(m.split(".", 1)[1], m) for m in missing)
        warning = (f"Only {present} of {total} key inputs were entered (missing: {names}). "
                   "The agreement estimate is less certain.")
    return {"score": float(score), "missing_key_fields": missing, "warning": warning, "confidence_reduced": False}


# ================================================================================ alternatives
def alternatives(proba_row: np.ndarray, classes: list[str], exclude: str | None, k: int, displays: dict) -> list[dict]:
    """Alternative shape: the k most probable classes other than ``exclude``, highest first."""
    p = np.asarray(proba_row, dtype=float).ravel()
    order = np.argsort(-p, kind="stable")
    out = []
    for i in order:
        g = classes[i]
        if g == exclude:
            continue
        out.append({"group": str(g), "display": displays.get(g, str(g).replace("_", " ")),
                    "probability": float(min(max(p[i], 0.0), 1.0))})
        if len(out) >= k:
            break
    return out


# ================================================================================ evidence
def _fmt(v: float) -> str:
    v = float(v)
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:.3g}"


def _missing(v) -> bool:
    return v is None or v is pd.NA or (isinstance(v, (float, np.floating)) and np.isnan(v))


def _status(v: float, ref) -> str:
    lo, hi = ref
    if v > hi:
        return "high"
    if v < lo:
        return "low"
    return "normal"


def _measurement_phrase(kind: str, code: str, stat: str, v) -> tuple[str, str | None]:
    disp = (LAB_DISPLAY if kind == "lab" else VITAL_DISPLAY).get(code, code.replace("_", " "))
    unit = (LAB_UNITS if kind == "lab" else VITAL_UNITS).get(code, "")
    ref = (LAB_REF if kind == "lab" else VITAL_REF).get(code)
    if stat == "n":
        n = 0 if _missing(v) else int(v)
        return (f"{disp} measured {n} time{'s' if n != 1 else ''} before the check" if n
                else f"No {disp} result before the check"), (str(n) if n else None)
    if stat == "abnormal":
        if _missing(v):
            return f"{disp} not available before the check", None
        return (f"{disp} outside the reference range" if v else f"{disp} within the reference range"), None
    if _missing(v):
        what = "Previous " + disp + " (past year)" if stat == "prior_last" else disp
        return f"{what} not available", None
    value_text = f"{_fmt(v)} {unit}".strip()
    st = _status(float(v), ref) if ref else None
    if stat == "prior_last":
        word = {"high": "elevated", "low": "low", "normal": f"within {_fmt(ref[0])}-{_fmt(ref[1])} {unit}".strip(),
                None: ""}[st]
        return f"Previous {disp} (past year) {word} ({value_text})".replace("  ", " "), value_text
    qual = _STAT_WORD.get(stat, "")
    inner = f"{qual}{value_text}"
    if kind == "vital" and code == "temp":
        phrase = {"high": "Fever", "low": "Low temperature", "normal": "No fever"}[st]
        return f"{phrase} (temp {inner})", value_text
    if kind == "vital" and code == "spo2" and st == "low":
        return f"Low oxygen saturation ({inner})", value_text
    if st == "normal":   # say the range: 'normal' would overstate e.g. an SBP of 150 (range 90-160)
        return f"{disp} within {_fmt(ref[0])}-{_fmt(ref[1])} {unit} ({inner})".replace("  ", " "), value_text
    word = {"high": "elevated", "low": "low", None: ""}[st]
    return f"{disp} {word} ({inner})".replace("  ", " "), value_text


def _history_name(group: str) -> str:
    if group in HISTORY_DISPLAY:
        return HISTORY_DISPLAY[group]
    try:
        from .normalize.vocab import get_vocab
        d = get_vocab().group_display(group)
        if d:
            return d[0].lower() + d[1:] if not d[:2].isupper() else d
    except Exception:  # pragma: no cover
        pass
    return group.replace("_", " ")


def describe_feature(feature: str, value) -> tuple[str, str | None]:
    """Plain-language phrase (and value text) for a model input feature and its value."""
    if " & " in feature:
        a, b = feature.split(" & ", 1)
        return f"Combination of {feature_label(a)} and {feature_label(b)}", None
    m = _MEAS_RE.match(feature)
    if m:
        return _measurement_phrase(m.group(1), m.group(2), m.group(3), value)
    if feature.startswith("hx_"):
        g = feature[3:]
        if g.endswith("_n"):
            g = g[:-2]
            n = 0 if _missing(value) else int(value)
            name = _history_name(g)
            return (f"{n} earlier record{'s' if n != 1 else ''} of {name}" if n
                    else f"No earlier record of {name}"), (str(n) if n else None)
        name = _history_name(g)
        return (f"History of {name}" if not _missing(value) and value else f"No recorded history of {name}"), None
    for prefix, table in (("dx_", CHARLSON_DISPLAY), ("elix_", {})):
        if feature.startswith(prefix):
            key = feature[len(prefix):]
            name = table.get(key, key.replace("_", " "))
            return (f"History of {name}" if not _missing(value) and value else f"No recorded history of {name}"), None
    if feature.startswith("med_class_"):
        cls = feature[len("med_class_"):].replace("_", " ")
        return (f"Medication list includes {cls}" if not _missing(value) and value
                else f"No {cls} on the medication list"), None
    if feature.startswith("comp_current_"):
        return f"Complication this visit: {feature[len('comp_current_'):].replace('_', ' ')}", None
    if feature == "chief_complaint":
        return ("No chief complaint recorded" if _missing(value) else
                f"Chief complaint: {str(value).replace('_', ' ')}"), (None if _missing(value) else str(value))
    if feature == "acuity":
        return ("Triage acuity not recorded" if _missing(value) else f"Triage acuity ESI {int(value)}"), None
    if feature == "age":
        return ("Age not recorded" if _missing(value) else f"Age {int(value)} years"), None
    if feature == "sex":
        return ("Sex not recorded" if _missing(value) else f"Sex: {value}"), None
    if feature == "charlson_score":
        return f"Charlson comorbidity score {_fmt(0 if _missing(value) else value)}", None
    m = re.match(r"^n_prior_(ed|inpatient|outpatient)_(\d+)d$", feature)
    if m:
        n = 0 if _missing(value) else int(value)
        kind = {"ed": "ED", "inpatient": "hospital", "outpatient": "outpatient"}[m.group(1)]
        return f"{n} {kind} visit{'s' if n != 1 else ''} in the past {m.group(2)} days", None
    if feature == "days_since_last_discharge":
        return ("No earlier hospital stay" if _missing(value)
                else f"{_fmt(value)} days since the last hospital discharge"), None
    label = feature.replace("_", " ")
    if _missing(value):
        return f"{label.capitalize()}: not recorded", None
    return f"{label.capitalize()}: {_fmt(value) if isinstance(value, (int, float, np.number)) else value}", None


def feature_label(feature: str) -> str:
    """Short name of a feature without its value (for interaction terms)."""
    m = _MEAS_RE.match(feature)
    if m:
        disp = (LAB_DISPLAY if m.group(1) == "lab" else VITAL_DISPLAY).get(m.group(2), m.group(2))
        return disp
    for prefix in ("hx_", "dx_", "elix_", "med_class_"):
        if feature.startswith(prefix):
            return feature[len(prefix):].replace("_", " ")
    return feature.replace("_", " ")


def _raw_feature_map(model, columns) -> dict[str, str]:
    """Transformed design column -> raw input feature (one-hot levels and missing indicators collapse)."""
    raw = list(model.feature_names_in_)
    raw_set = set(raw)
    cats = []
    for name, _, cols in getattr(model.estimator_.named_steps["pre"], "transformers_", []):
        if name == "cat":
            cats = sorted(cols, key=len, reverse=True)
    out = {}
    for c in columns:
        if c in raw_set or " & " in c:
            out[c] = c
        elif c.startswith("missingindicator_") and c[len("missingindicator_"):] in raw_set:
            out[c] = c[len("missingindicator_"):]
        else:
            out[c] = next((cat for cat in cats if c.startswith(cat + "_")), c)
    return out


_FAMILY_STAT = re.compile(r"^((?:lab|vital)_.+?)_(first|last|min|max|mean|n|abnormal)$")
_FAMILY_COUNT = re.compile(r"^(hx_.+?)_n$")


#: Charlson / Elixhauser categories that name the same condition as a history group: shown as ONE evidence item
#: ("History of chronic liver disease" and "History of liver disease" were listed separately).
COMORBIDITY_FAMILY = {
    "dx_mi": "hx_acs", "dx_chf": "hx_heart_failure", "dx_chronic_pulmonary": "hx_copd_asthma",
    "dx_mild_liver": "hx_chronic_liver_disease", "dx_severe_liver": "hx_liver_decompensation",
    "dx_renal": "hx_ckd", "dx_diabetes": "hx_diabetes", "dx_diabetes_complicated": "hx_diabetes",
    "dx_cerebrovascular": "hx_cerebrovascular", "dx_dementia": "hx_dementia", "dx_cancer": "hx_cancer",
    "dx_metastatic": "hx_cancer", "elix_hypertension": "hx_hypertension", "elix_obesity": "hx_obesity",
    "elix_alcohol_abuse": "hx_substance_use", "elix_drug_abuse": "hx_substance_use",
    "elix_deficiency_anemia": "hx_anemia", "elix_psychoses": "hx_psych", "elix_depression": "hx_psych",
}


def _measure_family(f: str) -> str:
    """Summaries of one measurement or condition collapse onto one key: lab_wbc_first/_max/_abnormal -> lab_wbc,
    hx_heart_failure/_n -> hx_heart_failure, dx_chf -> hx_heart_failure. The prior-visit value
    (lab_x_prior_last) stays separate."""
    if " & " in f or "_prior_" in f:
        return f
    if f in COMORBIDITY_FAMILY:
        return COMORBIDITY_FAMILY[f]
    m = _FAMILY_STAT.match(f) or _FAMILY_COUNT.match(f)
    return m.group(1) if m else f


def _collapse_measure_families(agg: pd.Series) -> pd.Series:
    """One evidence item per measurement: the net contribution of the family, shown through the member with
    the largest contribution in the net direction (one temperature of 38.6 is one 'Fever' item, not three)."""
    if agg.empty:
        return agg
    fam = agg.index.map(_measure_family)
    out = {}
    for key, g in agg.groupby(fam):
        net = float(g.sum())
        if abs(net) <= 1e-12:
            continue
        same = g[np.sign(g) == np.sign(net)]
        rep = (same if len(same) else g).abs().idxmax()
        out[rep] = net
    return pd.Series(out, dtype=float)


def evidence(model, X_row: pd.DataFrame, target_class: str, top_k: int) -> list[dict]:
    """EvidenceItem dicts: the input features that most support / contradict ``target_class`` for this row.

    Contributions (model scale, toward the target class) are summed per raw input feature (one-hot levels
    and missing indicators collapse onto their feature), non-clinical inputs are left out, and the top_k by
    absolute contribution are returned with plain-language text, e.g. 'WBC elevated (15.2 x10^3/uL): supports'.
    """
    from .features.build import align_columns

    X = align_columns(X_row.iloc[[0]], model.feature_names_in_)
    contrib, _, _ = model.contributions(X, target_class=target_class)
    fmap = _raw_feature_map(model, contrib.columns)
    agg = contrib.iloc[0].groupby(contrib.columns.map(fmap)).sum()
    agg = agg[[f for f in agg.index if not (set(f.split(" & ")) & NON_CLINICAL)]]
    agg = agg[agg.abs() > 1e-12]
    agg = _collapse_measure_families(agg)
    agg = agg.reindex(agg.abs().sort_values(ascending=False).index[:top_k])
    raw = X.iloc[0]
    items = []
    for f, c in agg.items():
        v = raw[f] if f in raw.index else None
        phrase, value_text = describe_feature(f, v)
        direction = "supports" if c > 0 else "contradicts"
        items.append({"feature": f, "text": f"{phrase}: {direction}", "value_text": value_text,
                      "contribution": float(c), "direction": direction})
    return items
