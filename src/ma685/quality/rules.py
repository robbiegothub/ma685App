"""Cleaning rules used by ``ma685.quality.clean`` (lenient mode). All tunables live here.

Every rule has a counter name in ``ISSUES``; the quality report uses exactly these names.
"""
from __future__ import annotations

# ---- counters (issue name -> what it means). Nothing is changed or dropped without one of these.
ISSUES: dict[str, str] = {
    "missing_table": "Contract table absent from the source; replaced by an empty table.",
    "missing_column": "Contract column absent; added as all-null.",
    "undeclared_column": "Column not in the contract; dropped (number of columns).",
    "unparseable_value": "Value could not be parsed as the contract type; set to null.",
    "whitespace_stripped": "Leading/trailing whitespace removed from an identifier or text field.",
    "empty_string_to_null": "Empty string set to null.",
    "missing_required": "Null in a non-nullable field with no safe default; row quarantined.",
    "vocab_mapped": "Free-text category variant mapped to the contract vocabulary.",
    "vocab_unmapped": "Category not recognised; set to the fallback level unknown/other.",
    "vocab_unmapped_set_null": "Category not recognised in a nullable field without a fallback level; set to null.",
    "vocab_unmapped_quarantined": "Category not recognised in a required field without a fallback; row quarantined.",
    "missing_filled_unknown": "Null in a required categorical field; set to unknown/other.",
    "icd_normalized": "ICD code reformatted (dot removed, upper case, spaces removed).",
    "icd_version_inferred": "Missing ICD version inferred from the code (letter first = ICD-10).",
    "icd_version_invalid": "ICD version not 9/10; row quarantined.",
    "text_lowercased": "Drug or allergen name lower-cased.",
    "out_of_range": "Contract range violated for a coded integer (acuity, seq_num); set to null.",
    "exact_duplicate": "Exact duplicate row removed (kept the first copy).",
    "near_duplicate": "Vital sign repeated within 2 min with a near-identical value; later copy removed.",
    "duplicate_key": "Primary-key duplicate that is not an exact duplicate; first kept, others quarantined.",
    "unit_relabelled": "Unit spelling variant of the contract unit; relabelled, value unchanged.",
    "unit_converted": "Value converted to the contract unit.",
    "unit_filled": "Missing unit on a row with no value; contract unit filled in.",
    "unknown_unit": "Unit not in the conversion map; row quarantined.",
    "implausible_value": "Value outside the physiologic range; value set to null (not clipped).",
    "missing_known_time": "Known-time column is null; kept as NaT = never available to features.",
    "date_only_time": "Known-time timestamp at exactly midnight (date only); moved to 23:59:59 that day.",
    "date_only_anchor": "Initial-diagnosis recorded_time is date only (cutoff anchor); set to NaT, the visit is "
                        "excluded from dx_check (contract: cutoff sanity).",
    "collect_before_order": "Lab collect_time < order_time; row quarantined.",
    "result_before_collect": "Lab result_time < collect_time; row quarantined.",
    "med_end_before_start": "Medication end_time < start_time; end_time set to null.",
    "end_before_start": "Encounter end_time < start_time; encounter and its child rows quarantined.",
    "triage_time_out_of_range": "triage_time before start_time or after end_time; set to null.",
    "parent_encounter_quarantined": "Child row of a quarantined encounter; quarantined.",
    "orphan_patient": "patient_id not in patients; row quarantined.",
    "orphan_encounter": "encounter_id not in encounters; row quarantined.",
    "patient_encounter_mismatch": "Row patient_id differs from its encounter's patient_id; row quarantined.",
    "linked_encounter_missing_set_null": "linked_ed_encounter_id not in encounters; set to null.",
    "schema_failure": "Row still failed contract validation after cleaning; quarantined.",
    "possible_duplicate_patient": "Patient shares birth_date+sex+race+ethnicity+language+marital_status with another id "
                                  "(flagged, NOT merged; count of patients in flagged groups).",
}

# Known-time columns: date-only rule and missing-known-time counter apply to these.
KNOWN_TIME_COLUMNS = {
    "labs": ["result_time"],
    "vitals": ["charttime"],
    "medications": ["recorded_time"],
    "allergies": ["recorded_time"],
    "complications": ["recorded_time"],
    "diagnoses": ["recorded_time"],
}
# Tables whose null known-time is NOT "missing": the contract defines a fallback (diagnoses -> encounter end).
KNOWN_TIME_HAS_FALLBACK = {"diagnoses"}

# ---- vocabulary synonyms. Keys are normalised: stripped, lower case, spaces/hyphens -> "_".
SYNONYMS: dict[str, dict[str, str]] = {
    "sex": {"f": "female", "w": "female", "woman": "female", "m": "male", "man": "male", "u": "unknown",
            "unk": "unknown", "x": "other", "nonbinary": "other", "non_binary": "other"},
    "race": {"caucasian": "white", "african_american": "black", "black_or_african_american": "black",
             "asian_american": "asian", "american_indian_or_alaska_native": "other",
             "native_hawaiian_or_other_pacific_islander": "other", "multiracial": "other",
             "two_or_more_races": "other", "declined": "unknown", "not_reported": "unknown",
             "patient_declined": "unknown", "unk": "unknown"},
    "ethnicity": {"hispanic_or_latino": "hispanic", "latino": "hispanic", "not_hispanic_or_latino": "not_hispanic",
                  "non_hispanic": "not_hispanic", "declined": "unknown", "unk": "unknown"},
    "language": {"eng": "english", "en": "english", "esp": "spanish", "es": "spanish", "spa": "spanish",
                 "espanol": "spanish", "unk": "unknown"},
    "insurance": {"medicare_advantage": "medicare", "medicare_part_a": "medicare", "medicare_part_b": "medicare",
                  "medicaid_managed_care": "medicaid", "medi_cal": "medicaid", "blue_cross": "private",
                  "bcbs": "private", "commercial": "private", "hmo": "private", "ppo": "private",
                  "aetna": "private", "uninsured": "self_pay", "self": "self_pay", "selfpay": "self_pay",
                  "tricare": "other", "va": "other", "workers_comp": "other"},
    "marital_status": {"m": "married", "s": "single", "never_married": "single", "d": "divorced",
                       "separated": "divorced", "w": "widowed", "widow": "widowed", "widower": "widowed"},
    "encounter_type": {"emergency": "ed", "er": "ed", "ip": "inpatient", "admission": "inpatient",
                       "op": "outpatient", "clinic": "outpatient", "ambulatory": "outpatient"},
    "chief_complaint": {"cp": "chest_pain", "sob": "dyspnea", "shortness_of_breath": "dyspnea",
                        "abd_pain": "abdominal_pain", "febrile": "fever", "fall": "fall_injury",
                        "ams": "altered_mental_status", "confusion": "altered_mental_status",
                        "generalized_weakness": "weakness"},
    "ed_disposition": {"admit": "admitted", "inpatient": "admitted", "home": "discharged",
                       "discharge": "discharged", "lwbs": "left_without_being_seen", "eloped": "left_without_being_seen",
                       "transfer": "transferred", "expired": "died", "deceased": "died"},
    "discharge_disposition": {"hh": "home_health", "home_health_care": "home_health",
                              "skilled_nursing_facility": "snf", "irf": "rehab",
                              "against_medical_advice": "ama", "expired": "died", "deceased": "died"},
    "admission_type": {"er": "emergency", "planned": "elective", "scheduled": "elective"},
    "lab_code": {"hemoglobin": "hgb", "hb": "hgb", "platelets": "plt", "platelet": "plt", "na": "sodium",
                 "k": "potassium", "hco3": "bicarbonate", "co2": "bicarbonate", "urea_nitrogen": "bun",
                 "creat": "creatinine", "cr": "creatinine", "glu": "glucose", "lactic_acid": "lactate",
                 "trop": "troponin", "troponin_i": "troponin", "hs_troponin": "troponin", "alb": "albumin",
                 "white_blood_cells": "wbc"},
    "abnormal_flag": {"h": "high", "l": "low", "n": "normal", "hh": "critical", "ll": "critical",
                      "c": "critical", "panic": "critical"},
    "lab_context": {"protocol": "triage", "clinician": "ordered", "clinic": "outpatient"},
    "measure": {"heart_rate": "hr", "pulse": "hr", "systolic": "sbp", "diastolic": "dbp",
                "resp_rate": "rr", "respiratory_rate": "rr", "o2sat": "spo2", "o2_sat": "spo2",
                "temperature": "temp", "pain_score": "pain"},
    "source": {"initial": "triage", "reassessment": "repeat", "mar": "administered", "given": "administered",
               "prescription": "discharge", "med_rec": "home", "home_med": "home"},
    "allergen_type": {"medication": "drug", "env": "environmental"},
    "severity": {"mod": "moderate", "sev": "severe", "unk": "unknown"},
    "complication": {"acute_kidney_injury": "aki", "c_diff": "cdiff", "ssi": "surgical_site_infection",
                     "ade": "adverse_drug_event", "dvt": "vte", "pe": "vte"},
}

# ---- units. Contract unit per lab_code / vital measure.
CONTRACT_LAB_UNITS = {
    "wbc": "10^3/uL", "hgb": "g/dL", "plt": "10^3/uL", "sodium": "mmol/L", "potassium": "mmol/L",
    "bicarbonate": "mmol/L", "bun": "mg/dL", "creatinine": "mg/dL", "glucose": "mg/dL", "lactate": "mmol/L",
    "troponin": "ng/L", "albumin": "g/dL",
    # round 2 (dx_check targets)
    "bnp": "pg/mL", "d_dimer": "ng/mL FEU", "lipase": "U/L", "bilirubin": "mg/dL", "inr": "ratio",
}
CONTRACT_VITAL_UNITS = {"hr": "/min", "sbp": "mmHg", "dbp": "mmHg", "rr": "/min", "spo2": "%", "temp": "degC",
                        "pain": "0-10", "weight": "kg"}

# (code, normalised unit) -> (multiplier, addend applied BEFORE multiplying). contract = (x + add) * mult
_CELL = {"10^3/ul": 1.0, "k/ul": 1.0, "x10^3/ul": 1.0, "10*3/ul": 1.0, "10^9/l": 1.0, "x10^9/l": 1.0,
         "thou/ul": 1.0}
LAB_UNIT_CONVERSIONS: dict[tuple[str, str], tuple[float, float]] = {
    **{("wbc", u): (m, 0.0) for u, m in _CELL.items()},
    **{("plt", u): (m, 0.0) for u, m in _CELL.items()},
    ("hgb", "g/dl"): (1.0, 0.0), ("hgb", "g/l"): (0.1, 0.0), ("hgb", "mmol/l"): (1.611, 0.0),
    **{(c, u): (1.0, 0.0) for c in ("sodium", "potassium", "bicarbonate") for u in ("mmol/l", "meq/l")},
    ("bun", "mg/dl"): (1.0, 0.0), ("bun", "mmol/l"): (2.801, 0.0),
    ("creatinine", "mg/dl"): (1.0, 0.0), ("creatinine", "umol/l"): (1 / 88.42, 0.0),
    ("glucose", "mg/dl"): (1.0, 0.0), ("glucose", "mmol/l"): (18.016, 0.0),
    ("lactate", "mmol/l"): (1.0, 0.0), ("lactate", "mg/dl"): (1 / 9.008, 0.0),
    ("troponin", "ng/l"): (1.0, 0.0), ("troponin", "pg/ml"): (1.0, 0.0), ("troponin", "ng/ml"): (1000.0, 0.0),
    ("troponin", "ug/l"): (1000.0, 0.0),
    ("albumin", "g/dl"): (1.0, 0.0), ("albumin", "g/l"): (0.1, 0.0),
    # round 2 labs
    ("bnp", "pg/ml"): (1.0, 0.0), ("bnp", "ng/l"): (1.0, 0.0), ("bnp", "pmol/l"): (3.464, 0.0),
    ("d_dimer", "ng/mlfeu"): (1.0, 0.0), ("d_dimer", "ug/lfeu"): (1.0, 0.0),
    ("d_dimer", "ug/mlfeu"): (1000.0, 0.0), ("d_dimer", "mg/lfeu"): (1000.0, 0.0),
    ("lipase", "u/l"): (1.0, 0.0), ("lipase", "iu/l"): (1.0, 0.0), ("lipase", "units/l"): (1.0, 0.0),
    ("bilirubin", "mg/dl"): (1.0, 0.0), ("bilirubin", "umol/l"): (1 / 17.1, 0.0),
    ("inr", "ratio"): (1.0, 0.0), ("inr", "{ratio}"): (1.0, 0.0), ("inr", "{inr}"): (1.0, 0.0), ("inr", "inr"): (1.0, 0.0),
}
VITAL_UNIT_CONVERSIONS: dict[tuple[str, str], tuple[float, float]] = {
    **{("hr", u): (1.0, 0.0) for u in ("/min", "bpm", "beats/min", "min-1")},
    **{(m, "mmhg"): (1.0, 0.0) for m in ("sbp", "dbp")},
    **{("rr", u): (1.0, 0.0) for u in ("/min", "breaths/min", "br/min", "min-1")},
    **{("spo2", u): (1.0, 0.0) for u in ("%", "percent", "pct")},
    **{("temp", u): (1.0, 0.0) for u in ("degc", "c", "°c", "celsius", "cel")},
    **{("temp", u): (5.0 / 9.0, -32.0) for u in ("degf", "f", "°f", "fahrenheit", "[degf]")},
    **{("pain", u): (1.0, 0.0) for u in ("0-10", "score", "{score}", "/10")},
    **{("weight", u): (1.0, 0.0) for u in ("kg", "kgs", "kilogram", "kilograms")},
    **{("weight", u): (0.4536, 0.0) for u in ("lb", "lbs", "pound", "pounds", "[lb_av]")},
}

# ---- physiologic plausibility ranges in CONTRACT units (inclusive). Outside -> value NaN.
# Wide on purpose: they catch impossible values and unit errors, not abnormal results.
PHYSIO_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "labs": {
        "wbc": (0.1, 500.0), "hgb": (2.0, 25.0), "plt": (1.0, 2000.0), "sodium": (90.0, 200.0),
        "potassium": (1.0, 12.0), "bicarbonate": (2.0, 60.0), "bun": (1.0, 300.0), "creatinine": (0.1, 30.0),
        "glucose": (10.0, 3000.0), "lactate": (0.1, 35.0), "troponin": (0.0, 100000.0), "albumin": (0.5, 7.0),
        "bnp": (0.0, 50000.0), "d_dimer": (0.0, 100000.0), "lipase": (0.0, 20000.0), "bilirubin": (0.0, 60.0),
        "inr": (0.5, 15.0),
    },
    "vitals": {
        "hr": (20.0, 300.0), "sbp": (40.0, 300.0), "dbp": (15.0, 200.0), "rr": (3.0, 80.0),
        "spo2": (40.0, 100.0), "temp": (25.0, 45.0), "pain": (0.0, 10.0), "weight": (20.0, 350.0),
    },
}

NEAR_DUP_SECONDS = 120          # vitals within this many seconds ...
NEAR_DUP_REL_TOL = 0.02         # ... and |dv| <= max(abs tol, rel tol * |v|) are near-duplicates
NEAR_DUP_ABS_TOL = 1.0

# Fields used to flag possible duplicate patients (flag only, never merged).
DUP_PATIENT_KEYS = ["birth_date", "sex", "race", "ethnicity", "language", "marital_status"]


def norm_key(x: str) -> str:
    return "_".join(str(x).strip().lower().replace("-", " ").split())


def norm_unit(x: str) -> str:
    return str(x).strip().lower().replace(" ", "").replace("µ", "u").replace("μ", "u")
