"""Synthetic EHR generator for the MA685 data contract (research prototype, synthetic data only).

Produces the 8 contract tables (see ``src/ma685/contract/spec.py``) for two prediction tasks:

* ``ed_admit_triage``: admission from an ED visit, predicted at triage + 60 min.
* ``readmit30_discharge``: non-elective readmission within 30 days, predicted at discharge.

Design
------
* Each patient has a latent frailty ``f ~ N(0, 1)``. It drives age, Charlson-type comorbidities
  (coded as ICD-10 on encounters), lab baselines, polypharmacy, allergies, ED visit frequency,
  admission and readmission risk and death. Each ED visit has an acute severity
  ``s = 0.5 f + 0.2 age_decade + N(0, 1)`` that drives acuity, chief complaint, triage vitals and
  labs and the admission decision. Each inpatient stay has an instability term ``z_inst`` visible
  in the last labs/vitals before discharge and in the readmission risk. Observables are noisy, so a
  good model reaches a realistic (not perfect) AUROC.
* Timing: ED arrival -> triage 5-30 min -> triage-protocol labs collected near triage and resulted
  20-90 min later (some after the 60-min cutoff on purpose) -> clinician-ordered labs and repeat
  vitals later in the visit -> departure 2-10 h. Stays last 1-15 days with daily labs, q8h vitals,
  ordered/administered meds, complications and discharge meds recorded shortly before end_time.
* Missingness: low-acuity visits often get no labs (MAR given acuity); lactate is drawn mainly in
  sick patients (MNAR); demographics have unknown levels; ~1% null birth_date; a few null
  order/collect/result times.
* CANARY LEAKAGE ROWS: ED repeat vitals and ED ordered lactate/troponin whose known_time is at or
  after the ED cutoff carry a strong label signal (admitted patients deteriorate, get extreme late
  lactate/troponin). A pipeline that ignores known_time shows inflated AUROC.
* ``dirty=True`` injects realistic rough-data problems after clean generation (see
  ``inject_dirty``); the injected counts are attached as ``tables.injected``.

Usage::

    python data/synthetic/generate.py --n-patients 5000 --seed 685 [--dirty] --out data/synthetic/output

Deterministic for a given seed and parameters.
"""
from __future__ import annotations

import argparse
import heapq
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
try:  # installed (pip install -e .) or already importable
    from ma685.contract.schemas import coerce, validate_tables
    from ma685.contract.spec import TABLES
except ImportError:  # pragma: no cover - running the script without an installed package
    sys.path.insert(0, str(_REPO / "src"))
    from ma685.contract.schemas import coerce, validate_tables
    from ma685.contract.spec import TABLES

DEFAULT_OUT = _REPO / "data" / "synthetic" / "output"
MIN_PER_DAY = 1440.0
MIN_PER_YEAR = 365.25 * MIN_PER_DAY
ED_CUTOFF_MIN = 60.0  # ed_admit_triage cutoff = triage_time + 60 min


class GeneratedTables(dict):
    """dict[str, DataFrame] of contract tables, plus ``injected`` ({table: {issue: n}}) and ``params``."""

    injected: dict[str, dict[str, int]]
    params: dict

    def __init__(self, *args, injected=None, params=None, **kw):
        super().__init__(*args, **kw)
        self.injected = injected or {}
        self.params = params or {}


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------------------------
# Vocabularies used by the generator
# --------------------------------------------------------------------------------------------
COMORB = ["chf", "diabetes", "ckd", "copd", "cancer", "mi", "stroke", "dementia", "liver", "pvd", "htn"]
# (intercept, frailty coef, age-decade coef) on the logit scale
COMORB_MODEL = {
    "chf": (-3.0, 0.85, 0.45), "diabetes": (-1.6, 0.45, 0.15), "ckd": (-2.7, 0.8, 0.4),
    "copd": (-2.5, 0.6, 0.25), "cancer": (-3.0, 0.5, 0.3), "mi": (-3.1, 0.6, 0.4),
    "stroke": (-3.6, 0.5, 0.45), "dementia": (-4.6, 0.5, 0.9), "liver": (-3.5, 0.6, 0.0),
    "pvd": (-3.5, 0.6, 0.35), "htn": (-0.7, 0.4, 0.5),
}
COMORB_CODES = {
    "chf": ["I509", "I5022", "I5032", "I5042", "I110"],
    "diabetes": ["E119", "E1165", "E1122", "E1140", "E1151"],
    "ckd": ["N183", "N184", "N185", "N189", "I129"],
    "copd": ["J449", "J441", "J440"],
    "cancer": ["C349", "C509", "C61", "C189", "C259", "C787", "C900"],
    "mi": ["I252", "I2510", "I214"],
    "stroke": ["I639", "I634", "I6930", "Z8673"],
    "dementia": ["F0390", "F0391", "G309", "G301"],
    "liver": ["K7030", "K746", "K7460", "K760", "K7031"],
    "pvd": ["I739", "I7020", "I70209"],
    "htn": ["I10"],
}
NOISE_CODES = ["E785", "F419", "Z87891", "K219", "E039", "M545", "G4733", "F329", "E669", "Z7901"]
CC = ["chest_pain", "dyspnea", "abdominal_pain", "fever", "fall_injury", "altered_mental_status",
      "weakness", "other", "unknown"]
CC_BASE_W = np.array([0.14, 0.10, 0.15, 0.09, 0.10, 0.05, 0.08, 0.27, 0.02])
CC_CODES = {  # (symptom codes typical when discharged, more serious codes typical when admitted)
    "chest_pain": (["R0789", "R079", "R0782"], ["I214", "I200", "I2510", "I4891"]),
    "dyspnea": (["R0602", "J069", "J209"], ["J189", "I5023", "J441", "J9601", "I2699"]),
    "abdominal_pain": (["R1010", "R1030", "K5900", "K529"], ["K3580", "K8000", "K5660", "K8590"]),
    "fever": (["R509", "J069", "B349"], ["A419", "N390", "J189", "L03115"]),
    "fall_injury": (["W19XXXA", "S0990XA", "S6990XA", "S8000XA"], ["S72001A", "S32010A", "S065X0A"]),
    "altered_mental_status": (["R4182", "R410"], ["A419", "E871", "F05", "N390", "I639"]),
    "weakness": (["R531", "R55", "E860"], ["N179", "D649", "E871", "R6520"]),
    "other": (["M545", "R51", "J069", "T7840XA", "R42"], ["K922", "E1110", "N390", "I480"]),
    "unknown": (["R69", "R6889"], ["R6889", "R69"]),
}
ELECTIVE_CODES = ["Z5111", "M1611", "M1711", "I2510", "K8020", "C189", "M4806", "N400", "I350"]
ED_DISP = ["admitted", "discharged", "transferred", "left_without_being_seen", "died", "other"]
DISCH_DISP = ["home", "home_health", "snf", "rehab", "ama", "transfer", "hospice", "died", "other"]

LABS = ["wbc", "hgb", "plt", "sodium", "potassium", "bicarbonate", "bun", "creatinine", "glucose",
        "lactate", "troponin", "albumin"]
LI = {c: i for i, c in enumerate(LABS)}
#            unit         ref_low ref_high loinc      log?  dev_coef noise  decimals  gen_lo gen_hi crit_lo crit_hi
LAB_SPEC = {
    "wbc": ("10^3/uL", 4.0, 11.0, "6690-2", True, 0.18, 0.18, 1, 0.5, 80, 1.0, 30.0),
    "hgb": ("g/dL", 12.0, 17.5, "718-7", False, -0.35, 0.5, 1, 4.0, 20.0, 6.5, None),
    "plt": ("10^3/uL", 150, 400, "777-3", True, -0.05, 0.10, 0, 8, 1200, 20.0, 1000.0),
    "sodium": ("mmol/L", 135, 145, "2951-2", False, -1.5, 1.5, 0, 112, 165, 120.0, 160.0),
    "potassium": ("mmol/L", 3.5, 5.1, "2823-3", False, 0.10, 0.30, 1, 2.2, 7.8, 2.8, 6.2),
    "bicarbonate": ("mmol/L", 22, 29, "1963-8", False, -1.3, 1.5, 0, 6, 45, 10.0, 40.0),
    "bun": ("mg/dL", 7, 20, "3094-0", True, 0.18, 0.15, 0, 2, 180, None, 100.0),
    "creatinine": ("mg/dL", 0.6, 1.3, "2160-0", True, 0.12, 0.08, 2, 0.3, 14.0, None, 5.0),
    "glucose": ("mg/dL", 70, 140, "2345-7", True, 0.10, 0.18, 0, 35, 900, 40.0, 450.0),
    "lactate": ("mmol/L", 0.5, 2.0, "2524-7", True, 0.35, 0.20, 1, 0.3, 20.0, None, 4.0),
    "troponin": ("ng/L", 0.0, 14.0, "89579-7", True, 0.50, 0.30, 0, 1.0, 50000, None, 1000.0),
    "albumin": ("g/dL", 3.5, 5.0, "1751-7", False, -0.20, 0.15, 1, 1.2, 5.6, 1.5, None),
}
VITALS = ["hr", "sbp", "dbp", "rr", "spo2", "temp", "pain"]
VITAL_UNITS = {"hr": "/min", "sbp": "mmHg", "dbp": "mmHg", "rr": "/min", "spo2": "%", "temp": "degC",
               "pain": "0-10"}

DRUGS = {
    "furosemide": "diuretic", "spironolactone": "diuretic", "hydrochlorothiazide": "diuretic",
    "metoprolol": "beta_blocker", "carvedilol": "beta_blocker", "lisinopril": "ace_arb",
    "losartan": "ace_arb", "metformin": "oral_hypoglycemic", "glipizide": "oral_hypoglycemic",
    "insulin glargine": "insulin", "insulin lispro": "insulin", "aspirin": "antiplatelet",
    "clopidogrel": "antiplatelet", "apixaban": "anticoagulant", "warfarin": "anticoagulant",
    "enoxaparin": "anticoagulant", "heparin": "anticoagulant", "atorvastatin": "statin",
    "rosuvastatin": "statin", "albuterol": "bronchodilator", "tiotropium": "bronchodilator",
    "prednisone": "corticosteroid", "dexamethasone": "corticosteroid", "oxycodone": "opioid",
    "morphine": "opioid", "hydromorphone": "opioid", "lorazepam": "benzodiazepine",
    "alprazolam": "benzodiazepine", "quetiapine": "antipsychotic", "haloperidol": "antipsychotic",
    "sertraline": "antidepressant", "trazodone": "antidepressant", "tacrolimus": "immunosuppressant",
    "methotrexate": "immunosuppressant", "ceftriaxone": "antibiotic",
    "piperacillin-tazobactam": "antibiotic", "vancomycin": "antibiotic", "azithromycin": "antibiotic",
    "cephalexin": "antibiotic", "pantoprazole": "ppi", "omeprazole": "ppi", "amlodipine": "other",
    "levothyroxine": "other", "gabapentin": "other", "donepezil": "other", "lactulose": "other",
    "ondansetron": "other", "acetaminophen": "other", "tamsulosin": "other",
}
COMORB_DRUGS = {
    "chf": ["furosemide", "metoprolol", "lisinopril", "spironolactone", "carvedilol"],
    "diabetes": ["metformin", "insulin glargine", "glipizide", "atorvastatin"],
    "ckd": ["amlodipine", "losartan", "furosemide"],
    "copd": ["albuterol", "tiotropium", "prednisone"],
    "cancer": ["ondansetron", "oxycodone", "dexamethasone", "methotrexate"],
    "mi": ["aspirin", "atorvastatin", "clopidogrel", "metoprolol"],
    "stroke": ["apixaban", "aspirin", "rosuvastatin"],
    "dementia": ["donepezil", "quetiapine", "trazodone"],
    "liver": ["spironolactone", "lactulose", "furosemide"],
    "pvd": ["aspirin", "atorvastatin", "clopidogrel"],
    "htn": ["amlodipine", "lisinopril", "hydrochlorothiazide", "losartan"],
}
NOISE_DRUGS = ["omeprazole", "sertraline", "lorazepam", "gabapentin", "levothyroxine", "tamsulosin",
               "acetaminophen", "alprazolam", "warfarin", "tacrolimus", "pantoprazole"]
CC_DRUGS = {
    "chest_pain": ["aspirin", "heparin", "morphine"], "dyspnea": ["albuterol", "furosemide", "prednisone"],
    "abdominal_pain": ["ondansetron", "morphine", "pantoprazole"],
    "fever": ["ceftriaxone", "acetaminophen", "vancomycin"], "fall_injury": ["acetaminophen", "oxycodone"],
    "altered_mental_status": ["haloperidol", "ceftriaxone"], "weakness": ["acetaminophen", "ondansetron"],
    "other": ["acetaminophen", "ondansetron", "hydromorphone"], "unknown": ["acetaminophen"],
}
ALLERGENS = [  # allergen, type, typical reaction
    ("penicillin", "drug", "hives"), ("sulfa", "drug", "rash"), ("codeine", "drug", "nausea"),
    ("aspirin", "drug", "wheezing"), ("morphine", "drug", "itching"), ("iodinated contrast", "drug", "hives"),
    ("latex", "environmental", "rash"), ("peanut", "food", "anaphylaxis"), ("shellfish", "food", "swelling"),
    ("pollen", "environmental", "rhinitis"), ("egg", "food", "rash"), ("adhesive tape", "other", "rash"),
]
COMPLICATIONS = ["aki", "sepsis", "fall", "pressure_injury", "vte", "delirium", "cdiff",
                 "surgical_site_infection", "adverse_drug_event", "other"]


# --------------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------------
def generate(n_patients: int = 5000, seed: int = 685, start: str = "2019-01-01", end: str = "2024-12-31",
             dirty: bool = False) -> GeneratedTables:
    """Generate all 8 contract tables. Clean output passes ``validate_tables`` (strict).

    With ``dirty=True`` rough-data problems are injected after clean generation; the result is NOT
    contract-valid and ``result.injected`` holds ``{table: {issue: count}}``.
    """
    params = dict(n_patients=int(n_patients), seed=int(seed), start=str(start), end=str(end), dirty=bool(dirty))
    rng = np.random.default_rng(seed)
    g = _Generator(rng, n_patients, pd.Timestamp(start), pd.Timestamp(end))
    raw = g.run()
    tables = {name: coerce(name, raw[name]) for name in TABLES}
    if dirty:
        tables, injected = inject_dirty(tables, seed=seed + 1)
        return GeneratedTables(tables, injected=injected, params=params)
    return GeneratedTables(tables, params=params)


class _Generator:
    def __init__(self, rng: np.random.Generator, n: int, start: pd.Timestamp, end: pd.Timestamp):
        self.rng = rng
        self.n = int(n)
        self.t0 = start.normalize()
        # data cover [start, end] inclusive of the end date
        self.t_end = float((end.normalize() + pd.Timedelta(days=1) - self.t0) / pd.Timedelta(minutes=1))

    # ---- helpers -------------------------------------------------------------------------
    def ts(self, minutes) -> pd.Series:
        """Minutes since t0 -> datetime64 (second resolution). NaN -> NaT. Never exactly midnight
        (exact midnight is reserved as the 'date-only' signal of rough data)."""
        m = np.asarray(minutes, dtype="float64")
        secs = np.round(m * 60.0)
        midnight = np.isfinite(secs) & (np.mod(secs, 86400.0) == 0)
        secs = np.where(midnight, secs + 1.0, secs)
        return pd.Series(self.t0 + pd.to_timedelta(secs, unit="s"))

    def time_of_day(self, k: int, profile: str) -> np.ndarray:
        """Minute-of-day samples. ED: busy late morning to evening."""
        rng = self.rng
        if profile == "ed":
            h = np.mod(rng.normal(14.5, 4.5, k), 24.0)
        elif profile == "clinic":
            h = rng.uniform(8.0, 16.5, k)
        else:
            h = rng.uniform(7.0, 9.0, k)
        return h * 60.0

    # ---- main ----------------------------------------------------------------------------
    def run(self) -> dict[str, pd.DataFrame]:
        self._patients()
        self._encounters()
        enc = self._encounter_frame()
        labs, vitals = self._labs_vitals()
        meds = self._medications()
        dx = self._diagnoses()
        comp = self._complications()
        allergies = self._allergies()
        pats = self._patient_frame()
        return {"patients": pats, "encounters": enc, "diagnoses": dx, "labs": labs, "vitals": vitals,
                "medications": meds, "allergies": allergies, "complications": comp}

    # ---- patients ------------------------------------------------------------------------
    def _patients(self):
        rng, n = self.rng, self.n
        f = rng.normal(size=n)
        raw_age = 50 + 9 * f + rng.normal(0, 16, n)
        # adults only; re-spread out-of-range ages (clipping would create many identical birth dates)
        age0 = np.where(raw_age < 18, 18 + rng.uniform(0, 12, n), np.where(raw_age > 97, 85 + rng.uniform(0, 12, n), raw_age))
        adec = (age0 - 60) / 10
        com = np.zeros((n, len(COMORB)), dtype=bool)
        for j, c in enumerate(COMORB):
            a, bf, ba = COMORB_MODEL[c]
            com[:, j] = rng.random(n) < _sig(a + bf * f + ba * adec)
        sex = rng.choice(["female", "male", "other", "unknown"], n, p=[0.52, 0.473, 0.002, 0.005])
        female = sex == "female"
        # exogenous death hazard (per year)
        haz = 0.006 * np.exp(0.8 * f + 0.045 * (age0 - 60))
        tdeath = rng.exponential(1.0 / haz) * MIN_PER_YEAR
        death = np.where(tdeath < self.t_end, tdeath, np.inf)

        # stable per-patient lab baselines (latent scale)
        C = {c: com[:, j].astype(float) for j, c in enumerate(COMORB)}
        B = np.zeros((n, len(LABS)))
        pn = lambda sd: rng.normal(0, sd, n)  # noqa: E731
        B[:, LI["wbc"]] = np.log(7.5) + 0.04 * f + 0.1 * C["cancer"] + pn(0.15)
        B[:, LI["hgb"]] = 14.2 - 1.2 * female - 0.45 * f - 1.2 * C["ckd"] - 1.0 * C["cancer"] - 0.6 * C["liver"] + pn(0.8)
        B[:, LI["plt"]] = np.log(245) - 0.5 * C["liver"] + pn(0.2)
        B[:, LI["sodium"]] = 139.5 - 1.5 * C["chf"] - 2.0 * C["liver"] - 0.4 * f + pn(1.5)
        B[:, LI["potassium"]] = 4.1 + 0.4 * C["ckd"] + pn(0.2)
        B[:, LI["bicarbonate"]] = 25.5 - 1.5 * C["ckd"] + 0.8 * C["copd"] + pn(1.2)
        B[:, LI["bun"]] = np.log(15) + 0.6 * C["ckd"] + 0.12 * f + 0.2 * C["chf"] + pn(0.2)
        B[:, LI["creatinine"]] = np.log(0.9) + 0.75 * C["ckd"] + 0.1 * f - 0.15 * female + pn(0.15)
        B[:, LI["glucose"]] = np.log(100) + 0.4 * C["diabetes"] + pn(0.12)
        B[:, LI["lactate"]] = np.log(1.1) + 0.3 * C["liver"] + pn(0.1)
        B[:, LI["troponin"]] = np.log(5) + 0.6 * C["ckd"] + 0.5 * C["mi"] + 0.5 * C["chf"] + 0.15 * f + pn(0.4)
        B[:, LI["albumin"]] = 4.1 - 0.25 * f - 0.5 * C["liver"] - 0.3 * C["cancer"] + pn(0.2)

        # home medication list (polypharmacy grows with comorbidity and frailty)
        drug_names = list(DRUGS)
        home = []
        for i in range(n):
            lst = []
            for j, c in enumerate(COMORB):
                if com[i, j]:
                    for d in COMORB_DRUGS[c]:
                        if rng.random() < 0.55:
                            lst.append(d)
            k = rng.poisson(0.6 + 1.2 * _sig(f[i]))
            if k:
                lst.extend(rng.choice(NOISE_DRUGS, size=min(k, len(NOISE_DRUGS)), replace=False).tolist())
            home.append(sorted(set(lst), key=drug_names.index))
        self.P = dict(f=f, age0=age0, adec=adec, com=com, C=C, sex=sex, female=female, death=death, B=B,
                      home=home)

    def _patient_frame(self) -> pd.DataFrame:
        rng, n, P = self.rng, self.n, self.P
        pid = np.array([f"P{i + 1:06d}" for i in range(n)])
        birth = self.t0 - pd.to_timedelta(np.round(P["age0"] * 365.25), unit="D")
        birth = pd.Series(birth).dt.normalize()
        birth[rng.random(n) < 0.01] = pd.NaT
        race = rng.choice(["white", "black", "asian", "other", "unknown"], n, p=[0.60, 0.18, 0.07, 0.10, 0.05])
        eth = rng.choice(["hispanic", "not_hispanic", "unknown"], n, p=[0.15, 0.80, 0.05])
        lang = np.where(eth == "hispanic",
                        rng.choice(["english", "spanish", "other", "unknown"], n, p=[0.55, 0.42, 0.01, 0.02]),
                        rng.choice(["english", "spanish", "other", "unknown"], n, p=[0.93, 0.01, 0.045, 0.015]))
        old = P["age0"] >= 63
        ins = np.where(old,
                       rng.choice(["medicare", "medicaid", "private", "self_pay", "other", "unknown"], n,
                                  p=[0.84, 0.05, 0.07, 0.01, 0.01, 0.02]),
                       rng.choice(["medicare", "medicaid", "private", "self_pay", "other", "unknown"], n,
                                  p=[0.06, 0.24, 0.55, 0.08, 0.04, 0.03]))
        mar = np.where(P["age0"] >= 75,
                       rng.choice(["single", "married", "divorced", "widowed", "unknown"], n,
                                  p=[0.08, 0.42, 0.12, 0.34, 0.04]),
                       rng.choice(["single", "married", "divorced", "widowed", "unknown"], n,
                                  p=[0.35, 0.45, 0.13, 0.03, 0.04]))
        death = np.where(np.isfinite(P["death"]), P["death"], np.nan)
        return pd.DataFrame({
            "patient_id": pid, "birth_date": birth.values, "sex": P["sex"], "race": race, "ethnicity": eth,
            "language": lang, "insurance": ins, "marital_status": mar,
            "death_time": self.ts(death).values,
        })

    # ---- encounters (sequential per patient) ---------------------------------------------
    def _encounters(self):
        rng, P, t_end = self.rng, self.P, self.t_end
        f, adec, com, C = P["f"], P["adec"], P["com"], P["C"]
        ncom = com[:, :10].sum(1)  # Charlson-type categories (excludes htn)
        lam_ed = np.exp(-0.9 + 0.6 * f + 0.12 * ncom)  # per year
        lam_el = 0.010 * np.exp(0.3 * f) + 0.05 * C["cancer"] + 0.008 * (P["age0"] > 60)
        lam_op = 0.22 * np.exp(0.3 * f)

        E = {k: [] for k in ["pid", "type", "start", "end", "triage", "s", "admitted", "forced", "ed_disp",
                             "adm_type", "disch", "linked", "los", "z", "comp", "readmit_sched"]}

        def add(**kw):
            for k in E:
                E[k].append(kw.get(k, None))
            return len(E["pid"]) - 1

        A0 = -1.95  # admission intercept
        R0 = -4.5  # readmission intercept
        for i in range(self.n):
            fi, ai = f[i], adec[i]
            death = P["death"][i]
            horizon = min(t_end, death)
            yrs = horizon / MIN_PER_YEAR
            ev = []
            for kind, lam, prof in ((0, lam_ed[i], "ed"), (1, lam_el[i], "elective"), (2, lam_op[i], "clinic")):
                k = rng.poisson(lam * yrs)
                if k:
                    days = np.floor(rng.uniform(0, max(horizon - MIN_PER_DAY, 0) / MIN_PER_DAY, k))
                    for t in days * MIN_PER_DAY + self.time_of_day(k, prof):
                        ev.append((float(t), kind))
            heapq.heapify(ev)
            busy_until = -np.inf
            adm_times: list[float] = []
            while ev:
                t, kind = heapq.heappop(ev)
                if t >= min(t_end - MIN_PER_DAY, death) or t < busy_until:
                    continue
                if kind == 2:  # outpatient
                    add(pid=i, type="outpatient", start=t, end=t + rng.uniform(15, 60))
                    continue
                ed_idx = None
                if kind in (0, 3):  # ED visit (3 = forced readmission through the ED)
                    s = 0.5 * fi + 0.2 * ai + rng.normal() + (1.1 if kind == 3 else 0.0)
                    triage = t + rng.uniform(5, 30)
                    if rng.random() < _sig(-8.5 + 1.3 * s):  # died in the ED
                        end = t + rng.uniform(60, 300)
                        add(pid=i, type="ed", start=t, end=end, triage=triage, s=s, admitted=False,
                            forced=kind == 3, ed_disp="died")
                        death = end
                        break
                    admitted = kind == 3 or rng.random() < _sig(A0 + 1.3 * s + 0.25 * ai)
                    if admitted:
                        end, disp = t + rng.uniform(240, 600), "admitted"
                    else:
                        r = rng.random()
                        lwbs_p = 0.05 if s < -0.5 else 0.01
                        if r < lwbs_p:
                            end, disp = t + rng.uniform(95, 240), "left_without_being_seen"
                        elif r < lwbs_p + 0.02:
                            end, disp = t + rng.uniform(150, 480), "transferred"
                        elif r < lwbs_p + 0.03:
                            end, disp = t + rng.uniform(120, 360), "other"
                        else:
                            end, disp = t + rng.uniform(120, 420), "discharged"
                    ed_idx = add(pid=i, type="ed", start=t, end=end, triage=triage, s=s, admitted=admitted,
                                 forced=kind == 3, ed_disp=disp)
                    busy_until = end
                    if not admitted:
                        continue
                    ip_start, adm_type = end, ("emergency" if rng.random() < 0.85 else "urgent")
                elif kind == 4:  # direct urgent readmission (no ED visit)
                    s = 0.5 * fi + 0.2 * ai + rng.normal() + 0.8
                    ip_start, adm_type = t, "urgent"
                else:  # 1 = elective, 5 = planned (elective) return
                    s = 0.3 * fi + rng.normal(0, 0.6) - 0.5
                    ip_start, adm_type = np.floor(t / MIN_PER_DAY) * MIN_PER_DAY + rng.uniform(390, 540), "elective"
                    if ip_start < busy_until:
                        continue

                # ---- inpatient stay ----
                base_los = np.log(2.0) if adm_type == "elective" else np.log(3.2)
                los = int(np.clip(np.round(np.exp(base_los + 0.18 * s + 0.12 * fi + rng.normal(0, 0.5))), 1, 15))
                end = (np.floor(ip_start / MIN_PER_DAY) + los) * MIN_PER_DAY + rng.uniform(600, 1020)
                end = max(end, ip_start + 720)
                z = rng.normal()
                comp = rng.random() < _sig(-2.4 + 0.45 * fi + 0.5 * np.log(los) + 0.25 * s)
                n_prior = sum(1 for a in adm_times if ip_start - a < MIN_PER_YEAR)
                adm_times.append(ip_start)
                if rng.random() < _sig(-5.0 + 0.7 * s + 0.5 * fi + 0.3 * z):
                    disch = "died"
                else:
                    age_now = P["age0"][i] + ip_start / MIN_PER_YEAR
                    w = np.array([
                        0.60,  # home
                        0.12 + 0.08 * (age_now > 70),  # home_health
                        0.04 + 0.10 * (age_now > 75) + 0.04 * max(fi, 0),  # snf
                        0.03,  # rehab
                        0.02,  # ama
                        0.02,  # transfer
                        0.01 + 0.04 * C["cancer"][i] * (fi > 0.5),  # hospice
                        0.0,  # died (handled above)
                        0.01,  # other
                    ])
                    disch = DISCH_DISP[rng.choice(9, p=w / w.sum())]
                if death <= end:  # exogenous death falls inside the stay -> in-hospital death
                    disch = "died"
                open_stay = end >= t_end
                sched = False
                if not open_stay and disch not in ("died", "ama", "transfer", "hospice"):
                    lp = (R0 + 0.85 * fi + 0.35 * min(n_prior, 3) + 0.3 * np.log(los)
                          + 0.35 * (disch in ("snf", "home_health")) + 0.45 * comp + 1.1 * z)
                    if rng.random() < _sig(lp):
                        sched = True
                        delay = 1 + 29 * rng.beta(1.0, 2.0)
                        rt = end + delay * MIN_PER_DAY
                        heapq.heappush(ev, (float(rt), 3 if rng.random() < 0.85 else 4))
                    if C["cancer"][i] and rng.random() < 0.10:
                        heapq.heappush(ev, (float(end + rng.uniform(7, 28) * MIN_PER_DAY), 5))
                add(pid=i, type="inpatient", start=ip_start, end=None if open_stay else end, s=s,
                    adm_type=adm_type, disch=None if open_stay else disch, linked=ed_idx, los=los, z=z,
                    comp=comp, readmit_sched=sched)
                if open_stay:
                    break
                busy_until = end
                if disch == "died":
                    death = end
                    break
                if disch == "hospice":
                    death = min(death, end + rng.uniform(2, 60) * MIN_PER_DAY)
            P["death"][i] = death if death < t_end else np.inf
        self.E = {k: np.array(v, dtype=object) for k, v in E.items()}
        Ea = self.E
        self.e_pid = Ea["pid"].astype(int)
        self.e_type = Ea["type"].astype(str)
        self.e_start = Ea["start"].astype(float)
        self.e_end = np.array([np.nan if v is None else v for v in Ea["end"]], dtype=float)
        self.e_triage = np.array([np.nan if v is None else v for v in Ea["triage"]], dtype=float)
        self.e_s = np.array([0.0 if v is None else v for v in Ea["s"]], dtype=float)
        self.e_adm = np.array([bool(v) for v in Ea["admitted"]])
        self.e_id = np.array([f"E{k + 1:07d}" for k in range(len(self.e_pid))])
        self.e_cc = np.full(len(self.e_pid), None, dtype=object)

    def _encounter_frame(self) -> pd.DataFrame:
        rng, P = self.rng, self.P
        Ea = self.E
        ed = self.e_type == "ed"
        n_e = len(self.e_pid)
        # chief complaint (ED): depends on comorbidities, age and severity
        idx = np.where(ed)[0]
        pid = self.e_pid[idx]
        C = P["C"]
        s = self.e_s[idx]
        W = np.tile(CC_BASE_W, (len(idx), 1))
        age_now = P["age0"][pid] + self.e_start[idx] / MIN_PER_YEAR
        W[:, 1] *= 1 + 1.5 * C["chf"][pid] + 1.5 * C["copd"][pid] + 0.3 * np.clip(s, 0, None)
        W[:, 0] *= 1 + 1.0 * C["mi"][pid]
        W[:, 5] *= 1 + 2.0 * C["dementia"][pid] + 0.5 * np.clip(s, 0, None)
        W[:, 4] *= 1 + 0.8 * C["dementia"][pid] + 0.6 * (age_now > 75)
        W[:, 6] *= 1 + 0.6 * (age_now > 75) + 0.3 * np.clip(s, 0, None)
        W[:, 3] *= 1 + 0.4 * np.clip(s, 0, None)
        W /= W.sum(1, keepdims=True)
        u = rng.random(len(idx))[:, None]
        cc_i = (u > np.cumsum(W, 1)).sum(1)
        self.e_cc[idx] = np.array(CC)[np.minimum(cc_i, len(CC) - 1)]
        # acuity (ESI) from a noisy view of severity; 1% missing
        e = 0.85 * s + rng.normal(0, 0.6, len(idx))
        esi = np.select([e > 2.3, e > 1.0, e > -0.3, e > -1.3], [1, 2, 3, 4], 5).astype(float)
        esi[rng.random(len(idx)) < 0.01] = np.nan
        acuity = np.full(n_e, np.nan)
        acuity[idx] = esi
        self.e_acuity = acuity

        linked = np.array([None if v is None else self.e_id[v] for v in Ea["linked"]], dtype=object)
        return pd.DataFrame({
            "encounter_id": self.e_id,
            "patient_id": np.array([f"P{i + 1:06d}" for i in self.e_pid]),
            "encounter_type": self.e_type,
            "start_time": self.ts(self.e_start).values,
            "end_time": self.ts(self.e_end).values,
            "triage_time": self.ts(self.e_triage).values,
            "acuity": pd.array(np.where(np.isnan(acuity), pd.NA, acuity), dtype="Int64"),
            "chief_complaint": self.e_cc,
            "ed_disposition": Ea["ed_disp"],
            "admission_type": Ea["adm_type"],
            "discharge_disposition": Ea["disch"],
            "linked_ed_encounter_id": linked,
        })

    # ---- labs and vitals -----------------------------------------------------------------
    def _lab_values(self, pid, code_idx, dev):
        rng, B = self.rng, self.P["B"]
        n = len(pid)
        vals = np.empty(n)
        for k, code in enumerate(LABS):
            m = code_idx == k
            if not m.any():
                continue
            unit, lo, hi, loinc, logs, dc, sd, dec, glo, ghi, *_ = LAB_SPEC[code]
            lat = B[pid[m], k] + dc * dev[m] + rng.normal(0, sd, m.sum())
            v = np.exp(lat) if logs else lat
            vals[m] = np.round(np.clip(v, glo, ghi), dec)
        return vals

    def _labs_vitals(self):
        rng, P = self.rng, self.P
        L = {k: [] for k in ["pid", "enc", "code", "dev", "order", "collect", "result", "ctx", "override"]}

        def push(pid, enc, code, dev, order, collect, result, ctx, override=None):
            n = len(pid)
            L["pid"].append(np.asarray(pid, int)); L["enc"].append(np.asarray(enc, int))
            L["code"].append(np.asarray(code, int)); L["dev"].append(np.asarray(dev, float))
            L["order"].append(np.asarray(order, float)); L["collect"].append(np.asarray(collect, float))
            L["result"].append(np.asarray(result, float)); L["ctx"].append(np.full(n, ctx, dtype=object))
            L["override"].append(np.full(n, np.nan) if override is None else np.asarray(override, float))

        V = {k: [] for k in ["pid", "enc", "measure", "value", "source", "time"]}
        C = P["C"]
        ed = np.where(self.e_type == "ed")[0]
        pid_ed = self.e_pid[ed]
        s_ed = self.e_s[ed]
        tri = self.e_triage[ed]
        start_ed, end_ed = self.e_start[ed], self.e_end[ed]
        adm_ed = self.e_adm[ed]
        cc_ed = self.e_cc[ed]
        acu = self.e_acuity[ed]
        n_ed = len(ed)
        cutoff = tri + ED_CUTOFF_MIN

        # ---- ED triage labs: drawn by protocol, mostly for higher acuity (MAR given acuity) ----
        p_draw = np.select([acu == 1, acu == 2, acu == 3, acu == 4, acu == 5], [0.95, 0.9, 0.6, 0.2, 0.05], 0.5)
        drawn = rng.random(n_ed) < p_draw
        panel = ["wbc", "hgb", "plt", "sodium", "potassium", "bicarbonate", "bun", "creatinine", "glucose"]
        ch = np.isin(cc_ed, ["chest_pain", "dyspnea"])
        rows_e, rows_c = [], []
        for c in panel:
            m = drawn & (rng.random(n_ed) < 0.96)
            rows_e.append(np.where(m)[0]); rows_c.append(np.full(m.sum(), LI[c]))
        m = drawn & ((ch & (rng.random(n_ed) < 0.9)) | (rng.random(n_ed) < 0.12))
        rows_e.append(np.where(m)[0]); rows_c.append(np.full(m.sum(), LI["troponin"]))
        m = drawn & (rng.random(n_ed) < _sig(-2.0 + 1.6 * s_ed))  # MNAR: lactate mostly in the sick
        rows_e.append(np.where(m)[0]); rows_c.append(np.full(m.sum(), LI["lactate"]))
        m = drawn & (rng.random(n_ed) < 0.15)
        rows_e.append(np.where(m)[0]); rows_c.append(np.full(m.sum(), LI["albumin"]))
        re, rc = np.concatenate(rows_e), np.concatenate(rows_c)
        coll_v = tri + rng.uniform(-3, 15, n_ed)
        base_delay = rng.uniform(20, 75, n_ed)
        collect = coll_v[re]
        order = tri[re] - rng.uniform(0, 4, len(re))
        order = np.maximum(order, start_ed[re] + 1)
        collect = np.maximum(collect, order + 1)
        result = collect + np.clip(base_delay[re] + rng.normal(0, 6, len(re)), 20, 90)
        push(pid_ed[re], ed[re], rc, s_ed[re], order, collect, result, "triage")

        # ---- ED ordered labs later in the visit. CANARY: post-cutoff values encode the label ----
        p_ord = np.where(adm_ed, 0.85, _sig(-1.6 + 0.8 * s_ed))
        has_ord = rng.random(n_ed) < p_ord
        rows_e, rows_c = [], []
        for c, p in (("lactate", 0.9), ("troponin", 0.8), ("potassium", 0.5), ("creatinine", 0.5), ("hgb", 0.4)):
            m = has_ord & (rng.random(n_ed) < p)
            rows_e.append(np.where(m)[0]); rows_c.append(np.full(m.sum(), LI[c]))
        re, rc = np.concatenate(rows_e), np.concatenate(rows_c)
        o_v = tri + rng.uniform(15, 240, n_ed)
        o_v = np.minimum(o_v, np.maximum(end_ed - 45, tri + 15))
        order = o_v[re]
        collect = order + rng.uniform(5, 25, len(re))
        result = collect + rng.uniform(25, 80, len(re))
        canary = adm_ed[re] & (result >= cutoff[re])
        override = np.full(len(re), np.nan)
        nonadm_late = (~adm_ed[re]) & (result >= cutoff[re])
        lac, trop = rc == LI["lactate"], rc == LI["troponin"]
        override[lac & canary] = np.round(np.exp(rng.normal(np.log(4.8), 0.3, (lac & canary).sum())), 1)
        override[trop & canary] = np.round(np.exp(rng.normal(np.log(120), 0.6, (trop & canary).sum())), 0)
        override[lac & nonadm_late] = np.round(np.exp(rng.normal(np.log(1.2), 0.3, (lac & nonadm_late).sum())), 1)
        override[trop & nonadm_late] = np.round(np.exp(rng.normal(np.log(6), 0.5, (trop & nonadm_late).sum())), 0)
        push(pid_ed[re], ed[re], rc, s_ed[re], order, collect, result, "ordered", override)

        # ---- ED vitals: triage set + repeats; post-cutoff repeats are CANARY rows ----
        fever = cc_ed == "fever"
        painful = np.isin(cc_ed, ["chest_pain", "abdominal_pain", "fall_injury"])
        tv = tri - rng.uniform(0, 4, n_ed)
        self._emit_vitals(V, pid_ed, ed, s_ed, tv, "triage", fever, painful, np.zeros(n_ed), adm_ed, all_measures=True)
        # repeats: first at triage + 20-90 min, then every 60-150 min until departure (max 6)
        t_rep = tri + rng.uniform(20, 90, n_ed)
        for k in range(6):
            alive = t_rep < end_ed - 10
            if not alive.any():
                break
            ii = np.where(alive)[0]
            ramp = np.clip((t_rep[ii] - cutoff[ii]) / 60.0, 0, 1)
            self._emit_vitals(V, pid_ed[ii], ed[ii], s_ed[ii] * (1 - 0.5 * ramp), t_rep[ii], "repeat",
                              fever[ii], painful[ii], ramp, adm_ed[ii], all_measures=False)
            t_rep = t_rep + rng.uniform(60, 150, n_ed)

        # ---- inpatient: admission labs (if not via ED), daily morning labs, q8h vitals ----
        ip = np.where(self.e_type == "inpatient")[0]
        Ea = self.E
        z_ip = np.array([Ea["z"][k] for k in ip], dtype=float)
        lin = np.array([Ea["linked"][k] is not None for k in ip])
        st = self.e_start[ip]
        en = np.where(np.isnan(self.e_end[ip]), self.t_end, self.e_end[ip])
        pid_ip = self.e_pid[ip]
        s_ip = self.e_s[ip]
        # admission draw for direct/elective admissions
        dd = np.where(~lin)[0]
        if len(dd):
            ct = st[dd] + rng.uniform(30, 120, len(dd))
            reps = np.repeat(dd, 9)
            codes = np.tile([LI[c] for c in panel], len(dd))
            ct_r = np.repeat(ct, 9)
            push(pid_ip[reps], ip[reps], codes, s_ip[reps], ct_r - rng.uniform(5, 30, len(reps)), ct_r,
                 ct_r + rng.uniform(40, 120, len(reps)), "ordered")
        # mornings
        first_morning = (np.floor(st / MIN_PER_DAY) + 1) * MIN_PER_DAY
        n_morn = np.maximum(np.floor((en - 120 - first_morning - 300) / MIN_PER_DAY) + 1, 0).astype(int)
        n_morn = np.minimum(n_morn, 15)
        st_idx = np.repeat(np.arange(len(ip)), n_morn)
        k_idx = np.concatenate([np.arange(m) for m in n_morn]) if n_morn.sum() else np.array([], int)
        coll = first_morning[st_idx] + k_idx * MIN_PER_DAY + 300 + rng.uniform(0, 90, len(st_idx))
        last = k_idx >= (n_morn[st_idx] - 2)
        dev = s_ip[st_idx] * np.exp(-(k_idx + 1) / 2.5) + 1.7 * z_ip[st_idx] * last
        # panel per draw
        rows_d, rows_c = [], []
        for c in panel:
            m = rng.random(len(st_idx)) < 0.95
            rows_d.append(np.where(m)[0]); rows_c.append(np.full(m.sum(), LI[c]))
        m = (k_idx == 0) | (rng.random(len(st_idx)) < 0.25)
        rows_d.append(np.where(m)[0]); rows_c.append(np.full(m.sum(), LI["albumin"]))
        m = (k_idx <= 1) & (s_ip[st_idx] > 1.0)
        rows_d.append(np.where(m)[0]); rows_c.append(np.full(m.sum(), LI["lactate"]))
        rd, rc = np.concatenate(rows_d), np.concatenate(rows_c)
        cl = coll[rd]
        order = np.maximum(cl - rng.uniform(30, 600, len(rd)), st[st_idx[rd]] + 1)
        push(pid_ip[st_idx[rd]], ip[st_idx[rd]], rc, dev[rd], order, cl, cl + rng.uniform(45, 180, len(rd)),
             "ordered")
        # inpatient vitals q8h
        n_set = np.maximum(np.floor((en - st - 60) / 480) + 1, 1).astype(int)
        s_idx = np.repeat(np.arange(len(ip)), n_set)
        j_idx = np.concatenate([np.arange(m) for m in n_set])
        tv = st[s_idx] + 60 + 480 * j_idx + rng.uniform(-45, 45, len(s_idx))
        ok = tv < en[s_idx] - 5
        s_idx, j_idx, tv = s_idx[ok], j_idx[ok], tv[ok]
        day = j_idx / 3.0
        lastday = tv > en[s_idx] - 1440
        dev_v = s_ip[s_idx] * np.exp(-day / 2.5) + 1.0 * z_ip[s_idx] * lastday
        self._emit_vitals(V, pid_ip[s_idx], ip[s_idx], dev_v, tv, "repeat", np.zeros(len(s_idx), bool),
                          np.zeros(len(s_idx), bool), np.zeros(len(s_idx)), np.zeros(len(s_idx), bool),
                          all_measures=True, pain_p=0.5)

        # ---- outpatient labs ----
        op = np.where(self.e_type == "outpatient")[0]
        has = rng.random(len(op)) < 0.45
        op = op[has]
        if len(op):
            op_panel = ["creatinine", "glucose", "hgb", "sodium", "potassium", "bun", "wbc", "plt", "albumin"]
            probs = [0.9, 0.9, 0.8, 0.85, 0.85, 0.85, 0.7, 0.7, 0.3]
            rows_o, rows_c = [], []
            for c, p in zip(op_panel, probs):
                m = rng.random(len(op)) < p
                rows_o.append(np.where(m)[0]); rows_c.append(np.full(m.sum(), LI[c]))
            ro, rc = np.concatenate(rows_o), np.concatenate(rows_c)
            ordt = self.e_start[op]
            colt = ordt + rng.uniform(0, 30, len(op))
            rest = colt + rng.uniform(60, 1440, len(op))
            push(self.e_pid[op[ro]], op[ro], rc, rng.normal(0, 0.3, len(ro)), ordt[ro], colt[ro], rest[ro],
                 "outpatient")

        # ---- assemble labs ----
        A = {k: np.concatenate(v) for k, v in L.items()}
        vals = self._lab_values(A["pid"], A["code"], A["dev"])
        vals = np.where(np.isnan(A["override"]), vals, A["override"])
        nl = len(vals)
        codes = np.array(LABS)[A["code"]]
        spec = [LAB_SPEC[c] for c in LABS]
        unit = np.array([sp[0] for sp in spec])[A["code"]]
        rlo = np.array([sp[1] for sp in spec], float)[A["code"]]
        rhi = np.array([sp[2] for sp in spec], float)[A["code"]]
        loinc = np.array([sp[3] for sp in spec], dtype=object)[A["code"]]
        clo = np.array([np.nan if sp[10] is None else sp[10] for sp in spec])[A["code"]]
        chi = np.array([np.nan if sp[11] is None else sp[11] for sp in spec])[A["code"]]
        flag = np.where(vals < rlo, "low", np.where(vals > rhi, "high", "normal")).astype(object)
        crit = (vals < np.nan_to_num(clo, nan=-np.inf)) | (vals > np.nan_to_num(chi, nan=np.inf))
        flag[crit] = "critical"
        flag[rng.random(nl) < 0.04] = None
        loinc[rng.random(nl) < 0.08] = None
        order, collect, result = A["order"].copy(), A["collect"].copy(), A["result"].copy()
        order[rng.random(nl) < 0.06] = np.nan
        collect[rng.random(nl) < 0.01] = np.nan
        result[rng.random(nl) < 0.004] = np.nan  # natural: never resulted / interface failure
        enc_ids = self.e_id[A["enc"]].astype(object)
        is_op = A["ctx"] == "outpatient"
        enc_ids[is_op & (rng.random(nl) < 0.2)] = None  # standalone outpatient draws
        keep = ~(result >= self.t_end)
        labs = pd.DataFrame({
            "patient_id": np.array([f"P{i + 1:06d}" for i in A["pid"]]),
            "encounter_id": enc_ids, "lab_code": codes, "loinc": loinc, "value": vals, "unit": unit,
            "ref_low": rlo, "ref_high": rhi, "abnormal_flag": flag, "lab_context": A["ctx"],
            "order_time": self.ts(order).values, "collect_time": self.ts(collect).values,
            "result_time": self.ts(result).values,
        })[keep]
        labs = labs.sort_values(["patient_id", "collect_time", "lab_code"], kind="stable").reset_index(drop=True)

        Vv = {k: np.concatenate(v) for k, v in V.items()}
        vit = pd.DataFrame({
            "patient_id": np.array([f"P{i + 1:06d}" for i in Vv["pid"]]),
            "encounter_id": self.e_id[Vv["enc"]], "measure": Vv["measure"], "value": Vv["value"],
            "unit": np.array([VITAL_UNITS[m] for m in Vv["measure"]], dtype=object),
            "source": Vv["source"], "charttime": self.ts(Vv["time"]).values,
        })
        vit = vit.sort_values(["patient_id", "charttime", "measure"], kind="stable").reset_index(drop=True)
        return labs, vit

    def _emit_vitals(self, V, pid, enc, s, t, source, fever, painful, ramp, admitted, all_measures, pain_p=1.0):
        rng, P = self.rng, self.P
        n = len(pid)
        f = P["f"][pid]
        C = P["C"]
        sp = np.clip(s, 0, None)
        canary = admitted * ramp  # only > 0 for admitted ED patients after the cutoff
        well = (~admitted.astype(bool)) * ramp
        hr = 80 + 9 * s + 2 * f + rng.normal(0, 11, n) + 22 * canary - 4 * well
        sbp = 133 - 6 * s + 6 * C["htn"][pid] + rng.normal(0, 18, n) - 18 * canary
        dbp = 0.5 * sbp + 12 + rng.normal(0, 8, n)
        rr = 17 + 2.0 * s + 1.5 * C["copd"][pid] + rng.normal(0, 2.5, n) + 5 * canary - 1 * well
        spo2 = 97.3 - 1.2 * sp - 2.0 * C["copd"][pid] + rng.normal(0, 1.5, n) - 4 * canary + 0.5 * well
        temp = 36.9 + 0.25 * s + 0.9 * fever + rng.normal(0, 0.35, n) + 0.5 * canary
        pain = np.where(painful, rng.normal(6, 2.5, n), rng.normal(2.5, 2.5, n))
        vals = {
            "hr": np.round(np.clip(hr, 30, 210)), "sbp": np.round(np.clip(sbp, 60, 240)),
            "dbp": np.round(np.clip(dbp, 30, 140)), "rr": np.round(np.clip(rr, 8, 50)),
            "spo2": np.round(np.clip(spo2, 70, 100)), "temp": np.round(np.clip(temp, 34.0, 41.5), 1),
            "pain": np.round(np.clip(pain, 0, 10)),
        }
        measures = VITALS if all_measures else ["hr", "sbp", "dbp", "rr", "spo2", "temp", "pain"]
        for m in measures:
            p_keep = 0.97 if source == "triage" else (0.85 if m != "pain" else 0.35)
            if m == "pain":
                p_keep *= pain_p
            keep = rng.random(n) < p_keep
            v = vals[m][keep].astype(float)
            miss = rng.random(len(v)) < (0.08 if m == "pain" else 0.005)
            v[miss] = np.nan
            V["pid"].append(pid[keep]); V["enc"].append(enc[keep]); V["measure"].append(np.full(keep.sum(), m, object))
            V["value"].append(v); V["source"].append(np.full(keep.sum(), source, object))
            V["time"].append(t[keep])

    # ---- medications ---------------------------------------------------------------------
    def _medications(self) -> pd.DataFrame:
        rng, P = self.rng, self.P
        rows = {k: [] for k in ["pid", "enc", "drug", "source", "start", "end", "rec"]}

        def add(pid, enc, drug, source, start, end, rec):
            rows["pid"].append(pid); rows["enc"].append(enc); rows["drug"].append(drug)
            rows["source"].append(source); rows["start"].append(start); rows["end"].append(end)
            rows["rec"].append(rec)

        home = P["home"]
        Ea = self.E
        ed_ord_p = 0.25 + 0.5 * self.e_adm
        for e in range(len(self.e_pid)):
            p = self.e_pid[e]
            typ = self.e_type[e]
            if typ == "ed":
                tri = self.e_triage[e]
                if home[p] and rng.random() < 0.9:  # home meds reconciled at triage
                    rec = tri + rng.uniform(0, 20)
                    for d in home[p]:
                        if rng.random() < 0.85:
                            add(p, e, d, "home", np.nan, np.nan, rec)
                if rng.random() < ed_ord_p[e]:
                    opts = CC_DRUGS[self.e_cc[e]]
                    for d in rng.choice(opts, size=rng.integers(1, len(opts) + 1), replace=False):
                        rt = tri + rng.uniform(20, 300)
                        rt = min(rt, self.e_end[e] - 5)
                        add(p, e, d, "ordered", rt, np.nan, rt)
                        if rng.random() < 0.8:
                            at = min(rt + rng.uniform(10, 60), self.e_end[e] - 1)
                            add(p, e, d, "administered", at, at, at)
            elif typ == "inpatient":
                st = self.e_start[e]
                en = self.e_end[e] if not np.isnan(self.e_end[e]) else self.t_end
                if Ea["linked"][e] is None and home[p] and rng.random() < 0.9:
                    rec = st + rng.uniform(15, 120)
                    for d in home[p]:
                        if rng.random() < 0.85:
                            add(p, e, d, "home", np.nan, np.nan, rec)
                ordered = [d for d in home[p] if rng.random() < 0.7]
                ordered += ["enoxaparin" if rng.random() < 0.7 else "heparin"]
                if self.e_s[e] > 0.8 and rng.random() < 0.6:
                    ordered.append(str(rng.choice(["ceftriaxone", "piperacillin-tazobactam", "vancomycin"])))
                if rng.random() < 0.5:
                    ordered.append(str(rng.choice(["pantoprazole", "acetaminophen", "ondansetron", "oxycodone"])))
                if P["C"]["diabetes"][p]:
                    ordered.append("insulin lispro")
                ordered = list(dict.fromkeys(ordered))
                for d in ordered:
                    rt = st + rng.uniform(30, 360)
                    if rt >= en:
                        continue
                    add(p, e, d, "ordered", rt, en if not np.isnan(self.e_end[e]) else np.nan, rt)
                    na = rng.integers(0, 3)
                    for _ in range(na):
                        at = rng.uniform(rt, en)
                        add(p, e, d, "administered", at, at, at)
                disch = Ea["disch"][e]
                if disch is not None and disch != "died":
                    rec = en - rng.uniform(30, 240)
                    dlist = [d for d in home[p] if rng.random() < 0.85]
                    if self.e_s[e] > 0.8 and rng.random() < 0.4:
                        dlist.append("cephalexin")
                    if rng.random() < 0.15:
                        dlist.append(str(rng.choice(["apixaban", "furosemide", "oxycodone", "prednisone"])))
                    for d in dict.fromkeys(dlist):
                        add(p, e, d, "discharge", en, np.nan, rec)
        st = np.array(rows["start"], float)
        en = np.array(rows["end"], float)
        rec = np.array(rows["rec"], float)
        src = np.array(rows["source"], dtype=object)
        nm = len(rec)
        # home meds: a known start date for some, far in the past
        hm = (src == "home") & (rng.random(nm) < 0.4)
        st[hm] = rec[hm] - rng.uniform(30, 2000, hm.sum()) * MIN_PER_DAY
        rec[rng.random(nm) < 0.01] = np.nan  # natural: unknown entry time -> never available
        pid = np.array(rows["pid"], int)
        drugs = np.array(rows["drug"], dtype=object)
        df = pd.DataFrame({
            "patient_id": np.array([f"P{i + 1:06d}" for i in pid]),
            "encounter_id": self.e_id[np.array(rows["enc"], int)],
            "drug_name": drugs, "drug_class": np.array([DRUGS[d] for d in drugs], dtype=object),
            "source": src, "start_time": self.ts(st).values, "end_time": self.ts(en).values,
            "recorded_time": self.ts(rec).values,
        })
        return df

    # ---- diagnoses -----------------------------------------------------------------------
    def _diagnoses(self) -> pd.DataFrame:
        rng, P = self.rng, self.P
        com = P["com"]
        out = {k: [] for k in ["pid", "enc", "code", "seq", "rec"]}
        Ea = self.E
        # chronic codes are stable per patient (one code chosen per comorbidity)
        chronic = [[str(rng.choice(COMORB_CODES[c])) for j, c in enumerate(COMORB) if com[i, j]]
                   for i in range(self.n)]
        for e in range(len(self.e_pid)):
            p = self.e_pid[e]
            typ = self.e_type[e]
            end = self.e_end[e]
            codes = []
            if typ == "ed":
                mild, severe = CC_CODES[self.e_cc[e]]
                codes.append(str(rng.choice(severe if (self.e_adm[e] and rng.random() < 0.7) else mild)))
                codes += [c for c in chronic[p] if rng.random() < 0.45]
                p_rec = 0.15
            elif typ == "inpatient":
                if Ea["adm_type"][e] == "elective":
                    codes.append(str(rng.choice(ELECTIVE_CODES)))
                else:
                    link = Ea["linked"][e]
                    cc = self.e_cc[link] if link is not None else str(rng.choice(CC[:7]))
                    codes.append(str(rng.choice(CC_CODES[cc][1])))
                codes += [c for c in chronic[p] if rng.random() < 0.85]
                if Ea["comp"][e] and rng.random() < 0.5:
                    codes.append(str(rng.choice(["N179", "A419", "F05", "Y848"])))
                p_rec = 0.2
            else:
                codes += [c for c in chronic[p] if rng.random() < 0.7]
                if not codes:
                    codes.append("Z0000")
                p_rec = 1.0
            if rng.random() < 0.3:
                codes.append(str(rng.choice(NOISE_CODES)))
            codes = list(dict.fromkeys(codes))
            st = self.e_start[e]
            for k, c in enumerate(codes):
                if typ == "outpatient":
                    rec = end if rng.random() < 0.5 else np.nan
                elif rng.random() < p_rec:
                    # entered during the encounter or up to 3 days after it ended
                    hi = end if not np.isnan(end) else self.t_end
                    rec = rng.uniform(st + 30, hi + 3 * MIN_PER_DAY) if typ == "inpatient" else \
                        rng.uniform(hi - 60, hi + 1 * MIN_PER_DAY)
                    rec = min(rec, self.t_end - 1)
                else:
                    rec = np.nan
                out["pid"].append(p); out["enc"].append(e); out["code"].append(c)
                out["seq"].append(k + 1); out["rec"].append(rec)
        return pd.DataFrame({
            "patient_id": np.array([f"P{i + 1:06d}" for i in out["pid"]]),
            "encounter_id": self.e_id[np.array(out["enc"], int)],
            "icd_code": out["code"], "icd_version": 10,
            "seq_num": out["seq"], "recorded_time": self.ts(np.array(out["rec"], float)).values,
            # round-2 contract: coded encounter diagnoses are FINAL (principal = seq 1)
            "dx_role": np.where(np.array(out["seq"]) == 1, "final_principal", "final_secondary"),
        })

    # ---- complications -------------------------------------------------------------------
    def _complications(self) -> pd.DataFrame:
        rng, P = self.rng, self.P
        Ea = self.E
        rows = {k: [] for k in ["pid", "enc", "comp", "rec"]}
        for e in np.where(self.e_type == "inpatient")[0]:
            if not Ea["comp"][e]:
                continue
            p = self.e_pid[e]
            age_now = P["age0"][p] + self.e_start[e] / MIN_PER_YEAR
            w = np.array([0.18 + 0.1 * P["C"]["ckd"][p], 0.1, 0.08, 0.08, 0.05, 0.1 + 0.15 * (age_now > 75),
                          0.05, 0.08 * (Ea["adm_type"][e] == "elective"), 0.1, 0.05])
            k = 1 if rng.random() < 0.8 else 2
            chosen = rng.choice(len(COMPLICATIONS), size=k, replace=False, p=w / w.sum())
            st = self.e_start[e]
            en = self.e_end[e] if not np.isnan(self.e_end[e]) else self.t_end - 1
            for c in chosen:
                rec = st + rng.uniform(0.15, 0.95) * (en - st)
                if rng.random() < 0.03:
                    rec = np.nan
                rows["pid"].append(p); rows["enc"].append(e); rows["comp"].append(COMPLICATIONS[c])
                rows["rec"].append(rec)
        return pd.DataFrame({
            "patient_id": np.array([f"P{i + 1:06d}" for i in np.array(rows["pid"], int)], dtype=object),
            "encounter_id": self.e_id[np.array(rows["enc"], int)] if rows["enc"] else np.array([], object),
            "complication": rows["comp"], "recorded_time": self.ts(np.array(rows["rec"], float)).values,
        })

    # ---- allergies -----------------------------------------------------------------------
    def _allergies(self) -> pd.DataFrame:
        rng, P = self.rng, self.P
        first = np.full(self.n, np.nan)
        order = np.argsort(self.e_start, kind="stable")
        for e in order[::-1]:
            first[self.e_pid[e]] = self.e_start[e]
        rows = {k: [] for k in ["pid", "allergen", "type", "reaction", "sev", "rec"]}
        n_all = rng.poisson(0.3 * np.exp(0.25 * P["f"]))
        for i in np.where(n_all > 0)[0]:
            k = min(n_all[i], len(ALLERGENS))
            for a in rng.choice(len(ALLERGENS), size=k, replace=False):
                name, typ, reaction = ALLERGENS[a]
                if np.isnan(first[i]):
                    rec = rng.uniform(0, self.t_end - MIN_PER_DAY)
                elif rng.random() < 0.8:
                    rec = first[i] + rng.uniform(5, 40)
                else:
                    rec = rng.uniform(first[i], self.t_end - MIN_PER_DAY)
                if rng.random() < 0.08:
                    rec = np.nan
                sev = str(rng.choice(["mild", "moderate", "severe", "unknown"], p=[0.45, 0.3, 0.1, 0.15]))
                if reaction == "anaphylaxis":
                    sev = "severe"
                rows["pid"].append(i); rows["allergen"].append(name); rows["type"].append(typ)
                rows["reaction"].append(reaction if rng.random() < 0.8 else None)
                rows["sev"].append(sev); rows["rec"].append(rec)
        return pd.DataFrame({
            "patient_id": np.array([f"P{i + 1:06d}" for i in np.array(rows["pid"], int)], dtype=object),
            "allergen": rows["allergen"], "allergen_type": rows["type"], "reaction": rows["reaction"],
            "severity": rows["sev"], "recorded_time": self.ts(np.array(rows["rec"], float)).values,
        })


# --------------------------------------------------------------------------------------------
# Dirty-data injection
# --------------------------------------------------------------------------------------------
def inject_dirty(tables: dict[str, pd.DataFrame], seed: int = 686,
                 rate: float = 0.004) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, int]]]:
    """Inject realistic rough-data problems into CLEAN contract tables.

    Returns (dirty_tables, injected) where ``injected[table][issue] = n``. Issue names match the
    counters used by ``ma685.quality.clean`` so tests can check the quality report catches each one.
    Rows touched by different issues are disjoint (except where noted) so counts are attributable.
    """
    rng = np.random.default_rng(seed)
    t = {k: v.copy() for k, v in tables.items()}
    inj: dict[str, dict[str, int]] = {}

    def note(table, issue, n):
        if n:
            inj.setdefault(table, {})[issue] = inj.get(table, {}).get(issue, 0) + int(n)

    def k_of(n_rows, mult=1.0, lo=3):
        return int(min(n_rows, max(lo, round(rate * mult * n_rows))))

    pools: dict[str, np.ndarray] = {}

    def take(table, k, mask=None):
        """Draw k distinct row positions not used by another issue."""
        df = t[table]
        if table not in pools:
            pools[table] = np.ones(len(df), bool)
        avail = pools[table].copy()
        if mask is not None:
            avail &= np.asarray(mask, bool)
        cand = np.where(avail)[0]
        k = min(k, len(cand))
        pick = np.sort(rng.choice(cand, size=k, replace=False)) if k else np.array([], int)
        pools[table][pick] = False
        return pick

    # ---- string columns as object so free text fits ----
    for name, df in t.items():
        for c in df.columns:
            if isinstance(df[c].dtype, pd.StringDtype) or df[c].dtype == object or str(df[c].dtype) == "str":
                df[c] = df[c].astype(object)

    labs, vit, enc, pts = t["labs"], t["vitals"], t["encounters"], t["patients"]
    col = labs.columns.get_loc

    # labs: glucose in mmol/L (value converted, unit relabelled)
    i = take("labs", k_of(len(labs), 2), (labs["lab_code"] == "glucose") & labs["value"].notna())
    labs.iloc[i, col("value")] = np.round(labs["value"].to_numpy()[i] / 18.016, 1)
    labs.iloc[i, col("ref_low")] = np.round(labs["ref_low"].to_numpy()[i] / 18.016, 1)
    labs.iloc[i, col("ref_high")] = np.round(labs["ref_high"].to_numpy()[i] / 18.016, 1)
    labs.iloc[i, col("unit")] = "mmol/L"
    n_conv = len(i)
    # labs: creatinine in umol/L
    i = take("labs", k_of(len(labs)), (labs["lab_code"] == "creatinine") & labs["value"].notna())
    for c in ("value", "ref_low", "ref_high"):
        labs.iloc[i, col(c)] = np.round(labs[c].to_numpy(dtype=float)[i] * 88.42, 0)
    labs.iloc[i, col("unit")] = "umol/L"
    note("labs", "unit_converted", n_conv + len(i))
    # labs: unknown unit
    i = take("labs", k_of(len(labs), 0.3), labs["lab_code"] == "sodium")
    labs.iloc[i, col("unit")] = "mg%"
    note("labs", "unknown_unit", len(i))
    # labs: physiologically implausible values
    i = take("labs", k_of(len(labs), 0.5), labs["lab_code"].isin(["potassium", "hgb", "sodium"]) & labs["value"].notna())
    bad = {"potassium": 45.0, "hgb": 0.0, "sodium": 1390.0}
    labs.iloc[i, col("value")] = [bad[c] for c in labs["lab_code"].to_numpy()[i]]
    note("labs", "implausible_value", len(i))
    # labs: missing result_time
    i = take("labs", k_of(len(labs)), labs["result_time"].notna())
    labs.iloc[i, col("result_time")] = pd.NaT
    note("labs", "missing_known_time", len(i) + int(tables["labs"]["result_time"].isna().sum()))
    # labs: date-only result_time (midnight)
    i = take("labs", k_of(len(labs), 0.5), labs["result_time"].notna() & labs["collect_time"].notna())
    labs.iloc[i, col("result_time")] = labs["result_time"].iloc[i].dt.normalize().to_numpy()
    # midnight result may now precede collect -> the 23:59:59 rule restores order; count as date_only
    note("labs", "date_only_time", len(i))
    # labs: result before collect
    i = take("labs", k_of(len(labs), 0.5), labs["result_time"].notna() & labs["collect_time"].notna())
    labs.iloc[i, col("result_time")] = (labs["collect_time"].iloc[i]
                                        - pd.to_timedelta(rng.uniform(10, 120, len(i)), unit="min")).to_numpy()
    note("labs", "result_before_collect", len(i))
    # labs: collect before order
    i = take("labs", k_of(len(labs), 0.3), labs["order_time"].notna() & labs["collect_time"].notna())
    labs.iloc[i, col("order_time")] = (labs["collect_time"].iloc[i]
                                       + pd.to_timedelta(rng.uniform(10, 60, len(i)), unit="min")).to_numpy()
    note("labs", "collect_before_order", len(i))
    # labs: orphan patient ids
    i = take("labs", k_of(len(labs), 0.2))
    labs.iloc[i, col("patient_id")] = [f"PX{900000 + j:06d}" for j in range(len(i))]
    note("labs", "orphan_patient", len(i))

    # vitals
    vcol = vit.columns.get_loc
    i = take("vitals", k_of(len(vit), 2), (vit["measure"] == "temp") & vit["value"].notna())
    vit.iloc[i, vcol("value")] = np.round(vit["value"].to_numpy()[i] * 9 / 5 + 32, 1)
    vit.iloc[i, vcol("unit")] = "degF"
    note("vitals", "unit_converted", len(i))
    i = take("vitals", k_of(len(vit), 0.5), vit["measure"].isin(["hr", "sbp", "spo2"]) & vit["value"].notna())
    bad = {"hr": 400.0, "sbp": 0.0, "spo2": 150.0}
    vit.iloc[i, vcol("value")] = [bad[m] for m in vit["measure"].to_numpy()[i]]
    note("vitals", "implausible_value", len(i))
    i = take("vitals", k_of(len(vit), 0.1))
    vit.iloc[i, vcol("patient_id")] = [f"PX{800000 + j:06d}" for j in range(len(i))]
    note("vitals", "orphan_patient", len(i))
    i = take("vitals", k_of(len(vit), 0.1))
    vit.iloc[i, vcol("encounter_id")] = [f"EX{j:07d}" for j in range(len(i))]
    note("vitals", "orphan_encounter", len(i))
    # near-duplicate vitals: same encounter/measure/source, 20-90 s later, value within +-1
    i = take("vitals", k_of(len(vit)), vit["value"].notna() & vit["charttime"].notna()
             & (vit["measure"] != "temp") & (vit["unit"] != "degF"))
    nd = vit.iloc[i].copy()
    nd["charttime"] = nd["charttime"] + pd.to_timedelta(rng.uniform(20, 90, len(i)), unit="s")
    step = np.where(nd["measure"].isin(["spo2", "pain"]), 0.0, rng.choice([-1.0, 0.0, 1.0], len(i)))
    nd["value"] = nd["value"].astype(float) + step
    note("vitals", "near_duplicate", len(i))

    # medications / allergies / complications / diagnoses: date-only recorded_time
    for name in ("medications", "allergies", "complications", "diagnoses"):
        df = t[name]
        i = take(name, k_of(len(df), 1.0 if name != "diagnoses" else 0.5), df["recorded_time"].notna())
        df.iloc[i, df.columns.get_loc("recorded_time")] = df["recorded_time"].iloc[i].dt.normalize().to_numpy()
        note(name, "date_only_time", len(i))
    meds = t["medications"]
    i = take("medications", k_of(len(meds), 0.2))
    meds.iloc[i, meds.columns.get_loc("patient_id")] = [f"PX{700000 + j:06d}" for j in range(len(i))]
    note("medications", "orphan_patient", len(i))

    # diagnoses: ICD codes with dots / lower case
    dx = t["diagnoses"]
    i = take("diagnoses", k_of(len(dx), 3), dx["icd_code"].str.len() > 3)
    codes = dx["icd_code"].to_numpy()[i]
    newc = [(c[:3] + "." + c[3:]) for c in codes]
    newc = [c.lower() if j % 2 == 0 else c for j, c in enumerate(newc)]
    dx.iloc[i, dx.columns.get_loc("icd_code")] = newc
    note("diagnoses", "icd_normalized", len(i))

    # exact duplicate rows (copies of untouched rows)
    dups = {}
    for name, mult in (("labs", 1.0), ("vitals", 1.0), ("medications", 1.0), ("diagnoses", 0.5)):
        df = t[name]
        i = take(name, k_of(len(df), mult))
        dups[name] = df.iloc[i].copy()
        note(name, "exact_duplicate", len(i))

    # encounters: end before start (discharged ED visits; children get quarantined too)
    ecol = enc.columns.get_loc
    i = take("encounters", k_of(len(enc), 0.25, lo=3),
             (enc["encounter_type"] == "ed") & (enc["ed_disposition"] == "discharged"))
    s0, e0 = enc["start_time"].iloc[i].to_numpy(), enc["end_time"].iloc[i].to_numpy()
    enc.iloc[i, ecol("start_time")] = e0
    enc.iloc[i, ecol("end_time")] = s0
    enc.iloc[i, ecol("triage_time")] = pd.NaT
    note("encounters", "end_before_start", len(i))
    # encounters: free-text category variants
    variants_cc = {"chest_pain": "Chest Pain", "dyspnea": "SOB", "abdominal_pain": "abd pain",
                   "fever": "FEVER ", "fall_injury": "Fall"}
    i = take("encounters", k_of(len(enc), 1.0), enc["chief_complaint"].isin(list(variants_cc)))
    enc.iloc[i, ecol("chief_complaint")] = [variants_cc[c] for c in enc["chief_complaint"].to_numpy()[i]]
    n_v = len(i)
    variants_disp = {"admitted": "Admit", "discharged": "Home", "left_without_being_seen": "LWBS"}
    i = take("encounters", k_of(len(enc), 0.5), enc["ed_disposition"].isin(list(variants_disp)))
    enc.iloc[i, ecol("ed_disposition")] = [variants_disp[c] for c in enc["ed_disposition"].to_numpy()[i]]
    note("encounters", "vocab_mapped", n_v + len(i))

    # patients: free-text variants and unmapped values
    pcol = pts.columns.get_loc
    vmap = {
        "sex": {"female": ["F", "Female", "FEMALE "], "male": ["M", "Male", "m"]},
        "language": {"spanish": ["spanish ", "Spanish", "ESP"], "english": ["English", "ENG", "en"]},
        "insurance": {"medicare": ["Medicare Advantage", "MEDICARE"], "private": ["Blue Cross", "Commercial"],
                      "medicaid": ["Medicaid Managed Care"], "self_pay": ["Self Pay", "uninsured"]},
        "race": {"white": ["Caucasian", "White"], "black": ["African American", "Black or African American"]},
        "ethnicity": {"hispanic": ["Hispanic or Latino"], "not_hispanic": ["Not Hispanic or Latino"]},
        "marital_status": {"widowed": ["Widow"], "married": ["Married", "M"]},
    }
    n_v = 0
    for c, mp in vmap.items():
        i = take("patients", k_of(len(pts), 3 if c in ("sex", "language", "insurance") else 1.5),
                 pts[c].isin(list(mp)))
        pts.iloc[i, pcol(c)] = [str(rng.choice(mp[v])) for v in pts[c].to_numpy()[i]]
        n_v += len(i)
    note("patients", "vocab_mapped", n_v)
    i = take("patients", 3, pts["race"].isin(["white", "black", "asian", "other"]))
    pts.iloc[i, pcol("race")] = ["Klingon", "N/A?", "zz"][: len(i)]
    note("patients", "vocab_unmapped", len(i))
    # possible duplicate patients: same birth_date + sex + demographics, different id, no encounters
    i = take("patients", k_of(len(pts), 0.6, lo=3), pts["birth_date"].notna()
             & pts["sex"].isin(["female", "male"]) & pts["race"].isin(["white", "black", "asian", "other"]))
    dp = pts.iloc[i].copy()
    nmax = int(pts["patient_id"].str[1:].astype(int).max()) if len(pts) else 0
    dp["patient_id"] = [f"P{nmax + 1 + j:06d}" for j in range(len(i))]
    dp["insurance"] = "unknown"
    dp["death_time"] = pd.NaT
    note("patients", "possible_duplicate_patient", len(i))

    t["labs"] = pd.concat([labs, dups["labs"]], ignore_index=True)
    t["vitals"] = pd.concat([vit, nd, dups["vitals"]], ignore_index=True)
    t["medications"] = pd.concat([meds, dups["medications"]], ignore_index=True)
    t["diagnoses"] = pd.concat([dx, dups["diagnoses"]], ignore_index=True)
    t["patients"] = pd.concat([pts, dp], ignore_index=True)
    # shuffle row order a little (real extracts are not sorted)
    for name in ("labs", "vitals"):
        t[name] = t[name].sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    return t, inj


# --------------------------------------------------------------------------------------------
# I/O and CLI
# --------------------------------------------------------------------------------------------
def write_tables(tables: dict[str, pd.DataFrame], out_dir: str | Path, params: dict | None = None,
                 injected: dict | None = None) -> Path:
    """Write one parquet per table plus manifest.json (params, row counts, injected issues)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    manifest = {"params": params or getattr(tables, "params", {}),
                "rows": {k: int(len(v)) for k, v in tables.items()},
                "injected": injected if injected is not None else getattr(tables, "injected", {}),
                "note": "Synthetic data. Research prototype, not for clinical use."}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n-patients", type=int, default=5000)
    p.add_argument("--seed", type=int, default=685)
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--dirty", action="store_true")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    a = p.parse_args(argv)
    t0 = time.perf_counter()
    tables = generate(a.n_patients, a.seed, a.start, a.end, dirty=a.dirty)
    gen_s = time.perf_counter() - t0
    if not a.dirty:
        validate_tables(tables)
    out = write_tables(tables, a.out)
    print(f"generated in {gen_s:.1f}s -> {out}")
    for k, v in tables.items():
        print(f"  {k:<14}{len(v):>9,}")
    if a.dirty:
        print("injected:", json.dumps(tables.injected))


if __name__ == "__main__":
    main()
