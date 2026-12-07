"""Diagnosis model for the synthetic generator (dx_check task, round 2). Synthetic data only.

Everything the generator needs to give each ED visit a latent FINAL diagnosis group and to make the
chart depend on it: group frequencies, patient-level risk modifiers, chief-complaint distributions,
lab and vital-sign effects, ED treatment and confirmatory tests, and ICD-10-CM codes with their
preferred text. Group ids, ICD prefixes and ``confusable_with`` come from
``config/diagnosis_targets.yaml`` (shared contract); the numbers below are generator design choices.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

_REPO = Path(__file__).resolve().parents[2]
TARGETS_PATH = _REPO / "config" / "diagnosis_targets.yaml"

OTHER = "other"
CC = ["chest_pain", "dyspnea", "abdominal_pain", "fever", "fall_injury", "altered_mental_status",
      "weakness", "syncope", "urinary_symptoms", "skin_infection", "gi_bleeding", "nausea_vomiting",
      "hyperglycemia", "other", "unknown"]  # = contract CHIEF_COMPLAINTS (checked by the generator)


def load_targets(path: Path = TARGETS_PATH) -> dict:
    raw = yaml.safe_load(open(path, encoding="utf-8"))
    pool = [g["id"] for g in raw["pool"]]
    return {
        "pool": pool,
        "n_targets": int(raw.get("n_targets", 10)),
        "other_class": raw.get("other_class", OTHER),
        "prefixes": {g["id"]: [str(p).upper() for p in g.get("icd10_prefixes", [])] for g in raw["pool"]},
        "confusable": {g["id"]: [c for c in g.get("confusable_with", []) if c in pool] for g in raw["pool"]},
    }


# ---------------------------------------------------------------------------------------------
# Frequencies (share of ED visits by FINAL group). The 10 common groups are clearly separated from
# the 5 rare ones (>= 2x), so the top-10 target selection is stable across seeds. Non-pool finals
# ("other": back pain, abdominal pain NOS, injuries, headache, ...) are ~27% of visits.
# ---------------------------------------------------------------------------------------------
TARGET_FREQ = {
    "pneumonia": 0.090, "uti": 0.080, "heart_failure": 0.075, "copd_asthma": 0.070, "sepsis": 0.065,
    "acs": 0.060, "aki": 0.055, "gi_bleed": 0.050, "liver_decompensation": 0.046, "pulmonary_embolism": 0.044,
    "dka": 0.019, "cellulitis": 0.019, "syncope": 0.019, "stroke_tia": 0.018, "pancreatitis": 0.018,
    OTHER: 0.300,
}

# Patient-level log-weight modifiers: {group: {term: coef}}; terms are comorbidity names, "adec"
# (age decade centred at 60), "female", "male", "anticoag" (anticoagulant on the home list).
GROUP_MODIFIERS = {
    "pneumonia": {"copd": 0.5, "adec": 0.3, "dementia": 0.5, "cancer": 0.3},
    "uti": {"female": 0.7, "adec": 0.3, "dementia": 0.6, "diabetes": 0.3},
    "heart_failure": {"chf": 2.6, "adec": 0.3, "ckd": 0.4, "mi": 0.3},
    "copd_asthma": {"copd": 2.4, "adec": -0.1},
    "sepsis": {"adec": 0.35, "dementia": 0.5, "cancer": 0.6, "diabetes": 0.3, "ckd": 0.3},
    "acs": {"mi": 1.2, "diabetes": 0.4, "htn": 0.3, "adec": 0.35, "male": 0.4, "pvd": 0.3},
    "aki": {"ckd": 1.3, "chf": 0.4, "diabetes": 0.3, "adec": 0.2},
    "gi_bleed": {"liver": 1.6, "adec": 0.3, "anticoag": 0.5},
    "liver_decompensation": {"liver": 3.8},
    "pulmonary_embolism": {"cancer": 1.0, "adec": 0.2},
    "dka": {"diabetes": 3.0, "adec": -0.3},
    "stroke_tia": {"stroke": 1.0, "adec": 0.45, "htn": 0.3},
    "cellulitis": {"diabetes": 0.6, "pvd": 0.6},
    "pancreatitis": {"liver": 0.8},
    "syncope": {"adec": 0.45},
    OTHER: {"adec": -0.1},
}
HISTORY_BOOST = 0.9  # log-weight added for a group that was a prior final diagnosis of the patient

# Severity shift (drives acuity, non-specific lab/vital deviation, admission) and admission logit shift.
SEVERITY_SHIFT = {
    "sepsis": 0.8, "dka": 0.6, "stroke_tia": 0.5, "pulmonary_embolism": 0.4, "gi_bleed": 0.4, "acs": 0.4,
    "liver_decompensation": 0.3, "heart_failure": 0.3, "pneumonia": 0.3, "pancreatitis": 0.3, "aki": 0.2,
    "copd_asthma": 0.2, "uti": 0.0, "cellulitis": -0.2, "syncope": -0.1, OTHER: -0.35,
}
ADMIT_SHIFT = {
    "sepsis": 1.3, "dka": 1.1, "stroke_tia": 0.9, "pulmonary_embolism": 0.7, "gi_bleed": 0.7, "acs": 0.7,
    "liver_decompensation": 0.8, "heart_failure": 0.7, "pneumonia": 0.4, "pancreatitis": 0.6, "aki": 0.4,
    "copd_asthma": -0.1, "uti": -0.6, "cellulitis": -0.5, "syncope": -0.4, OTHER: -0.9,
}

# Chief-complaint distribution per final group, over CC (order above). Overlapping on purpose.
CC_DIST = {
    #                     cp   dysp abd  fev  fall ams  weak sync urin skin gibl n/v  hypg oth  unk
    "pneumonia":         [.05, .45, .01, .27, .01, .06, .08, .00, .00, .00, .00, .01, .00, .05, .01],
    "heart_failure":     [.08, .62, .01, .01, .01, .02, .12, .01, .00, .00, .00, .00, .00, .11, .01],
    "copd_asthma":       [.05, .80, .00, .02, .00, .01, .03, .00, .00, .00, .00, .00, .00, .08, .01],
    "pulmonary_embolism": [.32, .48, .01, .01, .01, .01, .05, .04, .00, .00, .00, .00, .00, .06, .01],
    "acs":               [.70, .12, .02, .00, .01, .01, .05, .02, .00, .00, .00, .02, .00, .04, .01],
    "sepsis":            [.02, .10, .05, .30, .03, .20, .15, .01, .04, .02, .00, .02, .00, .05, .01],
    "uti":               [.00, .01, .18, .20, .02, .08, .08, .00, .35, .00, .00, .03, .00, .04, .01],
    "aki":               [.01, .04, .06, .02, .03, .10, .38, .02, .04, .00, .00, .12, .02, .15, .01],
    "gi_bleed":          [.01, .02, .18, .00, .02, .02, .16, .04, .00, .00, .45, .04, .00, .05, .01],
    "dka":               [.01, .04, .18, .02, .00, .12, .12, .00, .02, .00, .00, .17, .25, .06, .01],
    "liver_decompensation": [.01, .05, .32, .02, .01, .22, .07, .00, .00, .00, .08, .06, .00, .15, .01],
    "stroke_tia":        [.01, .01, .00, .00, .08, .28, .38, .04, .00, .00, .00, .02, .00, .17, .01],
    "cellulitis":        [.00, .00, .01, .20, .03, .00, .02, .00, .00, .62, .00, .00, .00, .11, .01],
    "pancreatitis":      [.03, .00, .70, .01, .00, .00, .01, .00, .00, .00, .00, .20, .00, .04, .01],
    "syncope":           [.04, .02, .00, .00, .18, .03, .10, .50, .00, .00, .00, .01, .00, .11, .01],
    OTHER:               [.12, .04, .17, .04, .20, .03, .05, .02, .02, .02, .01, .05, .01, .20, .02],
}
LAB_ORDER = ["wbc", "hgb", "plt", "sodium", "potassium", "bicarbonate", "bun", "creatinine", "glucose",
             "lactate", "troponin", "albumin", "bnp", "d_dimer", "lipase", "bilirubin", "inr"]
# Lab effects on the latent scale (log scale for log-normal labs, raw units for hgb/sodium/potassium/
# bicarbonate/albumin). The chart shows these diluted by atypical presentation; confirmatory tests
# ordered AFTER the check cutoff show them at full strength (leakage canaries).
LAB_EFFECTS = {
    "pneumonia": {"wbc": .35, "lactate": .25, "d_dimer": .5, "bnp": .25, "sodium": -1.5, "bun": .1},
    "heart_failure": {"bnp": 1.9, "troponin": .7, "sodium": -2.5, "bun": .25, "creatinine": .15, "d_dimer": .3},
    "copd_asthma": {"bicarbonate": 2.5, "wbc": .12, "d_dimer": .15, "glucose": .08},
    "pulmonary_embolism": {"d_dimer": 1.9, "troponin": .7, "bnp": .7, "lactate": .2},
    "acs": {"troponin": 2.6, "bnp": .5, "glucose": .1},
    "sepsis": {"wbc": .55, "lactate": .9, "creatinine": .35, "bun": .35, "plt": -.3, "bicarbonate": -4.0,
               "bilirubin": .35, "d_dimer": .9},
    "uti": {"wbc": .35, "creatinine": .1},
    "aki": {"creatinine": 1.1, "bun": .9, "potassium": .7, "bicarbonate": -3.5},
    "gi_bleed": {"hgb": -3.2, "bun": .75, "inr": .1},
    "dka": {"glucose": 1.4, "bicarbonate": -11.0, "potassium": .6, "lactate": .3, "creatinine": .3, "wbc": .3,
            "sodium": -2.0},
    "liver_decompensation": {"bilirubin": 1.4, "inr": .4, "albumin": -.9, "sodium": -4.0, "plt": -.4, "hgb": -1.2,
                             "creatinine": .2},
    "stroke_tia": {"glucose": .1},
    "cellulitis": {"wbc": .3},
    "pancreatitis": {"lipase": 2.6, "wbc": .3, "bilirubin": .3, "glucose": .15},
    "syncope": {"troponin": .2, "hgb": -.4},
    OTHER: {},
}
VITAL_EFF_ORDER = ["hr", "sbp", "rr", "spo2", "temp", "pain"]
VITAL_EFFECTS = {
    "pneumonia": {"hr": 10, "rr": 4, "spo2": -3, "temp": 1.0},
    "heart_failure": {"hr": 6, "sbp": 14, "rr": 4, "spo2": -3, "temp": -0.1},
    "copd_asthma": {"hr": 9, "rr": 6, "spo2": -5},
    "pulmonary_embolism": {"hr": 18, "rr": 5, "spo2": -4, "temp": 0.2},
    "acs": {"hr": 4, "sbp": 6, "pain": 2},
    "sepsis": {"hr": 22, "sbp": -20, "rr": 5, "spo2": -2, "temp": 1.3},
    "uti": {"hr": 6, "temp": 0.8, "pain": 1},
    "aki": {"hr": 4, "sbp": -8},
    "gi_bleed": {"hr": 14, "sbp": -14},
    "dka": {"hr": 16, "sbp": -6, "rr": 8},
    "liver_decompensation": {"hr": 5, "sbp": -10, "temp": 0.2},
    "stroke_tia": {"sbp": 26},
    "cellulitis": {"hr": 5, "temp": 0.7, "pain": 2},
    "pancreatitis": {"hr": 12, "temp": 0.4, "pain": 3},
    "syncope": {"hr": -4, "sbp": -8},
    OTHER: {},
}
WEIGHT_EFFECT = {"heart_failure": 4.0, "liver_decompensation": 3.0, "dka": -2.0}

# Confirmatory labs ordered after the initial diagnosis (to confirm the working/final diagnosis).
CONFIRM_LABS = {
    "pneumonia": ["wbc", "lactate"], "heart_failure": ["bnp", "troponin"], "copd_asthma": ["bicarbonate"],
    "pulmonary_embolism": ["d_dimer", "troponin"], "acs": ["troponin"], "sepsis": ["lactate", "wbc", "creatinine"],
    "uti": ["wbc"], "aki": ["creatinine", "bun", "potassium"], "gi_bleed": ["hgb", "inr", "bun"],
    "dka": ["glucose", "bicarbonate", "potassium"], "liver_decompensation": ["bilirubin", "inr", "albumin"],
    "stroke_tia": ["glucose"], "cellulitis": ["wbc"], "pancreatitis": ["lipase", "bilirubin"],
    "syncope": ["troponin", "hgb"], OTHER: [],
}
CONFIRM_GAIN = 1.5  # confirmatory (post-cutoff) results show the full group effect x this

# ED treatment ordered after the initial diagnosis (leakage canaries in the medications table).
SIGNATURE_MEDS = {
    "pneumonia": ["ceftriaxone", "azithromycin"], "heart_failure": ["furosemide", "nitroglycerin"],
    "copd_asthma": ["albuterol", "ipratropium", "methylprednisolone"],
    "pulmonary_embolism": ["heparin", "apixaban"], "acs": ["aspirin", "heparin", "nitroglycerin", "clopidogrel"],
    "sepsis": ["vancomycin", "piperacillin-tazobactam", "lactated ringer"], "uti": ["ceftriaxone", "nitrofurantoin"],
    "aki": ["sodium chloride"], "gi_bleed": ["pantoprazole", "octreotide"],
    "dka": ["insulin regular", "potassium chloride", "sodium chloride"],
    "liver_decompensation": ["lactulose", "rifaximin", "ceftriaxone"], "stroke_tia": ["aspirin", "alteplase"],
    "cellulitis": ["cefazolin", "vancomycin"], "pancreatitis": ["lactated ringer", "hydromorphone"],
    "syncope": ["sodium chloride"], OTHER: ["acetaminophen", "ketorolac", "ondansetron"],
}

# ---------------------------------------------------------------------------------------------
# ICD-10-CM codes (no dot) and preferred text. Real codes; texts abbreviated where long.
# ---------------------------------------------------------------------------------------------
GROUP_CODES = {
    "pneumonia": ["J189", "J181", "J159", "J129", "J13"],
    "heart_failure": ["I5023", "I5033", "I509", "I5021", "I110"],
    "copd_asthma": ["J441", "J440", "J45901", "J4541"],
    "pulmonary_embolism": ["I2699", "I2609", "I2694"],
    "acs": ["I214", "I200", "I2109", "I2119", "I249"],
    "sepsis": ["A419", "A4151", "R6520", "R6521"],
    "uti": ["N390", "N10", "N3000"],
    "aki": ["N179", "N170"],
    "gi_bleed": ["K922", "K921", "K920", "K254", "K264"],
    "dka": ["E1110", "E1010", "E1100"],
    "liver_decompensation": ["K7290", "K7291", "K7041", "K7031", "K7011", "K767", "K766", "I8511"],
    "stroke_tia": ["I639", "G459", "I6350"],
    "cellulitis": ["L03115", "L03116", "L03317", "L03119"],
    "pancreatitis": ["K8590", "K8510", "K8520"],
    "syncope": ["R55"],
}
# Non-pool ("other") final diagnoses by chief complaint.
OTHER_CODES_BY_CC = {
    "chest_pain": ["R0789", "R079", "R0781", "I4891", "F410", "K219"],
    "dyspnea": ["R0602", "J069", "J209", "F419"],
    "abdominal_pain": ["R1010", "R1030", "K5900", "K529", "N200", "K8020", "K3580", "R112"],
    "fever": ["R509", "J069", "B349", "J111", "U071"],
    "fall_injury": ["S0990XA", "S6990XA", "S8000XA", "S72001A", "S32010A"],
    "altered_mental_status": ["R4182", "F05", "E871", "F10129", "R569"],
    "weakness": ["R531", "E860", "D649", "E876", "R5383"],
    "other": ["M5450", "R519", "T7840XA", "R42", "M79604", "R21", "L02416"],
    "syncope": ["R42", "I951", "R001"],
    "urinary_symptoms": ["N200", "R300", "R339"],
    "skin_infection": ["L02416", "L02211", "R21"],
    "gi_bleeding": ["K648", "K625", "K5730"],
    "nausea_vomiting": ["R112", "K529", "A084"],
    "hyperglycemia": ["R739", "E1165"],
    "unknown": ["R69", "R6889"],
}
# Symptom codes used as an INITIAL (working) diagnosis that maps to "other".
SYMPTOM_CODES_BY_CC = {
    "chest_pain": ["R079", "R0789"], "dyspnea": ["R0602"], "abdominal_pain": ["R109", "R1010"],
    "fever": ["R509"], "fall_injury": ["R296", "S0990XA"], "altered_mental_status": ["R4182"],
    "weakness": ["R531"], "syncope": ["R42"], "urinary_symptoms": ["R300"], "skin_infection": ["R21"],
    "gi_bleeding": ["K625"], "nausea_vomiting": ["R112"], "hyperglycemia": ["R739"],
    "other": ["R6889", "R42"], "unknown": ["R69"],
}

CODE_TEXT = {
    # pool groups
    "J189": "Pneumonia, unspecified organism", "J181": "Lobar pneumonia, unspecified organism",
    "J159": "Unspecified bacterial pneumonia", "J129": "Viral pneumonia, unspecified",
    "J13": "Pneumonia due to Streptococcus pneumoniae",
    "I5023": "Acute on chronic systolic (congestive) heart failure",
    "I5033": "Acute on chronic diastolic (congestive) heart failure", "I509": "Heart failure, unspecified",
    "I5021": "Acute systolic (congestive) heart failure", "I110": "Hypertensive heart disease with heart failure",
    "J441": "Chronic obstructive pulmonary disease with (acute) exacerbation",
    "J440": "Chronic obstructive pulmonary disease with acute lower respiratory infection",
    "J45901": "Unspecified asthma with (acute) exacerbation",
    "J4541": "Moderate persistent asthma with (acute) exacerbation",
    "I2699": "Other pulmonary embolism without acute cor pulmonale",
    "I2609": "Other pulmonary embolism with acute cor pulmonale",
    "I2694": "Multiple subsegmental pulmonary emboli without acute cor pulmonale",
    "I214": "Non-ST elevation (NSTEMI) myocardial infarction", "I200": "Unstable angina",
    "I2109": "ST elevation (STEMI) myocardial infarction of anterior wall",
    "I2119": "ST elevation (STEMI) myocardial infarction of inferior wall",
    "I249": "Acute ischemic heart disease, unspecified",
    "A419": "Sepsis, unspecified organism", "A4151": "Sepsis due to Escherichia coli [E. coli]",
    "R6520": "Severe sepsis without septic shock", "R6521": "Severe sepsis with septic shock",
    "N390": "Urinary tract infection, site not specified", "N10": "Acute pyelonephritis",
    "N3000": "Acute cystitis without hematuria",
    "N179": "Acute kidney failure, unspecified", "N170": "Acute kidney failure with tubular necrosis",
    "K922": "Gastrointestinal hemorrhage, unspecified", "K921": "Melena", "K920": "Hematemesis",
    "K254": "Chronic or unspecified gastric ulcer with hemorrhage",
    "K264": "Chronic or unspecified duodenal ulcer with hemorrhage",
    "E1110": "Type 2 diabetes mellitus with ketoacidosis without coma",
    "E1010": "Type 1 diabetes mellitus with ketoacidosis without coma",
    "E1100": "Type 2 diabetes mellitus with hyperosmolarity without coma",
    "K7290": "Hepatic failure, unspecified without coma", "K7291": "Hepatic failure, unspecified with coma",
    "K7031": "Alcoholic cirrhosis of liver with ascites", "K7460": "Unspecified cirrhosis of liver",
    "K7469": "Other cirrhosis of liver", "K767": "Hepatorenal syndrome", "K766": "Portal hypertension",
    "I639": "Cerebral infarction, unspecified", "G459": "Transient cerebral ischemic attack, unspecified",
    "I6350": "Cerebral infarction due to unspecified occlusion or stenosis of unspecified cerebral artery",
    "L03115": "Cellulitis of right lower limb", "L03116": "Cellulitis of left lower limb",
    "L03317": "Cellulitis of buttock", "L03119": "Cellulitis of unspecified part of limb",
    "K8590": "Acute pancreatitis without necrosis or infection, unspecified",
    "K8510": "Biliary acute pancreatitis without necrosis or infection",
    "K8520": "Alcohol induced acute pancreatitis without necrosis or infection",
    "R55": "Syncope and collapse",
    # other finals and symptoms
    "R0789": "Other chest pain", "R079": "Chest pain, unspecified", "R0781": "Pleurodynia",
    "I4891": "Unspecified atrial fibrillation", "F410": "Panic disorder", "K219": "Gastro-esophageal reflux disease without esophagitis",
    "R0602": "Shortness of breath", "J069": "Acute upper respiratory infection, unspecified",
    "J209": "Acute bronchitis, unspecified", "F419": "Anxiety disorder, unspecified",
    "R1010": "Upper abdominal pain, unspecified", "R1030": "Lower abdominal pain, unspecified",
    "R109": "Unspecified abdominal pain", "K5900": "Constipation, unspecified",
    "K529": "Noninfective gastroenteritis and colitis, unspecified", "N200": "Calculus of kidney",
    "K8020": "Calculus of gallbladder without cholecystitis without obstruction",
    "K3580": "Unspecified acute appendicitis", "R112": "Nausea with vomiting, unspecified",
    "R509": "Fever, unspecified", "B349": "Viral infection, unspecified",
    "J111": "Influenza due to unidentified influenza virus with other respiratory manifestations",
    "U071": "COVID-19", "S0990XA": "Unspecified injury of head, initial encounter",
    "S6990XA": "Unspecified injury of unspecified wrist, hand and finger(s), initial encounter",
    "S8000XA": "Contusion of unspecified knee, initial encounter",
    "S72001A": "Fracture of unspecified part of neck of right femur, initial encounter",
    "S32010A": "Wedge compression fracture of first lumbar vertebra, initial encounter",
    "R296": "Repeated falls", "R4182": "Altered mental status, unspecified",
    "F05": "Delirium due to known physiological condition", "E871": "Hypo-osmolality and hyponatremia",
    "F10129": "Alcohol abuse with intoxication, unspecified", "R569": "Unspecified convulsions",
    "R531": "Weakness", "E860": "Dehydration", "D649": "Anemia, unspecified", "E876": "Hypokalemia",
    "R5383": "Other fatigue", "M5450": "Low back pain, unspecified", "R519": "Headache, unspecified",
    "T7840XA": "Allergy, unspecified, initial encounter", "R42": "Dizziness and giddiness",
    "M79604": "Pain in right leg", "R21": "Rash and other nonspecific skin eruption",
    "L02416": "Cutaneous abscess of left lower limb", "R69": "Illness, unspecified",
    "R6889": "Other general symptoms and signs",
    "I951": "Orthostatic hypotension", "R001": "Bradycardia, unspecified", "R300": "Dysuria",
    "R339": "Retention of urine, unspecified", "L02211": "Cutaneous abscess of abdominal wall",
    "K648": "Other hemorrhoids", "K625": "Hemorrhage of anus and rectum",
    "K5730": "Diverticulosis of large intestine without perforation or abscess without bleeding",
    "A084": "Viral intestinal infection, unspecified", "R739": "Hyperglycemia, unspecified",
    "K7041": "Alcoholic hepatic failure with coma", "K7011": "Alcoholic hepatitis with ascites",
    "I8511": "Secondary esophageal varices with bleeding",
    # chronic comorbidities (problem list and secondary codes)
    "I5022": "Chronic systolic (congestive) heart failure", "I5032": "Chronic diastolic (congestive) heart failure",
    "I5042": "Chronic combined systolic and diastolic (congestive) heart failure",
    "E119": "Type 2 diabetes mellitus without complications", "E1165": "Type 2 diabetes mellitus with hyperglycemia",
    "E1122": "Type 2 diabetes mellitus with diabetic chronic kidney disease",
    "E1140": "Type 2 diabetes mellitus with diabetic neuropathy, unspecified",
    "E1151": "Type 2 diabetes mellitus with diabetic peripheral angiopathy without gangrene",
    "N1830": "Chronic kidney disease, stage 3 unspecified", "N184": "Chronic kidney disease, stage 4 (severe)",
    "N185": "Chronic kidney disease, stage 5", "N189": "Chronic kidney disease, unspecified",
    "I129": "Hypertensive chronic kidney disease with stage 1-4 or unspecified chronic kidney disease",
    "J449": "Chronic obstructive pulmonary disease, unspecified", "J439": "Emphysema, unspecified",
    "C349": "Malignant neoplasm of unspecified part of bronchus or lung", "C509": "Malignant neoplasm of breast, unspecified",
    "C61": "Malignant neoplasm of prostate", "C189": "Malignant neoplasm of colon, unspecified",
    "C259": "Malignant neoplasm of pancreas, unspecified", "C787": "Secondary malignant neoplasm of liver",
    "C9000": "Multiple myeloma not having achieved remission",
    "I252": "Old myocardial infarction",
    "I2510": "Atherosclerotic heart disease of native coronary artery without angina pectoris",
    "Z955": "Presence of coronary angioplasty implant and graft",
    "Z8673": "Personal history of TIA and cerebral infarction without residual deficits",
    "I69351": "Hemiplegia following cerebral infarction affecting right dominant side",
    "I6930": "Unspecified sequelae of cerebral infarction",
    "F0390": "Unspecified dementia without behavioral disturbance", "F0391": "Unspecified dementia with behavioral disturbance",
    "G309": "Alzheimer's disease, unspecified", "G301": "Alzheimer's disease with late onset",
    "K7030": "Alcoholic cirrhosis of liver without ascites", "K760": "Fatty (change of) liver, not elsewhere classified",
    "K743": "Primary biliary cirrhosis", "B182": "Chronic viral hepatitis C",
    "I739": "Peripheral vascular disease, unspecified",
    "I70209": "Unspecified atherosclerosis of native arteries of extremities, unspecified extremity",
    "I10": "Essential (primary) hypertension",
    "E785": "Hyperlipidemia, unspecified", "Z87891": "Personal history of nicotine dependence",
    "E039": "Hypothyroidism, unspecified", "G4733": "Obstructive sleep apnea (adult) (pediatric)",
    "F329": "Major depressive disorder, single episode, unspecified", "E669": "Obesity, unspecified",
    "Z7901": "Long term (current) use of anticoagulants",
    "Z5111": "Encounter for antineoplastic chemotherapy", "M1611": "Unilateral primary osteoarthritis, right hip",
    "M1711": "Unilateral primary osteoarthritis, right knee", "M48061": "Spinal stenosis, lumbar region without neurogenic claudication",
    "N400": "Benign prostatic hyperplasia without lower urinary tract symptoms",
    "I350": "Nonrheumatic aortic (valve) stenosis",
    "Y848": "Other medical procedures as the cause of abnormal reaction of the patient",
    "Z0000": "Encounter for general adult medical examination without abnormal findings",
}

COMORB_CODES = {
    "chf": ["I509", "I5022", "I5032", "I5042", "I110"],
    "diabetes": ["E119", "E1165", "E1122", "E1140", "E1151"],
    "ckd": ["N1830", "N184", "N185", "N189", "I129"],
    "copd": ["J449", "J439"],
    "cancer": ["C349", "C509", "C61", "C189", "C259", "C787", "C9000"],
    "mi": ["I252", "I2510", "Z955"],
    "stroke": ["Z8673", "I69351", "I6930"],
    "dementia": ["F0390", "F0391", "G309", "G301"],
    "liver": ["K7030", "K7460", "K7469", "K743", "B182"],
    "pvd": ["I739", "I70209"],
    "htn": ["I10"],
}
NOISE_CODES = ["E785", "F419", "Z87891", "K219", "E039", "M5450", "G4733", "F329", "E669", "Z7901"]
ELECTIVE_CODES = ["Z5111", "M1611", "M1711", "I2510", "K8020", "C189", "M48061", "N400", "I350"]
COMPLICATION_CODES = ["N179", "A419", "F05", "Y848"]

# Descriptive groups for non-pool codes (dx_group of history/secondary rows).
_NONPOOL_GROUP = {}
for _c in COMORB_CODES["chf"]:
    _NONPOOL_GROUP[_c] = "chronic_heart_failure"
for _name, _grp in (("diabetes", "diabetes"), ("ckd", "chronic_kidney_disease"), ("copd", "chronic_lung_disease"),
                    ("cancer", "cancer"), ("mi", "coronary_artery_disease"), ("stroke", "cerebrovascular_history"),
                    ("dementia", "dementia"), ("liver", "chronic_liver_disease"), ("pvd", "peripheral_vascular_disease"),
                    ("htn", "hypertension")):
    for _c in COMORB_CODES[_name]:
        _NONPOOL_GROUP.setdefault(_c, _grp)


def icd_to_group(code: str, prefixes: dict[str, list[str]]) -> str:
    """Pool group by longest matching ICD-10 prefix, else a descriptive non-pool group."""
    code = str(code).upper().replace(".", "")
    best, blen = None, 0
    for g, pf in prefixes.items():
        for p in pf:
            if code.startswith(p) and len(p) > blen:
                best, blen = g, len(p)
    if best is not None:
        return best
    if code in _NONPOOL_GROUP:
        return _NONPOOL_GROUP[code]
    if code[:1] in ("S", "T", "W", "Y"):
        return "injury_or_external"
    if code[:1] == "R":
        return "symptom_sign"
    return "other_condition"


def build_tables(targets: dict, signal: float = 1.0):
    """Arrays indexed by group position (pool order, then other)."""
    groups = list(targets["pool"]) + [OTHER]
    G = len(groups)
    gi = {g: k for k, g in enumerate(groups)}
    freq = np.array([TARGET_FREQ.get(g, 0.01) for g in groups], float)
    freq /= freq.sum()
    lab_eff = np.zeros((G, len(LAB_ORDER)))
    vit_eff = np.zeros((G, len(VITAL_EFF_ORDER)))
    for g, k in gi.items():
        for lab, v in LAB_EFFECTS.get(g, {}).items():
            lab_eff[k, LAB_ORDER.index(lab)] = v
        for m, v in VITAL_EFFECTS.get(g, {}).items():
            vit_eff[k, VITAL_EFF_ORDER.index(m)] = v
    cc = np.array([CC_DIST.get(g, CC_DIST[OTHER]) for g in groups], float)
    cc /= cc.sum(1, keepdims=True)
    return dict(
        groups=groups, gi=gi, G=G, other=gi[OTHER], freq=freq,
        sev=np.array([SEVERITY_SHIFT.get(g, 0.0) for g in groups]),
        adm=np.array([ADMIT_SHIFT.get(g, 0.0) for g in groups]),
        lab_eff=lab_eff * signal, lab_eff_full=lab_eff, vit_eff=vit_eff * signal, cc=cc,
        weight_eff=np.array([WEIGHT_EFFECT.get(g, 0.0) for g in groups]) * signal,
        confusable=[[gi[c] for c in targets["confusable"].get(g, [])] for g in groups],
        codes=[GROUP_CODES.get(g, []) for g in groups],
    )


def patient_logweights(T: dict, C: dict, adec: np.ndarray, female: np.ndarray, anticoag: np.ndarray,
                       ed_weight: np.ndarray, iters: int = 40) -> np.ndarray:
    """(n_patients x G) log-weights; intercepts calibrated (IPF) so that the ED-visit-weighted
    marginal matches TARGET_FREQ."""
    n = len(adec)
    terms = dict(C)
    terms.update(adec=adec, female=female.astype(float), male=(~female).astype(float), anticoag=anticoag.astype(float))
    mod = np.zeros((n, T["G"]))
    for g, k in T["gi"].items():
        for term, coef in GROUP_MODIFIERS.get(g, {}).items():
            mod[:, k] += coef * np.asarray(terms[term], float)
    base = np.log(T["freq"])
    w = ed_weight / ed_weight.sum()
    for _ in range(iters):
        lw = base + mod
        p = np.exp(lw - lw.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        m = w @ p
        base = base + np.log(T["freq"] / np.maximum(m, 1e-12))
    return base + mod
