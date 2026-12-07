"""Messy raw two-site extract + hidden truth key (synthetic data only). Format: docs/raw_sources.md.

``write_messy_extract(tables, out_dir, seed, mess_rate)`` takes CLEAN contract tables (from
``generate.generate``) and writes the SAME patients and events as raw CSV extracts of two source
systems with different conventions, plus ``truth/`` for scoring a normalizer:

    <out>/site_a/*.csv  <out>/site_b/*.csv
    <out>/truth/columns.yaml   site -> file -> raw column -> contract field (+ layout, date formats)
    <out>/truth/values.parquet site, file, line, field, true_value (contract values, as strings)
    <out>/truth/duplicates.csv the same person under two raw ids (across sites)
    <out>/truth/README.md

The normalizer must NEVER read truth/. ``mess_rate`` (0-1, default 0.25) is the base probability that
a free-text/categorical value deviates from the site's canonical spelling; the rarer problems
(unmappable text, impossible values, duplicate lines, duplicate patients) scale with it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SITES = ("site_a", "site_b")
FILES = ("patients", "encounters", "diagnoses", "labs", "vitals", "medications", "allergies", "complications")
LOCAL_TZ = "America/New_York"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
# The one date column that is deliberately all-ambiguous in its numeric values (see README).
AMBIGUOUS_COLUMN = ("site_b", "complications", "noted_on")

# --------------------------------------------------------------------------------------------
# Raw column names: (site, file) -> [(raw column, contract field or special target)]
# Special targets: "split:sbp/dbp", "measure:<m>" (wide vitals), "combined:ref_low/ref_high", None
# --------------------------------------------------------------------------------------------
COLUMNS = {
    ("site_a", "patients"): [("MRN", "patient_id"), ("DOB", "birth_date"), ("Sex", "sex"), ("Race", "race"),
                             ("Ethnicity", "ethnicity"), ("PrefLanguage", "language"), ("Payer", "insurance"),
                             ("MaritalStatus", "marital_status"), ("DeathDT", "death_time")],
    ("site_b", "patients"): [("pt_id", "patient_id"), ("birthdate", "birth_date"), ("pt_age", None),
                             ("gender", "sex"), ("race_desc", "race"), ("ethnic_grp", "ethnicity"),
                             ("lang", "language"), ("insurance_plan", "insurance"), ("marital", "marital_status"),
                             ("date_of_death", "death_time")],
    ("site_a", "encounters"): [("EncounterID", "encounter_id"), ("MRN", "patient_id"), ("EncType", "encounter_type"),
                               ("ArrivalDT", "start_time"), ("DepartDT", "end_time"), ("TriageDT", "triage_time"),
                               ("ESI", "acuity"), ("ChiefComplaint", "chief_complaint"),
                               ("EDDisposition", "ed_disposition"), ("AdmitType", "admission_type"),
                               ("DischargeDisp", "discharge_disposition"), ("LinkedED", "linked_ed_encounter_id")],
    ("site_b", "encounters"): [("enc_id", "encounter_id"), ("pt_id", "patient_id"), ("visit_type", "encounter_type"),
                               ("start_time", "start_time"), ("end_time", "end_time"), ("triage_time", "triage_time"),
                               ("acuity", "acuity"), ("complaint", "chief_complaint"), ("ed_dispo", "ed_disposition"),
                               ("adm_type", "admission_type"), ("dc_disposition", "discharge_disposition"),
                               ("from_ed_visit", "linked_ed_encounter_id")],
    ("site_a", "diagnoses"): [("MRN", "patient_id"), ("EncounterID", "encounter_id"), ("DxType", "dx_role"),
                              ("Dx", "dx_text"), ("DxCode", "icd_code"), ("Seq", "seq_num"), ("DxDT", "recorded_time")],
    ("site_b", "diagnoses"): [("pt_id", "patient_id"), ("enc_id", "encounter_id"), ("diagnosis_type", "dx_role"),
                              ("DxText", "dx_text"), ("icd", "icd_code"), ("icd_ver", "icd_version"), ("seq", "seq_num"),
                              ("entered_at", "recorded_time")],
    ("site_a", "labs"): [("MRN", "patient_id"), ("EncounterID", "encounter_id"), ("LabName", "lab_code"),
                         ("LOINC", "loinc"), ("Lab Result", "value"), ("Units", "unit"),
                         ("RefRange", "combined:ref_low/ref_high"), ("Flag", "abnormal_flag"), ("LabType", "lab_context"),
                         ("OrderDT", "order_time"), ("CollectDT", "collect_time"), ("ResultDT", "result_time")],
    ("site_b", "labs"): [("pt_id", "patient_id"), ("enc_id", "encounter_id"), ("test", "lab_code"),
                         ("loinc_code", "loinc"), ("value", "value"), ("unit", "unit"), ("ref_low", "ref_low"),
                         ("ref_high", "ref_high"), ("abn", "abnormal_flag"), ("context", "lab_context"),
                         ("ordered", "order_time"), ("collected", "collect_time"), ("result_time", "result_time")],
    ("site_a", "vitals"): [("MRN", "patient_id"), ("EncounterID", "encounter_id"), ("TakenDT", "charttime"),
                           ("VitalType", "source"), ("HeartRate", "measure:hr"), ("BP", "split:sbp/dbp"),
                           ("RespRate", "measure:rr"), ("SpO2", "measure:spo2"), ("Temp", "measure:temp"),
                           ("PainScore", "measure:pain"), ("Weight", "measure:weight")],
    ("site_b", "vitals"): [("pt_id", "patient_id"), ("enc_id", "encounter_id"), ("measure", "measure"),
                           ("value", "value"), ("unit", "unit"), ("time", "charttime"), ("type", "source")],
    ("site_a", "medications"): [("MRN", "patient_id"), ("EncounterID", "encounter_id"), ("Medication", "drug_name"),
                                ("MedSource", "source"), ("StartDT", "start_time"), ("StopDT", "end_time"),
                                ("EnteredDT", "recorded_time")],
    ("site_b", "medications"): [("pt_id", "patient_id"), ("enc_id", "encounter_id"), ("drug", "drug_name"),
                                ("record_type", "source"), ("start_date", "start_time"), ("end_date", "end_time"),
                                ("recorded", "recorded_time")],
    ("site_a", "allergies"): [("MRN", "patient_id"), ("Allergen", "allergen"), ("AllergyType", "allergen_type"),
                              ("Reaction", "reaction"), ("Severity", "severity"), ("NotedDT", "recorded_time")],
    ("site_b", "allergies"): [("pt_id", "patient_id"), ("substance", "allergen"), ("category", "allergen_type"),
                              ("reaction_text", "reaction"), ("sev", "severity"), ("noted", "recorded_time")],
    ("site_a", "complications"): [("MRN", "patient_id"), ("EncounterID", "encounter_id"),
                                  ("Complication", "complication"), ("NotedDT", "recorded_time")],
    ("site_b", "complications"): [("pt_id", "patient_id"), ("enc_id", "encounter_id"), ("event", "complication"),
                                  ("noted_on", "recorded_time")],
}
DATE_ONLY = {("site_a", "patients", "DOB"), ("site_b", "patients", "birthdate")}

# --------------------------------------------------------------------------------------------
# Free-text variant lists. First entry = the site's canonical spelling (site_a uses [0];
# site_b uses [1] when present). Values in UNMAPPABLE lists are deliberately unknown to any
# reasonable vocabulary (they exercise the review/unmapped path).
# --------------------------------------------------------------------------------------------
CAT_VARIANTS = {
    "sex": {"female": ["F", "Female", "f", "FEMALE", "woman"], "male": ["M", "Male", "m", "MALE"],
            "other": ["X", "Other", "Nonbinary"], "unknown": ["U", "Unknown", "UNK", ""]},
    "race": {"white": ["White", "white", "Caucasian", "W"], "black": ["Black", "Black or African American", "African American", "AA"],
             "asian": ["Asian", "asian", "ASIAN", "Asian American"], "other": ["Other", "other", "Multiracial", "Pacific Islander"],
             "unknown": ["Unknown", "unknown", "Declined", "Patient refused", ""]},
    "ethnicity": {"hispanic": ["Hispanic", "Hispanic or Latino", "Latino", "Hisp"],
                  "not_hispanic": ["Not Hispanic", "Not Hispanic or Latino", "Non-Hispanic", "NH"],
                  "unknown": ["Unknown", "unknown", "Declined", ""]},
    "language": {"english": ["English", "ENG", "en", "english"], "spanish": ["Spanish", "SPA", "Español", "espanol"],
                 "other": ["Other", "Vietnamese", "Mandarin", "Portuguese", "Haitian Creole", "Russian"],
                 "unknown": ["Unknown", "UNK", ""]},
    "insurance": {"medicare": ["Medicare", "MEDICARE", "Medicare Adv", "Medicare Advantage", "MCR", "Medicare Part A"],
                  "medicaid": ["Medicaid", "MCD", "Medicaid MCO", "Medicaid Managed Care"],
                  "private": ["Commercial", "BCBS", "Blue Cross", "Aetna", "UnitedHealthcare", "Private"],
                  "self_pay": ["Self Pay", "Self-pay", "Uninsured", "SP"],
                  "other": ["Other", "Tricare", "VA", "Workers Comp"], "unknown": ["Unknown", "unknown", ""]},
    "marital_status": {"single": ["Single", "S", "Never married"], "married": ["Married", "MAR", "Spouse"],
                       "divorced": ["Divorced", "D", "Div"], "widowed": ["Widowed", "W", "Widow"],
                       "unknown": ["Unknown", "U", ""]},
    "encounter_type": {"ed": ["ED", "Emergency", "EMER", "ER visit"], "inpatient": ["Inpatient", "IP", "INPT", "Admission"],
                       "outpatient": ["Outpatient", "Clinic", "OP", "Office Visit"]},
    "chief_complaint": {
        "chest_pain": ["Chest pain", "chest pain", "CP", "CHEST PAIN", "chest tightness", "c/o chest pain"],
        "dyspnea": ["Shortness of breath", "SOB", "dyspnea", "DOE", "difficulty breathing", "sob"],
        "abdominal_pain": ["Abdominal pain", "abd pain", "ABD PAIN", "stomach ache", "belly pain", "RUQ pain"],
        "fever": ["Fever", "fever", "fever/chills", "febrile", "FEVER"],
        "fall_injury": ["Fall", "fall", "s/p fall", "fell at home", "mechanical fall"],
        "altered_mental_status": ["Altered mental status", "AMS", "confusion", "confused", "lethargy"],
        "weakness": ["Weakness", "generalized weakness", "gen weakness", "fatigue", "weak"],
        "syncope": ["Syncope", "syncope", "syncopal episode", "passed out", "fainting", "near syncope"],
        "urinary_symptoms": ["Urinary symptoms", "dysuria", "burning with urination", "UTI sx", "urinary frequency"],
        "skin_infection": ["Skin infection", "cellulitis", "leg redness", "red swollen leg", "abscess"],
        "gi_bleeding": ["GI bleed", "rectal bleeding", "melena", "black stools", "vomiting blood", "BRBPR"],
        "nausea_vomiting": ["Nausea/vomiting", "N/V", "n/v", "vomiting", "nausea"],
        "hyperglycemia": ["Hyperglycemia", "high blood sugar", "elevated BG", "high sugar", "hyperglycemia"],
        "other": ["Other", "back pain", "headache", "rash", "dizziness", "eye pain", "dental pain", "laceration"],
        "unknown": ["", "unknown", "see note", "per EMS"]},
    "ed_disposition": {"admitted": ["Admitted", "admit", "Admit", "ADMIT", "Admit to floor"],
                       "discharged": ["Discharged", "home", "Home", "D/C home", "Discharge"],
                       "transferred": ["Transferred", "transfer", "Xfer to OSH"],
                       "left_without_being_seen": ["LWBS", "lwbs", "Left without being seen", "Eloped"],
                       "died": ["Expired", "died", "Deceased"], "other": ["Other", "other", "Left AMA"]},
    "admission_type": {"emergency": ["Emergency", "EMER", "Emergent", "E"], "urgent": ["Urgent", "URG", "U"],
                       "elective": ["Elective", "Planned", "Scheduled", "EL"], "other": ["Other", "OTH"]},
    "discharge_disposition": {"home": ["Home", "Home/Self care", "Routine", "HOME"],
                              "home_health": ["Home Health", "Home w/ HHC", "HHA"],
                              "snf": ["SNF", "Skilled Nursing Facility", "Nursing home"],
                              "rehab": ["Rehab", "Acute rehab", "IRF"], "ama": ["AMA", "Against medical advice", "Left AMA"],
                              "transfer": ["Transfer", "Transferred to another hospital", "Xfer"],
                              "hospice": ["Hospice", "Home hospice"], "died": ["Expired", "Died"],
                              "other": ["Other", "OTH"]},
    "dx_role": {"initial": ["Working", "initial", "ED Impression", "Provisional", "working dx"],
                "final_principal": ["Principal", "final - primary", "Primary", "PRIN", "Final"],
                "final_secondary": ["Secondary", "final - secondary", "SEC", "Additional", "Other dx"],
                "problem_list": ["Problem List", "history", "PL", "PMH", "Chronic"]},
    "source_med": {"home": ["Home Med", "home", "PTA", "Med Rec"], "ordered": ["Ordered", "order", "Inpatient Order"],
                   "administered": ["Given", "MAR", "Administered"], "discharge": ["Discharge Rx", "dc rx", "DC Rx"]},
    "allergen_type": {"drug": ["Drug", "drug", "Medication", "MED"], "food": ["Food", "food"],
                      "environmental": ["Environmental", "environment", "Env"], "other": ["Other", "other"]},
    "severity": {"mild": ["Mild", "mild", "MILD", "low"], "moderate": ["Moderate", "mod", "MOD"],
                 "severe": ["Severe", "severe", "SEV", "high"], "unknown": ["Unknown", "unk", "UNK", ""]},
    "complication": {"aki": ["AKI", "acute kidney injury", "ARF"], "sepsis": ["Sepsis", "sepsis"],
                     "fall": ["Fall", "inpatient fall", "fall w/o injury"],
                     "pressure_injury": ["Pressure injury", "pressure ulcer", "decubitus", "bed sore"],
                     "vte": ["VTE", "DVT", "blood clot"], "delirium": ["Delirium", "delirium", "acute confusion"],
                     "cdiff": ["C diff", "C. difficile", "CDI"], "surgical_site_infection": ["SSI", "wound infection"],
                     "adverse_drug_event": ["ADE", "adverse drug reaction", "drug reaction"], "other": ["Other", "other"]},
    "lab_context": {"triage": ["Triage", "triage", "ED protocol"], "ordered": ["Ordered", "ordered", "Clinician"],
                    "outpatient": ["Outpatient", "clinic", "OP"]},
    "abnormal_flag": {"high": ["H", "high", "HI"], "low": ["L", "low", "LO"], "normal": ["N", "normal", "NL"],
                      "critical": ["C", "critical", "PANIC", "CRIT"]},
    "vital_source": {"triage": ["Triage", "triage", "initial"], "repeat": ["Reassess", "repeat", "reassessment"]},
}
UNMAPPABLE = {  # free text no vocabulary should resolve; truth keeps the underlying value
    "chief_complaint": ["not feeling right", "family concerned", "sent by PCP"],
    "insurance": ["see registration", "pending verification"],
    "race": ["N/A?", "zz"],
    "drug_name": ["home BP pill", "water pill", "blood thinner", "sugar shot", "inhaler (unknown)"],
    "allergen": ["the pink antibiotic", "some pain med"],
    "lab_code": ["Chem misc", "POC test"],
}

DX_VARIANTS = {
    # pneumonia
    "J189": ["pneumonia", "PNA", "CAP", "community acquired pneumonia", "pneumonia NOS", "pnuemonia"],
    "J181": ["lobar pneumonia", "RLL pneumonia", "LLL PNA"], "J159": ["bacterial pneumonia"],
    "J129": ["viral pneumonia"], "J13": ["pneumococcal pneumonia", "strep pneumonia"],
    # heart failure
    "I5023": ["acute on chronic systolic CHF", "acute on chronic HFrEF", "CHF exacerbation", "CHF exac"],
    "I5033": ["acute on chronic diastolic CHF", "HFpEF exacerbation", "diastolic CHF exacerbation"],
    "I509": ["CHF", "congestive heart failure", "heart failure", "HF"],
    "I5021": ["acute systolic heart failure", "acute HFrEF"],
    "I110": ["hypertensive heart disease with heart failure", "HTN heart disease w CHF"],
    "I5022": ["chronic systolic CHF", "HFrEF"], "I5032": ["chronic diastolic CHF", "HFpEF"],
    "I5042": ["chronic combined CHF"],
    # copd/asthma
    "J441": ["COPD exacerbation", "AECOPD", "COPD exac", "copd flare"],
    "J440": ["COPD with acute bronchitis", "COPD w/ LRTI"],
    "J45901": ["asthma exacerbation", "asthma attack", "acute asthma"],
    "J4541": ["moderate persistent asthma exacerbation"],
    "J449": ["COPD", "chronic obstructive pulmonary disease"], "J439": ["emphysema"],
    # PE
    "I2699": ["pulmonary embolism", "PE", "pulmonary embolus", "pulm embolism"],
    "I2609": ["PE with cor pulmonale", "massive PE"],
    "I2694": ["subsegmental PE", "multiple subsegmental pulmonary emboli"],
    # ACS
    "I214": ["NSTEMI", "non-ST elevation MI", "non STEMI"], "I200": ["unstable angina", "UA"],
    "I2109": ["anterior STEMI", "STEMI"], "I2119": ["inferior STEMI", "IWMI"],
    "I249": ["ACS", "acute coronary syndrome"],
    # sepsis / UTI / AKI
    "A419": ["sepsis", "septicemia", "sepsis unspecified", "sepis"], "A4151": ["E. coli sepsis", "sepsis due to E coli"],
    "R6520": ["severe sepsis"], "R6521": ["septic shock", "severe sepsis with shock"],
    "N390": ["UTI", "urinary tract infection", "U.T.I."], "N10": ["pyelonephritis", "acute pyelo", "pyelonephritus"],
    "N3000": ["cystitis", "acute cystitis"],
    "N179": ["AKI", "acute kidney injury", "acute renal failure", "ARF"], "N170": ["ATN", "acute tubular necrosis"],
    # GI bleed
    "K922": ["GI bleed", "GIB", "gastrointestinal bleeding", "upper GI bleed", "lower GI bleed"],
    "K921": ["melena", "black tarry stools"], "K920": ["hematemesis", "vomiting blood"],
    "K254": ["bleeding gastric ulcer", "gastric ulcer with hemorrhage"],
    "K264": ["bleeding duodenal ulcer", "duodenal ulcer w/ bleed"],
    # DKA
    "E1110": ["DKA", "diabetic ketoacidosis", "DKA type 2"], "E1010": ["DKA type 1", "T1DM with DKA"],
    "E1100": ["HHS", "hyperosmolar hyperglycemic state", "HONK"],
    # liver: decompensation (target) vs compensated / chronic (history)
    "K7290": ["liver failure", "hepatic failure", "end-stage liver disease", "ESLD", "end stage liver dz"],
    "K7291": ["hepatic encephalopathy", "liver failure with coma", "HE"],
    "K7041": ["alcoholic liver failure", "alcoholic hepatic failure with coma"],
    "K7031": ["decompensated cirrhosis", "alcoholic cirrhosis with ascites", "cirrhosis w/ ascites", "EtOH cirrhosis with ascites"],
    "K7011": ["alcoholic hepatitis with ascites", "EtOH hepatitis w ascites"],
    "K767": ["hepatorenal syndrome", "HRS"], "K766": ["portal hypertension", "portal HTN"],
    "I8511": ["bleeding varices", "variceal bleed", "esophageal variceal hemorrhage"],
    "K7460": ["cirrhosis", "liver cirrhosis", "cirrhosis of liver", "cirhosis"],
    "K7469": ["stage 4 cirrhosis", "cryptogenic cirrhosis", "other cirrhosis"],
    "K7030": ["alcoholic cirrhosis", "EtOH cirrhosis", "Laennec cirrhosis"],
    "K743": ["primary biliary cirrhosis", "PBC", "primary biliary cholangitis"],
    "B182": ["hepatitis C", "chronic hep C", "HCV"],
    # stroke / cellulitis / pancreatitis / syncope
    "I639": ["stroke", "CVA", "acute ischemic stroke", "cerebral infarction"],
    "G459": ["TIA", "transient ischemic attack", "mini stroke"], "I6350": ["ischemic stroke", "embolic stroke"],
    "L03115": ["cellulitis right leg", "RLE cellulitis"], "L03116": ["cellulitis left leg", "LLE cellulitis"],
    "L03317": ["cellulitis of buttock"], "L03119": ["cellulitis", "cellulitus", "limb cellulitis"],
    "K8590": ["acute pancreatitis", "pancreatitis", "pancreatits"], "K8510": ["gallstone pancreatitis", "biliary pancreatitis"],
    "K8520": ["alcoholic pancreatitis", "EtOH pancreatitis"],
    "R55": ["syncope", "syncope and collapse", "syncopal episode", "fainting"],
    # other finals and symptoms
    "R079": ["chest pain", "CP", "chest pain unspecified"], "R0789": ["atypical chest pain", "noncardiac chest pain"],
    "R0781": ["pleuritic chest pain"], "I4891": ["afib", "atrial fibrillation", "AF"], "F410": ["panic attack"],
    "K219": ["GERD", "acid reflux"], "R0602": ["shortness of breath", "SOB"],
    "J069": ["URI", "upper respiratory infection", "viral URI"], "J209": ["acute bronchitis", "bronchitis"],
    "F419": ["anxiety"], "R1010": ["epigastric pain", "upper abdominal pain"], "R1030": ["lower abdominal pain"],
    "R109": ["abdominal pain", "abd pain"], "K5900": ["constipation"], "K529": ["gastroenteritis", "AGE"],
    "N200": ["kidney stone", "nephrolithiasis", "renal colic"], "K8020": ["cholelithiasis", "gallstones"],
    "K3580": ["appendicitis", "acute appy"], "R112": ["nausea and vomiting", "N/V"], "R509": ["fever", "fever unspecified"],
    "B349": ["viral syndrome", "viral infection"], "J111": ["influenza", "flu"], "U071": ["COVID-19", "COVID", "covid 19"],
    "S0990XA": ["head injury", "closed head injury"], "S6990XA": ["hand injury", "wrist injury"],
    "S8000XA": ["knee contusion"], "S72001A": ["hip fracture", "R femoral neck fracture"],
    "S32010A": ["L1 compression fracture"], "R296": ["repeated falls", "frequent falls"],
    "R4182": ["altered mental status", "AMS"], "F05": ["delirium"], "E871": ["hyponatremia", "low sodium"],
    "F10129": ["alcohol intoxication", "EtOH intox"], "R569": ["seizure", "convulsions"],
    "R531": ["weakness", "generalized weakness"], "E860": ["dehydration"], "D649": ["anemia"],
    "E876": ["hypokalemia", "low potassium"], "R5383": ["fatigue"], "M5450": ["low back pain", "LBP", "back pain"],
    "R519": ["headache", "HA"], "T7840XA": ["allergic reaction"], "R42": ["dizziness", "vertigo"],
    "M79604": ["leg pain"], "R21": ["rash"], "L02416": ["abscess left leg"], "R69": ["illness unspecified"],
    "R6889": ["nonspecific symptoms"], "I951": ["orthostatic hypotension", "orthostasis"], "R001": ["bradycardia"],
    "R300": ["dysuria"], "R339": ["urinary retention"], "L02211": ["abdominal wall abscess"], "K648": ["hemorrhoids"],
    "K625": ["rectal bleeding", "BRBPR"], "K5730": ["diverticulosis"], "A084": ["viral gastroenteritis", "stomach flu"],
    "R739": ["hyperglycemia", "high blood sugar"],
    # chronic and other secondary codes
    "E119": ["type 2 diabetes", "T2DM", "DM2", "diabetes"], "E1165": ["T2DM with hyperglycemia", "uncontrolled diabetes"],
    "E1122": ["diabetic CKD"], "E1140": ["diabetic neuropathy"], "E1151": ["diabetic PAD"],
    "N1830": ["CKD stage 3", "CKD 3"], "N184": ["CKD stage 4", "CKD IV"], "N185": ["CKD stage 5", "CKD V"],
    "N189": ["CKD", "chronic kidney disease"], "I129": ["hypertensive CKD"],
    "C349": ["lung cancer", "NSCLC"], "C509": ["breast cancer"], "C61": ["prostate cancer"], "C189": ["colon cancer"],
    "C259": ["pancreatic cancer"], "C787": ["liver mets", "metastatic disease to liver"], "C9000": ["multiple myeloma", "MM"],
    "I252": ["old MI", "history of MI", "prior MI"], "I2510": ["CAD", "coronary artery disease"],
    "Z955": ["s/p PCI", "coronary stent"], "Z8673": ["history of stroke", "h/o CVA"],
    "I69351": ["right hemiparesis after stroke"], "I6930": ["sequelae of stroke"], "F0390": ["dementia"],
    "F0391": ["dementia with behavioral disturbance"], "G309": ["Alzheimer's", "Alzheimer disease"],
    "G301": ["late onset Alzheimer's"], "I739": ["PVD", "PAD", "peripheral vascular disease"],
    "I70209": ["atherosclerosis of extremities"], "I10": ["HTN", "hypertension", "high blood pressure"],
    "E785": ["HLD", "hyperlipidemia"], "Z87891": ["former smoker", "hx tobacco"], "E039": ["hypothyroidism"],
    "G4733": ["OSA", "sleep apnea"], "F329": ["depression", "MDD"], "E669": ["obesity"],
    "Z7901": ["on anticoagulation", "long term anticoagulant use"], "Z5111": ["chemotherapy"], "M1611": ["R hip OA"],
    "M1711": ["R knee OA"], "M48061": ["lumbar stenosis"], "N400": ["BPH"], "I350": ["aortic stenosis", "AS"],
    "Y848": ["complication of procedure"], "Z0000": ["annual physical", "routine exam"],
}
DX_UNMAPPABLE = {  # by group prefix of the code's group; generic fallback "other"
    "pneumonia": ["lung infxn", "chest cold went to lungs"], "heart_failure": ["fluid on lungs", "pump not working"],
    "copd_asthma": ["lungs tight again", "breathing attack"], "pulmonary_embolism": ["lung clot"],
    "acs": ["heart attack-ish", "cardiac event"], "sepsis": ["blood infection", "septic picture"],
    "uti": ["bladder infxn", "water infection"], "aki": ["kidneys shutting down", "renal insuff acute"],
    "gi_bleed": ["bleeding from bottom", "coffee ground emesis"], "dka": ["sugar way too high", "keto crisis"],
    "liver_decompensation": ["liver crash", "liver giving out"], "stroke_tia": ["brain attack", "facial droop eval"],
    "cellulitis": ["leg infection red", "skin infxn"], "pancreatitis": ["pancreas inflamed"],
    "syncope": ["fainted", "fall out episode"], "other": ["unwell", "general malaise ?", "see note"],
}
MED_VARIANTS = {
    "furosemide": ["Lasix", "furosemide 40mg", "Lasix 20 mg PO", "furosemide inj 40 mg IV"],
    "spironolactone": ["Aldactone", "spironolactone 25mg"], "hydrochlorothiazide": ["HCTZ", "HCTZ 25mg", "Microzide"],
    "metoprolol": ["metoprolol succ 25mg", "Toprol XL", "Lopressor", "metoprolol tartrate 25 mg"],
    "carvedilol": ["Coreg", "carvedilol 6.25mg"], "lisinopril": ["Zestril", "Prinivil", "lisinopril 10 mg"],
    "losartan": ["Cozaar", "losartan 50mg"], "metformin": ["Glucophage", "metformin 500mg ER"],
    "glipizide": ["Glucotrol"], "insulin glargine": ["Lantus", "glargine 20 units", "Basaglar"],
    "insulin lispro": ["Humalog", "lispro sliding scale"], "insulin regular": ["regular insulin", "Humulin R", "insulin drip"],
    "aspirin": ["ASA", "ASA 81", "aspirin 81 mg", "baby aspirin"], "clopidogrel": ["Plavix", "clopidogrel 75mg"],
    "apixaban": ["Eliquis", "apixaban 5mg"], "warfarin": ["Coumadin", "warfarin 5 mg"],
    "enoxaparin": ["Lovenox", "enoxaparin 40mg SC"], "heparin": ["heparin gtt", "heparin drip", "UFH"],
    "atorvastatin": ["Lipitor", "atorvastatin 40mg"], "rosuvastatin": ["Crestor"],
    "albuterol": ["Albuterol neb", "ProAir", "Ventolin HFA", "albuterol 2.5mg neb"], "tiotropium": ["Spiriva"],
    "ipratropium": ["Atrovent", "ipratropium neb"], "fluticasone-salmeterol": ["Advair", "Advair Diskus 250/50", "fluticasone/salmeterol"],
    "prednisone": ["prednisone 40mg", "Deltasone"], "dexamethasone": ["Decadron", "dex 10mg"],
    "methylprednisolone": ["Solu-Medrol", "methylpred 125 mg IV"], "oxycodone": ["Roxicodone", "oxycodone 5mg", "OxyContin"],
    "morphine": ["morphine 4mg IV", "MSO4", "MS Contin"], "hydromorphone": ["Dilaudid", "hydromorphone 0.5mg IV"],
    "lorazepam": ["Ativan"], "alprazolam": ["Xanax"], "quetiapine": ["Seroquel"], "haloperidol": ["Haldol"],
    "sertraline": ["Zoloft"], "trazodone": ["Desyrel", "trazodone 50mg qhs"], "tacrolimus": ["Prograf"],
    "methotrexate": ["MTX"], "ceftriaxone": ["Rocephin", "ceftriaxone 1g IV", "CTX 1 g"],
    "piperacillin-tazobactam": ["Zosyn", "pip-tazo", "pip/tazo 4.5g"], "vancomycin": ["vanc", "Vancomycin 1g IV", "vanco"],
    "azithromycin": ["Zithromax", "azithro 500mg", "Z-pak"], "cephalexin": ["Keflex"],
    "nitrofurantoin": ["Macrobid", "nitrofurantoin 100mg"], "cefazolin": ["Ancef", "cefazolin 2g IV"],
    "rifaximin": ["Xifaxan"], "pantoprazole": ["Protonix", "pantoprazole 40mg IV"], "omeprazole": ["Prilosec"],
    "amlodipine": ["Norvasc"], "levothyroxine": ["Synthroid", "levothyroxine 50mcg"], "gabapentin": ["Neurontin"],
    "donepezil": ["Aricept"], "lactulose": ["lactulose 20g", "Enulose", "Kristalose"],
    "ondansetron": ["Zofran", "zofran 4mg ODT"], "acetaminophen": ["Tylenol", "APAP", "APAP 650mg", "paracetamol"],
    "tamsulosin": ["Flomax"], "nitroglycerin": ["NTG", "nitro SL", "nitroglycerin 0.4mg SL", "Nitrostat"],
    "octreotide": ["Sandostatin", "octreotide gtt"], "sodium chloride": ["NS", "normal saline", "0.9% NaCl", "NS bolus 1L"],
    "lactated ringer": ["LR", "lactated ringers", "Ringer's lactate"],
    "potassium chloride": ["KCl", "K-Dur", "potassium chloride 20 mEq"], "alteplase": ["tPA", "Activase"],
    "ketorolac": ["Toradol"], "ibuprofen": ["Motrin", "Advil"], "metoclopramide": ["Reglan"],
}
ALLERGEN_VARIANTS = {
    "penicillin": ["Penicillin", "PCN", "Penicillins", "penicillin G"], "sulfa": ["Sulfa", "sulfa drugs", "Sulfonamides"],
    "codeine": ["Codeine", "codeine sulfate"], "aspirin": ["Aspirin", "ASA"], "morphine": ["Morphine", "MSO4"],
    "iodinated contrast": ["IV contrast", "Contrast dye", "iodine contrast"], "latex": ["Latex", "latex gloves"],
    "peanut": ["Peanuts", "peanut", "PEANUT"], "shellfish": ["Shellfish", "shrimp"], "pollen": ["Pollen", "seasonal pollen"],
    "egg": ["Eggs", "egg"], "adhesive tape": ["Tape", "adhesive", "Adhesive tape"],
}
LAB_NAMES = {
    "wbc": ["WBC", "White Blood Cell Count", "wbc"], "hgb": ["Hemoglobin", "Hgb", "HGB", "Hb"],
    "plt": ["Platelets", "PLT", "Platelet Count"], "sodium": ["Sodium", "Na", "NA+"], "potassium": ["Potassium", "K", "K+"],
    "bicarbonate": ["CO2", "Bicarbonate", "HCO3", "Total CO2", "TCO2"], "bun": ["BUN", "Urea Nitrogen", "Blood urea nitrogen"],
    "creatinine": ["Creatinine", "Creat", "Cr"], "glucose": ["Glucose", "Glu", "GLUCOSE, POC", "Fingerstick glucose", "BG"],
    "lactate": ["Lactate", "Lactic Acid", "Lactic acid, whole blood"], "troponin": ["Troponin I HS", "trop", "hs-TnI", "Troponin"],
    "albumin": ["Albumin", "Alb"], "bnp": ["BNP", "B-type natriuretic peptide", "B Natriuretic Peptide"],
    "d_dimer": ["D-Dimer", "D Dimer", "DDIMER", "d-dimer quant"], "lipase": ["Lipase", "LIPASE"],
    "bilirubin": ["Total Bilirubin", "T Bili", "Bilirubin, Total", "TBIL"], "inr": ["INR", "PT/INR", "Prothrombin INR"],
}
# site_b alternative units: lab -> (unit string, factor raw = contract * factor, decimals)
SITE_B_ALT_UNITS = {"glucose": ("mmol/L", 1 / 18.016, 1), "creatinine": ("umol/L", 88.42, 0),
                    "bilirubin": ("umol/L", 17.1, 0), "d_dimer": ("ug/mL FEU", 0.001, 2),
                    "troponin": ("pg/mL", 1.0, 0)}
VITAL_NAMES_B = {"hr": ["HR", "Pulse", "Heart Rate"], "sbp": ["SBP", "BP Systolic", "Systolic BP"],
                 "dbp": ["DBP", "BP Diastolic", "Diastolic BP"], "rr": ["RR", "Resp Rate", "Respirations"],
                 "spo2": ["SpO2", "O2 Sat", "Pulse Ox"], "temp": ["Temp", "Temperature", "T"],
                 "pain": ["Pain", "Pain Score", "pain 0-10"], "weight": ["Weight", "Wt", "Body weight"]}
VITAL_UNITS_B = {"hr": "bpm", "sbp": "mmHg", "dbp": "mmHg", "rr": "/min", "spo2": "%", "temp": "C", "pain": "0-10",
                 "weight": "kg"}
IMPOSSIBLE_VITALS = {"hr": 400.0, "temp": 45.0, "spo2": 150.0, "sbp": 400.0, "weight": 900.0}


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
class _Ctx:
    def __init__(self, rng: np.random.Generator, mess_rate: float):
        self.rng = rng
        self.mess = float(np.clip(mess_rate, 0.0, 1.0))
        self.counts: dict[str, int] = {}

    def count(self, key, n):
        self.counts[key] = self.counts.get(key, 0) + int(n)

    def variants(self, values, table: dict, site: str, rate: float | None = None, unmappable=None,
                 key: str = "") -> np.ndarray:
        """Map contract values to raw text: the site's canonical spelling, or (with prob rate) any variant.
        With ``unmappable``, a small share (6% x mess_rate) becomes text no vocabulary resolves."""
        rng = self.rng
        vals = pd.Series(np.asarray(values, dtype=object)).astype(object)
        rate = self.mess if rate is None else rate
        n = len(vals)
        out = np.full(n, "", dtype=object)
        u = rng.random(n)
        pick = rng.random(n)
        junk = rng.random(n) < (0.06 * self.mess if unmappable else 0.0)
        for v, idx in vals.groupby(vals, sort=False).indices.items():
            opts = table.get(v)
            if not opts:
                out[idx] = str(v)
                continue
            canon = opts[1] if (site == "site_b" and len(opts) > 1) else opts[0]
            o = np.array(opts, dtype=object)
            choice = o[np.minimum((pick[idx] * len(o)).astype(int), len(o) - 1)]
            out[idx] = np.where(u[idx] < rate, choice, canon)
        notnull = vals.notna().to_numpy()
        if unmappable:
            jk = junk & notnull
            um = np.array(unmappable, dtype=object)
            out[jk] = um[np.minimum((pick[jk] * len(um)).astype(int), len(um) - 1)]
        if key:
            self.count(f"{key}_noncanonical", int(((u < rate) & notnull).sum()))
            if unmappable:
                self.count(f"{key}_unmappable", int((junk & notnull).sum()))
        return out


def _typo(s: str, rng: np.random.Generator) -> str:
    if len(s) < 5:
        return s
    i = int(rng.integers(1, len(s) - 2))
    op = rng.integers(3)
    if op == 0:  # swap adjacent
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    if op == 1:  # drop
        return s[:i] + s[i + 1:]
    return s[:i] + s[i] + s[i:]  # double


def _minute(ts: pd.Series) -> pd.Series:
    """Raw extracts carry minutes, not seconds. Exact midnight is moved to 00:01 (a time of 00:00 would
    read as 'date only')."""
    m = ts.dt.floor("min")
    mid = m.notna() & (m == m.dt.normalize())
    return m.where(~mid, m + pd.Timedelta(minutes=1))


def _fmt_mdy(ts: pd.Series, date_only=False) -> np.ndarray:
    f = "%m/%d/%Y" if date_only else "%m/%d/%Y %H:%M"
    return ts.dt.strftime(f).fillna("").to_numpy(dtype=object)


def _fmt_written(ts: pd.Series, date_only=False) -> np.ndarray:
    mon = np.array(MONTHS, dtype=object)[(ts.dt.month.fillna(1).astype(int) - 1).to_numpy()]
    d = ts.dt.strftime("%d").fillna("").to_numpy(dtype=object)
    y = ts.dt.strftime("%Y").fillna("").to_numpy(dtype=object)
    hm = ts.dt.strftime(" %H:%M").fillna("").to_numpy(dtype=object)
    out = d + " " + mon + " " + y + ("" if date_only else hm)
    return np.where(ts.isna().to_numpy(), "", out)


def _fmt_site_b(ts: pd.Series, rng, date_only=False, ambiguous_design=False) -> np.ndarray:
    """site_b: DD/MM/YYYY HH:MM mostly; ~10% written months; ~10% ISO 8601 with a tz offset (timestamps)."""
    ts = ts.reset_index(drop=True)
    n = len(ts)
    out = ts.dt.strftime("%d/%m/%Y" if date_only else "%d/%m/%Y %H:%M").fillna("").to_numpy(dtype=object)
    written = _fmt_written(ts, date_only)
    if ambiguous_design:  # numeric only when ambiguous (day <= 12); otherwise written month
        day = ts.dt.day.fillna(0).to_numpy()
        return np.where(day > 12, written, out)
    u = rng.random(n)
    out = np.where((u < 0.10) & ts.notna().to_numpy(), written, out)
    if not date_only:
        iso = (u >= 0.10) & (u < 0.20) & ts.notna().to_numpy()
        if iso.any():
            loc = ts[iso].dt.tz_localize(LOCAL_TZ, ambiguous="NaT", nonexistent="NaT")
            ok = loc.notna().to_numpy()
            off = loc.dt.strftime("%Y-%m-%dT%H:%M:%S%z").fillna("").to_numpy(dtype=object)
            off = np.array([s[:-2] + ":" + s[-2:] if s else s for s in off], dtype=object)
            utc = loc.dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ").fillna("").to_numpy(dtype=object)
            use_utc = rng.random(iso.sum()) < 0.5
            val = np.where(use_utc, utc, off)
            idx = np.where(iso)[0]
            out[idx[ok]] = val[ok]
    return out


def _fmt_dates(ts: pd.Series, site: str, rng, date_only=False, ambiguous_design=False) -> np.ndarray:
    if site == "site_a":
        return _fmt_mdy(ts.reset_index(drop=True), date_only)
    return _fmt_site_b(ts, rng, date_only, ambiguous_design)


def _num(x, dec=None) -> np.ndarray:
    x = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=float)
    out = np.empty(len(x), dtype=object)
    for i, v in enumerate(x):
        if np.isnan(v):
            out[i] = ""
        elif dec is None:
            out[i] = f"{v:g}"
        elif dec == 0:
            out[i] = f"{v:.0f}"
        else:
            out[i] = f"{v:.{dec}f}"
    return out


def _tstr(s: pd.Series) -> pd.Series:
    """Truth values as strings (contract representation)."""
    s = s.reset_index(drop=True)
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.strftime("%Y-%m-%d %H:%M:%S").astype(object).where(s.notna(), None)
    if pd.api.types.is_float_dtype(s):
        return pd.Series([None if np.isnan(v) else f"{v:.10g}" for v in s.to_numpy(dtype=float)], dtype=object)
    return s.astype(object).where(s.notna(), None).map(lambda v: None if v is None else str(v))


# --------------------------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------------------------
def write_messy_extract(tables: dict[str, pd.DataFrame], out_dir, seed: int = 685, mess_rate: float = 0.25,
                        lab_limits: dict | None = None) -> dict:
    """``lab_limits``: {lab_code: (low, high)} reporting limits of the generator (values clipped there are
    written as "<low"/">high")."""
    out = Path(out_dir)
    lab_limits = lab_limits or {}
    rng = np.random.default_rng(seed + 7919)
    ctx = _Ctx(rng, mess_rate)
    t = {}
    for k, v in tables.items():  # string columns -> object with None (no pd.NA in numpy comparisons)
        v = v.copy()
        for c in v.columns:
            if isinstance(v[c].dtype, pd.StringDtype) or v[c].dtype == object:
                v[c] = v[c].astype(object).where(v[c].notna(), None)
        t[k] = v
    pats = t["patients"]
    n = len(pats)

    # ---- sites and raw ids ----
    site_of_pat = np.where(rng.random(n) < 0.55, "site_a", "site_b")
    pid2site = dict(zip(pats["patient_id"], site_of_pat))
    raw_a = rng.choice(np.arange(1_000_000, 9_999_999), n, replace=False)
    raw_b = rng.choice(np.arange(100_000, 999_999), n, replace=False)
    pid2raw = {p: (f"A{raw_a[i]}" if s == "site_a" else f"B-{raw_b[i]:06d}")
               for i, (p, s) in enumerate(zip(pats["patient_id"], site_of_pat))}
    enc = t["encounters"]
    ne = len(enc)
    ea = rng.choice(np.arange(10_000_000, 99_999_999), ne, replace=False)
    eid2raw = {}
    for i, (e, p) in enumerate(zip(enc["encounter_id"], enc["patient_id"])):
        eid2raw[e] = f"V{ea[i]}" if pid2site[p] == "site_a" else str(ea[i] + 300_000_000)

    files: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]] = {}

    def split(df):
        s = df["patient_id"].map(pid2site).to_numpy()
        return {site: df[s == site].reset_index(drop=True) for site in SITES}

    def base_truth(df, fields):
        return pd.DataFrame({f: _tstr(df[f]) for f in fields})

    def raw_ids(df, site):
        pid = df["patient_id"].map(pid2raw).to_numpy(dtype=object)
        eid = df["encounter_id"].map(eid2raw).fillna("").to_numpy(dtype=object) if "encounter_id" in df else None
        return pid, eid

    # ---- patients (+ duplicate persons across sites) ----
    for site, df in split(pats).items():
        cols = [c for c, _ in COLUMNS[(site, "patients")]]
        pid, _ = raw_ids(df, site)
        bd = df["birth_date"]
        raw = {cols[0]: pid, cols[1]: _fmt_dates(bd, site, rng, date_only=True)}
        if site == "site_b":
            ref = pd.Timestamp("2025-01-01")
            raw["pt_age"] = _num(np.floor((ref - bd).dt.days / 365.25))
        k = 2 if site == "site_a" else 3
        for field in ("sex", "race", "ethnicity", "language", "insurance", "marital_status"):
            raw[cols[k]] = ctx.variants(df[field], CAT_VARIANTS[field], site, unmappable=UNMAPPABLE.get(field),
                                        key=f"patients.{field}")
            k += 1
        raw[cols[k]] = _fmt_dates(_minute(df["death_time"]), site, rng)
        tr = base_truth(df, ["row_id", "patient_id", "birth_date", "sex", "race", "ethnicity", "language", "insurance",
                             "marital_status"])
        tr["death_time"] = _tstr(_minute(df["death_time"]))
        files[(site, "patients")] = (pd.DataFrame(raw)[cols], tr)

    # duplicates: the same person registered at the other site, sometimes with a conflicting birthdate
    n_dup = max(2, int(round(0.08 * ctx.mess * n))) if ctx.mess > 0 else 0
    dup_rows = []
    if n_dup:
        cand = np.where(pats["birth_date"].notna().to_numpy())[0]
        pick = rng.choice(cand, min(n_dup, len(cand)), replace=False)
        for g, i in enumerate(sorted(pick)):
            p = pats.iloc[i]
            home_site = pid2site[p["patient_id"]]
            other = "site_b" if home_site == "site_a" else "site_a"
            new_raw = f"A{9_000_000 + g}" if other == "site_a" else f"B-{990_000 + g:06d}"
            bd = p["birth_date"]
            conflict = rng.random() < 0.5
            if conflict:
                if bd.day <= 12 and bd.day != bd.month:
                    bd2 = pd.Timestamp(year=bd.year, month=bd.day, day=bd.month)  # day/month swapped
                else:
                    bd2 = bd + pd.DateOffset(years=1)
            else:
                bd2 = bd
            dup_rows.append(dict(group_id=f"DUP{g + 1:04d}", home_site=home_site, home_raw=pid2raw[p["patient_id"]],
                                 dup_site=other, dup_raw=new_raw, clean_patient_id=p["patient_id"],
                                 row_id=p["row_id"], birth_date=bd2, conflict=conflict, src=p))
        for site in SITES:
            mine = [d for d in dup_rows if d["dup_site"] == site]
            if not mine:
                continue
            raw0, tr0 = files[(site, "patients")]
            cols = list(raw0.columns)
            dd = pd.DataFrame([d["src"] for d in mine]).reset_index(drop=True)
            bds = pd.Series([d["birth_date"] for d in mine], dtype="datetime64[ns]")
            raw = {cols[0]: np.array([d["dup_raw"] for d in mine], dtype=object),
                   cols[1]: _fmt_dates(bds, site, rng, date_only=True)}
            if site == "site_b":
                raw["pt_age"] = _num(np.floor((pd.Timestamp("2025-01-01") - bds).dt.days / 365.25))
            k = 2 if site == "site_a" else 3
            for field in ("sex", "race", "ethnicity", "language", "insurance", "marital_status"):
                raw[cols[k]] = ctx.variants(dd[field], CAT_VARIANTS[field], site)
                k += 1
            raw[cols[k]] = np.full(len(mine), "", dtype=object)  # the other site does not know about the death
            tr = base_truth(dd, ["row_id", "patient_id", "sex", "race", "ethnicity", "language", "insurance",
                                 "marital_status"])
            tr["birth_date"] = _tstr(bds)
            tr["death_time"] = None
            files[(site, "patients")] = (pd.concat([raw0, pd.DataFrame(raw)[cols]], ignore_index=True),
                                         pd.concat([tr0, tr[tr0.columns]], ignore_index=True))
        ctx.count("duplicate_patients", len(dup_rows))
        ctx.count("duplicate_patients_conflicting_birthdate", sum(d["conflict"] for d in dup_rows))

    # ---- encounters ----
    for site, df in split(enc).items():
        cols = [c for c, _ in COLUMNS[(site, "encounters")]]
        pid, eid = raw_ids(df, site)
        acu = df["acuity"].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
        if site == "site_a":
            acu_s = _num(acu, 0)
        else:
            acu_s = np.array(["" if np.isnan(a) else (f"ESI {a:.0f}" if r < 0.7 else f"{a:.0f}")
                              for a, r in zip(acu, rng.random(len(acu)))], dtype=object)
        times = {f: _minute(df[f]) for f in ("start_time", "end_time", "triage_time")}
        raw = {
            cols[0]: eid, cols[1]: pid,
            cols[2]: ctx.variants(df["encounter_type"], CAT_VARIANTS["encounter_type"], site, key="encounters.type"),
            cols[3]: _fmt_dates(times["start_time"], site, rng), cols[4]: _fmt_dates(times["end_time"], site, rng),
            cols[5]: _fmt_dates(times["triage_time"], site, rng), cols[6]: acu_s,
            cols[7]: ctx.variants(df["chief_complaint"], CAT_VARIANTS["chief_complaint"], site,
                                  unmappable=UNMAPPABLE["chief_complaint"], key="encounters.chief_complaint"),
            cols[8]: ctx.variants(df["ed_disposition"], CAT_VARIANTS["ed_disposition"], site),
            cols[9]: ctx.variants(df["admission_type"], CAT_VARIANTS["admission_type"], site),
            cols[10]: ctx.variants(df["discharge_disposition"], CAT_VARIANTS["discharge_disposition"], site),
            cols[11]: df["linked_ed_encounter_id"].map(eid2raw).fillna("").to_numpy(dtype=object),
        }
        tr = base_truth(df, ["row_id", "encounter_id", "patient_id", "encounter_type", "acuity", "chief_complaint",
                             "ed_disposition", "admission_type", "discharge_disposition", "linked_ed_encounter_id"])
        for f, v in times.items():
            tr[f] = _tstr(v)
        files[(site, "encounters")] = (pd.DataFrame(raw)[cols], tr)

    # ---- diagnoses (free text + optional codes) ----
    for site, df in split(t["diagnoses"]).items():
        cols = [c for c, _ in COLUMNS[(site, "diagnoses")]]
        pid, eid = raw_ids(df, site)
        texts, codes_raw = _dx_text(df, site, ctx)
        rec = _minute(df["recorded_time"])
        seq = df["seq_num"].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
        raw = {cols[0]: pid, cols[1]: eid,
               cols[2]: ctx.variants(df["dx_role"], CAT_VARIANTS["dx_role"], site, key="diagnoses.dx_role"),
               cols[3]: texts, cols[4]: codes_raw}
        if site == "site_b":
            raw["icd_ver"] = np.where(rng.random(len(df)) < 0.5, "10", np.where(rng.random(len(df)) < 0.5, "ICD10", ""))
        raw[cols[-2]] = _num(seq, 0)
        raw[cols[-1]] = _fmt_dates(rec, site, rng)
        tr = base_truth(df, ["row_id", "patient_id", "encounter_id", "dx_role", "dx_group", "icd_code",
                             "icd_version", "seq_num"])
        tr["recorded_time"] = _tstr(rec)
        files[(site, "diagnoses")] = (pd.DataFrame(raw)[cols], tr)

    # ---- labs ----
    for site, df in split(t["labs"]).items():
        files[(site, "labs")] = _labs(df, site, ctx, raw_ids, lab_limits)

    # ---- vitals ----
    for site, df in split(t["vitals"]).items():
        if site == "site_a":
            files[(site, "vitals")] = _vitals_wide(df, ctx, raw_ids)
        else:
            files[(site, "vitals")] = _vitals_long(df, ctx, raw_ids)

    # ---- medications ----
    for site, df in split(t["medications"]).items():
        cols = [c for c, _ in COLUMNS[(site, "medications")]]
        pid, eid = raw_ids(df, site)
        drug = df["drug_name"].to_numpy(dtype=object)
        u = rng.random(len(df))
        pick = rng.random(len(df))
        names = np.empty(len(df), dtype=object)
        junk = rng.random(len(df)) < 0.04 * ctx.mess
        for i, d in enumerate(drug):
            opts = MED_VARIANTS.get(d, [])
            if junk[i]:
                names[i] = UNMAPPABLE["drug_name"][int(pick[i] * len(UNMAPPABLE["drug_name"]))]
            elif u[i] < 2 * ctx.mess and opts:
                names[i] = opts[int(pick[i] * len(opts))]
            else:
                names[i] = d if site == "site_b" else d.title()
        ctx.count("medications.drug_name_noncanonical", int((u < 2 * ctx.mess).sum()))
        ctx.count("medications.drug_name_unmappable", int(junk.sum()))
        times = {f: _minute(df[f]) for f in ("start_time", "end_time", "recorded_time")}
        raw = {cols[0]: pid, cols[1]: eid, cols[2]: names,
               cols[3]: ctx.variants(df["source"], CAT_VARIANTS["source_med"], site),
               cols[4]: _fmt_dates(times["start_time"], site, rng), cols[5]: _fmt_dates(times["end_time"], site, rng),
               cols[6]: _fmt_dates(times["recorded_time"], site, rng)}
        tr = base_truth(df, ["row_id", "patient_id", "encounter_id", "drug_name", "drug_class", "source"])
        for f, v in times.items():
            tr[f] = _tstr(v)
        files[(site, "medications")] = (pd.DataFrame(raw)[cols], tr)

    # ---- allergies ----
    for site, df in split(t["allergies"]).items():
        cols = [c for c, _ in COLUMNS[(site, "allergies")]]
        pid, _ = raw_ids(df, site)
        rec = _minute(df["recorded_time"])
        raw = {cols[0]: pid,
               cols[1]: ctx.variants(df["allergen"], ALLERGEN_VARIANTS, site, rate=min(1.0, 2 * ctx.mess),
                                     unmappable=UNMAPPABLE["allergen"], key="allergies.allergen"),
               cols[2]: ctx.variants(df["allergen_type"], CAT_VARIANTS["allergen_type"], site),
               cols[3]: df["reaction"].fillna("").to_numpy(dtype=object),
               cols[4]: ctx.variants(df["severity"], CAT_VARIANTS["severity"], site),
               cols[5]: _fmt_dates(rec, site, rng)}
        tr = base_truth(df, ["row_id", "patient_id", "allergen", "allergen_type", "reaction", "severity"])
        tr["recorded_time"] = _tstr(rec)
        files[(site, "allergies")] = (pd.DataFrame(raw)[cols], tr)

    # ---- complications (site_b noted_on = the deliberately ambiguous date column) ----
    for site, df in split(t["complications"]).items():
        cols = [c for c, _ in COLUMNS[(site, "complications")]]
        pid, eid = raw_ids(df, site)
        rec = _minute(df["recorded_time"])
        raw = {cols[0]: pid, cols[1]: eid,
               cols[2]: ctx.variants(df["complication"], CAT_VARIANTS["complication"], site),
               cols[3]: _fmt_dates(rec, site, rng, ambiguous_design=(site, "complications", cols[3]) == AMBIGUOUS_COLUMN)}
        tr = base_truth(df, ["row_id", "patient_id", "encounter_id", "complication"])
        tr["recorded_time"] = _tstr(rec)
        files[(site, "complications")] = (pd.DataFrame(raw)[cols], tr)

    # ---- write ----
    rows, long_parts = {}, []
    for (site, name), (raw, tr) in sorted(files.items()):
        assert len(raw) == len(tr), (site, name)
        if name in ("labs", "vitals", "medications"):  # real extracts are not sorted
            perm = rng.permutation(len(raw))
            raw, tr = raw.iloc[perm].reset_index(drop=True), tr.iloc[perm].reset_index(drop=True)
        d = out / site
        d.mkdir(parents=True, exist_ok=True)
        raw.astype(object).fillna("").to_csv(d / f"{name}.csv", index=False, encoding="utf-8")
        rows.setdefault(site, {})[name] = len(raw)
        tr = tr.copy()
        tr.insert(0, "line", np.arange(1, len(tr) + 1))
        lg = tr.melt(id_vars="line", var_name="field", value_name="true_value")
        lg = lg[lg["field"].notna()]
        lg.insert(0, "file", name)
        lg.insert(0, "site", site)
        long_parts.append(lg)
    values = pd.concat(long_parts, ignore_index=True)
    values = values.sort_values(["site", "file", "line", "field"], kind="stable").reset_index(drop=True)
    values["line"] = values["line"].astype("int64")
    for c in ("site", "file", "field"):
        values[c] = values[c].astype("category")
    values["true_value"] = values["true_value"].astype(object).where(values["true_value"].notna(), None)
    tdir = out / "truth"
    tdir.mkdir(parents=True, exist_ok=True)
    values.to_parquet(tdir / "values.parquet", index=False)
    dups = pd.DataFrame([
        r for d in dup_rows for r in (
            dict(group_id=d["group_id"], site=d["home_site"], raw_patient_id=d["home_raw"],
                 clean_patient_id=d["clean_patient_id"], role="primary",
                 conflicting_fields="birth_date" if d["conflict"] else ""),
            dict(group_id=d["group_id"], site=d["dup_site"], raw_patient_id=d["dup_raw"],
                 clean_patient_id=d["clean_patient_id"], role="duplicate",
                 conflicting_fields="birth_date" if d["conflict"] else ""))],
        columns=["group_id", "site", "raw_patient_id", "clean_patient_id", "role", "conflicting_fields"])
    dups.to_csv(tdir / "duplicates.csv", index=False, encoding="utf-8")
    (tdir / "columns.yaml").write_text(yaml.safe_dump(_columns_yaml(), sort_keys=False, allow_unicode=True),
                                       encoding="utf-8")
    (tdir / "README.md").write_text(_README.format(mess_rate=ctx.mess), encoding="utf-8")
    summary = {"rows": rows, "truth_rows": int(len(values)), "messiness": ctx.counts,
               "params": {"seed": int(seed), "mess_rate": ctx.mess, "n_patients": int(n)}}
    (tdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# --------------------------------------------------------------------------------------------
# per-file builders
# --------------------------------------------------------------------------------------------
def _dx_text(df: pd.DataFrame, site: str, ctx: _Ctx):
    """Free-text diagnosis + optional code column."""
    rng = ctx.rng
    codes = df["icd_code"].to_numpy(dtype=object)
    groups = df["dx_group"].to_numpy(dtype=object)
    pref = df["dx_text"].fillna("").to_numpy(dtype=object)
    nn = len(df)
    noncanon = rng.random(nn) < min(0.9, 2 * ctx.mess)
    kind = rng.choice(["variant", "typo", "code", "combo", "case", "unknown"], nn,
                      p=[0.42, 0.14, 0.12, 0.14, 0.10, 0.08])
    pick = rng.random(nn)
    code_col_p = 0.6 if site == "site_a" else 0.4
    has_code = rng.random(nn) < code_col_p
    dotted = rng.random(nn) < 0.5
    lower = rng.random(nn) < 0.2
    texts = np.empty(nn, dtype=object)
    code_out = np.empty(nn, dtype=object)

    def show(c, dot, low):
        s = c[:3] + "." + c[3:] if (dot and len(c) > 3) else c
        return s.lower() if low else s

    for i in range(nn):
        c = str(codes[i])
        var = DX_VARIANTS.get(c, []) or [pref[i] or c]
        k = kind[i] if noncanon[i] else "canonical"
        if k == "canonical":
            texts[i] = pref[i] or var[0]
        elif k == "variant":
            texts[i] = var[int(pick[i] * len(var))]
        elif k == "typo":
            texts[i] = _typo(var[int(pick[i] * len(var))], rng)
        elif k == "code":
            texts[i] = show(c, dotted[i], lower[i])
        elif k == "combo":
            texts[i] = f"{var[int(pick[i] * len(var))]} ({show(c, True, False)})"
        elif k == "case":
            texts[i] = (pref[i] or var[0]).upper() if pick[i] < 0.5 else (pref[i] or var[0]).lower()
        else:
            g = groups[i] if groups[i] in DX_UNMAPPABLE else "other"
            opts = DX_UNMAPPABLE[g]
            texts[i] = opts[int(pick[i] * len(opts))]
        code_out[i] = show(c, dotted[i], lower[i]) if (has_code[i] and k not in ("code", "unknown")) else ""
    for k in ("variant", "typo", "code", "combo", "case", "unknown"):
        ctx.count(f"diagnoses.text_{k}", int((noncanon & (kind == k)).sum()))
    ctx.count("diagnoses.code_column_filled", int((code_out != "").sum()))
    return texts, code_out


def _labs(df: pd.DataFrame, site: str, ctx: _Ctx, raw_ids, lab_limits: dict):
    rng = ctx.rng
    cols = [c for c, _ in COLUMNS[(site, "labs")]]
    pid, eid = raw_ids(df, site)
    nn = len(df)
    code = df["lab_code"].to_numpy(dtype=object).copy()
    val = df["value"].to_numpy(dtype=float).copy()
    unit = df["unit"].astype(object).to_numpy(dtype=object).copy()
    lo = df["ref_low"].to_numpy(dtype=float)
    hi = df["ref_high"].to_numpy(dtype=float)
    pending = df["result_time"].isna().to_numpy()
    true_val = np.where(pending, np.nan, val)
    # units: site_a contract units (cell counts as K/uL); site_b converts some labs
    factor = np.ones(nn)
    dec = np.full(nn, -1)
    if site == "site_a":
        unit = np.where(np.isin(code, ["wbc", "plt"]), "K/uL", unit).astype(object)
    else:
        alt = rng.random(nn) < min(0.6, 2 * ctx.mess)
        n_alt = 0
        for lab, (u, f, d) in SITE_B_ALT_UNITS.items():
            m = alt & (code == lab)
            unit[m] = u
            factor[m] = f
            dec[m] = d
            n_alt += int(m.sum())
        ctx.count("labs.alt_unit", n_alt)
    lo_lim = np.array([lab_limits.get(c, (-np.inf, np.inf))[0] for c in code], float)
    hi_lim = np.array([lab_limits.get(c, (-np.inf, np.inf))[1] for c in code], float)
    flag = df["abnormal_flag"].astype(object).to_numpy(dtype=object).copy()
    hflag = rng.random(nn) < 0.4 * ctx.mess
    impossible = (rng.random(nn) < 0.004 * ctx.mess / 0.25) & np.isin(code, ["potassium", "glucose", "hgb"]) & ~pending
    imp_val = {"potassium": 45.0, "glucose": 9999.0, "hgb": 0.0}
    raw_v = np.full(nn, "", dtype=object)
    x = val * factor
    for d in np.unique(dec):
        m = (dec == d) & ~np.isnan(x)
        fmt = "{:g}" if d < 0 else ("{:.0f}" if d == 0 else "{:.%df}" % d)
        raw_v[m] = [fmt.format(z) for z in x[m]]
    ok = ~np.isnan(val) & ~pending & ~impossible
    cens_lo = ok & (val <= lo_lim)
    cens_hi = ok & (val >= hi_lim)
    raw_v[cens_lo] = "<" + raw_v[cens_lo]
    raw_v[cens_hi] = ">" + raw_v[cens_hi]
    hf = ok & ~cens_lo & ~cens_hi & hflag & np.isin(flag, ["high", "low"]) & (site == "site_a")
    raw_v[hf] = raw_v[hf] + np.where(flag[hf] == "high", " H", " L")
    for i in np.where(impossible)[0]:
        raw_v[i] = f"{imp_val[code[i]]:g}"
    true_val[impossible] = np.nan
    pend_txt = np.where(rng.random(nn) < 0.8, "pending", "see note")
    raw_v[pending] = pend_txt[pending]
    ctx.count("labs.censored_value", int((cens_lo | cens_hi).sum()))
    ctx.count("labs.value_with_flag", int(hf.sum()))
    ctx.count("labs.pending", int(pending.sum()))
    ctx.count("labs.impossible_value", int(impossible.sum()))
    names = ctx.variants(code, LAB_NAMES, site, rate=min(1.0, 2 * ctx.mess), unmappable=UNMAPPABLE["lab_code"],
                         key="labs.lab_code")
    times = {f: _minute(df[f]) for f in ("order_time", "collect_time", "result_time")}
    rlo, rhi = lo * factor, hi * factor
    raw = {cols[0]: pid, cols[1]: eid, cols[2]: names,
           cols[3]: df["loinc"].fillna("").to_numpy(dtype=object), cols[4]: raw_v, cols[5]: unit}
    if site == "site_a":
        raw[cols[6]] = np.array([f"{a:g}-{b:g}" if not (np.isnan(a) or np.isnan(b)) else ""
                                 for a, b in zip(rlo, rhi)], dtype=object)
        rest = cols[7:]
    else:
        raw[cols[6]], raw[cols[7]] = _num(np.round(rlo, 3)), _num(np.round(rhi, 3))
        rest = cols[8:]
    raw[rest[0]] = ctx.variants(flag, CAT_VARIANTS["abnormal_flag"], site)
    raw[rest[1]] = ctx.variants(df["lab_context"], CAT_VARIANTS["lab_context"], site)
    raw[rest[2]] = _fmt_dates(times["order_time"], site, rng)
    raw[rest[3]] = _fmt_dates(times["collect_time"], site, rng)
    raw[rest[4]] = _fmt_dates(times["result_time"], site, rng)
    rawdf = pd.DataFrame(raw)[cols]
    tr = pd.DataFrame({f: _tstr(df[f]) for f in ("row_id", "patient_id", "encounter_id", "lab_code", "loinc",
                                                  "ref_low", "ref_high", "abnormal_flag", "lab_context")})
    tr["value"] = _tstr(pd.Series(true_val))
    tr["unit"] = _tstr(df["unit"])
    for f, v in times.items():
        tr[f] = _tstr(v)
    # exact duplicate lines (same event exported twice)
    k = int(round(0.008 * ctx.mess * nn))
    if k:
        di = rng.choice(nn, k, replace=False)
        rawdf = pd.concat([rawdf, rawdf.iloc[di]], ignore_index=True)
        tr = pd.concat([tr, tr.iloc[di]], ignore_index=True)
        ctx.count("labs.duplicate_line", k)
    return rawdf, tr


def _vitals_wide(df: pd.DataFrame, ctx: _Ctx, raw_ids):
    """site_a: one row per (encounter, time point, source); BP as "sbp/dbp", temp in F, weight in lb."""
    rng = ctx.rng
    cols = [c for c, _ in COLUMNS[("site_a", "vitals")]]
    df = df.copy()
    df["ct"] = _minute(df["charttime"])
    keys = ["patient_id", "encounter_id", "ct", "source"]
    df["_k"] = df.groupby(keys, sort=False, dropna=False).ngroup()
    first = df.drop_duplicates("_k").sort_values("_k").reset_index(drop=True)
    nk = len(first)
    measures = ["hr", "sbp", "dbp", "rr", "spo2", "temp", "pain", "weight"]
    val = {m: np.full(nk, np.nan) for m in measures}
    has = {m: np.zeros(nk, bool) for m in measures}
    rid = {m: np.full(nk, None, dtype=object) for m in measures}
    for m in measures:
        sub = df[df["measure"] == m].drop_duplicates("_k")
        k = sub["_k"].to_numpy()
        val[m][k] = sub["value"].to_numpy(dtype=float)
        has[m][k] = True
        rid[m][k] = sub["row_id"].to_numpy(dtype=object)
    truth_val = {m: val[m].copy() for m in measures}
    imp = {m: (rng.random(nk) < 0.004 * ctx.mess / 0.25) & has[m] & ~np.isnan(val[m]) for m in IMPOSSIBLE_VITALS}
    for m, mk in imp.items():
        truth_val[m][mk] = np.nan
        ctx.count(f"vitals.impossible_{m}", int(mk.sum()))

    def num(m, conv=lambda x: x, dec=0):
        out = np.full(nk, "", dtype=object)
        v = np.where(imp.get(m, np.zeros(nk, bool)), IMPOSSIBLE_VITALS.get(m, np.nan), val[m])
        ok = ~np.isnan(v)
        cv = conv(v)
        out[ok] = [f"{x:.{dec}f}" for x in cv[ok]]
        return out

    hr = num("hr")
    sbp_s, dbp_s = num("sbp"), num("dbp")
    bp = np.where(has["sbp"] | has["dbp"], sbp_s + "/" + dbp_s, "").astype(object)
    rr = num("rr")
    spo2 = num("spo2")
    pct = (rng.random(nk) < ctx.mess) & (spo2 != "")
    spo2 = np.where(pct, spo2 + "%", spo2).astype(object)
    temp = num("temp", lambda c: c * 9 / 5 + 32, 1)  # Fahrenheit (45 C impossible -> 113.0)
    tf = (rng.random(nk) < 0.5 * ctx.mess) & (temp != "")
    temp = np.where(tf, temp + " F", temp).astype(object)
    pain = num("pain")
    p10 = (rng.random(nk) < ctx.mess) & (pain != "")
    pain = np.where(p10, pain + "/10", pain).astype(object)
    in_kg = rng.random(nk) < 0.3
    wkg = num("weight", lambda x: x, 1)
    wlb = num("weight", lambda x: x / 0.45359237, 1)
    weight = np.where(wkg == "", "", np.where(in_kg, wkg + " kg", wlb + " lb")).astype(object)
    ctx.count("vitals.weight_lb", int(((~in_kg) & (wkg != "")).sum()))
    ctx.count("vitals.temp_F", int((temp != "").sum()))
    pid, eid = raw_ids(first, "site_a")
    raw = pd.DataFrame({cols[0]: pid, cols[1]: eid, cols[2]: _fmt_mdy(first["ct"]),
                        cols[3]: ctx.variants(first["source"], CAT_VARIANTS["vital_source"], "site_a"),
                        cols[4]: hr, cols[5]: bp, cols[6]: rr, cols[7]: spo2, cols[8]: temp, cols[9]: pain,
                        cols[10]: weight})
    tr = pd.DataFrame({"patient_id": _tstr(first["patient_id"]), "encounter_id": _tstr(first["encounter_id"]),
                       "charttime": _tstr(first["ct"]), "source": _tstr(first["source"])})
    for m in measures:
        tr[m] = _tstr(pd.Series(np.where(has[m], truth_val[m], np.nan)))
        tr[f"row_id.{m}"] = pd.Series(rid[m], dtype=object)
    return raw, tr


def _vitals_long(df: pd.DataFrame, ctx: _Ctx, raw_ids):
    """site_b: one row per measurement; temp mostly C, weight kg or lb."""
    rng = ctx.rng
    cols = [c for c, _ in COLUMNS[("site_b", "vitals")]]
    nn = len(df)
    m = df["measure"].to_numpy(dtype=object).copy()
    v = df["value"].to_numpy(dtype=float).copy()
    true_v = v.copy()
    unit = np.array([VITAL_UNITS_B[x] for x in m], dtype=object)
    raw_v = _num(v, None)
    tdec = m == "temp"
    tf = tdec & (rng.random(nn) < min(0.5, 2 * ctx.mess))
    raw_v[tdec] = _num(v[tdec], 1)
    raw_v[tf] = _num(v[tf] * 9 / 5 + 32, 1)
    unit[tf] = np.where(rng.random(tf.sum()) < 0.5, "F", "degF")
    unit[tdec & ~tf] = np.where(rng.random((tdec & ~tf).sum()) < 0.7, "C", "Cel")
    wt = m == "weight"
    lb = wt & (rng.random(nn) < 0.3)
    raw_v[wt] = _num(v[wt], 1)
    raw_v[lb] = _num(v[lb] / 0.45359237, 1)
    unit[lb] = np.where(rng.random(lb.sum()) < 0.5, "lb", "lbs")
    imp = (rng.random(nn) < 0.004 * ctx.mess / 0.25) & np.isin(m, list(IMPOSSIBLE_VITALS)) & ~np.isnan(v)
    for i in np.where(imp)[0]:
        x = IMPOSSIBLE_VITALS[m[i]]
        if m[i] == "temp" and unit[i] in ("F", "degF"):
            x = x * 9 / 5 + 32
        if m[i] == "weight" and unit[i] in ("lb", "lbs"):
            x = x / 0.45359237
        raw_v[i] = f"{x:.1f}" if m[i] in ("temp", "weight") else f"{x:.0f}"
        true_v[i] = np.nan
    ctx.count("vitals.impossible_value", int(imp.sum()))
    ctx.count("vitals.temp_F", int(tf.sum()))
    ctx.count("vitals.weight_lb", int(lb.sum()))
    ct = _minute(df["charttime"])
    pid, eid = raw_ids(df, "site_b")
    raw = pd.DataFrame({cols[0]: pid, cols[1]: eid,
                        cols[2]: ctx.variants(m, VITAL_NAMES_B, "site_b", key="vitals.measure"),
                        cols[3]: raw_v, cols[4]: unit, cols[5]: _fmt_site_b(ct, rng),
                        cols[6]: ctx.variants(df["source"], CAT_VARIANTS["vital_source"], "site_b")})
    tr = pd.DataFrame({f: _tstr(df[f]) for f in ("row_id", "patient_id", "encounter_id", "measure", "unit",
                                                  "source")})
    tr["value"] = _tstr(pd.Series(true_v))
    tr["charttime"] = _tstr(ct)
    return raw, tr


def _columns_yaml() -> dict:
    fmt = {"site_a": "%m/%d/%Y %H:%M", "site_b": "%d/%m/%Y %H:%M (+ ~10% '%d %b %Y %H:%M', ~10% ISO 8601 with offset)"}
    out = {}
    for (site, name), cols in COLUMNS.items():
        entry = {"file": f"{name}.csv"}
        if name == "vitals":
            entry["layout"] = "wide" if site == "site_a" else "long"
        entry["columns"] = {c: f for c, f in cols}
        dates = {}
        for c, f in cols:
            if f in ("birth_date",):
                dates[c] = "%m/%d/%Y" if site == "site_a" else "%d/%m/%Y (+ ~10% '%d %b %Y')"
            elif f in ("death_time", "start_time", "end_time", "triage_time", "recorded_time", "order_time",
                       "collect_time", "result_time", "charttime"):
                dates[c] = fmt[site]
        if (site, name, "noted_on") == AMBIGUOUS_COLUMN:
            dates["noted_on"] = ("AMBIGUOUS BY DESIGN: numeric values are '%d/%m/%Y %H:%M' but only occur with "
                                 "day <= 12; values with day > 12 are written as '%d %b %Y %H:%M'. A normalizer "
                                 "must flag this column, not guess.")
        entry["date_formats"] = dates
        notes = {}
        if site == "site_b" and name == "patients":
            notes["pt_age"] = "age in years on 2025-01-01; not a contract field"
        if name == "vitals" and site == "site_a":
            notes.update({"Temp": "degF", "Weight": "'<x> lb' or '<x> kg'", "BP": "'sbp/dbp'; a missing part is blank"})
        if name == "labs":
            notes["values"] = "'<x'/'>x' = reporting limit (censored); 'pending'/'see note' = no result"
            if site == "site_b":
                notes["units"] = {k: v[0] for k, v in SITE_B_ALT_UNITS.items()}
        if notes:
            entry["notes"] = notes
        out.setdefault(site, {})[name] = entry
    return out


_README = """# Truth key for the synthetic messy extract (SCORING ONLY)

The normalizer must never read this folder. It exists so a normalizer can be scored against what the
raw files really mean. Synthetic data only. mess_rate = {mess_rate}.

## Files
- `columns.yaml`: for each site and file, raw column -> contract field. Special targets:
  `split:sbp/dbp` (BP "120/80"), `measure:<m>` (a wide-vitals column holding measure <m>),
  `combined:ref_low/ref_high` (RefRange "4.0-11.0"), `null` (not a contract field, e.g. `pt_age`).
  Also lists the true date format of every date column and the layout of vitals (wide/long).
- `values.parquet`: one row per (site, file, line, field). `line` = 1-based data line in the CSV
  (raw row_id = "<site>:<file>:<line>"). `true_value` = the contract value as a string
  (datetimes "YYYY-MM-DD HH:MM:SS", numbers in contract units; null = should be null).
  - `field = row_id`: the row_id of the same row in the CLEAN output of the same seed
    (`generate.py --seed S` -> `syn:<table>:<n>`). Wide vitals (site_a) use `row_id.<measure>` and
    value fields named by measure (`hr`, `sbp`, ..., `weight`).
  - diagnoses carry `dx_group`, `icd_code` (no dot, upper case) and `dx_role`.
  - medications carry `drug_name` (generic) and `drug_class`.
- `duplicates.csv`: the same person under two raw ids (one per site). `conflicting_fields` lists what
  disagrees (birth_date). Duplicates must be flagged, never auto-merged.
- `summary.json`: row counts and how many values of each kind of messiness were produced.

## Scoring notes
- Datetimes: raw files carry minutes, so truth is minute resolution (seconds of the clean data are
  dropped; an exact 00:00 is written and scored as 00:01). site_b ISO values carry a tz offset or Z;
  truth is local (America/New_York) naive time.
- Unit round trips (glucose mmol/L, creatinine/bilirubin umol/L, d-dimer ug/mL, temp F, weight lb) lose
  precision: compare numbers with a tolerance (e.g. 1% or 0.1 absolute).
- Censored values ("<3", ">35000") sit at the generator's reporting limit: truth = the limit.
- "pending"/"see note" lab values: truth value is null (and result_time is null).
- Impossible values (HR 400, temp 45 C / 113 F, SpO2 150, weight 900 kg, K 45, glucose 9999, Hgb 0): truth
  value is null (the normalizer should null and flag them, not clip).
- Unmappable free text ("liver crash", "water pill", "Chem misc", ...) keeps the underlying true value
  in the truth key; sending such rows to review/unmapped is the expected behaviour.
- Duplicate person rows: truth of birth_date is what that site recorded (the conflict is real);
  patient_id truth is the shared clean id.
- Exact duplicate lab lines map to the same clean row_id.
- Date ambiguity: every date column has plenty of unambiguous values (day > 12) to infer its format
  EXCEPT `site_b/complications.csv: noted_on`, whose numeric values are all ambiguous by design.
"""
