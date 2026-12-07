# Data contract

> GENERATED from `src/ma685/contract/spec.py` by `python -m ma685 export-contract`. Do not edit by hand.

All model code reads ONLY these tables. `load_raw()` in `src/ma685/io/adapter.py` maps any source
(synthetic, a public stand-in, the real extract) onto them. When real data arrives, only the adapter changes.

**Conventions**
- Tidy/long tables keyed by `patient_id`, and by `encounter_id` where relevant.
- Timestamps are timezone-naive in ONE local time zone. The adapter converts.
- Categorical fields use the listed vocabularies. Unmapped source values become `unknown`/`other`
  in lenient mode and are counted in the data-quality report.
- **known_time**: every feature-bearing row has a time at which it became available. The leakage
  guard keeps a row for an index event only if `known_time < cutoff` (strictly before). Rows whose
  known_time is missing are treated as never available.
- Columns marked LABEL/CENSORING ONLY never become features.

**Assumptions to confirm with the real data** are marked ASSUMPTION.


## `patients`  (1. Demographics)

One row per patient. Static demographics. Values as recorded most recently.

- **known_time rule:** Treated as known at every cutoff (static). ASSUMPTION: demographics are not back-filled from later encounters in a way that encodes outcomes.
- **key:** `patient_id`
- **label/censoring only (never features):** death_time

| field | type | units | allowed values / range | nullable | description |
|---|---|---|---|---|---|
| `patient_id` | str |  |  | no | Stable pseudonymous patient identifier. |
| `birth_date` | datetime |  |  | yes | Date of birth (may be shifted for de-identification). |
| `sex` | str |  | female, male, other, unknown | no | Administrative sex. |
| `race` | str |  | white, black, asian, other, unknown | no | Self-reported race (collapsed). |
| `ethnicity` | str |  | hispanic, not_hispanic, unknown | no | Self-reported ethnicity. |
| `language` | str |  | english, spanish, other, unknown | no | Preferred language. |
| `insurance` | str |  | medicare, medicaid, private, self_pay, other, unknown | no | Primary payer. |
| `marital_status` | str |  | single, married, divorced, widowed, unknown | no | Marital status. |
| `death_time` | datetime |  |  | yes | Date/time of death if known. LABEL/CENSORING ONLY. |

## `encounters`  (7. Prior visits (and index events))

One row per encounter. ED visits, inpatient admissions, outpatient visits. Index events for both tasks come from this table. Prior-visit features are derived from it.

- **known_time rule:** As a PRIOR visit: known at end_time (the visit is counted once it is finished). For the CURRENT visit, triage fields are known at triage_time and all other fields are known at end_time.
- **key:** `encounter_id`

| field | type | units | allowed values / range | nullable | description |
|---|---|---|---|---|---|
| `encounter_id` | str |  |  | no | Encounter identifier (ED visit, admission, or outpatient visit). |
| `patient_id` | str |  |  | no | Stable pseudonymous patient identifier. |
| `encounter_type` | str |  | ed, inpatient, outpatient | no | Encounter type. |
| `start_time` | datetime |  |  | no | ED arrival, admission time, or outpatient visit time. |
| `end_time` | datetime |  |  | yes | ED departure or hospital discharge. Null if still open. |
| `triage_time` | datetime |  |  | yes | ED triage completion time (ED only). |
| `acuity` | int | ESI level | 1-5 | yes | Emergency Severity Index, 1 = most urgent (ED only). |
| `chief_complaint` | str |  | chest_pain, dyspnea, abdominal_pain, fever, fall_injury, altered_mental_status, weakness, other, unknown | yes | Chief complaint, mapped to a small vocabulary (ED only). |
| `ed_disposition` | str |  | admitted, discharged, transferred, left_without_being_seen, died, other | yes | ED disposition (ED only). LABEL for ed_admit_triage. |
| `admission_type` | str |  | emergency, urgent, elective, other | yes | Admission type (inpatient only). 'elective' = planned. |
| `discharge_disposition` | str |  | home, home_health, snf, rehab, ama, transfer, hospice, died, other | yes | Discharge disposition (inpatient only). |
| `linked_ed_encounter_id` | str |  |  | yes | ED visit this admission came from (inpatient only). |

## `diagnoses`  (2. Diagnoses)

One row per coded diagnosis per encounter.

- **known_time rule:** recorded_time if present, else the encounter end_time, plus a configurable coding_lag (ASSUMPTION: final billing codes are assigned after discharge; default lag 0 days, review with real data).
- **key:** `encounter_id`, `icd_code`

| field | type | units | allowed values / range | nullable | description |
|---|---|---|---|---|---|
| `patient_id` | str |  |  | no | Stable pseudonymous patient identifier. |
| `encounter_id` | str |  |  | no | Encounter identifier (ED visit, admission, or outpatient visit). |
| `icd_code` | str |  |  | no | ICD code without dot, upper case (e.g. I509). |
| `icd_version` | int |  | 9, 10 | no | ICD version. |
| `seq_num` | int |  | 1-99 | yes | Diagnosis sequence; 1 = principal. |
| `recorded_time` | datetime |  |  | yes | When the code was entered, if known. |

## `labs`  (3. Lab results)

One row per lab result. Includes triage (point-of-care or protocol) labs and labs ordered later in the visit. Order, collect and result times are all kept because the leakage guard needs result_time.

- **known_time rule:** result_time. A lab ORDERED before the cutoff but RESULTED after it is NOT available. Rows with a missing result_time are dropped from features.

| field | type | units | allowed values / range | nullable | description |
|---|---|---|---|---|---|
| `patient_id` | str |  |  | no | Stable pseudonymous patient identifier. |
| `encounter_id` | str |  |  | yes | Encounter the row belongs to, if any. |
| `lab_code` | str |  | wbc, hgb, plt, sodium, potassium, bicarbonate, bun, creatinine, glucose, lactate, troponin, albumin | no | Harmonized lab code. |
| `loinc` | str |  |  | yes | LOINC code if available. |
| `value` | float |  |  | yes | Numeric result in the contract unit (see units). |
| `unit` | str |  |  | no | Unit after harmonization. Contract units: wbc 10^3/uL, hgb g/dL, plt 10^3/uL, sodium/potassium/bicarbonate mmol/L, bun mg/dL, creatinine mg/dL, glucose mg/dL, lactate mmol/L, troponin ng/L, albumin g/dL. |
| `ref_low` | float |  |  | yes | Lower reference limit. |
| `ref_high` | float |  |  | yes | Upper reference limit. |
| `abnormal_flag` | str |  | low, normal, high, critical | yes | Source abnormal flag. |
| `lab_context` | str |  | triage, ordered, outpatient | no | triage = drawn under a triage protocol, ordered = ordered later by a clinician, outpatient = outside an ED/inpatient visit. |
| `order_time` | datetime |  |  | yes | When the lab was ordered. |
| `collect_time` | datetime |  |  | yes | Specimen collection time. |
| `result_time` | datetime |  |  | yes | When the result was available. KNOWN TIME. |

## `vitals`  (4. Vital signs)

One row per vital-sign measurement.

- **known_time rule:** charttime.

| field | type | units | allowed values / range | nullable | description |
|---|---|---|---|---|---|
| `patient_id` | str |  |  | no | Stable pseudonymous patient identifier. |
| `encounter_id` | str |  |  | no | Encounter identifier (ED visit, admission, or outpatient visit). |
| `measure` | str |  | hr, sbp, dbp, rr, spo2, temp, pain | no | Vital sign. |
| `value` | float |  |  | yes | Value in contract units: hr /min, sbp/dbp mmHg, rr /min, spo2 %, temp degC, pain 0-10. |
| `unit` | str |  |  | no | Unit after harmonization. |
| `source` | str |  | triage, repeat | no | triage = taken at triage. repeat = later in the visit. |
| `charttime` | datetime |  |  | yes | Measurement time. KNOWN TIME. |

## `medications`  (5. Medications)

One row per medication record. home = pre-admission med list or reconciliation. ordered/administered = during the encounter. discharge = discharge prescriptions.

- **known_time rule:** recorded_time (when the record was entered, not the start of therapy).

| field | type | units | allowed values / range | nullable | description |
|---|---|---|---|---|---|
| `patient_id` | str |  |  | no | Stable pseudonymous patient identifier. |
| `encounter_id` | str |  |  | yes | Encounter the row belongs to, if any. |
| `drug_name` | str |  |  | no | Generic drug name, lower case. |
| `drug_class` | str |  | anticoagulant, antiplatelet, insulin, oral_hypoglycemic, opioid, benzodiazepine, antipsychotic, antidepressant, diuretic, beta_blocker, ace_arb, statin, corticosteroid, immunosuppressant, antibiotic, bronchodilator, ppi, other | no | Therapeutic class (harmonized). |
| `source` | str |  | home, ordered, administered, discharge | no | Record type. |
| `start_time` | datetime |  |  | yes | Therapy start, if known. |
| `end_time` | datetime |  |  | yes | Therapy end, if known. |
| `recorded_time` | datetime |  |  | yes | When the record was entered. KNOWN TIME. |

## `allergies`  (6. Allergies and prior complications)

One row per documented allergy.

- **known_time rule:** recorded_time.

| field | type | units | allowed values / range | nullable | description |
|---|---|---|---|---|---|
| `patient_id` | str |  |  | no | Stable pseudonymous patient identifier. |
| `allergen` | str |  |  | no | Allergen name, lower case. |
| `allergen_type` | str |  | drug, food, environmental, other | no | Allergen category. |
| `reaction` | str |  |  | yes | Reaction text, if recorded. |
| `severity` | str |  | mild, moderate, severe, unknown | no | Severity. |
| `recorded_time` | datetime |  |  | yes | When documented. KNOWN TIME. |

## `complications`  (6. Allergies and prior complications)

One row per documented complication or adverse event during an encounter.

- **known_time rule:** recorded_time.

| field | type | units | allowed values / range | nullable | description |
|---|---|---|---|---|---|
| `patient_id` | str |  |  | no | Stable pseudonymous patient identifier. |
| `encounter_id` | str |  |  | no | Encounter identifier (ED visit, admission, or outpatient visit). |
| `complication` | str |  | aki, sepsis, fall, pressure_injury, vte, delirium, cdiff, surgical_site_infection, adverse_drug_event, other | no | Complication category. |
| `recorded_time` | datetime |  |  | yes | When documented. KNOWN TIME. |
