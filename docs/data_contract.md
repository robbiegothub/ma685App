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


## Label definitions

### dx_check (primary task, round 2): does the chart support the proposed diagnosis?
- **Index event:** an adult ED visit with an INITIAL diagnosis (`diagnoses.dx_role = initial`; the row with the
  lowest `seq_num`, a missing `seq_num` counts as 1).
- **Proposed diagnosis:** that initial diagnosis, mapped to its modeling group (`dx_group`). It is NEVER a
  model input. It is only compared with the model output.
- **Cutoff (when the RN checks):** the initial diagnosis `recorded_time`. Features use rows with
  `known_time < cutoff` (strict).
- **Ground truth ("confirmed final diagnosis"):** if the visit led to an admission
  (`encounters.linked_ed_encounter_id`), the admission's `final_principal` diagnosis; otherwise the ED
  visit's own `final_principal` diagnosis. If an admitted visit's admission has no final principal
  diagnosis, the ED final principal is used. Mapped to `dx_group`, then to one of the N target classes in
  `config/diagnosis_targets.yaml` or `other`.
- **Excluded:** died in the ED, left without being seen, no final principal diagnosis on either the
  admission or the ED visit, no initial diagnosis, or an initial diagnosis without a `recorded_time`.
- **App vs training cutoff:** in training the cutoff is the initial diagnosis time; in the app it is
  `check_time` (default: now). RN-entered rows without a time are treated as known just before `check_time`
  (provenance method `assumed_time`), so they are used rather than silently dropped. Exception: history
  (problem-list) items without a date are assumed to predate the visit and are flagged for review.
- **RN entry uses the training timing rules** (`normalize/record.py`): a known-time value given as a date
  only counts as the end of that day (23:59:59), as in `quality/clean.py`; labs and non-home medications
  dated before arrival are previous data (prior visit or no encounter), not this visit's values; medications
  ordered, given or prescribed during this visit are not used (treatment follows the working diagnosis); a
  history item in the proposed diagnosis group is used only if dated before this visit; a prior visit on the
  same day as this visit is not used. A proposal with negation, rule-out, history or conflicting wording, or
  naming more than one diagnosis, gets no agreement level until confirmed.
- **Cutoff sanity:** the initial diagnosis time must fall inside the ED visit [arrival, departure]; a
  date-only initial time (no clock time) is not usable as a cutoff and the visit is excluded.
- **Problem-list rows recorded at or after ED arrival** are not features for dx_check (they can echo the
  working diagnosis).
- **Unmappable finals:** a final diagnosis that cannot be mapped to a group (no usable code or text match)
  is skipped; an admitted visit then falls back to the ED final; if neither maps, the visit is excluded.
- **Never features:** any diagnosis row of the index ED visit or its linked admission (initial, final,
  secondary, or problem-list rows attached to those encounters), whatever its timestamp says.
- **ASSUMPTION / label noise:** final diagnoses reflect coding practice and later information; they are
  "confirmed final diagnosis", not ground-truth disease. Initial and final groups disagree in roughly
  15-25% of ED visits (the synthetic generator uses about 20%). Agreement is reported among IN-SCOPE
  visits (proposed group is a modeled class), with the out-of-scope share reported separately.

### ed_admit_triage and readmit30_discharge (secondary tasks, round 1)
See `config/tasks.yaml`: ED disposition = admitted at triage + 60 min; unplanned (non-elective)
readmission within 30 days of discharge.

## Tables

## `patients`  (1. Demographics)

One row per patient. Static demographics. Values as recorded most recently.

- **known_time rule:** Treated as known at every cutoff (static). ASSUMPTION: demographics are not back-filled from later encounters in a way that encodes outcomes.
- **key:** `patient_id`
- **label/censoring only (never features):** death_time

| field | type | units | allowed values / range | nullable | description |
|---|---|---|---|---|---|
| `row_id` | str |  |  | yes | Stable row identifier assigned by the adapter/normalizer; links the row to its normalization provenance. Unique within the table when present. |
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
| `row_id` | str |  |  | yes | Stable row identifier assigned by the adapter/normalizer; links the row to its normalization provenance. Unique within the table when present. |
| `encounter_id` | str |  |  | no | Encounter identifier (ED visit, admission, or outpatient visit). |
| `patient_id` | str |  |  | no | Stable pseudonymous patient identifier. |
| `encounter_type` | str |  | ed, inpatient, outpatient | no | Encounter type. |
| `start_time` | datetime |  |  | no | ED arrival, admission time, or outpatient visit time. |
| `end_time` | datetime |  |  | yes | ED departure or hospital discharge. Null if still open. |
| `triage_time` | datetime |  |  | yes | ED triage completion time (ED only). |
| `acuity` | int | ESI level | 1-5 | yes | Emergency Severity Index, 1 = most urgent (ED only). |
| `chief_complaint` | str |  | chest_pain, dyspnea, abdominal_pain, fever, fall_injury, altered_mental_status, weakness, syncope, urinary_symptoms, skin_infection, gi_bleeding, nausea_vomiting, hyperglycemia, other, unknown | yes | Chief complaint, mapped to a small vocabulary (ED only). |
| `ed_disposition` | str |  | admitted, discharged, transferred, left_without_being_seen, died, other | yes | ED disposition (ED only). LABEL for ed_admit_triage. |
| `admission_type` | str |  | emergency, urgent, elective, other | yes | Admission type (inpatient only). 'elective' = planned. |
| `discharge_disposition` | str |  | home, home_health, snf, rehab, ama, transfer, hospice, died, other | yes | Discharge disposition (inpatient only). |
| `linked_ed_encounter_id` | str |  |  | yes | ED visit this admission came from (inpatient only). |

## `diagnoses`  (2. Diagnoses)

One row per diagnosis. dx_role says what it is: the INITIAL (working) diagnosis given during an ED visit, the FINAL principal/secondary diagnosis of an encounter, or a PROBLEM_LIST (history) entry. Free text is kept in dx_text; the normalizer fills icd_code/concept_id/dx_group from the vocabulary (data/vocab/diagnoses.csv).

- **known_time rule:** recorded_time if present, else the encounter end_time, plus a configurable coding_lag (ASSUMPTION: final billing codes are assigned after discharge; default lag 0 days, review with real data). Diagnoses of the INDEX encounter (any role) are never features for any task; for dx_check they are the target (final) and the thing being checked (initial).
- **key:** `row_id`

| field | type | units | allowed values / range | nullable | description |
|---|---|---|---|---|---|
| `row_id` | str |  |  | yes | Stable row identifier assigned by the adapter/normalizer; links the row to its normalization provenance. Unique within the table when present. |
| `patient_id` | str |  |  | no | Stable pseudonymous patient identifier. |
| `encounter_id` | str |  |  | yes | Encounter the row belongs to, if any. |
| `dx_role` | str |  | initial, final_principal, final_secondary, problem_list | no | initial / final_principal / final_secondary / problem_list. |
| `dx_text` | str |  |  | yes | Diagnosis as written in the source (raw text), if any. |
| `concept_id` | str |  |  | yes | Vocabulary concept (data/vocab/diagnoses.csv), if matched. |
| `dx_group` | str |  |  | yes | Modeling group of the concept (e.g. chronic_liver_disease), if matched. |
| `icd_code` | str |  |  | yes | ICD code without dot, upper case (e.g. I509). Null if the text could not be coded (it is then in the review queue). |
| `icd_version` | int |  | 9, 10 | yes | ICD version. |
| `seq_num` | int |  | 1-99 | yes | Diagnosis sequence; 1 = principal. |
| `recorded_time` | datetime |  |  | yes | When the code was entered, if known. |

## `labs`  (3. Lab results)

One row per lab result. Includes triage (point-of-care or protocol) labs and labs ordered later in the visit. Order, collect and result times are all kept because the leakage guard needs result_time.

- **known_time rule:** result_time. A lab ORDERED before the cutoff but RESULTED after it is NOT available. Rows with a missing result_time are dropped from features.

| field | type | units | allowed values / range | nullable | description |
|---|---|---|---|---|---|
| `row_id` | str |  |  | yes | Stable row identifier assigned by the adapter/normalizer; links the row to its normalization provenance. Unique within the table when present. |
| `patient_id` | str |  |  | no | Stable pseudonymous patient identifier. |
| `encounter_id` | str |  |  | yes | Encounter the row belongs to, if any. |
| `lab_code` | str |  | wbc, hgb, plt, sodium, potassium, bicarbonate, bun, creatinine, glucose, lactate, troponin, albumin, bnp, d_dimer, lipase, bilirubin, inr | no | Harmonized lab code. |
| `loinc` | str |  |  | yes | LOINC code if available. |
| `value` | float |  |  | yes | Numeric result in the contract unit (see units). |
| `unit` | str |  |  | no | Unit after harmonization. Contract units: wbc 10^3/uL, hgb g/dL, plt 10^3/uL, sodium/potassium/bicarbonate mmol/L, bun mg/dL, creatinine mg/dL, glucose mg/dL, lactate mmol/L, troponin ng/L, albumin g/dL, bnp pg/mL, d_dimer ng/mL FEU, lipase U/L, bilirubin mg/dL (total), inr ratio. |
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
| `row_id` | str |  |  | yes | Stable row identifier assigned by the adapter/normalizer; links the row to its normalization provenance. Unique within the table when present. |
| `patient_id` | str |  |  | no | Stable pseudonymous patient identifier. |
| `encounter_id` | str |  |  | no | Encounter identifier (ED visit, admission, or outpatient visit). |
| `measure` | str |  | hr, sbp, dbp, rr, spo2, temp, pain, weight | no | Vital sign. |
| `value` | float |  |  | yes | Value in contract units: hr /min, sbp/dbp mmHg, rr /min, spo2 %, temp degC, pain 0-10, weight kg. |
| `unit` | str |  |  | no | Unit after harmonization. |
| `source` | str |  | triage, repeat | no | triage = taken at triage. repeat = later in the visit. |
| `charttime` | datetime |  |  | yes | Measurement time. KNOWN TIME. |

## `medications`  (5. Medications)

One row per medication record. home = pre-admission med list or reconciliation. ordered/administered = during the encounter. discharge = discharge prescriptions.

- **known_time rule:** recorded_time (when the record was entered, not the start of therapy).

| field | type | units | allowed values / range | nullable | description |
|---|---|---|---|---|---|
| `row_id` | str |  |  | yes | Stable row identifier assigned by the adapter/normalizer; links the row to its normalization provenance. Unique within the table when present. |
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
| `row_id` | str |  |  | yes | Stable row identifier assigned by the adapter/normalizer; links the row to its normalization provenance. Unique within the table when present. |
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
| `row_id` | str |  |  | yes | Stable row identifier assigned by the adapter/normalizer; links the row to its normalization provenance. Unique within the table when present. |
| `patient_id` | str |  |  | no | Stable pseudonymous patient identifier. |
| `encounter_id` | str |  |  | yes | Encounter the row belongs to, if any. |
| `complication` | str |  | aki, sepsis, fall, pressure_injury, vte, delirium, cdiff, surgical_site_infection, adverse_drug_event, other | no | Complication category. |
| `recorded_time` | datetime |  |  | yes | When documented. KNOWN TIME. |

## `provenance`  (Normalization provenance)

One row per normalized field value. status: auto = accepted automatically (confidence >= auto threshold); review = sent to the review queue (kept, used with a warning); unmapped = no candidate found (kept as raw text, not used as a coded value); rejected = reviewer rejected the match; confirmed = reviewer confirmed it.

- **known_time rule:** Not a feature table.
- **key:** `table`, `row_id`, `field`

| field | type | units | allowed values / range | nullable | description |
|---|---|---|---|---|---|
| `table` | str |  |  | no | Contract table the value belongs to. |
| `row_id` | str |  |  | no | row_id of the normalized row. |
| `field` | str |  |  | no | Contract field name. |
| `raw_value` | str |  |  | yes | Value as it appeared in the source (stringified). |
| `normalized_value` | str |  |  | yes | Value written to the contract table (stringified). |
| `method` | str |  |  | no | How it was normalized, e.g. exact, abbreviation, synonym, icd_pattern, fuzzy, unit_conversion, date_format:%m/%d/%Y, bp_split, censored, column_map. |
| `confidence` | float |  | 0.0-1.0 | no | 0-1 match confidence. |
| `status` | str |  | auto, review, unmapped, rejected, confirmed | no | Decision status. |
| `source` | str |  |  | yes | Source/site and raw column the value came from. |
