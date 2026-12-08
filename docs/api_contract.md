# HTTP API contract (v1 + round 2), for the front-end team

> **Research prototype for MA685 coursework. Not for clinical use.** Every response carries this text in
> the `X-MA685-Disclaimer` header, and the predict, explain and health bodies include it as `disclaimer`. Show it in the UI.
> `/check-diagnosis` bodies carry a longer decision-support disclaimer (see [Round 2](#round-2-diagnosis-check-primary-feature)).

**Primary feature (round 2):** `POST /check-diagnosis`, plus the helpers `GET /vocab/search` and
`POST /normalize/preview`. Jump to [Round 2](#round-2-diagnosis-check-primary-feature). The round-1 risk
endpoints (`/predict`, `/explain`) are unchanged.

- Source of truth: `src/ma685/api/schemas.py` (round 1) and `src/ma685/api/dx_schemas.py` (round 2), Pydantic v2.
- JSON Schemas: `docs/api_schemas/<Model>.json` plus `docs/api_schemas/openapi.json`. Generate client types from these files.
  - Regenerate with `python -m ma685 export-schemas`. A test fails if these files are out of date.
- Interactive docs while the server runs: `http://127.0.0.1:8000/docs` (Swagger) and `/redoc`.
- Example fixtures: `src/ma685/api/mocks/*.json`. All data in them is synthetic.

## Base URL and running the mock server

- Base URL (local dev): `http://127.0.0.1:8000`. Endpoints have no prefix in v1.
- Mock mode serves fixtures, so no trained models are needed (PowerShell, from the repo root):
  ```powershell
  $env:MA685_MOCK=1; .\.venv\Scripts\python.exe -m ma685 serve
  # or: .\.venv\Scripts\python.exe -m ma685 serve --mock --host 127.0.0.1 --port 8000
  # or: $env:MA685_MOCK=1; .\.venv\Scripts\python.exe -m uvicorn ma685.api.app:app --port 8000
  ```
- Model mode: run without `MA685_MOCK`. The server loads trained models through `ModelService`.
  - If loading fails, it logs a warning and falls back to mocks. Check `GET /health`: `mode` is `"mock"` or `"model"`.
- CORS allows `http://localhost:{3000,5173,8501}` and `http://127.0.0.1:{3000,5173,8501}`.
- Content type: `application/json`, UTF-8.
- Timestamps: ISO 8601 **without a timezone offset** (`2026-03-14T08:52:00`), in the hospital's local time.
  - Round 1 (`PatientRecord` in `/predict`): request timestamps with an offset (`Z`, `+01:00`) are still rejected with 422. Do not send `Date.toISOString()` output as-is.
  - Round 2 (the RN entry in `/check-diagnosis` and `/normalize/preview`): date strings are free text. Offsets ARE accepted there and converted to local time. Other accepted forms: `MM/DD/YYYY`, `DD/MM/YYYY`, `12 Mar 2023 14:05`, with or without a time.
  - Responses always use naive local ISO times.

## Tasks and models

| task | index event | prediction time (cutoff) | outcome |
|---|---|---|---|
| `ed_admit_triage` | ED visit | triage time + 60 min | admitted to hospital from this ED visit |
| `readmit30_discharge` | inpatient stay | discharge time | unplanned readmission within 30 days |

- Models: `logreg`, `rf`, `lgbm`, `ebm`. Each task has exactly one default model (`is_default: true` in `/models`).
  - The default is used when `model` is omitted.

## Semantics (read before building the UI)

- **probability**: a *calibrated* probability (0 to 1) of the outcome. It can be shown as a percentage.
- **threshold**: the model's decision threshold, chosen on out-of-fold training predictions (see `threshold_policy`).
- **risk_category** (computed by the server; do not recompute it):
  - `high`: probability >= threshold
  - `moderate`: 0.5 × threshold <= probability < threshold
  - `low`: probability < 0.5 × threshold
- **cutoff / leakage guard**: the model may only use data that was available at prediction time.
  - Each row has a `known_time`, for example `result_time` for labs, `charttime` for vitals and `recorded_time` for meds, allergies and complications.
    - Diagnoses: `recorded_time`, otherwise the end_time of the diagnosis's encounter.
    - Prior encounters: their `end_time`.
  - Rows with `known_time >= cutoff_time`, or with no known_time, are **ignored**. This is the same rule used in training. Without it, the model would see "future" data (for example a troponin resulted after the cutoff) and the scores would look better than they are.
  - `n_rows_ignored_after_cutoff` reports, per group, how many submitted or stored rows were dropped. Show it so users understand why entered data did not change the score.
  - So always send `result_time`, `charttime` and `recorded_time`. Rows without them are ignored.
  - The current encounter's triage fields (`triage_time`, `acuity`, `chief_complaint`) count as known at triage. Its other fields (`end_time`, dispositions) count as known at `end_time`.
    - For the ED task, those other fields are therefore not used.
- **missing_feature_groups**: groups with zero usable rows before the cutoff. Their features are treated as missing.
  - For `allergies` and `complications`, no rows is often normal.
- **explanation**: a local explanation of the *uncalibrated* model output.
  - `scale`: `"logodds"` for logreg, lgbm and ebm; `"probability"` for rf (TreeSHAP on the predicted probability). `base_value` and each `contribution` use this unit.
  - `method`: `linear` (logreg), `treeshap` (rf, lgbm), `ebm` (ebm).
  - `base_value` + the sum of ALL feature contributions = the uncalibrated model output. `top_features` holds only the top_k features, sorted by |contribution| in descending order.
  - The contributions explain direction and relative size, but **they do not sum exactly to the calibrated `probability`**. Calibration is a separate monotone step. Do not display them as "percentage points of risk".
  - `direction` is `increases_risk` if contribution > 0, `decreases_risk` if < 0.
  - `feature` is the model-input name after one-hot encoding (for example `chief_complaint_dyspnea`, `lab_lactate_last`, `vital_sbp_min`, `n_prior_ed_365d`, `charlson_score`, `age`, `acuity`). Use `display_name` for labels.
  - `value` is number, string or null (null = missing). One-hot features are 0/1.
  - Contributions do not compare across models with different `scale`.
- Mock mode only:
  - The probability is a deterministic hash of the input. The same input always gives the same number, and different inputs give different numbers.
  - The explanation is a fixed example and does not match the hashed probability.

## Endpoints

### `GET /health`
- 200 → `HealthResponse`
  ```json
  {"status": "ok", "version": "0.1.0", "mode": "mock", "run_id": null,
   "disclaimer": "Research prototype for MA685 coursework. Not for clinical use.",
   "dx_mode": "mock", "dx_run_id": null}
  ```
- `status`: `ok` | `degraded`. `run_id`: the trained-model run being served, or null in mock mode.
- `dx_mode` (round 2): what serves `/check-diagnosis`, either `model` or `mock`. It can be `mock` while `mode` is `model`, when the binary models are trained but no dx_check run exists yet (or the normalizer/decision packages are missing). Show a "demo data" banner when `dx_mode` is `mock`. `dx_run_id`: the dx_check run, or null.

### `GET /models`
- Query: `task` (optional; `ed_admit_triage` | `readmit30_discharge` | `dx_check`).
- 200 → `ModelInfo[]`. Unfiltered it lists **all three tasks** (12 entries in mock mode: 3 tasks × 4 models). 422 if `task` is invalid.
- dx_check entries (round 2, additive fields):
  - `metrics`: the binary fields (`auroc` ... `specificity`) are `null`. The dx fields are filled instead: `top1_acc`, `top3_acc`, `macro_auroc`, `agreement_auroc`, `alert_rate_when_correct`, `flag_rate_when_incorrect`, `precision_well_supported`. They are measured on test_random.
  - `threshold` = the `well_supported` threshold. `agreement_thresholds` = `{well_supported, uncertain, derived_on}`.
  - `classes` = the modeled target groups plus `other`. A proposed diagnosis is "in scope" only if its group is one of these, other than `other`.
  - `is_default`: the best model by **out-of-fold** `top1_acc`, with ties broken by OOF `agreement_auroc`. Test metrics are never used to choose it.
  - Binary entries always have the five binary metrics. `agreement_thresholds` and `classes` are null for them.
  ```json
  [{"task": "ed_admit_triage", "model": "lgbm",
    "model_version": "mock-20261201-090000/ed_admit_triage__lgbm",
    "trained_at": "2026-12-01T09:00:00", "data_source": "synthetic",
    "metrics": {"auroc": 0.846, "auprc": 0.702, "brier": 0.139, "sensitivity": 0.792, "specificity": 0.733},
    "threshold": 0.35, "threshold_policy": "max_youden_oof",
    "n_features": 44, "features": ["age", "sex_male", "...", "lab_lactate_last", "vital_sbp_min", "..."],
    "is_default": true}]
  ```
- `metrics` are point estimates on the held-out `test_random` split. Sensitivity and specificity are measured at `threshold`.

### `POST /predict`
- Body: `PredictRequest`. Provide **exactly one** of:
  - `encounter_id`: score an index encounter already in the loaded dataset. `index_time` is not allowed here; the server takes it from the dataset.
  - `patient` + `index_time`: score new data.
    - `ed_admit_triage`: `index_time` = triage time; cutoff = index_time + 60 min.
    - `readmit30_discharge`: `index_time` = discharge time; cutoff = index_time.
- Other fields:
  - `task` (required)
  - `model` (optional, default per task)
  - `request_id` (optional; echoed back, generated if omitted)
  - `include_explanation` (default false)
  - `top_k` (1-50, default 5)
- Unknown fields are rejected with 422 at every level, so typos fail loudly.
- `patient` (`PatientRecord`) uses the same tables, field names and vocabularies as `docs/data_contract.md`:
  - `demographics`: one patients row. `patient_id` is optional; `death_time` is not accepted.
  - `current_encounter`: one encounters row. `encounter_type` must be `ed` for the ED task and `inpatient` for readmission. `encounter_id` is optional.
  - `prior_encounters`: encounters rows. `encounter_id` is required here because diagnoses link to it.
  - `diagnoses`, `labs`, `vitals`, `medications`, `allergies`, `complications`: lists of contract rows.
    - `patient_id` is optional everywhere.
    - A null `encounter_id` on a diagnosis, vital or complication means "the current encounter".
  - Categorical values must come from the contract vocabularies (enums in the JSON Schema). Values are in contract units; for example lactate is mmol/L and temperature is degC.
- Example request (full version in `src/ma685/api/mocks/request_predict_patient_ed.json`):
  ```json
  {
    "task": "ed_admit_triage", "model": "lgbm", "request_id": "fe-demo-001",
    "index_time": "2026-03-14T08:52:00", "include_explanation": true, "top_k": 3,
    "patient": {
      "demographics": {"birth_date": "1948-02-11T00:00:00", "sex": "female", "race": "white",
                       "ethnicity": "not_hispanic", "language": "english", "insurance": "medicare",
                       "marital_status": "widowed"},
      "current_encounter": {"encounter_type": "ed", "start_time": "2026-03-14T08:31:00",
                            "triage_time": "2026-03-14T08:52:00", "acuity": 2, "chief_complaint": "dyspnea"},
      "prior_encounters": [{"encounter_id": "ENC-OLD-IP-1", "encounter_type": "inpatient",
                            "start_time": "2025-11-02T14:10:00", "end_time": "2025-11-07T11:00:00"}],
      "diagnoses": [{"encounter_id": "ENC-OLD-IP-1", "icd_code": "I509", "icd_version": 10, "seq_num": 1}],
      "labs": [{"lab_code": "lactate", "value": 3.4, "unit": "mmol/L", "lab_context": "triage",
                "result_time": "2026-03-14T09:20:00"},
               {"lab_code": "troponin", "value": 41.0, "unit": "ng/L", "lab_context": "ordered",
                "result_time": "2026-03-14T10:15:00"}],
      "vitals": [{"measure": "sbp", "value": 96, "unit": "mmHg", "source": "triage",
                  "charttime": "2026-03-14T08:50:00"}],
      "medications": [{"drug_name": "apixaban", "drug_class": "anticoagulant", "source": "home",
                       "recorded_time": "2025-11-07T10:00:00"}],
      "allergies": [], "complications": []
    }
  }
  ```
  - The troponin is resulted at 10:15, after the 09:52 cutoff, so it is ignored and counted in `n_rows_ignored_after_cutoff.labs`.
- Short form: `{"task": "ed_admit_triage", "encounter_id": "SYN-E000231", "include_explanation": true}`
- 200 → `PredictResponse`
  ```json
  {
    "request_id": "fe-demo-001", "task": "ed_admit_triage", "model": "lgbm",
    "model_version": "mock-20261201-090000/ed_admit_triage__lgbm",
    "probability": 0.4832, "risk_category": "high", "threshold": 0.35,
    "cutoff_time": "2026-03-14T09:52:00",
    "n_rows_ignored_after_cutoff": {"prior_encounters": 0, "diagnoses": 1, "labs": 1, "vitals": 1,
                                    "medications": 0, "allergies": 0, "complications": 0},
    "missing_feature_groups": ["complications"],
    "explanation": {
      "base_value": -0.85, "scale": "logodds", "method": "treeshap",
      "top_features": [
        {"feature": "lab_lactate_last", "display_name": "Lactate, last before cutoff (mmol/L)",
         "value": 3.4, "contribution": 0.52, "direction": "increases_risk"},
        {"feature": "acuity", "display_name": "Triage acuity (ESI, 1 = most urgent)",
         "value": 2.0, "contribution": 0.44, "direction": "increases_risk"},
        {"feature": "age", "display_name": "Age (years)", "value": 78.0, "contribution": 0.31,
         "direction": "increases_risk"}]},
    "disclaimer": "Research prototype for MA685 coursework. Not for clinical use."
  }
  ```
  - `explanation` is `null` unless `include_explanation` is true.
  - `n_rows_ignored_after_cutoff` always lists all 7 groups: `prior_encounters`, `diagnoses`, `labs`, `vitals`, `medications`, `allergies`, `complications`.
- Errors:
  - 422 validation:
    - both or neither of `encounter_id`/`patient`
    - `patient` without `index_time`, or `index_time` with `encounter_id`
    - wrong `encounter_type` for the task
    - a value outside its vocabulary or range (e.g. acuity outside 1-5)
    - a timezone offset
    - unknown fields
  - 404: unknown `encounter_id`, an encounter that is not an index encounter for this task, or a model that is not available.
  - 500: model error.

### `GET /explain/{patient_id}`
- Query:
  - `task` (required)
  - `model` (optional, default per task)
  - `encounter_id` (optional; default = the patient's most recent index encounter for the task)
  - `top_k` (1-50, default 5)
- 200 → `ExplainResponse`
  ```json
  {
    "patient_id": "SYN-P00017", "encounter_id": "SYN-E000232", "task": "readmit30_discharge",
    "model": "ebm", "model_version": "mock-20261201-090000/readmit30_discharge__ebm",
    "cutoff_time": "2026-03-19T11:30:00", "probability": 0.7821,
    "explanation": {"base_value": -1.73, "scale": "logodds", "method": "ebm", "top_features": [
      {"feature": "n_prior_inpatient_365d", "display_name": "Inpatient stays in prior 365 days",
       "value": 2.0, "contribution": 0.34, "direction": "increases_risk"},
      {"feature": "discharge_disposition_snf", "display_name": "Discharged to skilled nursing facility",
       "value": 1.0, "contribution": 0.27, "direction": "increases_risk"}]},
    "disclaimer": "Research prototype for MA685 coursework. Not for clinical use."
  }
  ```
- Errors:
  - 404: unknown patient, an encounter that does not belong to the patient or is not an index encounter for the task, or a model that is not available.
  - 422: missing or invalid `task`, invalid `model`, or `top_k` outside 1-50.
- Mock data: known patients are `SYN-P00017` (ED `SYN-E000231`, inpatient `SYN-E000232`), `SYN-P00042` (ED `SYN-E000517`) and `SYN-P00105` (ED `SYN-E001190`, inpatient `SYN-E001208`). See `mocks/encounters.json`.

## Round 2: diagnosis check (primary feature)

The RN enters chart data (7 variable groups) plus the diagnosis given at this visit. The API returns
**decision support**: how well the entered chart supports that diagnosis, the most likely alternatives,
the evidence, a data-completeness warning, and notes on how typed values were read. It never says a
diagnosis is "wrong", and the UI must not say so either.

### Pipeline (identical to training)
1. The RN entry is normalized by `ma685.normalize.normalize_record`, the same normalizer used for the training extracts. It handles typos, abbreviations, ICD codes in text, date formats, units, BP `120/80`, `<0.5`, `12.3 H` and `pending`.
2. One index event is built: the current ED visit `__current__`, with cutoff = `check_time` (default: now).
3. Features are built through the **same leakage guard as training**, the `dx_check` task config:
   - A row is used only if `known_time < check_time` (strict).
   - All diagnosis rows of the current visit are denied: the proposed diagnosis itself, plus anything else entered for this visit.
   - Complications marked `current_visit: true` are also denied.
4. The model gives calibrated probabilities over the modeled diagnosis groups plus `other` (multi-class).
5. `ma685.decision` turns these into the agreement level, completeness, alternatives and evidence.

If no trained dx_check run exists (or the normalize/decision packages are missing), the server answers
from the mock engine and `GET /health` shows `dx_mode: "mock"`.

### Timing rules the UI should explain
- **Rows without a time are used, not dropped.** The normalizer sets their known time to `check_time` minus 1 second (provenance method `assumed_time:check_time`) and adds an `auto` note.
- **`pending` (or "see note") is never a result.** That lab has no value and is not used.
- **Rows timed at or after `check_time` are ignored** and counted in `rows_ignored_after_cutoff`. This includes a row timed exactly at `check_time`, the same tie rule as training. They do not change the result, so show the counts ("1 lab was resulted after the check time and was not used").
  - Keys: `prior_encounters`, `diagnoses` (history plus prior-visit diagnoses, never the proposed one), `labs`, `vitals`, `medications`, `allergies`, `complications`.
  - One BP entry is 2 rows (sbp, dbp).
- `cutoff_time` echoes the check time as naive local ISO.

### What `support_probability` means, and what it does not
- It **is** the model's calibrated estimate of P(the confirmed final diagnosis group = the proposed group | the chart entered so far). It is calibrated on patient-grouped out-of-fold data, using synthetic training data.
- It **is not**:
  - the probability that the patient has the disease;
  - a judgment of the clinician;
  - a check of anything that was not entered.
- A low value means "this chart, as entered, looks more like other groups". It can be low because data are missing, or because the confirmed final diagnosis often differs from the first impression in similar charts. It never means the RN made an error.
- It is null when the diagnosis is out of scope.
- The `alternatives` are the most probable other groups. The `other` class is never listed, and they are not a differential diagnosis.

### Agreement levels (show the TEXT, not only a color)
| `agreement_level` | default rule (configurable) | default `agreement_label` |
|---|---|---|
| `well_supported` | `support_probability >= well_supported` (0.55) | "Well supported by the chart" |
| `uncertain` | `uncertain` (0.20) <= p < `well_supported` | "Uncertain: the chart partly supports it" |
| `not_well_supported` | p < `uncertain` | "Not well supported by the chart" |
- The thresholds live in `config/decision_support.yaml`. `ma685 train` re-derives them on **out-of-fold** predictions with two targets:
  - at most 10% of CORRECT initial diagnoses are shown `not_well_supported` (limits alert fatigue);
  - `well_supported` cases are correct at least 90% of the time.
- The derived values are written to the run's `decision_support.json`. `/models` shows them as `agreement_thresholds` per dx_check model. The server computes the level, so do not recompute it in the UI.
- **Low completeness moves the level one step toward `uncertain`.** If `completeness.score < 0.6`, a `well_supported` or `not_well_supported` result becomes `uncertain`, and `completeness.confidence_reduced` is true. Say so next to the badge.
- Accessibility:
  - Always render `agreement_label` as text. If you add a color or icon, also add an `aria-label` with the label.
  - Never encode support/contradict by color alone. Use the words in `evidence[].text` and `direction`.
  - Percentages: show `support_probability` as "about 86%". Do not show more than 2 significant digits.

### `POST /check-diagnosis`
- Body: `CheckDiagnosisRequest`.
  - `entry` (`RNEntry`): `demographics`, `current_visit`, `proposed_diagnosis` (required, free text, abbreviation or ICD-10), `labs`, `vitals`, `medications`, `allergies`, `history`, `complications`, `prior_visits`. All values are raw strings as typed.
    - `complications[].current_visit` (bool, default false; additive): true = it happened during this visit. Such complications are never used by the tool and are shown back in `normalization_notes`. Send it only when the box is ticked.
  - `check_time` (optional; default now), `date_format_hint` (`MDY` | `DMY`, resolves `03/04/2025`), `model` (default: the dx_check default model), `top_k_alternatives` (1-10, default 3), `top_k_evidence` (1-20, default 6), `request_id`.
  - Unknown fields are rejected with 422 at every level.
- 200 → `CheckDiagnosisResponse`. Field guide:
  - `in_scope`: false if the proposed diagnosis does not map to a modeled group, or could not be matched at all. Then `agreement_level`, `agreement_label` and `support_probability` are null, `evidence` is `[]`, and `out_of_scope_message` (additive) holds the text to show instead. `alternatives` are still returned (top groups for this chart).
  - `level_withheld_reason` (additive): set when the proposal is in scope but its wording needs confirming (negation, rule-out, history wording, more than one diagnosis, code/text conflict). Then `agreement_level`, `support_probability` and `evidence` are null/empty: show the reason instead of a badge.
  - `level_confirmation_rate` (additive): the share of out-of-fold training cases with this level whose initial diagnosis was confirmed. Show it with the badge ("in past cases rated this way, the final diagnosis matched X% of the time"). Do not headline `support_probability`: it is spread over all classes, so a well-supported proposal can have a low number.
  - `proposed_rank`, `n_classes` (additive): the proposal's rank among the modeled classes (1 = most likely).
  - RN timing rules (same as training): date-only times count as the end of that day; labs and non-home meds dated before arrival are previous data; meds ordered or given during this visit are not used; a history item in the proposed group is used only if dated before the visit. Each case adds a normalization note.
  - `proposed`: how the typed diagnosis was read: `concept_id`, `preferred_term`, `icd10`, `group` / `group_display`, `match_method`, `match_confidence`.
  - `evidence[]`: the features that most support (`direction: "supports"`) or point away from (`"contradicts"`) the PROPOSED group, sorted by |contribution|.
    - `text` is plain language for the RN. `contribution` is on `evidence_scale` (`logodds`, or `probability` for rf).
    - Show `text` and `direction`. Do not show `contribution` as percentage points.
  - `completeness`: `score` (0-1, the share of 15 key inputs available before the check), `missing_key_fields` (e.g. `vitals.spo2`), `warning` (text or null), `confidence_reduced`.
  - `normalization_notes[]`: one per value that was not an exact match, e.g. "We read 'cirhosis' as Cirrhosis of liver (K74.60). Please confirm."
    - `status: auto` = informational; `review` = please confirm; `unmapped` = not understood, kept as text and not used; `rejected` = implausible value (e.g. HR 400), not used.
    - Always show `review` and `unmapped` notes.
  - `needs_confirmation`: true if any note has status `review`, `unmapped` or `rejected`. Show a confirmation prompt.
  - `heavy_normalization`: true if more than 30% of entered values needed non-exact matching. Suggest a review of the whole entry.
  - `disclaimer`: always present. The text comes from `config/decision_support.yaml` (`disclaimer`). Show it on every screen with a result.
- Errors: 422 for schema violations (missing or empty `proposed_diagnosis`, unknown fields, `age_years` outside 0-120, bad `model` / `date_format_hint` / `top_k_*`) and for an unreadable `check_time`. 404 if `model` names a model that is not trained. 500 for a model error.
- Example fixtures: `src/ma685/api/mocks/request_check_messy.json`, `request_check_out_of_scope.json`, `request_check_low_completeness.json`.

**Example 1: messy RN entry** (abridged from `request_check_messy.json`)
```json
{"request_id": "fe-dx-messy-001", "check_time": "03/14/2026 09:40",
 "entry": {
   "demographics": {"birth_date": "02/11/1948", "sex": "F"},
   "current_visit": {"triage_time": "3/14/2026 8:52 AM", "chief_complaint": "SOB", "acuity": "ESI 2"},
   "proposed_diagnosis": "CHF exac",
   "labs": [{"name": "BNP", "value": "1450", "unit": "pg/mL", "result_time": "03/14/2026 09:15"},
            {"name": "trop", "value": "<0.01", "unit": "ng/mL", "result_time": "03/14/2026 09:20"},
            {"name": "glu", "value": "7.2", "result_time": "03/14/2026 09:05"},
            {"name": "lactate", "value": "2.9", "unit": "mmol/L", "result_time": "03/14/2026 10:15"},
            {"name": "D-dimer", "value": "pending"}],
   "vitals": [{"measure": "BP", "value": "158/92", "time": "03/14/2026 08:50"},
              {"measure": "temp", "value": "100.4 F", "time": "03/14/2026 08:50"},
              {"measure": "O2 sat", "value": "89%", "time": "03/14/2026 08:50"},
              {"measure": "wt", "value": "182", "unit": "lbs"}],
   "medications": [{"name": "Lasix", "source": "home", "recorded_time": "11/07/2025 10:00"}],
   "history": [{"diagnosis": "cirhosis", "recorded_time": "06/20/2024"}],
   "complications": [{"description": "fell in ED bathroom", "time": "03/14/2026 09:10", "current_visit": true}],
   "prior_visits": [{"visit_type": "admission", "start": "11/02/2025 14:10", "end": "11/07/2025 11:00",
                     "diagnosis": "CHF (I50.9)"}]}}
```
Response (mock; abridged: 3 of 6 evidence items, 4 of the notes):
```json
{"request_id": "fe-dx-messy-001", "model": "lgbm", "model_version": "mock-20261201-090000/dx_check__lgbm",
 "in_scope": true,
 "proposed": {"raw": "CHF exac", "concept_id": "DX-HF", "preferred_term": "Heart failure, unspecified",
              "icd10": "I50.9", "group": "heart_failure", "group_display": "Heart failure exacerbation",
              "match_method": "abbreviation", "match_confidence": 0.95},
 "agreement_level": "well_supported", "agreement_label": "Well supported by the chart",
 "support_probability": 0.855,
 "alternatives": [{"group": "pneumonia", "display": "Pneumonia", "probability": 0.0723},
                  {"group": "sepsis", "display": "Sepsis", "probability": 0.0194},
                  {"group": "pulmonary_embolism", "display": "Pulmonary embolism", "probability": 0.0151}],
 "evidence": [
   {"feature": "lab_bnp_max", "text": "BNP elevated (1450 pg/mL): supports Heart failure exacerbation",
    "value_text": "1450 pg/mL", "contribution": 0.2579, "direction": "supports"},
   {"feature": "dx_hist_heart_failure", "text": "History of heart failure (entered as 'CHF (I50.9)'): supports Heart failure exacerbation",
    "value_text": "entered as 'CHF (I50.9)'", "contribution": 0.174, "direction": "supports"},
   {"feature": "lab_wbc_max", "text": "WBC elevated (12.3 10^3/uL): points away from Heart failure exacerbation",
    "value_text": "12.3 10^3/uL", "contribution": -0.0867, "direction": "contradicts"}],
 "evidence_scale": "logodds",
 "completeness": {"score": 1.0, "missing_key_fields": [], "warning": null, "confidence_reduced": false},
 "normalization_notes": [
   {"field": "history[0].diagnosis", "raw_value": "cirhosis", "normalized_value": "DX-CIRR",
    "display": "Cirrhosis of liver (K74.60)", "method": "fuzzy", "confidence": 0.847, "status": "review",
    "message": "We read 'cirhosis' as Cirrhosis of liver (K74.60). Please confirm."},
   {"field": "labs[3].value", "raw_value": "7.2", "normalized_value": "129.7152", "display": "129.7 mg/dL",
    "method": "assumed_unit:mmol/L", "confidence": 0.85, "status": "review",
    "message": "No unit was entered for Glucose 7.2; we read it as mmol/L (129.7 mg/dL). Please confirm."},
   {"field": "vitals[5].time", "raw_value": "", "normalized_value": "2026-03-14T09:39:59",
    "display": "Mar 14, 2026 9:39", "method": "assumed_time:check_time", "confidence": 1.0, "status": "auto",
    "message": "No time was entered for vitals[5]; we assumed it was available at the check time."},
   {"field": "complications[0].description", "raw_value": "fell in ED bathroom", "normalized_value": "fall",
    "display": "fall", "method": "current_visit_not_used", "confidence": 0.88, "status": "auto",
    "message": "'fell in ED bathroom' happened during this visit. It is shown for reference and is not used by the tool."}],
 "needs_confirmation": true, "heavy_normalization": true,
 "rows_ignored_after_cutoff": {"prior_encounters": 0, "diagnoses": 0, "labs": 1, "vitals": 0,
                               "medications": 0, "allergies": 0, "complications": 0},
 "cutoff_time": "2026-03-14T09:40:00",
 "disclaimer": "Decision support only. This tool estimates how well the entered chart supports the diagnosis; it does not make or rule out diagnoses. Clinical judgment decides. Research prototype, not for clinical use.",
 "out_of_scope_message": null}
```
- The lactate was resulted at 10:15, after the 09:40 check, so it is ignored (`labs: 1`). The pending D-dimer is not a result and is not counted.
- Glucose 7.2 without a unit, and the typo 'cirhosis', need confirmation.

**Example 2: out of scope** (`request_check_out_of_scope.json`, proposed "ankle sprain"):
```json
{"in_scope": false, "agreement_level": null, "agreement_label": null, "support_probability": null,
 "proposed": {"raw": "ankle sprain", "concept_id": "DX-SPRAIN", "preferred_term": "Sprain of ankle",
              "icd10": "S93.409A", "group": null, "group_display": null, "match_method": "synonym",
              "match_confidence": 0.97},
 "evidence": [], "alternatives": [{"group": "gi_bleed", "display": "Gastrointestinal bleeding", "probability": 0.1068}, "..."],
 "out_of_scope_message": "This diagnosis is outside the conditions the tool was built to assess. No agreement score is given.",
 "disclaimer": "Decision support only. ..."}
```
- Out of scope also covers groups that are in the pool but not modeled (e.g. `syncope`, compensated cirrhosis = `chronic_liver_disease`) and text that could not be matched (then a `proposed_diagnosis` note with status `unmapped` asks the RN to check the spelling).
- Show `out_of_scope_message` in place of the badge. The flat alternatives in this example carry little information.

**Example 3: low completeness** (`request_check_low_completeness.json`: only age, chief complaint "fever" and one temperature, proposed "pneumonia"):
```json
{"in_scope": true, "agreement_level": "uncertain", "agreement_label": "Uncertain: the chart partly supports it",
 "support_probability": 0.266,
 "completeness": {"score": 0.2,
   "missing_key_fields": ["vitals.hr", "vitals.sbp", "vitals.rr", "vitals.spo2", "labs.wbc", "labs.hgb",
                          "labs.sodium", "labs.potassium", "labs.creatinine", "labs.glucose",
                          "demographics.sex", "current_visit.acuity"],
   "warning": "Only 3 of 15 key items are available before the check time (missing: heart rate, ...). Treat the result with extra caution.",
   "confidence_reduced": false}}
```
- Here the level was already `uncertain`, so `confidence_reduced` is false. With the same low completeness, a `well_supported` or `not_well_supported` result would show `uncertain` with `confidence_reduced: true`.

### `GET /vocab/search`
- Query: `q` (1-200 chars; text, abbreviation or code), `domain` (`dx` | `med` | `lab` | `allergen`, default `dx`), `limit` (1-50, default 10).
- 200 → `VocabSearchResult[]`, best first. For autocomplete or "did you mean". `group` is the diagnosis group (dx) or the drug class (med, fixture vocabulary).
  ```json
  [{"domain": "dx", "concept_id": "DX-HF", "preferred_term": "Heart failure, unspecified", "code": "I50.9",
    "code_system": "ICD10CM", "group": "heart_failure", "matched_on": "abbreviation", "score": 1.0}]
  ```
- Uses the real vocabulary (`ma685.normalize.search_vocab`) when installed. Otherwise it uses the small fixture vocabulary in `src/ma685/api/mocks/vocab.json`, whose concept ids are illustrative.

### `POST /normalize/preview`
- Body: `NormalizePreviewRequest` = `{kind, value, unit?, context?, date_format_hint?}`.
  - `kind`: `date`, `dx`, `med`, `lab_name`, `lab_value` (context = the lab name), `vital` (context = the measure), `allergen`, `category` (context = the field: `sex`, `language`, `insurance`, `chief_complaint`, `acuity`, ...).
- 200 → `NormalizePreviewResponse`: `normalized`, `display`, `method`, `confidence`, `status`, `warnings` (e.g. `implausible: hr 400 /min`, `ambiguous date ...`), `candidates`.
  - Additive: `group` / `group_display` for `kind=dx`, so the UI does not need to parse `display`.
  ```json
  {"raw": "cirhosis", "normalized": "DX-CIRR", "display": "Cirrhosis of liver (K74.60)", "method": "fuzzy",
   "confidence": 0.847, "status": "review", "warnings": [],
   "candidates": [{"domain": "dx", "concept_id": "DX-CIRR", "preferred_term": "Cirrhosis of liver", "...": "..."}],
   "group": "chronic_liver_disease", "group_display": "Chronic liver disease (compensated cirrhosis)"}
  ```
- For inline feedback while typing. The values are not stored. `/check-diagnosis` re-normalizes the whole entry.

### Mock mode for the diagnosis check
- `MA685_MOCK=1` serves a deterministic, **rule-based stand-in** (`src/ma685/api/mock_dx.py`), not the model. Its output follows the input:
  - typos give `review` notes;
  - missing key inputs give the completeness warning;
  - non-modeled diagnoses give `in_scope: false`;
  - late rows are ignored and counted, and change nothing else.
- Its probabilities are illustrative only. Mock "modeled" groups: pneumonia, heart_failure, copd_asthma, pulmonary_embolism, acs, sepsis, uti, aki, gi_bleed, liver_decompensation (+ other). The real list is `/models` → `classes`.

### Known gap
- **An RN-confirmed match cannot be sent yet.** The request has no field that says "I confirm concept X for this text". For now the UI replaces the typed text with the chosen `preferred_term` (or code) before re-checking, which then matches exactly. A future additive field (e.g. `confirmed_concept_id` per item) can close this gap.

### Disclaimer (round 2)
- `/check-diagnosis` returns `disclaimer` in every body. The text comes from `config/decision_support.yaml` (`disclaimer`), currently: "Decision support only. This tool estimates how well the entered chart supports the diagnosis; it does not make or rule out diagnoses. Clinical judgment decides. Research prototype, not for clinical use."
- Show it on every screen with a result. The `X-MA685-Disclaimer` header (round-1 text) is still sent on every response.

## Errors (all endpoints)

- Body: `ErrorResponse` = `{"error": ..., "detail": ...}`
  - `error`: `validation_error` (422) | `not_found` (404) | `http_error` (other 4xx, e.g. 405) | `internal_error` (500)
  - `detail`: a string, or for request validation a list of `{"loc": [...], "msg": "...", "type": "..."}`.
  ```json
  {"error": "validation_error",
   "detail": [{"loc": ["body"], "msg": "Value error, provide exactly one of `encounter_id` or `patient`",
               "type": "value_error"}]}
  ```
  ```json
  {"error": "not_found", "detail": "unknown patient 'NOPE'"}
  ```

## Versioning

- This is v1. Paths have no prefix.
- Changes within v1 are **additive only**: new optional request fields, new response fields, new endpoints, or new enum values in `missing_feature_groups`/`n_rows_ignored_after_cutoff`.
  - Round 2 added: the three diagnosis-check endpoints; `dx_check` in `ModelInfo.task` and in the `/models` filter; `ModelInfo.agreement_thresholds` / `classes`; the dx fields in `Metrics`; `HealthResponse.dx_mode` / `dx_run_id`.
  - One relaxation: `Metrics` binary fields are now nullable in the schema, but they are always present for binary tasks (enforced by a validator).
  - Round 2 also added these optional fields: `CheckDiagnosisResponse.out_of_scope_message`, `RNComplication.current_visit`, and `NormalizePreviewResponse.group` / `group_display`.
  - Clients must ignore response fields they do not know.
- Breaking changes (removing or renaming a field, changing a type or meaning) go to a new `/v2/...` prefix. v1 keeps working during the transition.
- `model_version` changes whenever models are retrained. Log it alongside any prediction you show.

## Disclaimer

- Research prototype for MA685 coursework. **Not for clinical use.** The models are trained on synthetic or de-identified data for coursework and are not validated for patient care. Show the `disclaimer` text on every screen that shows a prediction.
