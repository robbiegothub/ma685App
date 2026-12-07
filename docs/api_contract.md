# HTTP API contract (v1), for the front-end team

> **Research prototype for MA685 coursework. Not for clinical use.** Every response carries this text in
> the `X-MA685-Disclaimer` header, and the predict, explain and health bodies include it as `disclaimer`. Show it in the UI.

- Source of truth: `src/ma685/api/schemas.py` (Pydantic v2).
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
  - Request timestamps with an offset (`Z`, `+01:00`) are rejected with 422. Do not send `Date.toISOString()` output as-is.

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
   "disclaimer": "Research prototype for MA685 coursework. Not for clinical use."}
  ```
- `status`: `ok` | `degraded`. `run_id`: the trained-model run being served, or null in mock mode.

### `GET /models`
- Query: `task` (optional; `ed_admit_triage` | `readmit30_discharge`).
- 200 → `ModelInfo[]` (8 entries unfiltered: 2 tasks × 4 models). 422 if `task` is invalid.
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
  - Clients must ignore response fields they do not know.
- Breaking changes (removing or renaming a field, changing a type or meaning) go to a new `/v2/...` prefix. v1 keeps working during the transition.
- `model_version` changes whenever models are retrained. Log it alongside any prediction you show.

## Disclaimer

- Research prototype for MA685 coursework. **Not for clinical use.** The models are trained on synthetic or de-identified data for coursework and are not validated for patient care. Show the `disclaimer` text on every screen that shows a prediction.
