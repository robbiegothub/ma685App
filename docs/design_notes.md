# Design notes: modeling back end (raw material for the design doc)

Bullet notes for the group to rewrite into the design doc. **ASSUMPTION** marks anything that
depends on the real data's actual structure. Research prototype, not for clinical use.

---

## 1. Problem framing
- Two binary risk-prediction tasks share one pipeline:
  - **T1 `ed_admit_triage`**: will this ED visit end in hospital admission?
    - Index event: every adult ED visit.
    - Prediction time: triage + 60 min, so triage labs that have resulted can be used.
    - Label: `ed_disposition == admitted`.
    - Excluded: died in ED, left without being seen (**ASSUMPTION**, no admission decision was made).
    - Use case: early bed-management and flow signal.
  - **T2 `readmit30_discharge`**: unplanned readmission within 30 days.
    - Index event: every adult inpatient stay.
    - Prediction time: at discharge.
    - Label: a non-elective inpatient admission starting within 30 days after discharge.
    - Excluded: died, hospice, transfer, AMA; died within 30 days without readmission (competing risk); stays whose 30-day follow-up runs past the data end.
    - Use case: targeting a transitional-care program.
- The tasks are configured in `config/tasks.yaml`, not hard-coded. Changing the window, cutoff or exclusions does not need code changes.
- **ASSUMPTION**: "unplanned" = `admission_type != elective`. A proper planned-readmission algorithm (CMS-style) needs procedure codes we may not have.
- **ASSUMPTION**: readmissions are only seen within the same health system. Readmissions elsewhere are invisible, so the label undercounts.

## 2. Architecture

```mermaid
flowchart LR
  subgraph Sources
    S1[Synthetic generator<br/>data/synthetic]:::py
    S2[Real extract<br/>MA685_DATA_DIR]:::py
    S3[MIMIC-IV demo<br/>optional]:::py
  end
  S1 & S2 & S3 --> A["load_raw() adapter<br/>src/ma685/io"]:::py
  A --> Q["Quality module<br/>clean, quarantine, report"]:::py
  Q --> C["Contract tables (8)<br/>pandera-validated"]:::py
  C --> G["AsOfView leakage guard<br/>known_time < cutoff"]:::py
  G --> F["Feature builder<br/>1 row per index event"]:::py
  F --> SP["Patient + temporal split<br/>leak screen"]:::py
  SP --> M["4 models via RiskModel interface<br/>nested CV, calibration, threshold"]:::py
  M --> R["Run folder runs/&lt;id&gt;<br/>predictions, metrics, explanations"]:::py
  R --> RA["R analysis<br/>CIs, DeLong, calibration, DCA,<br/>fairness, all figures"]:::r
  R --> API["FastAPI service<br/>/health /models /predict /explain"]:::py
  API --> FE["Front end<br/>(teammate)"]:::fe
  classDef py fill:#dbeafe,stroke:#1e40af
  classDef r fill:#dcfce7,stroke:#166534
  classDef fe fill:#fef3c7,stroke:#92400e
```

- **Language split**: no job is done in both languages.
  - Python: data, features, models, the API, and point metrics needed at runtime.
  - R: uncertainty (bootstrap CIs), model-comparison tests, calibration and decision curves, fairness analysis, and every figure (wesanderson palettes).
  - Hand-off: a run folder with fixed files (`docs/run_outputs.md`).
- **Front end**: depends only on the REST/JSON contract (`docs/api_contract.md`, `docs/api_schemas/*.json`). Mock mode (`MA685_MOCK=1`) lets the front end start before any model exists.
- **When real data arrives**: only `load_raw("real")` changes.
- **Environments**: Python 3.11 with pinned `requirements.txt`; R 4.6 with `renv.lock`.

## 3. Data contract (summary; full table in `docs/data_contract.md`)
- 8 tidy tables:
  - `patients`
  - `encounters` (ED, inpatient and outpatient visits; also the index events)
  - `diagnoses` (ICD)
  - `labs`
  - `vitals`
  - `medications`
  - `allergies`
  - `complications`
- These map to the brief's 7 variable groups: demographics, diagnoses, labs, vitals, medications, allergies/complications, prior visits.
- Every feature-bearing row has a **known_time**, the moment it became available:
  - labs: `result_time` (NOT order or collect time)
  - vitals: `charttime`
  - medications, allergies, complications: `recorded_time`
  - diagnoses: `recorded_time`, else encounter end + coding lag
  - prior encounters: `end_time`
- The contract is generated from one Python spec (`src/ma685/contract/spec.py`). The doc, the validation schemas and the API row models all come from it, so they cannot drift apart.
- **ASSUMPTION**: the real source has
  - a stable patient ID
  - lab result timestamps
  - triage timestamps
  - ED disposition
  - admission type
  - a link from admission to the ED visit
- **Public stand-ins** (details in `docs/public_datasets.md`):
  - The MIMIC-IV / MIMIC-IV-ED demos (open, 100 patients) fit the contract shape well enough to test the adapter.
  - MIMIC-IV-ED has NO separate triage timestamp, so ED `intime` would be used.
  - Full MIMIC requires per-person credentialing and a DUA, and forbids sending data to online AI services.
  - Synthea lacks triage-versus-later-lab timing.

## 4. Data quality (the real data is expected to be rough)
- **Two modes**:
  - strict: synthetic data and tests. Any contract violation fails.
  - lenient: real data. Never crash; quarantine bad rows; count every rule application in `quality_report.json`.
- **Rules**:
  - unit harmonization (e.g. glucose mmol/L → mg/dL, °F → °C)
  - physiologic range checks (implausible → missing plus a count; never clipped)
  - duplicate removal
  - ICD normalization
  - mapping free-text categories to the contract vocabulary, falling back to unknown/other
- **Timestamp problems are resolved toward EXCLUSION** (conservative):
  - missing known_time → never available
  - date-only → end of that day
  - order/collect/result inversions → quarantined
  - discharge before admission → encounter quarantined
- **Likely duplicate patients** (same DOB + sex + demographics) are flagged, not merged. They are a split-leakage risk (see §6).
- **The synthetic generator has a `--dirty` mode** that injects every one of these problems, so the cleaning code is tested before real data exists.

## 5. Features (one row per index event; `src/ma685/features/build.py`)
- **Demographics**: age (at the cutoff), sex, language, insurance, marital status.
  - Race and ethnicity are NOT model inputs by default. They are kept for fairness analysis (configurable; worth a design-doc discussion).
- **Current encounter** (allowlisted fields only):
  - T1: acuity (ESI), chief complaint, arrival hour and weekend, door-to-triage minutes.
  - T2: length of stay, admission type, discharge disposition, came from ED, weekend discharge.
- **Diagnoses**: Charlson categories plus score (Quan ICD-10), plus selected Elixhauser categories (hypertension, fluid/electrolyte, anemia, coagulopathy, obesity, weight loss, alcohol, drugs, psychoses, depression). Prior encounters only. Raw ICD codes are not used.
  - **ASSUMPTION**: ICD-10 only. ICD-9 rows are ignored for now.
- **Labs** (12 analytes) and **vitals** (7):
  - first, last, min, max, count and an abnormal flag within the current episode, before the cutoff
  - last prior lab value within 365 days
  - count of abnormal results
- **Medications**:
  - distinct active meds (home list within 365 days plus the current episode)
  - home med count
  - discharge med count
  - 18 class flags
  - high-risk class count
  - polypharmacy (≥ 5)
  - distinct prior meds within 365 days
- **Allergies**: count, any drug allergy, any severe allergy.
- **Complications**: prior count within 365 days; current-stay flags (T2).
- **Prior utilization**: ED and inpatient visits in the last 30/90/365 days, outpatient visits in 365 days, days since last discharge, inpatient days in 365 days.
- **Missingness is kept explicit**:
  - Count features: zero rows means 0.
  - Measured values: missing stays NaN.
  - The model pipelines add missing indicators and impute INSIDE each CV fold (LR, RF). LightGBM and EBM handle NaN natively.
- **Feature building is row-local** (no cross-patient statistics), so it is safe before the split. Everything that is fitted happens inside the pipelines.

## 6. Leakage controls (top risk, one test for each)
1. **Time**:
   - Feature code sees data only through `AsOfView`, which keeps rows with `known_time < cutoff` (strict; ties excluded; NaT excluded).
   - A lab ordered before the cutoff but resulted after it is excluded.
   - Tests use a hand-built world with exact timestamps (`tests/test_leakage.py`).
2. **Label-proxy fields**:
   - Index-encounter fields are allowlisted per task.
   - A denylist (ED disposition, end time, admission and discharge fields for T1) is checked at config load.
   - Current-visit diagnoses and complications are denied for T1 even if their timestamps look early (rough data).
3. **Index-stay final coding (T2)**: diagnoses coded at discharge are excluded by default (**ASSUMPTION**: coding happens after discharge).
4. **Automated leak screen**:
   - Any single feature, or its missingness, with training AUROC above 0.85 fails the run unless allowlisted with a reason.
   - Catches things like "lactate is only drawn after the admission decision".
5. **Split**:
   - Patient-level split (no patient in both train and test) plus a temporal holdout, with a 30-day buffer for T2 labels.
   - Imputation, scaling, encoding, tuning, calibration and threshold choice all happen inside training folds.
   - Test sets are used once.
6. **Perturbation test**: changing every post-cutoff value leaves the feature matrix identical.
7. **Canary rows**:
   - The synthetic data includes extreme post-cutoff labs and vitals that correlate with the label.
   - If they leak, AUROC jumps toward 1.0. A suspiciously high AUROC is itself a red flag.

## 7. Models (shared `RiskModel` interface: `fit`, `predict` (calibrated), `tune`, `explain`, `global_explanation`, `save/load`)
1. **Elastic-net logistic regression**: interpretable baseline; class-weighted; standardized inputs.
2. **Random forest**: nonlinear, robust, little tuning; balanced subsample weights.
3. **LightGBM**:
   - usually the strongest on tabular data
   - native missing handling
   - exact TreeSHAP via `pred_contrib`
   - chosen over XGBoost for speed; easy to swap
4. **Explainable Boosting Machine (GAM with pairwise interactions)**:
   - Different inductive bias from the others: additive shape functions.
   - As readable as LR (a curve per feature) while capturing nonlinearity, e.g. U-shaped vitals.
   - Exact contributions.
   - Preferred over a small MLP, which rarely beats boosting on tabular data and is the hardest to explain.
- **Calibration**: Platt scaling fit on patient-grouped out-of-fold scores, so the final model never calibrates on its own training predictions. Class weighting distorts probabilities, which is why recalibration matters.
- **Class imbalance**: class weights (LR, RF, LightGBM) plus threshold choice. No oversampling.
- **Default model per task** for the API: best out-of-fold AUROC, never chosen on the test set.

## 8. Tuning and evaluation
- **Nested CV on training patients**:
  - outer 5-fold StratifiedGroupKFold gives honest out-of-fold predictions
  - inner 3-fold randomized search (patient-grouped)
- Search spaces live in `config/models.yaml`. Chosen parameters, and the parameters chosen in every outer fold (a stability check), are logged to `params.json`.
- **Metrics**: AUROC, AUPRC (more informative at low prevalence), Brier, calibration intercept and slope, plus sensitivity, specificity, PPV and NPV at the threshold.
- **Threshold**: chosen on out-of-fold predictions, never on test. Policies are placeholders for the team to justify clinically:
  - T2: sensitivity ≥ 0.80, because missing a high-risk discharge costs more than an extra follow-up call.
  - T1: Youden, or a PPV target if bed management can only act on a limited number of flags.
- **R adds**:
  - patient-cluster bootstrap 95% CIs
  - DeLong tests against the LR baseline (note: ignores repeat visits)
  - calibration plots
  - decision-curve analysis (net benefit across thresholds)
- **Evaluated on**: `test_random` (unseen patients, same era) and `test_temporal` (unseen patients, later era; a dataset-shift check).

## 9. Explainability
- **Global**:
  - LR coefficients
  - impurity importance (RF) and gain (LightGBM)
  - EBM term importance and shape functions
  - permutation importance (all models, held-out AUROC drop)
  - mean |SHAP / contribution|
  - partial dependence plots (calibrated probability)
- **Local** (`/predict?include_explanation`, `/explain/{patient}`): top-k features with value, contribution and direction, plus the base value.
  - Contributions are in log-odds (LR, LightGBM, EBM) or probability (RF TreeSHAP).
  - They are additive on the uncalibrated model output, which is tested.
- **Subgroups** (R):
  - AUROC, calibration-in-the-large (O/E), FNR and FPR at the threshold by sex, race, ethnicity, insurance and age band
  - cells under 11 patients suppressed

## 10. Serving (`docs/api_contract.md`)
- **Endpoints**:
  - `GET /health`
  - `GET /models`: per task × model version, metrics, threshold, features, default flag
  - `POST /predict`: a known `encounter_id`, OR new contract-shaped patient data plus `index_time`
  - `GET /explain/{patient_id}`
- **New data** goes through the same leakage guard as training. The response reports how many rows were ignored for being after the cutoff, and which feature groups were empty.
- **Disclaimer**: every response carries it (body and/or `X-MA685-Disclaimer` header).

## 11. Risks and limitations
- **Leakage** (see §6). Remaining exposure:
  - timestamps that are wrong in the source, e.g. a backdated `recorded_time`
  - fields whose meaning changes once an outcome is known
- **Label definition**:
  - no planned-readmission algorithm
  - out-of-system readmissions are missed
  - LWBS and ED deaths are excluded
- **Dataset shift**: case-mix, coding practice, lab assays, COVID-era utilization. The temporal holdout measures it, but cannot prevent it.
- **Bias and fairness**:
  - Insurance and language can proxy for socioeconomic status. Utilization features encode access to care (fewer prior visits ≠ healthier).
  - Report subgroup calibration and error rates.
  - Race is excluded as an input by default, but other features can still proxy for it.
- **Missing-not-at-random**: lab ordering reflects clinician suspicion. The missing indicators are informative, which is fine at prediction time but means the model learns practice patterns.
- **Repeat visits**: the same patient contributes several index events. Grouped CV handles leakage but not the correlation in CIs (handled by the cluster bootstrap in R; not by DeLong).
- **Synthetic data**: all current numbers are on synthetic data and say NOTHING about real performance. They only show that the pipeline runs and the guards work.
- **Privacy**:
  - Never commit or paste real data (`DATA_HANDLING.md`).
  - Trained tree and EBM models can memorize rare individuals.
  - Credentialed-data DUAs forbid online AI tools.

## 12. Open questions for when we get data
- Which source system and extract?
  - Is there a stable patient ID across encounters, and across hospitals?
  - Is the time zone consistent?
- Are triage time, lab result time and medication-record time all available?
  - Are they real event times or batch-load times?
- How are triage labs identified (an order set, a location, a time window)?
- What do ED disposition and admission type look like? Can planned admissions be identified?
- ICD-9 vs ICD-10 mix? When are diagnosis codes assigned relative to discharge (the coding lag)?
- Medication data: home med reconciliation present? Drug class mapping (ATC, RxNorm)?
- Allergies and complications: structured or free text?
- Data window and volume: enough events after exclusions? Prevalence?
- Data-use agreement:
  - where data may live
  - whether AI tools can be used on derived artifacts
  - small-cell rules
- Which threshold policy is clinically justified for each task, and who acts on a flag?
