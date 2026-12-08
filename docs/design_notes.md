# Design notes: modeling back end (raw material for the design doc)

Bullet notes for the group to rewrite into the design doc. **ASSUMPTION** marks anything that
depends on the real data's actual structure. Research prototype, not for clinical use.

- **Round 1**: §1–§12 (two binary risk tasks). Updated in place where round 2 changes them.
- **Round 2**: new primary task `dx_check` (RN diagnosis check), messy-data normalization, Streamlit RN front end.
  - §13 task reframing · §14 label definition · §15 data cleaning and normalization · §16 decision support
  - §17 front-end screens · §18 round-2 risks · §19 round-2 open questions · **§20 Results (round 2), placeholders**
- Section numbers §2 (architecture) and §12 (open questions) are referenced from `DesignPlan.md`,
  `docs/design_doc_draft.md` and `README.md`. Keep them stable.

---

## 1. Problem framing
- **Round 2: three tasks share one pipeline.** One primary (multi-class) task and two secondary (binary) tasks.
  - **T0 `dx_check` (PRIMARY, round 2)**: does the chart support the diagnosis given for this ED visit?
    - An RN enters chart data plus the proposed (working) diagnosis. The app returns decision support, not a verdict.
    - Model: multi-class prediction of the confirmed final diagnosis group from the chart only (§13).
    - Index event: adult ED visit with a recorded initial diagnosis. Cutoff: that diagnosis's `recorded_time`.
    - Label: confirmed final diagnosis group (§14).
    - Use case: an independent second look at the working diagnosis, with ranked alternatives.
  - **T1 and T2 are now SECONDARY**: still trained and tested, no new features, same definitions as below.
- Round-1 binary tasks:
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
  - Round 2 adds `config/diagnosis_targets.yaml` (target groups, N), `config/decision_support.yaml` (agreement levels, wording, completeness), `config/normalization.yaml` and `config/column_map.yaml`.
- **ASSUMPTION**: "unplanned" = `admission_type != elective`. A proper planned-readmission algorithm (CMS-style) needs procedure codes we may not have.
- **ASSUMPTION**: readmissions are only seen within the same health system. Readmissions elsewhere are invisible, so the label undercounts.

## 2. Architecture

Round 2 version. New: the normalization layer, review queue, decision-support module and Streamlit front end.

```mermaid
flowchart LR
  subgraph Sources
    S1["Synthetic generator, clean<br/>data/synthetic"]:::py
    S1M["Synthetic generator --messy<br/>raw format + hidden truth key"]:::py
    S2["Real extract<br/>MA685_DATA_DIR"]:::py
    S3["MIMIC-IV demo<br/>optional"]:::py
  end
  subgraph NORM["Normalization layer, src/ma685/normalize"]
    N1["Column map<br/>proposals, human confirms"]:::norm
    N2["Term matching<br/>ICD-10, RxNorm, LOINC<br/>concept groups"]:::norm
    N3["Dates, units, values<br/>BP split, censored, pending"]:::norm
    N4["Duplicates and conflicts<br/>flag, never merge"]:::norm
    N1 --> N2 --> N3 --> N4
  end
  S1 & S1M & S2 & S3 --> A["load_raw() adapter<br/>src/ma685/io"]:::py
  A -->|messy or real| N1
  A -->|clean synthetic| Q
  N2 -.-> RQ["Review queue CSV<br/>top-3 candidates"]:::hum
  N1 -.-> CM["config/column_map.yaml<br/>human confirms"]:::hum
  RQ -.->|human decisions| RD["config/review_decisions.csv"]:::hum
  RD -.-> N2
  CM -.-> N1
  N4 --> PV["Provenance table<br/>+ data-quality report"]:::norm
  N4 --> Q["Quality module<br/>contract-level checks, quarantine"]:::py
  Q --> C["Contract tables<br/>pandera-validated"]:::py
  C --> G["AsOfView leakage guard<br/>known_time &lt; cutoff<br/>index-visit dx denied"]:::py
  G --> F["Feature builder<br/>1 row per index event"]:::py
  F --> SP["Patient + temporal split<br/>leak screen"]:::py
  SP --> M["4 models via RiskModel v2<br/>binary + multi-class<br/>nested CV, calibration"]:::py
  M --> R["Run folder runs/&lt;id&gt;<br/>predictions, class probs, metrics,<br/>decision_support.json"]:::py
  R --> RA["R analysis<br/>CIs, calibration, subgroups,<br/>clean vs messy, figures"]:::r
  R --> DS["Decision-support module<br/>src/ma685/decision.py<br/>levels, alternatives, evidence"]:::py
  DS --> API["FastAPI<br/>/check-diagnosis /vocab/search<br/>/normalize/preview + v1 endpoints"]:::py
  API -->|same normalize_record| N2
  FE["Streamlit RN app<br/>frontend/, tablet, no storage"]:::fe -->|raw RN entry over HTTP| API
  API -->|decision-support JSON| FE
  classDef py fill:#dbeafe,stroke:#1e40af
  classDef norm fill:#ede9fe,stroke:#5b21b6
  classDef hum fill:#fee2e2,stroke:#991b1b
  classDef r fill:#dcfce7,stroke:#166534
  classDef fe fill:#fef3c7,stroke:#92400e
```

- Diagram reading notes:
  - Dotted edges = human-in-the-loop steps (column confirmation, review queue). Nothing in red is automatic.
  - In the app, RN input re-enters at term matching: the API calls the same `normalize_record()` as training, then the same guard, features and model.
  - Clean synthetic data is already contract-shaped and skips normalization. **ASSUMPTION**: the MIMIC demo path goes through normalization too (its free-text fields need it).
- **Language split**: no job is done in both languages.
  - Python: data, normalization, features, models, decision support, the API, the front end, and point metrics needed at runtime.
  - R: uncertainty (bootstrap CIs), model-comparison tests, calibration and decision curves, fairness analysis, clean-vs-messy tables, and every figure (wesanderson palettes).
  - Hand-off: a run folder with fixed files (`docs/run_outputs.md`, v2 section for dx_check).
- **Front end**: Streamlit (Python) talking to the FastAPI back end over HTTP. Depends only on the REST/JSON contract (`src/ma685/api/dx_schemas.py`, `docs/api_contract.md`). Mock mode (`MA685_MOCK=1`) lets it start before any model exists.
  - Why HTTP and not importing the model directly: keeps the contract honest, and normalization runs server-side in one place.
- **When real data arrives**: `load_raw("real")` plus a confirmed `config/column_map.yaml`. Vocabulary additions go in `data/vocab/`.
- **Environments**: Python 3.11 with pinned `requirements.txt` (round 2 adds `rapidfuzz`, `streamlit`); R 4.6 with `renv.lock`.

## 3. Data contract (summary; full table in `docs/data_contract.md`)
- 8 tidy feature tables, plus 1 audit table (round 2):
  - `patients`
  - `encounters` (ED, inpatient and outpatient visits; also the index events)
  - `diagnoses` (ICD)
  - `labs`
  - `vitals`
  - `medications`
  - `allergies`
  - `complications`
  - `provenance` (round 2; not a feature table): one row per normalized field value
- These map to the brief's 7 variable groups: demographics, diagnoses, labs, vitals, medications, allergies/complications, prior visits.
- **Round-2 contract changes**:
  - `diagnoses.dx_role` ∈ {initial, final_principal, final_secondary, problem_list}; `dx_text` (raw), `concept_id`, `dx_group`.
  - labs: 12 → 17 analytes (adds BNP, D-dimer, lipase, total bilirubin, INR; needed to separate the target diagnoses).
  - vitals: adds `weight`.
  - Every table has `row_id` (`<site>:<file>:<line>` for raw extracts), which links each row to its provenance rows.
  - Label definitions section for dx_check (details in §14).
- Every feature-bearing row has a **known_time**, the moment it became available:
  - labs: `result_time` (NOT order or collect time)
  - vitals: `charttime`
  - medications, allergies, complications: `recorded_time`
  - diagnoses: `recorded_time`, else encounter end + coding lag
  - prior encounters: `end_time`
- The contract is generated from one Python spec (`src/ma685/contract/spec.py`). The doc, the validation schemas and the API row models all come from it, so they cannot drift apart.
- **Raw format** (`docs/raw_sources.md`): one CSV per variable group per site, all values read as text, site-specific column names. The messy generator writes this format plus a truth key.
- **Vocabulary tables** (`data/vocab/`, curated, real ICD-10-CM / LOINC / RxNorm codes): diagnoses, meds, labs, allergens, abbreviations, groups (hierarchy).
- **ASSUMPTION**: the real source has
  - a stable patient ID
  - lab result timestamps
  - triage timestamps
  - ED disposition
  - admission type
  - a link from admission to the ED visit
  - (round 2) an initial/working diagnosis with a timestamp, distinguishable from the final diagnosis (see §19)
- **Public stand-ins** (details in `docs/public_datasets.md`):
  - The MIMIC-IV / MIMIC-IV-ED demos (open, 100 patients) fit the contract shape well enough to test the adapter.
  - MIMIC-IV-ED has NO separate triage timestamp, so ED `intime` would be used.
  - MIMIC-IV-ED `diagnosis` holds ED discharge diagnoses only. **ASSUMPTION**: no initial/working diagnosis with its own time, so dx_check labels cannot be built from it as-is.
  - Full MIMIC requires per-person credentialing and a DUA, and forbids sending data to online AI services.
  - Synthea lacks triage-versus-later-lab timing.

## 4. Data quality (the real data is expected to be rough)
- **Round 2**: raw-level cleaning (column names, terms, dates, units, duplicates) moved into the normalization layer (§15). The `quality/` module stays as the contract-level check AFTER normalization.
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
- **The synthetic generator has two dirty modes**:
  - `--dirty` (round 1): contract-shaped data with injected problems; tests `quality/`.
  - `--messy` (round 2): raw-format, two sites, plus a hidden truth key; tests the normalizer (§15).

## 5. Features (one row per index event; `src/ma685/features/build.py`)
- **Demographics**: age (at the cutoff), sex, language, insurance, marital status.
  - Race and ethnicity are NOT model inputs by default. They are kept for fairness analysis (configurable; worth a design-doc discussion).
- **Current encounter** (allowlisted fields only):
  - T0 (dx_check) and T1: acuity (ESI), chief complaint, arrival hour and weekend, door-to-triage minutes.
  - T2: length of stay, admission type, discharge disposition, came from ED, weekend discharge.
- **Diagnoses** (prior encounters and pre-cutoff problem list only; never the index visit):
  - Charlson categories plus score (Quan ICD-10), plus selected Elixhauser categories (hypertension, fluid/electrolyte, anemia, coagulopathy, obesity, weight loss, alcohol, drugs, psychoses, depression).
  - Round 2: history flags by vocabulary group (`dx_group`, e.g. prior heart failure, prior COPD, chronic liver disease, prior VTE). Raw ICD codes are not used.
  - **ASSUMPTION**: ICD-10 only. ICD-9 rows are ignored for now.
- **Labs** (17 analytes in round 2) and **vitals** (8, with weight):
  - first, last, min, max, count and an abnormal flag within the current episode, before the cutoff
  - last prior lab value within 365 days
  - count of abnormal results
  - BMI only where height exists. **Note**: the contract has no height field yet (see final report / §19).
- **Medications**:
  - distinct active meds (home list within 365 days plus the current episode)
  - home med count
  - discharge med count
  - 18 class flags
  - high-risk class count
  - polypharmacy (≥ 5)
  - distinct prior meds within 365 days
- **Allergies**: count, any drug allergy, any severe allergy.
- **Complications**: prior count within 365 days; current-stay flags (T2 only; denied for T0/T1).
- **Prior utilization**: ED and inpatient visits in the last 30/90/365 days, outpatient visits in 365 days, days since last discharge, inpatient days in 365 days.
- **Missingness is kept explicit**:
  - Count features: zero rows means 0.
  - Measured values: missing stays NaN.
  - The model pipelines add missing indicators and impute INSIDE each CV fold (LR, RF). LightGBM and EBM handle NaN natively.
- **Feature building is row-local** (no cross-patient statistics), so it is safe before the split. Everything that is fitted happens inside the pipelines.
- **Limitation for T0**: the structured chart has no imaging, ECG, physical exam or notes. These drive several target diagnoses (ACS: ECG; PE: CT; stroke: exam; pneumonia: chest X-ray). Expect weaker separation for those classes.
- **Limitation for T0**: chief complaint is mapped to 9 values (chest pain, dyspnea, abdominal pain, fever, fall/injury, altered mental status, weakness, other, unknown). No category for syncope, urinary symptoms, skin redness/swelling, GI bleeding signs or focal neuro deficits, so free text with that signal collapses to `other`. Candidate change for the contract owner.

## 6. Leakage controls (top risk, one test for each)
1. **Time**:
   - Feature code sees data only through `AsOfView`, which keeps rows with `known_time < cutoff` (strict; ties excluded; NaT excluded).
   - A lab ordered before the cutoff but resulted after it is excluded.
   - Tests use a hand-built world with exact timestamps (`tests/test_leakage.py`).
2. **Label-proxy fields**:
   - Index-encounter fields are allowlisted per task.
   - A denylist (ED disposition, end time, admission and discharge fields for T0 and T1) is checked at config load.
   - Current-visit diagnoses and complications are denied for T0 and T1 even if their timestamps look early (rough data).
3. **Index-stay final coding (T2)**: diagnoses coded at discharge are excluded by default (**ASSUMPTION**: coding happens after discharge).
4. **Automated leak screen**:
   - Any single feature, or its missingness, with training AUROC above 0.85 fails the run unless allowlisted with a reason.
   - Catches things like "lactate is only drawn after the admission decision".
   - T0: **ASSUMPTION** applied one-vs-rest per class (univariate AUROC is binary). Some legitimately strong pairs may need allowlisting (e.g. lipase for pancreatitis); each needs a written reason.
5. **Split**:
   - Patient-level split (no patient in both train and test) plus a temporal holdout, with a 30-day buffer for T2 labels.
   - Imputation, scaling, encoding, tuning, calibration and threshold choice all happen inside training folds.
   - Test sets are used once.
   - T0: choosing the top-N target classes, and deriving the agreement thresholds, both use training data only.
6. **Perturbation test**: changing every post-cutoff value leaves the feature matrix identical.
7. **Canary rows**:
   - The synthetic data includes extreme post-cutoff labs and vitals that correlate with the label.
   - If they leak, AUROC jumps toward 1.0. A suspiciously high AUROC is itself a red flag.
8. **T0-specific rules and tests**: see §14 (index-visit diagnosis rows of every role denied; X unchanged when the final or proposed diagnosis changes; backdated problem-list entries denied).

## 7. Models (shared `RiskModel` interface v2: `fit`, `predict_proba` (calibrated, n × K), `predict` (binary), `tune`, `contributions`, `explain`, `global_explanation`, `save/load`; `docs/model_interface.md`)
1. **Elastic-net logistic regression**: interpretable baseline; class-weighted; standardized inputs. Multinomial for T0.
2. **Random forest**: nonlinear, robust, little tuning; balanced subsample weights.
3. **LightGBM**:
   - usually the strongest on tabular data
   - native missing handling
   - exact TreeSHAP via `pred_contrib` (per class for multi-class)
   - chosen over XGBoost for speed; easy to swap
4. **Explainable Boosting Machine (GAM with pairwise interactions)**:
   - Different inductive bias from the others: additive shape functions.
   - As readable as LR (a curve per feature) while capturing nonlinearity, e.g. U-shaped vitals.
   - Exact contributions; multi-class with interactions supported (interpret 0.7.8; to confirm at run time).
   - Preferred over a small MLP, which rarely beats boosting on tabular data and is the hardest to explain.
- **Calibration**:
  - Binary (T1, T2): Platt scaling fit on patient-grouped out-of-fold scores, so the final model never calibrates on its own training predictions.
  - Multi-class (T0): temperature scaling on patient-grouped out-of-fold logits. One parameter, keeps the ranking, so the top-3 alternatives do not change.
  - Class weighting distorts probabilities, which is why recalibration matters.
- **Class imbalance**: class weights (LR, RF, LightGBM; EBM sample weights) plus threshold choice. No oversampling.
- **Default model per task** for the API: best out-of-fold score, never chosen on the test set.
  - T0: best OOF top-1 accuracy, ties broken by OOF agreement AUROC (`train.pick_dx_default`). **ASSUMPTION**: team to confirm (agreement AUROC or macro AUROC are the alternatives).

## 8. Tuning and evaluation
- **Nested CV on training patients**:
  - outer 5-fold StratifiedGroupKFold gives honest out-of-fold predictions
  - inner 3-fold randomized search (patient-grouped)
- Search spaces live in `config/models.yaml`. Chosen parameters, and the parameters chosen in every outer fold (a stability check), are logged to `params.json`.
- **Metrics (T1, T2)**: AUROC, AUPRC (more informative at low prevalence), Brier, calibration intercept and slope, plus sensitivity, specificity, PPV and NPV at the threshold.
- **Metrics (T0, `docs/run_outputs.md` v2)**:
  - discrimination: macro AUROC, macro AUPRC (one-vs-rest)
  - calibration and loss: multi-class Brier, log loss, ECE
  - accuracy: top-1, top-3
  - agreement (the task the RN cares about):
    - `agreement_auroc`: how well the support probability separates correct from incorrect initial diagnoses
    - `alert_rate_when_correct`: share of correct initial diagnoses shown "not well supported" (alert burden)
    - `flag_rate_when_incorrect`: share of incorrect initial diagnoses shown "not well supported" (what the tool catches)
    - `precision_well_supported`
  - calibration of P(proposed) and a support-level × correctness table (R)
  - sanity bound: agreement AUROC well below 1.0 (leak check)
- **Threshold**: chosen on out-of-fold predictions, never on test. Policies are placeholders for the team to justify clinically:
  - T2: sensitivity ≥ 0.80, because missing a high-risk discharge costs more than an extra follow-up call.
  - T1: Youden, or a PPV target if bed management can only act on a limited number of flags.
  - T0: agreement-level thresholds from an alert-rate cap (§16).
- **R adds**:
  - patient-cluster bootstrap 95% CIs
  - DeLong tests against the LR baseline (note: ignores repeat visits)
  - calibration plots
  - decision-curve analysis (net benefit across thresholds; binary tasks)
  - T0: multi-class comparison table, support-level reliability, subgroup alert rates, clean-vs-messy table
- **Evaluated on**: `test_random` (unseen patients, same era) and `test_temporal` (unseen patients, later era; a dataset-shift check).
- **T0 clean-vs-messy grid**: train clean/test clean, train messy/test messy, train clean/test messy (§15).

## 9. Explainability
- **Global**:
  - LR coefficients
  - impurity importance (RF) and gain (LightGBM)
  - EBM term importance and shape functions
  - permutation importance (all models, held-out AUROC drop)
  - mean |SHAP / contribution|
  - partial dependence plots (calibrated probability)
  - T0: per class where the method allows it.
- **Local** (`/predict?include_explanation`, `/explain/{patient}`): top-k features with value, contribution and direction, plus the base value.
  - Contributions are in log-odds (LR, LightGBM, EBM) or probability (RF TreeSHAP).
  - They are additive on the uncalibrated model output, which is tested.
  - T0: `contributions(target_class=proposed)`, i.e. what pushes toward or away from the PROPOSED group. Turned into plain-language evidence (§16).
- **Subgroups** (R):
  - AUROC, calibration-in-the-large (O/E), FNR and FPR at the threshold by sex, race, ethnicity, insurance and age band
  - T0: agreement AUROC, alert rate when correct and flag rate when incorrect by the same subgroups
  - cells under 11 patients suppressed

## 10. Serving (`docs/api_contract.md`; round-2 models in `src/ma685/api/dx_schemas.py`)
- **Endpoints (v1, kept)**:
  - `GET /health`
  - `GET /models`: per task × model version, metrics, threshold, features, default flag
  - `POST /predict`: a known `encounter_id`, OR new contract-shaped patient data plus `index_time`
  - `GET /explain/{patient_id}`
- **Endpoints (round 2, additive)**:
  - `POST /check-diagnosis`: raw RN entry (free text, flexible dates, mixed units) + proposed diagnosis + `check_time` → decision-support response.
    - Pipeline: normalize → contract → AsOfView (cutoff = `check_time`) → features → model → decision support.
  - `GET /vocab/search?domain=dx|med|lab|allergen&q=`: autocomplete.
  - `POST /normalize/preview`: parse one value as the RN types it and show how it was read.
- **New data** goes through the same leakage guard as training. The response reports how many rows were ignored for being after the cutoff, and which feature groups were empty.
- **Disclaimer**: every response carries it (body and/or `X-MA685-Disclaimer` header).

## 11. Risks and limitations
- Round-2 risks (automation bias, alert fatigue, label noise, normalization errors, ...) are in **§18**.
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
  - T0: a BNP or D-dimer being ordered already reflects the clinician's working hypothesis, so it partly echoes the proposed diagnosis even though the diagnosis itself is not an input.
- **Repeat visits**: the same patient contributes several index events. Grouped CV handles leakage but not the correlation in CIs (handled by the cluster bootstrap in R; not by DeLong).
- **Synthetic data**: all current numbers are on synthetic data and say NOTHING about real performance. They only show that the pipeline runs and the guards work.
- **Privacy**:
  - Never commit or paste real data (`DATA_HANDLING.md`).
  - Trained tree and EBM models can memorize rare individuals.
  - Credentialed-data DUAs forbid online AI tools.

## 12. Open questions for when we get data
- Round-2 questions (initial vs final diagnosis recording, problem lists, site formats, clinical partners) are in **§19**.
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

---

# Round 2

## 13. Task reframing (dx_check)
- **What the RN does**: enters chart data (7 variable groups) plus the diagnosis given for the current ED visit.
- **What the app returns**: decision support on whether the chart supports that diagnosis.
  - agreement level + support probability
  - top-3 alternatives
  - plain-language evidence
  - completeness and "please confirm" warnings
  - disclaimer
- **Formulation (chosen: option a, multi-class)**:
  - Model: P(final group = k | chart) for K = N target groups + `other`.
  - Support = calibrated P(final = proposed group | chart).
  - Alternatives = the top-3 classes other than the proposed one, highest first.
  - The proposed diagnosis is never a model input. It is used only after prediction, to pick which probability to report.
- **Options compared**

| | (a) multi-class (chosen) | (b) one binary model per diagnosis | (c) pairwise agreement score |
|---|---|---|---|
| Shape | 1 model, K classes | N models (× 4 algorithms = 4N) | 1 model f(chart, proposed) → P(agree) |
| Probabilities | one distribution, sums to 1 | do not sum to 1; not comparable across models | one number per pair; needs its own calibration |
| Alternatives | free: rank the other classes | need ad hoc rescaling to rank | must score every candidate pair |
| Training data | every visit trains every class | each model sees few positives for rare classes | needs artificial negative pairs (sampling choices change the answer) |
| Proposed dx as input | no | no | yes, by construction → anchoring/echo risk |
| Unseen diagnoses | out of scope | out of scope | can score in principle (its one advantage), irrelevant for a fixed target set |
| Calibration | temperature scaling, 1 parameter | N separate Platt fits | hard: depends on the negative sampling |
| Explanation | per-class contributions toward the proposed class | per-model | entangled with the proposed-dx input |
| Cost | out-of-scope diagnoses get no score | 4N models to train, tune, monitor | label construction and calibration effort |

- **Why chart-only input**:
  - **Anchoring**: if the proposed diagnosis is an input, the model learns "final = initial" (≈ 80% of the time true) and mostly echoes it. That is the error mode we want to catch.
  - **Automation bias**: an echo looks like independent confirmation. RNs and physicians may then trust the original diagnosis more, not less.
  - **Independence**: disagreement between the chart-only distribution and the proposed diagnosis is informative only if the model did not see the proposal.
  - **Cost**: loses whatever the clinician knew that is not in the structured chart (exam, ECG, imaging, gestalt). Accepted; stated in "what the tool does not do" (§16).
  - Residual echo: test ordering reflects the working hypothesis (a D-dimer is ordered because PE is suspected). See §11 and §18.
- **Target set**:
  - `config/diagnosis_targets.yaml`: a curated pool of 15 commonly confused ED groups, chosen as a coherent differential by presentation:
    - dyspnea: pneumonia, heart failure exacerbation, COPD/asthma exacerbation, pulmonary embolism
    - chest pain: ACS, PE
    - infection / fever: sepsis, UTI/pyelonephritis, cellulitis, pneumonia
    - metabolic / renal: DKA/hyperglycemic crisis, AKI
    - abdominal: GI bleed, acute pancreatitis, decompensated chronic liver disease
    - neuro / collapse: stroke/TIA, syncope
  - `n_targets: 10` = top 10 of the pool by frequency of the FINAL diagnosis in the TRAINING data (ties by pool order). All other final diagnoses → `other`.
  - N is config. Changing N or the pool needs a retrain, not a code change. The chosen class list is saved with the run (`classes_`) and served by the API.
  - **ASSUMPTION**: the top 10 by frequency on real data will differ from synthetic; the front end must read the list from the API, not hard-code it.
  - Tradeoff for larger N: more diagnoses assessed, fewer cases per class, harder calibration, more alternatives that are clinically unrelated.
- **Out-of-scope handling**:
  - Proposed diagnosis maps to a group that is not one of the N targets (including pool groups ranked below N, and `other`) → `in_scope = false`, no agreement level, no support probability, the config message ("outside the conditions the tool was built to assess").
  - Proposed text that cannot be matched (status `unmapped`) → not silently treated as out of scope. The RN is asked to pick from autocomplete or confirm.
  - Low-confidence match (status `review`) → scored, but with a "please confirm" note at the top of the results.
  - **ASSUMPTION / team decision**: whether to still show the top-3 groups for an out-of-scope proposal. Proposal: show them under "Conditions the tool can assess that fit this chart", never as a replacement for the proposal.
  - If `other` is among the top alternatives → shown as "A condition outside the modeled set", not hidden.

## 14. Label definition (dx_check; source of truth: `docs/data_contract.md` "Label definitions", `config/tasks.yaml`)
- **Index event**: adult ED visit with an initial diagnosis (`dx_role = initial`, `seq_num = 1`).
- **Proposed diagnosis**: that initial diagnosis, mapped to its group. Compared with the output only.
- **Cutoff**: the initial diagnosis `recorded_time` (strict `<`). Models "the RN checks right when the working diagnosis is entered".
- **Which diagnosis counts as "correct"** (the confirmed final diagnosis):
  - Admitted (an inpatient stay with `linked_ed_encounter_id` = this visit) → that admission's principal discharge diagnosis (`final_principal`).
  - Not admitted → the ED visit's own `final_principal`.
  - Mapped: ICD code → vocabulary concept → `dx_group` → one of the N targets or `other`.
  - Why the admission diagnosis wins: it reflects the most work-up (imaging, cultures, echo, serial troponins), so it is the closest reference standard we have.
  - Consequence: label quality differs by disposition. Admitted patients get a better-worked-up label than discharged ones.
- **Timing**:
  - The label can arrive days or weeks later (discharge coding). It is never needed at serving time.
  - Features use only rows with `known_time < cutoff`; the label is free to use anything after.
  - Admissions still open at the data end have no final diagnosis → excluded (missing final dx).
  - **ASSUMPTION**: coding lag only matters for features from prior encounters (`coding_lag_days`, default 0).
- **Exclusions**: died in the ED; left without being seen; no final principal diagnosis; no initial diagnosis; age < 18.
  - **ASSUMPTION**: transfers out and AMA are kept, labelled by the ED final diagnosis. Their labels are weaker (less work-up). Candidate sensitivity analysis.
  - **ASSUMPTION**: only the principal initial diagnosis (`seq_num = 1`) is checked. A second working diagnosis is ignored.
  - Open: if an admitted visit has no admission `final_principal`, does it fall back to the ED final or get excluded? `tasks.yaml` (`..._else_ed_final_principal`) and the contract wording differ (see final report).
- **Label noise** (labels are "confirmed final diagnosis", not ground-truth disease):
  - **Coding practice**:
    - Sepsis sequencing rules: sepsis present on admission is coded principal, so ED "UTI" + admission "sepsis due to UTI" counts as a mismatch even though the ED diagnosis was clinically reasonable.
    - Combination codes: COPD with acute lower respiratory infection (J44.0) lands in `copd_asthma`, not `pneumonia`.
    - Symptom codes as ED finals: "chest pain, unspecified", "dyspnea" → `other`, though the RN's proposal may have been a target group.
    - Specificity: "hyperglycemia" vs DKA; cirrhosis codes vs decompensation.
  - **Evolving diagnoses**: working "pneumonia" → CT shows PE; "chest pain" → troponin rise → NSTEMI; "UTI" → bacteremia → sepsis. The initial diagnosis was reasonable at the cutoff; the label reflects later information.
  - **ED final vs admission final**: ED "CHF exacerbation" → admission principal "pneumonia" (both treated); ED "syncope" → admission "NSTEMI". The ED final is often a symptom; the admission final is a cause.
  - **Coexisting conditions**: HF and pneumonia together; only one is principal. The other is counted as "incorrect" though present. Single-label target vs multi-label reality.
  - Synthetic data: about 20% initial ≠ final, with a designed confusion structure (HF ↔ COPD ↔ pneumonia, PE ↔ pneumonia, sepsis ↔ UTI, ...). Real noise rate and structure unknown (contract estimate 15–25%).
  - Consequences: agreement AUROC has a ceiling below 1; "not well supported" ≠ "wrong"; calibrated probabilities describe agreement with coding, not truth.
  - Possible extension (not implemented): a lenient agreement metric that also counts the proposal correct if it appears among `final_secondary` codes.
- **Leakage rules and their tests** (`tests/test_leakage_dx.py`):
  - All diagnosis rows of the index ED visit AND its linked admission are denied, any role (initial, final_principal, final_secondary, problem_list), whatever their timestamps say.
    - Test: the final diagnosis cannot reach the feature matrix (no feature derives from those rows).
  - Index-visit complications denied (`current_encounter_denied_tables: [diagnoses, complications]`).
  - Problem-list entries are features only if `recorded_time < cutoff` AND not linked to the index visit or its admission.
    - Test: a problem-list entry backdated in rough data but tied to the current encounter is denied.
  - Perturbation tests:
    - changing the final diagnosis leaves X identical
    - changing the proposed diagnosis leaves X identical (it only enters the agreement step)
  - Index-encounter fields allowlisted (start, triage time, acuity, chief complaint). Disposition, end time and admission fields denied: disposition alone predicts final group (sepsis and HF are admitted more often).
  - Top-N target selection and agreement thresholds computed on training/OOF data only.
  - Canary rows: post-cutoff BNP, D-dimer, lipase, troponin consistent with the final diagnosis. Leak → agreement AUROC near 1.0.
- **Training vs serving cutoff** (to resolve): training cutoff = initial diagnosis time; the API cutoff = `check_time` (default "now"). If the RN checks hours later, the app sees more results than the model saw at training. Proposal: the front end labels `check_time` as "time the diagnosis was given" and pre-fills it. See §18.

## 15. Data cleaning and normalization strategy (`src/ma685/normalize/`, `docs/raw_sources.md`)
- **Principles**:
  - **Raw kept next to normalized**: `dx_text` keeps the written diagnosis; every normalized value has a provenance row with `raw_value` and `normalized_value`.
  - **Provenance**: one row per normalized field value: table, row_id, field, raw, normalized, method (exact, abbreviation, synonym, icd_pattern, fuzzy, unit_conversion, date_format, bp_split, censored, column_map), confidence, status, source column. Every decision is traceable and reversible.
  - **Confidence thresholds** (`config/normalization.yaml`):
    - ≥ 0.92 → `auto` (accepted)
    - 0.75–0.92 → `review` (used, flagged, sent to the review queue)
    - < 0.75 → `unmapped` (kept as raw text, NOT used as a coded value)
    - columns: ≥ 0.90 pre-filled as "proposed" only; a human always confirms
  - **Review queue**: `review_queue.csv` = review and unmapped rows with the top-3 candidates. Human decisions (`confirmed`, `rejected`) are stored in `config/review_decisions.csv` and re-applied on every load.
  - **Never guess silently**: every non-exact step is logged; ambiguity is flagged, not resolved by guessing; an unmapped REQUIRED column stops the load with an error.
  - **Same pipeline in training and in the app**: one `normalize_record()`. The API runs RN input through it; `/normalize/preview` shows the RN how a value was read.
  - **Deterministic and offline**: rapidfuzz edit distance + curated dictionaries. No embedding model (would need a download; harder to audit).
  - **Data-quality report per load** (JSON + Markdown): % auto / review / unmapped per field, unmapped terms by frequency, date-format decisions and ambiguity counts, unit conversions, impossible values, duplicates and conflicts, quarantined rows.
- **1. Column names**
  - Problem: `pt_age`, `HeartRate`, `Dx`, `DOB`, `ResultDT`, `Lab Result`; different per site.
  - Approach: `python -m ma685 suggest-columns <dir>` → name similarity (lower-case, split camelCase, expand abbreviations) + type/value checks (parses as date? numeric range? overlap with the vocabulary?) → proposals in `config/column_map.yaml` with confidence, method, status `proposed`.
  - A human sets `confirmed`. Wide vs long vitals layout declared per file. Combined columns mapped as `split:sbp/dbp`.
  - Required field without a confirmed mapping → load fails loudly.
- **2. Synonyms and overlapping concepts**
  - Problem: "liver failure", "ESLD", "stage 4 cirrhosis", "decompensated cirrhosis"; "CHF" vs "HFrEF" vs "cardiomyopathy".
  - Approach: vocabulary concepts (`data/vocab/diagnoses.csv`) with preferred term, ICD-10, synonyms, abbreviations, `specificity`.
  - Concept hierarchy (`groups.csv`: group → parent_group): overlapping concepts are separate concepts in one group. Cirrhosis and liver failure are grouped, not merged. The specific concept is kept for display and audit; the model uses the group.
  - `grouping_note` records why concepts were grouped (reviewable by a clinician).
  - Code and text together ("CHF (I50.9)"): code wins when consistent; conflict → review.
  - **ASSUMPTION / recommendation**: negation and uncertainty cues ("r/o PE", "?PE", "no hx of CHF", "hx of") are not parsed; such entries go to review, never auto-accepted.
- **3. Typos and abbreviations**
  - Problem: "cirhosis", "pnuemonia", "CHF exac", "afib", "HTN", "PCN", brand names ("Lasix").
  - Approach: exact → abbreviation dictionary (by domain: dx, med, lab, allergy) → synonym → code pattern (ICD/LOINC/RxNorm) → fuzzy. Each step has its own confidence.
  - Hazards to test: meaning-flipping near-misses (hypo/hyperglycemia, hypo/hyperkalemia; 1 character apart), ambiguous abbreviations ("MS": morphine sulfate / multiple sclerosis / mitral stenosis), very short strings.
  - **Recommendation**: fuzzy-only matches with a small margin between the top 2 candidates, or a hypo/hyper-type difference, go to review regardless of score.
- **4. Dates**
  - Problem: ISO, MM/DD/YYYY, DD/MM/YYYY, "12 Mar 2023 14:05", with or without time, with or without a time-zone offset.
  - Approach: infer the format per (site, file, column) from unambiguous values (day > 12), needing at least 5 (`min_unambiguous_evidence`).
  - Columns where every value is ambiguous are flagged, never guessed row by row. The app uses `date_format_hint` (MDY/DMY), else flags.
  - Time-zone-aware values → local naive time (`America/New_York`). Date-only → end of day (conservative; round-1 rule).
  - Why it matters: a day/month swap can move a lab across the cutoff (leak or loss) or make a prior visit look current.
  - **ASSUMPTION**: no 2-digit years or spreadsheet serial dates in the real extract; check on arrival.
- **5. Units and values**
  - Units: °F → °C, lb → kg, glucose mmol/L → mg/dL, creatinine µmol/L → mg/dL, per the `accepted_units` in `data/vocab/labs.csv`. Unknown unit → review.
  - High-risk conversions: troponin ng/mL vs ng/L (× 1000) and conventional vs high-sensitivity assays (not interchangeable); D-dimer FEU vs DDU. Flag, do not convert silently.
  - Missing unit inferred from the plausible range only with status `review` (e.g. temp "101.2" → °F).
  - Values:
    - BP "120/80" → sbp + dbp (`bp_split`)
    - "<0.5", ">1000" → value at the limit, method `censored`
    - "pending", "see note", "cancelled" → NOT a result: no value and no known_time
    - "12.3 H" → value 12.3, flag stripped
    - impossible (HR 400, temp 45 °C, weight 900 kg) → NA + flag, never clipped
- **6. Duplicates and conflicts**
  - Exact duplicate rows → one kept, count reported.
  - Same patient under two IDs (two sites, typos in identifiers) → flagged as a duplicate group, never auto-merged.
  - Conflicting fields (two birthdates, two sexes) → listed in the report. **ASSUMPTION**: the record being scored keeps its own value; the conflict is a note.
  - Near-duplicate results (same lab, minutes apart, different values) → both kept, flagged.
  - **Recommendation**: use the duplicate group as the CV grouping key so the same person cannot sit in train and test under two IDs.
- **Testing against a messy synthetic truth key**
  - `generate.py --messy`: two sites with different column names and date conventions, synonyms, typos, abbreviations, mixed units, BP strings, censored and pending labs, duplicate patients with conflicting birthdates.
  - Hidden `truth/` folder (column map, true values per (site, file, line), duplicate groups). The normalizer never reads it; only the evaluation does.
  - Unit tests with deliberately messy examples for every problem type.
  - Targets: auto-accept precision ≥ 0.98; every low-confidence item in the review queue; nothing dropped silently (every raw row ends as a contract row, a quarantined row or a report line); column-map accuracy.
- **Clean-vs-messy evaluation**
  - Grid: train clean/test clean (reference); train messy/test messy (the real-data scenario); train clean/test messy (what serving messy RN input to a clean-trained model costs).
  - Reading: messy→messy close to clean→clean = the normalizer preserves the signal.
  - Caveat: we wrote both the mess and the cleaner, so synthetic results overstate real performance. Real data will contain problems we did not imagine.

## 16. Decision-support framing (`config/decision_support.yaml`, `src/ma685/decision.py`)
- **Agreement levels** (from the calibrated support probability p):
  - `well_supported` ("Well supported by the chart"): p ≥ upper threshold (placeholder 0.55)
  - `uncertain` ("Uncertain: the chart partly supports it"): lower ≤ p < upper (placeholder 0.20)
  - `not_well_supported` ("Not well supported by the chart"): p < lower
- **How the thresholds are chosen** (`derive_from_oof: true`):
  - On patient-grouped out-of-fold predictions only, never on test.
  - Lower threshold: at most 10% of CORRECT initial diagnoses fall below it (`max_alert_rate_when_correct`) → caps alert burden.
  - Upper threshold: the "well supported" band has observed correctness ≥ 0.90 (`min_precision_well_supported`).
  - Written to `decision_support.json` in the run folder; the API serves those values.
  - Test-set report: alert rate when correct, flag rate when incorrect, precision of "well supported".
  - **ASSUMPTION / open**: one global pair of thresholds. Rare classes (e.g. PE) have low prior probability, so correct rare diagnoses may be flagged more often. Report alert rate per class and per subgroup; per-class thresholds are an option.
  - Edge case to handle: if the derived upper threshold falls below the lower one, fail the run (do not silently reorder).
- **Wording rules**:
  - Never "wrong", "incorrect", "error", "misdiagnosis", "rule out", "confirms", "ruled in".
  - Describe the chart, not the clinician: "not well supported by the entered chart data", not "the diagnosis is not supported".
  - Alternatives: "Other conditions that fit this chart", not "should be" or "consider changing to".
  - Probabilities: one decimal % plus a frequency phrase where space allows ("about 3 in 10 similar charts"). **ASSUMPTION**: the team decides whether to show the number at all (risk of over-trust, §18).
  - No treatment, order or disposition advice.
  - Level is always text + icon + color, never color alone.
- **Evidence in plain language**:
  - Top 6 features (`evidence_top_k`) by |contribution| toward the PROPOSED group.
  - Template: `<display name> <qualifier> (<value> <unit>): supports | contradicts`, e.g. "WBC elevated (15.2 ×10³/µL): supports".
  - Qualifier from reference ranges (elevated / low / within range).
  - Missing-value features: "No BNP result entered", never "BNP normal".
  - Caveat shown in an info expander: evidence explains the model's estimate, not the cause of the patient's illness. Contributions are on the model scale (log-odds or probability), not percentage points.
- **Completeness warning**:
  - Score = fraction of key fields present: vitals (HR, SBP, RR, SpO2, temp), labs (WBC, Hgb, Na, K, creatinine, glucose), demographics (age, sex), current visit (chief complaint, acuity). 15 fields.
  - Below 0.6 → warning listing the missing key fields, and the agreement level moves one step toward "uncertain" (`confidence_reduced = true`).
  - Note: this also turns some "not well supported" results into "uncertain" when data are sparse. Intended (less confident = fewer alerts), but documented.
- **Normalization warnings**:
  - Every `review` or `unmapped` value shown as a "please confirm" note: "We read 'cirhosis' as cirrhosis (0.86). Please confirm."
  - `needs_confirmation = true` → the notes appear above the result.
  - `heavy_normalization` (> 30% of entered values needed non-exact matching) → an extra note.
  - Rows ignored because their time is at or after the check time are counted and shown.
- **Disclaimer** (config text, every result screen and in the footer): decision support only; estimates how well the entered chart supports the diagnosis; does not make or rule out diagnoses; clinical judgment decides; research prototype, not for clinical use.
- **What the tool does NOT do**:
  - diagnose, confirm or rule out anything
  - assess diagnoses outside the N modeled groups
  - use imaging, ECG, physical exam, notes or clinician gestalt
  - recommend tests, treatment, orders or disposition
  - change or write to the chart
  - store what the RN entered
  - replace the treating clinician's judgment; it has not been validated for patient care

## 17. Front-end screens (Streamlit, `frontend/`; calls the FastAPI)
- **Patient-file upload** (`frontend/upload.py`):
  - **Formats.** A CSV in long format, one row per item (`section,name,value,unit,time,detail`), or a JSON entry (as saved by the app, or a full `/check-diagnosis` request). Templates can be downloaded from the panel.
  - **Fills the form, never submits.** Values stay as typed, so the same normalization and "please confirm" notes apply. Bad rows are skipped and listed by row number.
  - **Privacy.** A "synthetic only" tick box gates the uploader, files stay in memory, and the 1 MB / 2,000-row limits apply.
  - **Round trip.** Entry → CSV → entry is exact for all example patients (tested).
- **Wireframe (flow)**

```mermaid
flowchart TB
  subgraph ENTRY["Screen 1: Patient entry"]
    direction TB
    E0["Header: disclaimer, Load example clean or messy, Clear form"]
    E1["Tab: Demographics"]
    E2["Tab: Current visit and proposed diagnosis"]
    E3["Tab: Labs, editable table"]
    E4["Tab: Vitals, editable table"]
    E5["Tab: Medications"]
    E6["Tab: Allergies"]
    E7["Tab: History and prior visits"]
    E0 --> E1 --> E2 --> E3 --> E4 --> E5 --> E6 --> E7
  end
  subgraph RESULTS["Screen 2: Results panel"]
    direction TB
    RES["Please-confirm notes, if any"]
    R1["Agreement badge: icon, text, color"]
    R2["Support probability"]
    R3["Top-3 alternatives"]
    R4["Evidence bar chart: supports vs contradicts"]
    R5["Completeness warning"]
    R6["Rows ignored after check time"]
    R7["Disclaimer"]
    RES --> R1 --> R2 --> R3 --> R4 --> R5 --> R6 --> R7
  end
  START(["RN opens the app on a tablet"]) --> E0
  E2 -.-> VOC["GET /vocab/search<br/>autocomplete"]
  E3 -.-> PREV["POST /normalize/preview<br/>shows how a value was read"]
  E7 --> SUBMIT["Button: Check diagnosis"]
  SUBMIT --> API["POST /check-diagnosis"]
  API --> SCOPE{"Proposed diagnosis in scope?"}
  SCOPE -->|no| OOS["Out-of-scope message<br/>no score, disclaimer"]
  SCOPE -->|yes| RES
  R7 --> EDIT["Edit entry and re-check"]
  OOS --> EDIT
  EDIT --> E0
```

- **ASCII sketch: entry form** (tablet portrait, 768 × 1024)

```
+--------------------------------------------------------------------+
| MA685 Diagnosis Check        [Load example v] [Clear form]         |
| ! Decision support only. Research prototype, not for clinical use. |
+--------------------------------------------------------------------+
| [Demographics][Current visit + Dx][Labs][Vitals][Meds][Allergies]  |
| [History + prior visits]                                           |
+--------------------------------------------------------------------+
| Current visit + Dx                                                 |
|  Arrival time    [ 03/14/2026 08:31       ] -> read as Mar 14 08:31|
|  Triage time     [ 08:52                  ]                        |
|  Chief complaint [ SOB, worse x3d         ] -> read as: dyspnea    |
|  Acuity (ESI 1-5)[ 2 ]                                             |
|  Diagnosis given [ CHF exac            v ] -> Heart failure        |
|                    exacerbation (I50.9)  [Confirm] [Change]        |
|  Time diagnosis was given [ 09:40 ]   Date format [MDY v]          |
+--------------------------------------------------------------------+
| Labs (editable table; add / remove rows)                           |
|  Name    | Value  | Unit    | Result time | Read as                |
|  BNP     | 1450   | pg/mL   | 09:10       | bnp 1450 pg/mL     ok  |
|  trop    | <0.01  | ng/mL   | 09:15       | censored, unit ?  !    |
|  WBC     | 9.8    |         | 09:05       | 9.8 x10^3/uL       ok  |
|  lactate | pending|         |             | not a result yet   i   |
|  [+ Add lab]                                                       |
+--------------------------------------------------------------------+
|                 [   Check diagnosis   ]  (large button)            |
+--------------------------------------------------------------------+
```

- **ASCII sketch: results panel**

```
+--------------------------------------------------------------------+
| Please confirm (2)                                                 |
|  - We read 'CHF exac' as heart failure exacerbation (0.94).        |
|  - Troponin unit 'ng/mL' converted to ng/L (x1000). Please confirm.|
+--------------------------------------------------------------------+
| [ (check icon) WELL SUPPORTED BY THE CHART ]   support 72%         |
|  Proposed: Heart failure exacerbation (I50.9)                      |
+--------------------------------------------------------------------+
| Other conditions that fit this chart                               |
|  1. Pneumonia ............................ 12%                     |
|  2. COPD or asthma exacerbation ..........  7%                     |
|  3. A condition outside the modeled set ..  5%                     |
+--------------------------------------------------------------------+
| What in the chart drives this                                      |
|                          contradicts | supports                    |
|  BNP elevated (1450 pg/mL)           |##########                   |
|  Prior heart failure on problem list |######                       |
|  SpO2 low (89 %)                     |###                          |
|  Temp within range (37.0 C)          |##                           |
|  WBC within range (9.8)              |#                            |
|  No D-dimer result entered       ##  |                             |
+--------------------------------------------------------------------+
| ! Data completeness 0.73: missing creatinine, glucose, potassium.  |
| i 1 row ignored: entered after the check time.                     |
+--------------------------------------------------------------------+
| Decision support only. Does not make or rule out diagnoses.        |
| Clinical judgment decides. Research prototype, not for clinical use|
|                         [ Edit entry and re-check ]                |
+--------------------------------------------------------------------+
```

- **Entry behavior**:
  - Free text allowed everywhere; the normalized reading is shown next to the field ("read as") with ok / ! / i markers that have text labels.
  - Validation as you type flags implausible values; it never blocks submission.
  - Diagnosis and medication autocomplete via `/vocab/search`; free text still accepted.
  - Allergies as a multi-select with free entry.
  - Labs and vitals in `st.data_editor` (add/remove rows).
  - "Load example patient": clean and messy synthetic versions.
- **Tablet notes**:
  - Target: 768 × 1024 portrait (also landscape). Single column; no hover-only information.
  - Touch targets ≥ 44 × 44 px via CSS; large primary button; spacing between adjacent controls.
  - Value fields are text (so "<0.5" and "pending" work). Tradeoff: no numeric keypad by default. **ASSUMPTION**: acceptable; revisit with RN feedback.
- **Accessibility notes**:
  - Agreement shown as icon + text + color, never color alone; palette distinguishable with color-vision deficiency; contrast ≥ 4.5:1.
  - Every field has a visible label with its unit; errors shown next to the field in text.
  - Logical keyboard tab order (external keyboards on tablets).
  - Evidence chart also listed as text rows (screen readers cannot read the bars). **ASSUMPTION**: Streamlit's screen-reader support is limited; test with a screen reader if time allows.
  - No session time-outs that drop entered data mid-entry.
- **No persistence**:
  - State lives only in `st.session_state` for the browser session. No database, no files, no browser storage.
  - "Clear form" wipes the session; closing the tab ends it.
  - API: request bodies are not logged or stored. **ASSUMPTION**: to verify in the API code and uvicorn log settings.
  - Demo mode uses synthetic examples only. No real patient data in demos or screenshots.
- **Run**: `.\scripts\demo.ps1` starts the API (trained model, or mock fallback) and Streamlit. Tested with Streamlit AppTest (load example → submit → results render).

## 18. Round-2 risks and mitigations
- **Automation bias** (the RN or physician accepts the tool's view instead of thinking)
  - Mitigation: chart-only model (no echo of the proposal); "decision support" wording; alternatives shown even when well supported; evidence shown so the reasoning can be checked; disclaimer on every result; no auto-action.
- **Alert fatigue** (too many "not well supported" results get ignored)
  - Mitigation: lower threshold capped at ≤ 10% alerts among correct diagnoses (OOF); report the real alert rate on test and per class; the completeness rule softens alerts on sparse data; tunable in config with clinical partners.
- **Label noise in the "correct" diagnosis** (coding practice, evolving diagnoses, coexisting conditions)
  - Mitigation: call the label "confirmed final diagnosis"; never say "wrong"; prefer the admission diagnosis (most work-up); document noise examples (§14); sensitivity analyses (ED final only; lenient secondary-dx agreement); expect an agreement-AUROC ceiling below 1.
- **Normalization errors that change a record's meaning**
  - Examples: cirrhosis and liver failure merged into one concept; DD/MM read as MM/DD moves a lab across the cutoff; troponin ng/mL read as ng/L (1000× off); "hypoglycemia" fuzzy-matched to "hyperglycemia"; "r/o PE" read as PE.
  - Mitigation: grouped-not-merged hierarchy; per-column date inference with ambiguity flags (no row-by-row guessing); high-risk unit conversions flagged; meaning-flip near-misses and negation cues to review; raw value kept next to normalized; provenance; "please confirm" notes; auto-accept precision ≥ 0.98 tested against the truth key.
- **Over-trust in confidence scores** (a calibrated 0.72 read as certainty; match confidence read as correctness)
  - Mitigation: show levels first, numbers second; frequency wording; calibration plots and ECE reported; calibration is on synthetic or one site only, so state it; normalization confidence is labelled "match confidence", not probability of being right.
- **Out-of-scope diagnoses** (proposal outside the N groups, or truth is `other`)
  - Mitigation: explicit "not assessed" message, no score; `other` shown as an alternative, not hidden; the RN sees the list of assessable conditions; N is config.
- **Distribution shift between sites** (case mix, coding habits, assays, units, column formats)
  - Mitigation: temporal holdout; clean-vs-messy grid; per-site data-quality report; review the column map and vocabulary per site; recalibrate (temperature, thresholds) per site before use; monitor alert rate.
- **Fairness of alert rates across subgroups** (e.g. more "not well supported" for correct diagnoses in one language or insurance group)
  - Mitigation: report alert rate when correct, flag rate when incorrect and agreement AUROC by sex, race, ethnicity, insurance, language and age band (small cells suppressed); race/ethnicity not inputs by default; investigate gaps before any use.
- **Free-text entry errors at the bedside** (typo, wrong unit, wrong field, value in the wrong row)
  - Mitigation: "read as" preview while typing; plausibility flags; unit labels on every field; summary of normalization notes before the result; nothing silently dropped; edit-and-re-check loop.
- **Privacy of RN-entered data**
  - Mitigation: no persistence (session only); no request-body logging; local deployment; synthetic examples for demos; no real data in the repo (`DATA_HANDLING.md`); PHI rules apply if ever used with real patients.
- **Training/serving cutoff mismatch** (model trained at the initial-diagnosis time; RN may check later with more results)
  - Mitigation: `check_time` labelled as the time the diagnosis was given; rows after it ignored and counted; document the gap; option to train with a later cutoff if checks happen later in practice.
- **Residual echo through test ordering** (BNP ordered because HF is suspected)
  - Mitigation: document; ablation without order-dependent missingness indicators as a sensitivity analysis.
  - Limitation: the synthetic generator makes only POST-cutoff orders depend on the initial diagnosis, so synthetic agreement metrics cannot show this echo. Real data may look better than it is. Possible extension: a generator mode where some pre-cutoff orders follow the working diagnosis, reporting agreement AUROC with and without it.
- **Proposed diagnosis echoed through RN-entered history** (found by the reviewer)
  - Example: proposed "CHF exacerbation" plus "CHF" typed in History without a date was treated as current, so the model saw it.
  - Mitigation: undated history assumed to predate the visit and sent to review; problem-list rows recorded at or after ED arrival denied for dx_check; note when a history item matches the proposed group; tested (X unchanged).
- **Date-only diagnosis times** (a date without a clock time)
  - End-of-day is conservative for feature rows but moves a cutoff anchor past ED departure (a leak). Date-only initial-diagnosis times are treated as missing (visit excluded), and cutoffs outside the ED visit are excluded.
- **Duplicate-patient detection is weak without identifiers**
  - Matching uses birth date, sex and race only. On the messy synthetic extract, recall was 0.44: duplicates with conflicting birth dates are missed. Duplicates across the train/test split leak a little; the split key mitigates this only in synthetic data.
  - Mitigation for real data: use an MRN crosswalk or enterprise patient ID if available; add fuzzy name/DOB matching under the data-use agreement.
- **Support probability is not "probability the initial diagnosis is right"**
  - The clinician who gave the initial diagnosis knows things the chart-only model does not. On synthetic data, in-scope initial diagnoses were right about 77% of the time while the model's top-1 was about 60%, so support values sit far below observed correctness. The thresholds are therefore derived on OOF data, never assumed, and the UI shows levels before numbers.

- **Labs at the app are richer than labs at the training cutoff** (finding from the Phase 3 review):
  - In training the cutoff is the initial diagnosis time, and most results are not back by then. Share of dx_check visits with a result before the cutoff: WBC 3.8 %, creatinine 17.9 %, troponin 8.7 %, BNP 0.7 %, lipase and D-dimer 0.5 %. Vitals are present in 97 %.
  - An RN checking later will often enter these labs. The model has seen them, but rarely, so their effect at serving is extrapolated, and the thresholds and calibration were derived on visits that mostly had no labs.
  - Mitigations:
    - The app asks for the time the diagnosis was given (`check_time`), and anything after it is ignored.
    - Treatment given during the visit is not used.
    - The completeness score already says when key labs are missing.
  - On real data, the fix is to train with the cutoff the app will use (for example "initial diagnosis + 2 h", or the time of the RN check if it is logged) and re-derive the thresholds. This is a one-line `cutoff` change in `config/tasks.yaml` plus a rerun.

## 19. Round-2 open questions
- **Real data**:
  - How are initial (working) vs final diagnoses recorded? A separate field, the first ED diagnosis entry, the problem list, or free text in notes?
  - Is there a timestamp for when the working diagnosis was entered? Is it a real event time or a batch time?
  - Coding lag: when are ED final and admission principal diagnoses assigned relative to departure/discharge? Are they revised later?
  - Which systems hold problem lists, and are entries dated? Can entries be linked to (or separated from) the current encounter?
  - Site-specific formats: column names, date conventions (MDY/DMY), time zones, units (troponin assay type, D-dimer FEU/DDU), BP stored as one string or two columns, censored-value conventions.
  - How are patients matched across sites (duplicate IDs)? Is there an enterprise ID?
  - How often is the ED final a symptom code rather than a diagnosis?
  - Volume per target group after exclusions: which 10 groups are the most frequent at this site?
  - Is height recorded (for BMI)? It is not in the contract yet.
  - Free-text chief complaint available, or only a coded list?
- **Clinical partners**:
  - Acceptable alert rate among correct diagnoses (placeholder ≤ 10%) and minimum precision for "well supported" (placeholder 0.90).
  - Who confirms normalization decisions (column map, review queue): a data analyst, a nurse informaticist, a clinician? How fast?
  - Is the target list the right differential? Any group to add or split (e.g. NSTEMI vs unstable angina, HHS vs DKA)?
  - Should out-of-scope proposals still show alternatives?
  - Show the support probability as a number, or only the level?
  - When in the workflow would the RN check: at the time the diagnosis is given, or later? (decides the cutoff)
  - Which subgroup differences in alert rates would block use?
  - Is "decompensated chronic liver disease" meant to include compensated cirrhosis codes (current ICD prefixes do)?

## 20. Results (round 2)
Synthetic data only: these numbers check that the pipeline works and is leak-free. They say nothing about how it would perform on real patients.

- **Run:** `runs/20261207-213426-full-r2`.
  - Data: synthetic clean (seed 685, 5,000 patients) plus the messy two-site extract of the same patients.
  - N targets: 10. Classes: pneumonia, heart_failure, copd_asthma, pulmonary_embolism, acs, sepsis, uti, aki, gi_bleed, liver_decompensation, other.
  - dx_check index events: 14,082 clean and 13,580 messy.
  - Split: train 8,315 (2,940 patients) · test_random 2,927 (1,052) · test_temporal 761 (516).
- **Full report:** `analysis/output/20261207-213426-full-r2/report.html`, with 46 figures and tables in `tables/`.
  - CIs are 95 % percentile intervals from 500 patient-cluster bootstrap samples (split_key).
  - The R metrics match `metrics.parquet` to 3e-16 on all 616 values compared.

### 20.1 dx_check model comparison (train clean, `test_random`, n = 2,927)
| Model | Macro AUROC | Macro AUPRC | Brier (multi) | Log loss | ECE | Top-1 | Top-3 | Agreement AUROC | Alert rate when correct | Flag rate when incorrect | Precision well supported |
|---|---|---|---|---|---|---|---|---|---|---|---|
| logreg | 0.898 (0.891–0.905) | 0.525 | 0.556 | 1.233 | **0.020** | 0.592 | 0.859 | **0.760** (0.733–0.784) | 0.086 | 0.336 | 0.910 |
| rf | 0.888 (0.880–0.896) | 0.504 | 0.607 | 1.347 | 0.045 | 0.537 | 0.844 | 0.723 (0.693–0.751) | 0.078 | 0.252 | 0.907 |
| **lgbm** (default) | **0.911** (0.904–0.917) | **0.553** | **0.541** | **1.193** | 0.047 | 0.600 | **0.872** | 0.759 (0.735–0.784) | 0.084 | 0.323 | 0.906 |
| ebm | 0.903 (0.895–0.911) | 0.533 | 0.550 | 1.226 | 0.042 | **0.603** | 0.869 | 0.755 (0.730–0.780) | 0.081 | 0.294 | 0.910 |

- **`test_temporal`** (n = 761, the latest arrivals):

  | Model | Macro AUROC | Top-1 | Top-3 | Agreement AUROC | Alert rate when correct | Flag rate when incorrect |
  |---|---|---|---|---|---|---|
  | lgbm | 0.914 | 0.598 | 0.862 | 0.772 | 0.077 | 0.369 |
  | logreg | 0.907 | 0.585 | 0.852 | 0.765 | 0.077 | 0.396 |
  | ebm | 0.906 | 0.580 | 0.862 | 0.754 | 0.092 | 0.378 |
  | rf | 0.891 | 0.540 | 0.834 | 0.746 | 0.075 | 0.369 |

  There is no temporal drop (the synthetic data has no drift built in). ECE rises to 0.05–0.07.
- **Default model:** LightGBM. It had the best OOF top-1 (0.599), with OOF agreement AUROC as the tie-break. No test metric was used to choose it.
  - The four models are close. Logistic regression and EBM are within the CIs on agreement AUROC, and logistic regression is the best calibrated (ECE 0.020).
  - Logistic regression is bundled as the second model.
- **Baseline for context:** 78.9 % of in-scope initial diagnoses on test_random match the confirmed final group (76.6 % OOF). 34.3 % of visits have an initial diagnosis outside the 10 groups ("out of scope": no score is given for these).
  - Accepting every proposal would be right 79 % of the time, so the useful output is the ranking of support, not top-1. This is why the agreement metrics, not top-1, are the headline.
- **Leak check:** passed.
  - Every dx_check cell has top-1 ≤ 0.60 and agreement AUROC ≤ 0.77. A deliberately leaky version on the same generator reached top-1 ≈ 0.94.
  - The leak screen's maximum univariate one-vs-rest AUROC was 0.916 (creatinine max for AKI, allowlisted with a reason).
  - 0 messy test patients were in clean training.

### 20.2 Calibration and decision-support thresholds
- **Temperature** (fitted on patient-grouped OOF logits after undoing the class weights): logreg 1.04, rf 1.13, lgbm 1.46, ebm 1.04. Boosting was the most overconfident before scaling.
- **Thresholds**, derived on clean OOF in-scope rows (n = 5,548, of which 4,248 initial diagnoses were correct), per model; LightGBM shown:
  - well_supported at P(proposed) ≥ **0.215**
  - not_well_supported below **0.045**
  - OOF result: alert rate when correct 0.100 (target ≤ 0.10); precision of well_supported 0.900 (target ≥ 0.90).
  - The other models: logreg 0.214 / 0.040, rf 0.209 / 0.034, ebm 0.260 / 0.028.
  - The messy-trained models have their own thresholds. For LightGBM they are 0.387 / 0.045.
- **Why the cut-offs are low:** the "well supported" cut-off sits at a probability near 0.2. P(final = proposed) is spread over 11 classes, and 77 % of in-scope proposals are right, so a proposal with 0.25 support is usually confirmed even when another class scores higher (24.5 % of "well supported" test cases have another class ranked above the proposal; 87.8 % of those were still confirmed).
  - So the app shows, under the badge, what the level means: "In past cases rated this way, the final diagnosis matched the proposal X % of the time" (OOF confirmation rate per level, lgbm: 0.90 / 0.73 / 0.46). The raw probability and the proposal's rank ("ranked 2 of 11") are a small caption, not the headline.
- **Figures:** `figures/dx_reliability_clean_test_random.png` (reliability of P(proposed)) and `figures/dx_agreement_levels_clean_test_random.png`.

| Level (lgbm, test_random) | n | Initial dx correct | Initial dx incorrect | Share correct | Share of in-scope |
|---|---|---|---|---|---|
| well_supported | 936 | 848 | 88 | 0.906 | 48.7 % |
| uncertain | 729 | 543 | 186 | 0.745 | 37.9 % |
| not_well_supported | 258 | 127 | 131 | 0.492 | 13.4 % |
| out of scope | 1,004 | n/a | n/a | n/a | (34.3 % of all visits) |

What the levels mean in practice:

- A "not well supported" flag is right about half the time: it is a prompt to look again, not a finding.
- It catches 32 % of the incorrect initial diagnoses (131 of 405).
- 8.4 % of correct diagnoses are flagged.

### 20.3 Per-class results (lgbm, test_random)
| Class | n | One-vs-rest AUROC | Top-1 recall | Alert rate when initial dx correct | Most common confusion |
|---|---|---|---|---|---|
| pneumonia | 262 | 0.878 | 0.53 | 0.045 | other (25 %) |
| heart_failure | 234 | 0.926 | 0.58 | 0.052 | other (16 %) |
| copd_asthma | 218 | 0.951 | 0.59 | 0.060 | other (15 %) |
| pulmonary_embolism | 149 | 0.887 | **0.15** | **0.180** | other (36 %) |
| acs | 165 | 0.904 | 0.34 | 0.121 | other (47 %) |
| sepsis | 177 | 0.924 | 0.42 | 0.090 | pneumonia (21 %) |
| uti | 260 | 0.937 | 0.53 | 0.037 | other (28 %) |
| aki | 156 | 0.879 | 0.26 | 0.120 | other (58 %) |
| gi_bleed | 121 | 0.925 | 0.38 | 0.092 | other (44 %) |
| liver_decompensation | 123 | 0.929 | 0.43 | 0.135 | other (44 %) |
| other | 1,062 | 0.879 | 0.87 | n/a | pneumonia (3 %) |

- **"other" absorbs the mistakes.** It is 36 % of visits and is predicted for most mispredicted cases.
  - One-vs-rest AUROCs are high (0.88–0.95), but top-1 recall is low for pulmonary embolism, AKI and ACS.
- **Pulmonary embolism has the highest alert rate among correct diagnoses** (18 %, against 10 % overall).
  - That is clinically plausible: PE is a diagnosis of exclusion, and the chart before imaging carries little signal for it (d-dimer is often not yet resulted).
  - Clinical partners should decide whether PE needs its own threshold or should be left out of alerts. A per-class threshold is a small change in `decision.py`.

### 20.4 Subgroups (lgbm, test_random; cells under 11 suppressed)
| Subgroup | Level | n (in scope) | Agreement AUROC | Alert rate when correct | Flag rate when incorrect |
|---|---|---|---|---|---|
| Sex | female / male | 1,062 / 854 | 0.781 / 0.735 | 0.096 / 0.069 | 0.367 / 0.276 |
| Race | white / black / asian / other / unknown | 1,136 / 380 / 133 / 189 / 85 | 0.768 / 0.764 / 0.825 / 0.713 / 0.636 | 0.077 / 0.095 / 0.073 / 0.093 / 0.129 | 0.309 / 0.357 / 0.417 / 0.316 / 0.261 |
| Ethnicity | not hispanic / hispanic / unknown | 1,506 / 336 / 81 | 0.756 / 0.771 / 0.800 | 0.085 / 0.087 / 0.050 | 0.358 / 0.220 / 0.238 |
| Insurance | private / medicare / medicaid / self-pay | 737 / 686 / 304 / 103 | 0.716 / 0.813 / 0.748 / 0.793 | 0.106 / 0.070 / 0.074 / 0.075 | 0.302 / 0.395 / 0.274 / 0.261 |
| Age band | 18–44 / 45–64 / 65–79 / 80+ | 344 / 777 / 544 / 246 | 0.715 / 0.741 / 0.814 / 0.766 | 0.116 / 0.076 / 0.071 / 0.093 | 0.301 / 0.286 / 0.375 / 0.415 |

- **Gaps:** the largest are race "unknown" (AUROC 0.64, alert rate 13 %, n = 85) and age 18–44 (alert rate 12 %).
  - The generator has no subgroup bias built in, so these mostly reflect small cells and case mix: younger patients have less history.
  - Most bootstrap CIs overlap; see `tables/dx_fairness_subgroups.csv`.
- **On real data, this table is the one to watch.** Missing race and ethnicity is likely to go with fewer prior records, which lowers support for everyone in that group.

### 20.5 Clean vs messy (`clean_vs_messy.parquet`, test_random)
| Train → test | Model | Macro AUROC | Top-3 | Agreement AUROC | Alert rate when correct | ECE |
|---|---|---|---|---|---|---|
| clean → clean | lgbm | 0.911 | 0.872 | 0.759 | 0.084 | 0.047 |
| messy → messy | lgbm | 0.907 | 0.867 | 0.747 | 0.081 | 0.047 |
| clean → messy | lgbm | 0.907 | 0.867 | 0.753 | 0.084 | 0.040 |
| clean → clean | logreg | 0.898 | 0.859 | 0.760 | 0.086 | 0.020 |
| messy → messy | logreg | 0.885 | 0.844 | 0.743 | 0.089 | 0.021 |
| clean → messy | logreg | 0.890 | 0.850 | 0.746 | 0.092 | 0.015 |

- **Takeaway:** after normalization, the messy extract costs about 0.004–0.013 macro AUROC, about 0.5–1.5 points of top-3, and about 0.01–0.02 agreement AUROC. The alert rate among correct diagnoses stays at or below 0.10 for LightGBM, logistic regression and RF in every cell. EBM reaches 0.109 on clean → messy temporal.
  - **A model trained on clean data does as well on messy data as one trained on messy data.** So the normalizer, not retraining, is what protects performance.
  - On real data, the gap will depend on the review queue being worked: auto-accept covers 99.3 % of values, but 15 % of diagnosis text goes to review.
  - Figures: `figures/dx_clean_vs_messy_test_random.png`, `figures/dx_forest_messy.png`.

### 20.6 Normalization accuracy (messy load vs truth key)
The full write-up is in `docs/sample_data_quality_report.md`.

| Measure | Value |
|---|---|
| Auto-accept precision (target ≥ 0.98) | **0.9995** |
| Review rate | 0.32 % of values (diagnosis text 15.1 %, allergens 11.1 %) |
| Unmapped rate | 0.36 % (kept as raw text, status `unmapped`) |
| Column-map accuracy | 1.000 (auto-confirmed: synthetic only) |
| Overall value accuracy | 0.996 · dates 0.998 · diagnosis → target class 0.962 (auto precision 1.000) |
| Date columns flagged / total | 1 / 30. `site_b.complications.noted_on` mixes written months and ambiguous numbers; 276 values went to review |
| Unit conversions applied | 102,561 (°F → °C 78,356; lb → kg 6,647; creatinine, glucose, bilirubin, d-dimer SI → US) |
| Impossible values set to missing | 1,649 (SBP, HR, SpO2, Hgb 0, K 45, glucose 9999, weight) |
| Duplicate groups found / true | 171 pairs flagged / 100 true groups. Recall 0.44, precision 0.27: **weak** without identifiers |
| Rows dropped silently (target 0) | 0. 1,458 lab rows were quarantined (no lab name, or one we don't recognize) and listed in the report |

- **By field type:**
  - Lab names, units and values, and vitals: ≥ 99.6 % auto.
  - Medications: 98.1 % auto.
  - Chief complaint: 90.4 % auto, 8.0 % unmapped.
  - Allergens: 84.2 % auto.
  - Diagnosis text: 81.7 % auto, 15.1 % review, 3.2 % unmapped.
- **Top unmapped terms:** vague medication text ("home BP pill", "blood thinner", "water pill"), the "see note" placeholder, a chief complaint outside the contract list ("back pain"), and lab panel names ("Chem misc", "POC test").
- **Top review terms:** "CTX 1 g", "dex 10mg" (ambiguous: dexamethasone or dextrose), hedged diagnoses ("general malaise ?"), and "Personal history of …".

### 20.7 Secondary tasks re-check (T1, T2; definitions unchanged)
| Task (test_random) | logreg | rf | lgbm | ebm |
|---|---|---|---|---|
| ED admission at triage: AUROC / AUPRC / Brier | 0.869 / 0.684 / 0.118 | 0.868 / 0.680 / 0.117 | 0.873 / 0.692 / 0.116 | 0.869 / 0.683 / 0.117 |
| 30-day readmission: AUROC / AUPRC / Brier | 0.774 / 0.425 / 0.117 | 0.778 / 0.450 / 0.106 | 0.775 / 0.462 / 0.108 | 0.759 / 0.421 / 0.109 |

- Both tasks stay in the round-1 range. The leak screens passed: the maximum univariate AUROC was 0.806 for ED admission and 0.710 for readmission.
- Temporal test: ED admission AUROC 0.853–0.858. Readmission AUROC is 0.777–0.833, but it rests on only 198 events, so its CIs are wide.

### 20.8 Reviewer (Phase 3) findings and fixes
See §21.

## 21. Independent review (Phase 3) and fixes
A fresh read-only reviewer agent checked leakage, labels, training/serving skew, decision support, normalization safety, tests, privacy and docs, running probes against the committed model bundle.

**No leakage into training features, and no test data in model choice:**

- Target classes, the leak screen, thresholds and the default model all use training or OOF rows only.
- All folds are grouped by patient.
- The fixes from the early pass hold.

All findings were in the serving path (`/check-diagnosis`) or the presentation, and all are fixed. Each serving fix is pinned by `tests/test_api_dx_bundle.py`, which runs on the committed bundle, so it also runs on a fresh clone and in CI.

| # | Finding (severity) | Fix |
|---|---|---|
| 1 | **Date-only RN times read as 00:00 but as 23:59:59 in training (important).** A same-day history line "COPD, 2025-03-04" echoed the proposal and raised the level from uncertain to well supported. A date-only lab was visible before it could have resulted. | RN entry now uses the training rule: date-only = end of that day. A history item in the proposed group is used only if dated before the visit; otherwise it is dropped with a review note. A prior visit on the same day is not used. |
| 2 | **RN labs and meds were always attached to the current visit (important).** A creatinine from a year ago became "first creatinine this visit". Prior-result features were always empty at serving. | Labs and non-home meds dated before arrival go on the containing prior visit (or no encounter), with a note. |
| 3 | **Negated or hedged proposals were scored (important):** "no CHF", "rule out pneumonia", "h/o CHF", "pneumonia vs PE". | No level, probability or evidence until the RN confirms (`level_withheld_reason`). |
| 4 | **Level and percentage looked contradictory (important):** "Well supported" next to "22 %", with an alternative at 60 %. | The badge now shows the OOF confirmation rate for the level. The probability and rank move to a caption that explains the spread over 11 groups. |
| 5 | **Training cutoff vs app cutoff (design).** In training, almost no ED orders and few labs come before the initial diagnosis; at the app, treatment given for the working diagnosis would echo it back. | Medications ordered, given or prescribed during this visit are not used (note shown). Lab availability is a remaining shift, listed in §18. |
| 6 | Unreadable check time silently became "now"; check time before arrival was not flagged (minor). | Review notes for both. |
| 7 | Unit-critical labs without a unit were assumed (troponin 0.04 read as ng/L; D-dimer; weight) (minor). | RN path: no unit means not used, with a note asking for the unit (`values.UNIT_REQUIRED`). |
| 8 | Lipase reference range differed: 10 in features vs 13 in the training data (minor). | `features/reference.py` set to 13–60. |
| 9 | Partial dates took today's month and day ("2016" became Dec 7, 2016) (minor; also found in our own visual check). | Read as the first of the period, with review. A date without a year is unreadable. |
| also | Evidence repeated one measurement as first / min / max; prior values were mislabeled; an SBP of 150 was called "normal"; the R clean-vs-messy section failed on JSON nulls. | One evidence item per measurement; prior values parsed; the reference range is stated; R fixed and tested. |
| docs | The default-model rule in §7 was out of date; RN timing rules were missing from the data contract; `.claude/settings.local.json` was not in `.gitignore`. | All fixed. |
