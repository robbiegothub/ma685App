<!-- Paste-ready draft for the "Technical Design" tab of the MA685 App Google Doc.
     Source notes: docs/design_notes.md. Architecture diagram source (Mermaid) is in design_notes.md §2;
     render it at https://mermaid.live and insert the PNG where marked. -->

# Technical Design: Clinical Risk Prediction Back End

*Research prototype for MA685. Not for clinical use.*

## 1. Purpose and scope

This section describes the modeling back end of our clinical risk-prediction app: how data enters the system, how it is cleaned and turned into features, how the four models are trained and evaluated, how predictions are explained, and how the front end retrieves them. The front end is described separately.

The back end supports two prediction tasks through one shared pipeline:

| Task | Question | Prediction time | Population |
|---|---|---|---|
| ED admission (`ed_admit_triage`) | Will this emergency department visit end in hospital admission? | 60 minutes after triage | Adult ED visits |
| 30-day readmission (`readmit30_discharge`) | Will this patient have an unplanned readmission within 30 days? | At hospital discharge | Adult inpatient stays discharged alive |

The ED admission model is intended as an early signal for bed management. The readmission model is intended to help target a transitional-care program. Both tasks are defined in a configuration file rather than in code, so the prediction window, exclusions and cutoff can be changed without rewriting the pipeline.

We do not yet have access to the real data. Everything described here runs end to end today on a synthetic dataset built to match our data contract. When the real data arrives, only the data adapter needs to change.

## 2. Requirements

The back end must:

- Accept seven groups of input variables: demographics, diagnoses, lab results, vital signs, medications, allergies and prior complications, and prior visits.
- Use only information that would have been available at the prediction time.
- Provide four models that share one interface: train, predict calibrated probabilities, tune hyperparameters, and explain predictions.
- Report discrimination, calibration and clinically interpretable error rates, and compare all four models in one table.
- Explain predictions globally (which features matter overall) and locally (why this patient received this score).
- Report performance by demographic subgroup so that fairness can be assessed.
- Serve predictions to the front end through a documented JSON API.
- Never store or commit real patient data in the code repository.

## 3. System architecture

[Insert architecture diagram here: render the Mermaid source from docs/design_notes.md, section 2.]

Data flows through the system in eight stages:

1. **Source adapter.** A single function, `load_raw()`, reads a data source (synthetic data now, the real extract later) and maps it onto our data contract.
2. **Data quality.** Values are harmonized and validated. Problem rows are quarantined and counted in a data-quality report.
3. **Contract tables.** Eight validated tables form the only input the rest of the pipeline sees.
4. **Leakage guard.** For each prediction, the guard filters the data to what was known before the prediction time.
5. **Feature builder.** One row of features is produced per prediction event.
6. **Split and leak screen.** Patients are divided into training and test groups, and features that look suspiciously predictive are flagged.
7. **Models.** Four models are tuned, trained, calibrated and evaluated, and the results are written to a run folder.
8. **Outputs.** The R analysis reads the run folder to produce statistics and figures, and the API serves the trained models to the front end.

We split the work between Python and R so that no task is done in both languages. Python handles data processing, feature engineering, model training and the API. R handles statistical analysis: confidence intervals, model comparison tests, calibration and decision-curve analysis, fairness analysis, and all report figures (using palettes from the `wesanderson` package). The two halves communicate through a fixed set of files in each run folder. Both environments are pinned (Python 3.11 with `requirements.txt`, R 4.6 with `renv.lock`) so that every team member gets the same results.

## 4. Data contract

Because we do not have the real data yet, we defined the shape we need it in. The data contract is a set of eight tables in long (tidy) format:

| Table | Variable group | One row per | Availability time ("known time") |
|---|---|---|---|
| patients | Demographics | Patient | Static |
| encounters | Prior visits; also defines prediction events | ED visit, admission or outpatient visit | End of the visit |
| diagnoses | Diagnoses | Diagnosis code per encounter | Recorded time, otherwise end of encounter |
| labs | Lab results | Lab result | Result time |
| vitals | Vital signs | Measurement | Chart time |
| medications | Medications | Medication record | Recorded time |
| allergies | Allergies | Documented allergy | Recorded time |
| complications | Prior complications | Documented complication | Recorded time |

Each field has a defined type, unit, set of allowed values, and a rule for whether it may be missing. The full field-level dictionary is in `docs/data_contract.md`. It is generated automatically from the same specification the code uses to validate data, so the document and the validation rules cannot disagree.

The most important design decision in the contract is that every row carries a known time: the moment the information became available to a clinician. For lab results this is the result time, not the time the test was ordered or the specimen collected. This distinction separates a lab drawn at triage and resulted within the hour from a lab ordered at triage that does not come back until after the prediction time.

**Public stand-in data.** We evaluated public datasets that could substitute for the real data (details in `docs/public_datasets.md`).

- The MIMIC-IV and MIMIC-IV-ED demo datasets are openly licensed and match our table structure closely enough to test the adapter. With 100 patients they are too small for modeling, and they have no separate triage timestamp.
- Full MIMIC-IV requires individual credentialing, ethics training and a data use agreement. That agreement prohibits sending data to online AI services.
- Synthea is unlimited in size but lacks the timing detail our leakage controls depend on.

For now we use our own synthetic data generator.

## 5. Synthetic data

The synthetic generator creates about 5,000 patients over six years with realistic structure. A hidden per-patient frailty score drives age, comorbidities, abnormal labs and vitals, medication burden, visit frequency, admission and readmission, so the models have real but imperfect signal to learn. The generator reproduces:

- Realistic timing, including triage labs that sometimes result after the prediction time.
- Missing data that depends on patient acuity, as in real care.
- Class imbalance: about 25% of ED visits end in admission, and about 13% of discharges lead to readmission.

Two features make the synthetic data useful for testing rather than only for demonstration.

1. **Leakage canaries.** The generator inserts lab and vital-sign values after the prediction time that are strongly associated with the outcome. If the leakage guard ever fails, model performance jumps to an implausible level and the failure is visible.
2. **Dirty mode.** This mode injects the kinds of problems we expect in the real extract: wrong units, impossible values, duplicate rows, inconsistent category labels, malformed diagnosis codes, missing or date-only timestamps, and timestamps in the wrong order. The cleaning code is therefore tested before the real data arrives.

## 6. Data quality

We expect the real data to be rough, so the pipeline has two modes. Strict mode, used for synthetic data and automated tests, rejects any violation of the contract. Lenient mode, used for real data, never stops on a bad row. It applies a documented cleaning rule, quarantines the row if it cannot be fixed, and records every action in a data-quality report.

The cleaning rules are:

- Convert units to the contract unit (for example, glucose from mmol/L to mg/dL).
- Set physiologically impossible values to missing rather than clipping them, and count them.
- Remove exact and near-duplicate rows.
- Standardize diagnosis codes.
- Map free-text categories onto the contract vocabulary.

Timestamp problems are always resolved toward exclusion:

- A row without a known time is treated as never available.
- A date without a time is treated as the end of that day.
- A lab whose result time precedes its collection time is quarantined.

Possible duplicate patients are flagged for review rather than merged automatically.

## 7. Prediction events and outcomes

**ED admission.**
- A prediction event is every adult ED visit.
- The prediction time is triage plus 60 minutes, which lets the model use triage vital signs and any triage labs that have resulted.
- The outcome is a disposition of "admitted".
- Visits where the patient died in the ED or left without being seen are excluded, because no admission decision was made.

**30-day readmission.**
- A prediction event is every adult inpatient stay.
- The prediction time is discharge.
- The outcome is a non-elective inpatient admission that starts within 30 days after discharge.
- Excluded stays:
  - in-hospital deaths
  - discharges to hospice or another hospital
  - discharges against medical advice
  - patients who died within 30 days without being readmitted
  - stays whose 30-day follow-up extends past the end of the data

Two assumptions need confirmation with the real data. We treat any non-elective admission as unplanned, because a full planned-readmission algorithm requires procedure codes we may not have. We can also only observe readmissions to the same health system, so the readmission rate will be underestimated.

## 8. Preventing data leakage

Data leakage, where a model uses information that would not be available at prediction time, is the main technical risk in this project. It produces models that look excellent in testing and fail in practice. We use several independent controls, each covered by an automated test.

1. **Time filter.** Feature code cannot read the data tables directly. It receives data only through a leakage guard that keeps a row only if its known time is strictly earlier than the prediction time. Rows with a missing known time are never used. A lab ordered before the prediction time but resulted after it is excluded.
2. **Field allowlist.** For the encounter being predicted, only fields on a per-task allowlist are visible. For the ED task this means arrival time, triage time, acuity and chief complaint. Fields that reveal the outcome, such as the ED disposition or the discharge time, are on a denylist that is checked whenever the configuration is loaded.
3. **Denied tables.** Diagnoses and complications recorded during the ED visit being predicted are never used, even if their timestamps appear early. In rough data, a wrong timestamp should not open a path for leakage.
4. **Final coding.** For readmission, diagnosis codes assigned at discharge are excluded by default, because billing codes are usually finalized after the patient leaves.
5. **Automated leak screen.** Before training, the pipeline checks every feature on the training data. A run fails if any single feature, or the fact that it is missing, predicts the outcome with an AUROC above 0.85, unless a team member approves it with a written reason. This catches problems such as a lab test that is only ordered after the admission decision.
6. **Patient-level splitting.** No patient appears in both training and test data. All fitted preprocessing happens inside the training folds: imputation, scaling, encoding, hyperparameter tuning, calibration and threshold selection.
7. **Perturbation test.** An automated test changes every value recorded after the prediction time and confirms that the feature matrix does not change at all.

## 9. Features

Each prediction event becomes one row of about 150 features:

- **Demographics:**
  - Age at the prediction time, sex, preferred language, insurance and marital status.
  - Race and ethnicity are kept for fairness analysis but are not model inputs by default. The group should decide whether this is the right choice.
- **Current encounter:**
  - ED task: acuity level, chief complaint, arrival hour, weekend arrival, and time from arrival to triage.
  - Readmission task: length of stay, admission type, discharge destination, admission through the ED, and weekend discharge.
- **Diagnoses.** Diagnosis codes from earlier encounters are grouped into the Charlson comorbidity categories and score (Quan ICD-10 definitions), plus ten additional Elixhauser categories, rather than used as thousands of individual codes.
- **Labs and vital signs.** For 12 lab tests and 7 vital signs: the first, last, minimum and maximum value, the number of measurements, and whether any value was abnormal, all before the prediction time. Labs also include the most recent result from the previous year.
- **Medications:**
  - number of active medications and home medications
  - 18 therapeutic class indicators
  - number of high-risk drug classes
  - a polypharmacy flag (five or more medications)
- **Allergies and complications.** Number of allergies, any drug allergy, any severe allergy, and complications in the past year.
- **Prior utilization.** ED visits and admissions in the past 30, 90 and 365 days, outpatient visits in the past year, days since the last discharge, and inpatient days in the past year.

Missing data is handled explicitly. A count with no records is zero, but a lab that was never measured stays missing. The models then either add a missing-value indicator and impute within each training fold (logistic regression and random forest) or handle missing values natively (LightGBM and EBM).

## 10. Models

All four models implement the same interface (`fit`, `predict`, `tune`, `explain`), so the API and front end do not depend on which model is used.

| Model | Role | Why it is included |
|---|---|---|
| Elastic-net logistic regression | Interpretable baseline | Coefficients are directly readable; the penalty handles correlated features and selects variables |
| Random forest | Nonlinear ensemble | Captures interactions with little tuning; robust to outliers |
| LightGBM | Gradient boosting | Usually the most accurate model on tabular data; handles missing values natively; fast |
| Explainable Boosting Machine (EBM) | Generalized additive model with pairwise interactions | As interpretable as logistic regression but captures nonlinear effects such as U-shaped vital-sign risk |

We chose the EBM over a small neural network for the fourth model. Neural networks rarely outperform boosting on tabular clinical data, they need more tuning, and they are the hardest to explain. The EBM adds a different modeling approach (smooth per-feature risk curves) while keeping interpretability.

**Calibration.** Every model's raw scores are recalibrated with Platt scaling. The calibrator is fit on predictions for patients the model did not train on, so the reported probabilities are not overconfident. This step matters because the class weights we use for imbalance distort raw probabilities.

**Class imbalance.** We use class weights and choose the decision threshold deliberately. We do not oversample the data before splitting.

## 11. Training and evaluation

**Data splits.**
- Patients are randomly divided into a training group (75%) and a test group (25%).
- A temporal holdout is added: the most recent portion of the data is held back.
- Models are evaluated on two test sets:
  - unseen patients from the same period (`test_random`)
  - unseen patients from the later period (`test_temporal`), which shows how performance holds up as practice changes over time

**Tuning.**
- Hyperparameters are tuned with nested cross-validation on the training patients.
- The outer loop (5 folds, grouped by patient) gives an honest performance estimate.
- The inner loop (3 folds) runs a randomized hyperparameter search.
- All search spaces and the chosen values are saved with each run.

**Metrics.**
- Discrimination: AUROC, and AUPRC (more informative when the outcome is uncommon).
- Calibration: the Brier score, calibration plots, and calibration slope and intercept.
- At the chosen threshold: sensitivity, specificity, positive predictive value and negative predictive value.
- The R analysis adds patient-level bootstrap confidence intervals, DeLong tests comparing each model with the logistic regression baseline, and decision-curve analysis showing net clinical benefit across thresholds.
- All four models are compared in one table per task.

**Decision thresholds.** Thresholds are chosen on training data only, never on the test set, using a clinically motivated rule.
- Readmission: we propose a sensitivity of at least 80%, because missing a high-risk patient costs more than an unnecessary follow-up call.
- ED admission: we propose balancing sensitivity and specificity (the Youden index), or setting a minimum positive predictive value if bed managers can only act on a limited number of alerts.
- The group should confirm both choices.

## 12. Explainability

**Global explanations** show which features drive each model overall:

- logistic regression coefficients
- random forest and LightGBM feature importance
- EBM shape functions and term importance
- permutation importance (the drop in test AUROC when a feature is shuffled) for all models
- SHAP summaries
- partial dependence plots showing how predicted risk changes with each key feature

**Local explanations** show why a specific patient received a specific score. For each prediction, the API can return the top contributing features with their values and whether each one raised or lowered the risk. Contributions are exact for every model: linear terms for logistic regression, TreeSHAP for the tree models, and term scores for the EBM. They are additive on the model's internal scale, which we verify with an automated test.

## 13. Fairness

For each model, the R analysis reports performance separately by sex, race, ethnicity, insurance type and age group:

- AUROC
- the ratio of observed to expected outcomes (calibration within the group)
- false negative and false positive rates at the decision threshold

Groups with fewer than 11 patients are suppressed to protect privacy. Several features can act as proxies for social disadvantage even with race excluded as an input. Insurance and language reflect socioeconomic status. Prior-visit counts reflect access to care, not only illness.

## 14. Integration with the front end

The front end communicates with the back end through a REST API with JSON requests and responses:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service status and the version of the models being served |
| `GET /models` | Each available model with its test metrics, threshold and features |
| `POST /predict` | Risk score for a known encounter or for new patient data, optionally with an explanation |
| `GET /explain/{patient_id}` | Explanation of a patient's most recent prediction |

New patient data sent to `/predict` passes through the same leakage guard used in training. The response reports how many records were ignored because they came after the prediction time, and which data groups were empty.

Each response includes:

- the calibrated probability
- a risk category (low, moderate or high, relative to the threshold)
- the threshold
- a disclaimer that the system is not for clinical use

The full request and response formats are documented in `docs/api_contract.md`, with machine-readable schemas in `docs/api_schemas/`. A mock mode returns realistic example responses, so front-end development can proceed before any model is trained.

## 15. Data handling and team workflow

- Real patient data is never committed to the repository. The repository's ignore rules block data files, processed tables and model outputs, and the team's data-handling rules are in `DATA_HANDLING.md`.
- Real data is kept outside the shared OneDrive folder, in storage approved by the data use agreement.
- Real records are never pasted into AI tools or chat applications.
- The code repository is private on GitHub.
- Work is committed in small steps, each of which runs end to end on synthetic data.
- Automated tests cover the data contract, the leakage rules, the data-quality rules, the shared model interface and the API.

## 16. Risks and limitations

- **Leakage through bad timestamps.** Our controls depend on timestamps being correct. A backdated record in the source system could still leak information.
- **Outcome definitions.** Without a planned-readmission algorithm and with only same-system readmissions visible, the readmission outcome is approximate.
- **Dataset shift.** Patient mix, coding practices, lab assays and utilization patterns change over time. The temporal test set measures this effect but cannot prevent it.
- **Bias.** Models trained on historical care inherit its patterns, including unequal access. Subgroup calibration and error rates must be reviewed before any conclusions are drawn.
- **Informative missingness.** Whether a lab was ordered reflects a clinician's suspicion. The models learn ordering practices as well as patient physiology.
- **Repeated patients.** One patient can contribute several visits. Grouped cross-validation and the patient-level bootstrap account for this. The DeLong test does not.
- **Synthetic results.** Every number produced so far comes from synthetic data. These results show that the pipeline works and that the safeguards function. They say nothing about real-world performance.

## 17. Open questions for the real data

1. Is there a stable patient identifier across encounters and sites? Are all timestamps in one time zone?
2. Are triage time, lab result time and medication record time available, and are they true event times or batch-load times?
3. How are triage labs identified: by order set, location or time window?
4. How are ED disposition and admission type recorded, and can planned admissions be identified?
5. Are diagnoses coded in ICD-10, ICD-9 or both, and how long after discharge are codes assigned?
6. Is home medication reconciliation recorded? How are drugs mapped to classes?
7. Are allergies and complications structured fields or free text?
8. How many prediction events remain after exclusions, and what are the outcome rates?
9. What does the data use agreement allow regarding storage location, AI tools and small-cell reporting?
10. Which decision threshold is clinically justified for each task, and who would act on an alert?

## 18. Team responsibilities

| Area | Owner |
|---|---|
| Modeling back end (data contract, pipeline, models, API) | [name] |
| Statistical analysis and figures (R) | [name] |
| Front end | [name] |
| Design document and clinical framing | [name] |
