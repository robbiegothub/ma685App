<!-- Paste-ready draft for the "Technical Design" tab of the MA685 App Google Doc (round 2).
     Source notes: docs/design_notes.md (section numbers below refer to it). Architecture diagram (Mermaid) is in
     design_notes.md §2 and the front-end wireframe in §17; render them at https://mermaid.live and insert the PNGs
     where marked. All numbers come from synthetic data (run 20261207-213426-full-r2). -->

# Technical Design: Diagnosis Decision Support for ED Nurses

*Research prototype for MA685. Not for clinical use. All results are from synthetic data.*

## 1. Purpose and scope

This section describes the technical design of our app. It covers:

- what the app does
- how messy clinical data is cleaned into a standard form
- how the four models are trained and evaluated
- how the app turns a prediction into decision support for a nurse
- how the nurse-facing front end works

**Primary task: diagnosis check.** A registered nurse (RN) in the emergency department enters chart data for the current visit along with the diagnosis that was given. The app then answers one question: *how well does the chart support this diagnosis, and what else does it resemble?* It returns decision support, never a verdict. The app never tells a nurse that a diagnosis is wrong.

**Secondary tasks** (from our first design round, kept unchanged and retested):

| Task | Question | Prediction time | Population |
|---|---|---|---|
| ED admission | Will this ED visit end in hospital admission? | 60 minutes after triage | Adult ED visits |
| 30-day readmission | Will this patient have an unplanned readmission within 30 days? | At hospital discharge | Adult inpatient stays discharged alive |

We do not yet have the real data. Everything described here runs end to end today on synthetic data built to match our data contract. That synthetic data includes a deliberately messy two-site version. When the real data arrives, only the data adapter and the column map need to change.

## 2. Requirements

The system must:

- Accept seven groups of input variables:
  - demographics
  - diagnoses
  - lab results
  - vital signs
  - medications
  - allergies and complications
  - prior visits
- Accept data in the form real systems produce it: inconsistent column names, synonyms, typos and abbreviations, mixed date formats, mixed units, and duplicate records.
- Clean that data the same way in training and in the app, and record every cleaning decision so it can be traced and reversed.
- Use only information that was available at the time of the check.
- Provide four models behind one shared interface.
- Report discrimination, calibration and clinically interpretable error rates, and compare all four models in one table.
- Present results as decision support: an agreement level, likely alternatives, plain-language evidence, a data-completeness warning, the cleaning decisions that need confirming, and a disclaimer.
- Report performance by demographic subgroup.
- Provide a tablet-friendly front end that stores nothing between sessions.
- Never store or commit real patient data.

## 3. System architecture

[Insert architecture diagram here: render the Mermaid source from design_notes.md §2.]

Data flows through ten stages:

1. **Source adapter.** `load_raw()` reads a source: the synthetic data now, the real extract later.
2. **Normalization.** Raw files are mapped onto the data contract:
   - a human-confirmed column map
   - vocabulary matching for diagnoses, medications, labs and allergens
   - date and unit handling
   - duplicate detection

   Every decision goes into a provenance table, and every uncertain one goes into a review queue.
3. **Data quality.** Contract-level checks follow. Rows that cannot be fixed are quarantined and counted.
4. **Contract tables.** Eight validated tables are the only input the rest of the pipeline sees.
5. **Leakage guard.** For each prediction, the data is filtered to what was known before the cutoff time.
6. **Feature builder.** One row of features is built per prediction event.
7. **Split and leak screen.** Patients are divided into training and test groups. Any feature that alone predicts the outcome too well is flagged.
8. **Models.** Four models are tuned, trained, calibrated and evaluated, and the results go to a run folder.
9. **Decision support.** Calibrated probabilities become an agreement level, alternatives and evidence. The level cut-offs are derived on training data only.
10. **Outputs.** Three components read the run's outputs:
    - The R analysis produces statistics and figures.
    - The API serves the models.
    - The Streamlit front end is what the nurse uses.

Work is split between Python and R so that no task is done in both languages:

- **Python:** data processing, normalization, features, models, the API and the front end.
- **R:** statistical analysis (bootstrap confidence intervals, model comparison, calibration, fairness) and all report figures, using `wesanderson` palettes.

The two halves communicate through a fixed set of files in each run folder. Both environments are pinned: Python 3.11 with `requirements.txt`, and R 4.6 with `renv.lock`.

## 4. Data contract

The data contract is the shape we need the data in: eight tables in long (tidy) format. One row in each table is one record.

| Table | Variable group | One row per | Known time |
|---|---|---|---|
| patients | Demographics | Patient | Static |
| encounters | Prior visits; also defines prediction events | ED visit, admission or outpatient visit | End of the visit |
| diagnoses | Diagnoses | Diagnosis, with its role (see below) | Recorded time |
| labs | Lab results (17 tests) | Result | Result time |
| vitals | Vital signs (8 measures) | Measurement | Chart time |
| medications | Medications | Medication record | Recorded time |
| allergies | Allergies | Documented allergy | Recorded time |
| complications | Complications | Documented complication | Recorded time |

Two contract choices matter most.

- **Every row carries a known time:** the moment the information became available to a clinician. For lab results this is the result time, not the order time.
- **Every diagnosis carries a role:**
  - `initial`: the working diagnosis in the ED
  - `final_principal` and `final_secondary`: the confirmed diagnoses
  - `problem_list`: history

  The roles let the label and the leakage rules tell the diagnosis being checked apart from the diagnosis that confirms it.

A ninth table, `provenance`, records one row per cleaning decision. It holds the raw value, the normalized value, the method, a confidence score and a status (auto, review, unmapped or rejected). The field-level dictionary and the label definitions are in `docs/data_contract.md`. That document is generated from the same specification the code validates against, so the two cannot disagree.

## 5. Synthetic data

The generator creates 5,000 patients over six years. A hidden frailty score drives comorbidity, abnormal results, visit frequency, admission and readmission.

**Diagnoses.** Each ED visit has a final diagnosis with a realistic chart signature:

- labs and vital signs
- chief complaint
- history and medications

The generator also writes an initial diagnosis that disagrees with the final one in about 20% of visits. The confusions follow clinical patterns:

- heart failure, COPD and pneumonia confused with one another
- pulmonary embolism mistaken for pneumonia
- sepsis mistaken for a urinary infection

Three features make the synthetic data useful for testing.

1. **Leakage canaries.** The generator plants values after the cutoff that strongly reflect the outcome. If the leakage guard fails, performance jumps to an implausible level. A deliberately leaky version reaches 94% top-1 accuracy, against 60% for the guarded pipeline.
2. **A messy two-site extract.** Two "sites" export the same patients in raw form:
   - different column names
   - month-first dates at one site and day-first dates at the other
   - free-text diagnoses with typos and abbreviations ("cirhosis", "CHF exac", "PNA")
   - mixed units (°F, lb, mmol/L, µmol/L)
   - blood pressure stored as "150/95"
   - censored and pending lab values ("<0.5", "pending")
   - impossible values
   - duplicate patients across the sites
3. **A hidden truth key.** A separate key records what each messy value really means, so the cleaning can be scored. It is never used as a model input.

## 6. Cleaning messy data (normalization)

We expect the real data to be rough. The normalization layer follows five rules:

- **keep the raw value** next to the normalized one
- **record every decision** in the provenance table
- **never guess silently**: an ambiguous value is flagged, not resolved
- **use the same code** for the training data and for what the nurse types in the app
- **work offline and deterministically**: curated dictionaries plus edit-distance matching, with no downloaded language model

**The steps:**

1. **Column names.** The system proposes a mapping from each site's columns to the contract, based on name similarity and on what the values look like. A person must confirm every mapping. If a required field has no confirmed mapping, the load stops with an error.
2. **Clinical terms.** Diagnoses, medications, labs and allergens are matched in this order:
   - exact match
   - abbreviation ("PNA" → pneumonia)
   - synonym
   - ICD-10 code pattern
   - fuzzy match for typos ("cirhosis" → cirrhosis)

   Each match gets a confidence score. A match at 0.92 or above is accepted automatically. A match from 0.75 to 0.92 is used but sent to the review queue. A match below 0.75 is kept as text and not used as a coded value. Fuzzy matches are capped below the automatic level, so a typo is always confirmed by a person. Wording that changes meaning ("no", "rule out", "history of", "?") always goes to review.
3. **Overlapping concepts.** A curated vocabulary assigns concepts to clinical groups. It has 240 diagnosis concepts, 175 medications, 17 lab tests, 46 allergens and 146 abbreviations, and can be extended with the public ICD-10-CM code list of 74,706 codes. Specific concepts keep their identity while sharing a group: for example, cirrhosis and liver failure both belong to chronic liver disease.
4. **Dates.** Day-first versus month-first is decided per column from the unambiguous values, never row by row. A column whose order cannot be decided is flagged. Partial dates ("2016") are read as the first of the period and sent to review.
5. **Units and values.** Values are converted to the contract unit: °F to °C, lb to kg, and SI lab units to US units. Blood pressure strings are split. Censored values keep their limit, and "pending" is treated as not resulted. Impossible values are set to missing, never clipped.
6. **Duplicates.** Possible duplicate patients are flagged and never merged automatically.

Each load writes a data-quality report and a review queue. Decisions a person makes in the queue are saved and reapplied on every later load.

**Accuracy on the messy extract, scored against the truth key:**

| Measure | Value |
|---|---|
| Accepted automatically and correct | 99.95% |
| Sent to review | 0.3% of values |
| Left unmapped | 0.4% of values |
| Column mapping | 100% correct |
| Dates | 99.8% correct |
| Diagnosis → target group | 96.2% correct (100% of automatic matches) |
| Duplicate-patient detection | weak: 44% found without a shared identifier |

The full report is in `docs/sample_data_quality_report.md`.

## 7. Prediction tasks and labels

**Diagnosis check.** The model reads the chart and predicts the confirmed final diagnosis group. It never sees the proposed diagnosis. The proposal is compared with the prediction only afterwards.

- **Why this framing?** About 77% of in-scope initial diagnoses are confirmed. A model that saw the proposal would mostly repeat it, which defeats the purpose and invites automation bias. A chart-only model is an independent second opinion.
- **Classes:** ten common ED diagnosis groups that present similarly, plus "other":
  - pneumonia
  - heart failure
  - COPD/asthma
  - pulmonary embolism
  - acute coronary syndrome
  - sepsis
  - urinary tract infection
  - acute kidney injury
  - GI bleeding
  - decompensated chronic liver disease

  They are the most frequent ten of a curated pool of fifteen. The number is set in a configuration file.
- **Prediction event:** an adult ED visit with a recorded initial diagnosis.
- **Cutoff:** the time the initial diagnosis was recorded. It must fall inside the visit and carry a clock time.
- **Ground truth:** the principal discharge diagnosis if the patient was admitted, otherwise the ED final diagnosis, mapped to its group.
- **Excluded visits:** death in the ED, leaving without being seen, and visits with no mappable final diagnosis.
- **Label noise:** final diagnoses are coding decisions, so the label is "confirmed final diagnosis", not "true disease".
- **Out of scope:** a proposal outside the ten groups is "not assessed". The app gives no score and says so. This happens for about a third of visits.

**ED admission and 30-day readmission.** These are unchanged from round 1. The outcomes are admission at the ED disposition and an unplanned readmission within 30 days, with the standard exclusions (deaths, hospice, transfers, discharges against advice, incomplete follow-up).

## 8. Preventing data leakage

Data leakage, a model using information it would not have at the time, is the main technical risk. Each control below is covered by an automated test.

1. **Time filter.** Feature code receives data only through a guard. The guard keeps a row only if its known time is strictly before the cutoff. A row with no known time is never used.
2. **Field allowlist.** For the visit being predicted, only allowlisted fields are visible: arrival, triage, acuity and chief complaint. Fields that reveal the outcome are denied.
3. **Denied tables.** For the diagnosis check, no diagnosis or complication row of the current visit, or of the admission it led to, is ever a feature. This covers initial and final diagnoses. Problem-list entries recorded at or after ED arrival are also denied, because they can echo the working diagnosis.
4. **Leak screen.** Before training, any single feature that predicts a class with an AUROC above 0.92 fails the run unless it is approved with a written clinical reason. One example is creatinine for kidney injury.
5. **Patient-level splitting.** No patient appears in both training and test data, and the clean and messy versions use the same split. All fitted steps happen inside the training folds: imputation, encoding, tuning, calibration and threshold choice.
6. **Perturbation tests.** Two tests change the data and check that the features stay the same:
   - Changing every value recorded after the cutoff leaves the features unchanged.
   - Changing the proposed or the final diagnosis leaves them unchanged too.
7. **The same rules in the app.** The app applies the training timing rules to what the nurse enters:
   - A time given as a date only counts as the end of that day.
   - Labs and medications dated before arrival are treated as previous data.
   - Medications ordered or given during the visit are not used, because treatment follows the working diagnosis.
   - A history entry matching the proposed diagnosis is used only if it is dated before the visit.

## 9. Features

Each prediction event becomes one row of about 320 features:

- **Demographics.** Age, sex, language, insurance and marital status. Race and ethnicity are used for the fairness analysis, not as model inputs.
- **Current visit.** Acuity, chief complaint, arrival hour, weekend arrival, and time from arrival to triage.
- **Diagnosis history.** Earlier diagnoses rolled up through the vocabulary's groups, plus Charlson and Elixhauser categories.
- **Labs and vital signs.** For each of 17 lab tests and 8 vital signs, all before the cutoff:
  - first, last, minimum and maximum value
  - number of measurements
  - whether any value was abnormal
  - the most recent result from the past year
- **Medications.** Medication counts, 18 therapeutic-class indicators, high-risk classes and polypharmacy.
- **Allergies, complications and prior use of care.**

A count with no records is zero. A lab that was never measured stays missing, because not ordering a test is itself information.

## 10. Models

All four models share one interface: `fit`, calibrated `predict_proba`, `tune` and `explain`. The interface supports both multi-class and binary tasks.

| Model | Role | Why it is included |
|---|---|---|
| Elastic-net logistic regression | Interpretable baseline | Readable coefficients; best calibrated in our runs |
| Random forest | Nonlinear ensemble | Captures interactions with little tuning |
| LightGBM | Gradient boosting | Usually the most accurate on tabular data; handles missing values natively |
| Explainable Boosting Machine | Generalized additive model | Nonlinear per-feature risk curves while staying interpretable |

**Calibration.** For the diagnosis check, each model's scores are recalibrated by temperature scaling, fitted on predictions for patients it did not train on. First the class weights used for imbalance are undone, because they distort probabilities. The binary tasks use Platt scaling.

**Default model.** The app uses LightGBM. It was chosen on training-fold accuracy, never on the test set. Logistic regression is bundled as a second model.

## 11. Training and evaluation

**Splits.** Patients are divided into training (75%) and test (25%) groups, and the most recent period is also held out. There are two test sets: unseen patients from the same period, and unseen patients from the later period.

**Tuning.** Nested cross-validation runs on the training patients only: 5 outer folds grouped by patient, and 3 inner folds with a randomized search.

**Metrics for the diagnosis check:**

- **Discrimination:** macro-averaged AUROC and AUPRC (each class against the rest).
- **Accuracy:** top-1 accuracy, and top-3 accuracy (whether the true group is among the three most likely).
- **Calibration:** multi-class Brier score, log loss and calibration error.
- **Agreement metrics,** the ones that matter for decision support:
  - how well the support score separates correct from incorrect initial diagnoses (agreement AUROC)
  - the share of correct diagnoses that get flagged (alert burden)
  - the share of incorrect diagnoses that get flagged

The R analysis adds patient-level bootstrap confidence intervals and checks every metric against the Python values. They agree to 3 × 10⁻¹⁶.

**Clean versus messy.** We train and test on the clean data and on the messy data after cleaning, and also train on clean data and test on messy data. This shows what rough data costs once it has been cleaned.

## 12. Decision support output

The model's output is the probability that the confirmed diagnosis is the proposed group. The app turns that probability into an **agreement level**:

- well supported by the chart
- uncertain
- not well supported by the chart

The cut-offs are derived on training-fold predictions to meet two targets that clinical partners should confirm:

- **Alert burden:** at most 10% of correct diagnoses may be flagged "not well supported", to limit alert fatigue.
- **Precision:** at least 90% of "well supported" proposals must be confirmed.

If the chart is less than 60% complete, the level moves one step toward uncertain and a warning is shown.

The probability is spread over eleven groups, so a proposal can be well supported with a number near 20%. For that reason, the app headlines what the level means: "In past cases rated this way, the final diagnosis matched the proposal 90% of the time" (73% for uncertain, 46% for not well supported). The raw probability and the proposal's rank appear only as a small caption.

Each result also shows:

- **Three alternatives:** the most likely other groups, with probabilities.
- **Evidence:** the chart findings that most support or contradict the proposal, in plain language, for example "WBC elevated (highest 15.2 ×10³/µL): supports". Each measurement appears once.
- **Completeness:** which key fields were missing.
- **"Please confirm" notes:** every value the system had to interpret, for example "We read 'cirhosis' as cirrhosis of liver; please confirm".
- **A disclaimer** on every screen.

If the proposal contains rule-out, negation or history wording, or names more than one diagnosis, no level is shown until the nurse confirms a single diagnosis.

## 13. Results on synthetic data

On the random test set (2,927 visits), with 95% confidence intervals for the default model:

| Model | Macro AUROC | Top-1 | Top-3 | Agreement AUROC | Correct diagnoses flagged | Incorrect diagnoses flagged |
|---|---|---|---|---|---|---|
| Logistic regression | 0.898 | 0.592 | 0.859 | 0.760 | 8.6% | 33.6% |
| Random forest | 0.888 | 0.537 | 0.844 | 0.723 | 7.8% | 25.2% |
| **LightGBM** (default) | **0.911** (0.904–0.917) | 0.600 | **0.872** | 0.759 (0.735–0.784) | 8.4% | 32.3% |
| EBM | 0.903 | 0.603 | 0.869 | 0.755 | 8.1% | 29.4% |

- **Levels for LightGBM:**
  - 49% of in-scope proposals were well supported (91% of those were confirmed).
  - 38% were uncertain (74% confirmed).
  - 13% were not well supported (49% confirmed).

  A "not well supported" flag is a prompt to look again, not a finding.
- **Messy data,** after cleaning: macro AUROC 0.907, top-3 0.867 and agreement AUROC 0.747. That is a small cost. A model trained on clean data does as well on cleaned messy data as one trained on messy data, so the cleaning step, not retraining, is what protects performance.
- **Per diagnosis:** heart failure, COPD and urinary infection are recognized best.
  - Pulmonary embolism, kidney injury and acute coronary syndrome are often predicted as "other".
  - Correct pulmonary embolism diagnoses are flagged 18% of the time. That is clinically plausible, since PE is hard to see in the early chart, but it needs a decision from clinical partners.
- **Secondary tasks:** both stay at their round-1 levels.
  - ED admission: AUROC 0.87.
  - 30-day readmission: AUROC 0.77.
- **Leakage check:** passed. No model exceeds 0.60 top-1 accuracy, against 0.94 for a deliberately leaky pipeline. In the test, no messy-data patient appears in clean training data.

These numbers show that the pipeline works and that the safeguards function. They say nothing about real-world performance.

## 14. Explainability

- **Global:**
  - logistic regression coefficients
  - tree feature importance
  - EBM shape functions
  - permutation importance and SHAP summaries
  - partial dependence plots
- **Local:** for each result, per-class feature contributions toward the proposed diagnosis. These are exact for every model: linear terms, TreeSHAP for the tree models, and term scores for the EBM. The app turns them into the plain-language evidence list and bar chart.

## 15. Fairness

The R analysis reports, for each subgroup (sex, race, ethnicity, insurance, language and age band):

- agreement AUROC
- the share of correct diagnoses flagged
- the share of incorrect diagnoses flagged
- calibration

Groups smaller than 11 are suppressed.

On synthetic data the largest gaps were:

- patients with unknown race: agreement AUROC 0.64 and 13% of correct diagnoses flagged
- patients aged 18 to 44: 12% flagged, likely because they have less recorded history

On real data, this is the table to watch. Missing demographics often go with thinner records, which lowers support for everyone in that group.

## 16. Front end and API

[Insert front-end wireframe here: render the Mermaid source from design_notes.md §17.]

The nurse-facing front end is a Streamlit app designed for tablets: large touch targets and keyboard order. It has two parts.

- **Entry tabs:**
  - demographics
  - current visit and proposed diagnosis
  - labs
  - vital signs
  - medications
  - allergies and complications
  - history and prior visits

  Each field shows its unit. Implausible values are flagged but never block saving. Diagnoses and medications autocomplete, and free text is allowed. Dates and values are read back to the nurse as they type.
- **Result panel:**
  - the agreement badge (icon and text, never color alone) with its confirmation rate
  - alternatives
  - an evidence bar chart with a table version
  - the completeness warning
  - "please confirm" notes
  - the disclaimer

Example patients (clean, messy, low completeness and out of scope) let the team demonstrate the app without real data. Nothing persists after the browser tab closes.

The front end calls a REST/JSON API:

| Endpoint | Purpose |
|---|---|
| `POST /check-diagnosis` | Clean the entry, apply the leakage guard, run the model, return decision support |
| `GET /vocab/search` | Autocomplete for diagnoses, medications, labs and allergens |
| `POST /normalize/preview` | Show how one typed value is read |
| `GET /health`, `GET /models`, `POST /predict` | Service status and the secondary tasks |

Request and response formats are in `docs/api_contract.md`. A mock mode lets front-end work proceed without a trained model.

**Deployment.** The app is deployed on Streamlit Community Cloud. The API runs inside the app process, and the app serves a committed model bundle. The bundle holds only aggregate files from a synthetic training run, and the build script refuses row-level data. One command (`scripts/demo.ps1`) runs the whole system locally.

## 17. Data handling and team workflow

- Real patient data is never committed. Ignore rules block data files and run outputs; the rules are in `DATA_HANDLING.md`.
- Real data stays outside the shared OneDrive folder, in storage the data use agreement allows. Real records are never pasted into AI tools.
- The repository is private on GitHub.
- Work is committed in small steps, each of which runs end to end on synthetic data.
- About 490 automated tests cover the contract, leakage, cleaning, models, decision support, the API, the front end and the deploy bundle.
- An independent reviewer that wrote none of the code checked the system before release:
  - It confirmed that nothing leaks into training and that no test data is used to choose models.
  - It found nine problems in how the app read nurse entries and displayed results, all now fixed and tested. The most serious: a same-day history entry could repeat the proposed diagnosis back to the model, and an old lab could be read as a current value.

  The details are in design_notes.md §21.

## 18. Risks and limitations

- **Automation bias.** Nurses may defer to the badge. Mitigations:
  - The app never says a diagnosis is wrong.
  - It shows alternatives and evidence rather than a single answer.
  - It shows what the level means in past cases.
  - It withholds a level when the wording is ambiguous.
- **Alert fatigue.** The flag rate among correct diagnoses is capped at 10% on training data. Pulmonary embolism exceeds it.
- **Label noise.** The confirmed final diagnosis is a coding decision, not ground truth about disease.
- **Cleaning can change meaning.** Negation, "history of" and abbreviations with several meanings ("dex" can mean dexamethasone or dextrose) always go to review. A typo is never accepted without confirmation.
- **Training cutoff versus app use.** At the initial-diagnosis time, few lab results are back: WBC in 4% of visits, troponin in 9%. Nurses will often enter labs later, so the model extrapolates from rare examples. On real data, the model should be trained with the cutoff the app will actually use.
- **Leakage through bad timestamps.** A backdated record in the source system could still leak information. The leak screen and the perturbation tests reduce this risk but cannot remove it.
- **Duplicate patients.** Without a shared identifier, duplicates are hard to detect (44% found). A missed duplicate could appear in both training and test data.
- **Dataset shift and bias.** Coding, assays and patient mix change over time, and models inherit historical patterns of care. The subgroup tables must be reviewed before any conclusions are drawn.
- **Synthetic results.** No number in this document describes real patients.

## 19. Open questions

**For the real data:**

1. Is there a stable patient identifier across sites and encounters?
2. Are initial (working) and final diagnoses recorded separately, with times?
3. Are lab result times and medication times true event times or batch-load times?
4. Who confirms the column map and works the review queue, and how quickly?
5. Are diagnoses coded in ICD-10, and how long after discharge are codes assigned?
6. What does the data use agreement allow regarding storage, AI tools and small-cell reporting?

**For clinical partners:**

1. Is a flag rate of 10% among correct diagnoses acceptable? Is 90% the right precision for "well supported"?
2. Is our list of ten diagnosis groups the right differential? Should any group be split, for example NSTEMI versus unstable angina?
3. Should pulmonary embolism have its own threshold, or be left out of alerts?
4. When in the workflow would a nurse run the check? The answer decides the training cutoff.
5. Should the probability be shown at all, or only the level and its meaning?
6. Which subgroup differences in flag rates would block use?

## 20. Team responsibilities

| Area | Owner |
|---|---|
| Modeling back end (data contract, normalization, models, decision support, API) | [name] |
| Statistical analysis and figures (R) | [name] |
| Front end (Streamlit RN app) | [name] |
| Design document and clinical framing | [name] |
