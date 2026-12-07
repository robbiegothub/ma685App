# Run outputs: the Python → R hand-off

Python (`python -m ma685 train ...`) writes one folder per run. R (`analysis/`) reads ONLY these
files and never refits models. Python makes no figures. R makes no models.

`runs/` is gitignored because it contains row-level predictions.

```
runs/<run_id>/            run_id = YYYYMMDD-HHMMSS[-tag]; runs/latest.txt holds the newest run_id
  manifest.json
  predictions.parquet
  metrics.parquet
  thresholds.json
  params.json
  global_importance.parquet
  shap.parquet
  pdp.parquet
  quality_report.json
  models/<task>__<model>.joblib     (used by the API; R ignores it)
```

Tasks: `ed_admit_triage`, `readmit30_discharge`. Models: `logreg`, `rf`, `lgbm`, `ebm`.

## manifest.json
`{run_id, created_utc, data_source, git_commit, python_version, tasks: [...], models: [...],
  n_index_events: {task: n}, prevalence: {task: p}, temporal_cutoff: "YYYY-MM-DD"}`

## predictions.parquet (long; one row per task × model × split × index event)
| column | type | notes |
|---|---|---|
| task | str | |
| model | str | |
| split | str | `oof` = outer-CV out-of-fold on the training patients; `test_random`; `test_temporal` |
| fold | int | outer fold for `oof`, -1 for test splits |
| patient_id | str | |
| encounter_id | str | the index encounter |
| index_time | datetime | the cutoff time |
| y_true | int | 0/1 |
| y_prob | float | calibrated probability |
| sex, race, ethnicity, insurance, age_band | str | subgroup attributes for fairness analysis (age_band: 18-44, 45-64, 65-79, 80+) |

## metrics.parquet (Python point estimates; R adds CIs and tests)
`task, model, split, metric, value`, where metric ∈ {auroc, auprc, brier, sensitivity, specificity, ppv,
npv, threshold, n, prevalence}.

## thresholds.json
`{task: {model: {"threshold": float, "policy": str, "chosen_on": "oof"}}}`

## params.json
`{task: {model: {"search_space": {...}, "best_params": {...}, "inner_cv": {...}, "outer_cv_folds": int}}}`

## global_importance.parquet
`task, model, method, feature, importance, importance_sd`. Values of `method`:
- `coef` (logreg; standardized coefficients, signed)
- `impurity` (rf)
- `gain` (lgbm, normalized to sum 1)
- `ebm_term` (ebm; mean |term score|)
- `permutation` (all models; AUROC drop on test_random, on raw input features; `importance_sd` filled)
- `mean_abs_contribution` (all models; mean |local contribution| on the shap sample. rf is on the probability scale and the others on log-odds, so only compare it within a model)

## shap.parquet (local contributions on a sample of ≤ 1000 test_random rows per task × model; top 40 features)
`task, model, encounter_id, feature, contribution, feature_value, scale`.
- `scale` = `logodds` (logreg linear terms, lgbm TreeSHAP, EBM term scores) or `probability` (rf TreeSHAP).
- Contributions explain the uncalibrated model output.
- `feature_value` is the model-input value: float, NaN if missing, 0/1 for one-hot columns, and NaN for EBM interaction terms (`a & b`).

## pdp.parquet
`task, model, feature, grid_value, mean_prob` (top ≤ 8 numeric features per task × model, 20-point grid).

## quality_report.json
`{table: {issue: count}}` from the data-quality module, plus `{"rows_in": {...}, "rows_quarantined": {...}}`.

---

# v2 additions (round 2: dx_check, multi-class)

Binary tasks keep every file above unchanged. For `dx_check`:

## predictions.parquet (dx_check rows)
Same columns as above. `y_true` and `y_prob` become **null** for dx_check, and these columns are added
(null for binary tasks):
- `true_class` (str): target group id or `other`
- `proposed_class` (str): the initial diagnosis group, or `out_of_scope` when it is not a modeled group
- `pred_class` (str): argmax
- `support_prob` (float): calibrated P(class = proposed_class), null when out of scope
- `initial_correct` (int 0/1): proposed_class == true_class
- `agreement_level` (str): from the decision-support thresholds
- `top3` (str): `;`-joined top-3 classes
- `completeness` (float)
- `data_variant` (str): `clean` or `messy`; also present for binary tasks, where it is always `clean`

## class_probs.parquet (dx_check only, long)
`task, model, split, data_variant, encounter_id, class, prob`. Rows sum to 1 per encounter.

## metrics.parquet (dx_check metric names)
- Discrimination: `macro_auroc`, `macro_auprc`
- Calibration and loss: `brier_multiclass`, `log_loss`, `ece`
- Accuracy: `top1_acc`, `top3_acc`
- Agreement:
  - `agreement_auroc` (support_prob separating correct from incorrect initial diagnoses)
  - `alert_rate_when_correct` (share of correct initial diagnoses shown `not_well_supported`)
  - `flag_rate_when_incorrect` (share of incorrect initial diagnoses shown `not_well_supported`)
  - `precision_well_supported` (share of `well_supported` cases whose initial diagnosis was correct)
- Size: `n`, `n_classes`

There is also an extra column `data_variant` (clean/messy), plus `train_variant` for the clean-vs-messy grid.

## decision_support.json
The agreement thresholds derived on OOF data: `{"well_supported": p, "uncertain": p, "derived_on": "oof", ...}`.

## clean_vs_messy.parquet
`task, model, train_variant, test_variant, split, metric, value`, built from the grid (clean→clean,
messy→messy, clean→messy) on test_random and test_temporal.

All dx_check rows in predictions.parquet and class_probs.parquet also carry `train_variant` (the
clean→messy cell is written too) and `split_key`. `split_key` is the patient key used for the split:
the clean patient_id, which in synthetic messy extracts is mapped through the truth key ONLY for split
assignment and pairing, so every variant uses the same test patients and paired comparisons pair the
same people. Features never use the truth key. Real data has no truth key, so `split_key = patient_id`
and `manifest.split_key_source` records which applies.

## normalization_report.json (copied from the messy load)
- % auto-mapped / review / unmapped per field
- unmapped terms by frequency
- date ambiguity counts
- accuracy against the synthetic truth key:
  - `auto_precision`
  - `review_rate`
  - `unmapped_rate`
  - `column_map_accuracy`

## v2 details (as implemented)
- `train_variant` and `split_key` are on ALL prediction rows. For binary tasks, `split_key = patient_id`.
- Extra dx_check metric names:
  - `n_in_scope`
  - `initial_correct_rate_in_scope`
  - `out_of_scope_share`
- `global_importance.parquet` has a `class` column (multinomial logreg coefficients per class).
- `shap.parquet` and `pdp.parquet` gain `target_class` / `class` for dx_check.
- Files that hold the fitted target classes:
  - `dx_targets.json`
  - `manifest.dx_classes`
- Manifest fields:
  - `default_model`
  - `split_key_source`
  - `initial_correct_in_scope`
  - `out_of_scope_share`
  - `cross_variant_split_check`
- Models trained on messy data are in `models_messy/`. The API and the deploy bundle serve `models/` (clean).
