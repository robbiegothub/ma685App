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
