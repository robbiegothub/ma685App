# analysis/ — R statistics, figures and report

Python trains the models and writes `runs/<run_id>/` (format: `docs/run_outputs.md`, the contract).
R reads only those files. It adds uncertainty, model comparison, calibration, decision curves,
fairness and explanation plots, and makes **all** figures. R never refits a model.
This is a research prototype and is not for clinical use.

## Setup (Windows PowerShell, once)

R 4.6.x is not on PATH here, so call `Rscript.exe` by its full path. The packages are pinned in
`analysis/renv.lock`, and renv installs Windows binaries from CRAN.

```powershell
$R = "C:\Program Files\R\R-4.6.2\bin\Rscript.exe"
& $R -e "install.packages('renv', repos = 'https://cloud.r-project.org')"   # if renv is missing
Set-Location analysis
& $R -e "renv::restore(prompt = FALSE)"
Set-Location ..
```

`analysis/.Rprofile` activates renv whenever R starts in `analysis/`. The entry scripts below also
activate it when you start them from the repo root. Because the repo is in OneDrive, renv keeps
the project library in its user cache (`%LOCALAPPDATA%\R\cache\R\renv\library\analysis-*`) and not
in `analysis/renv/library`.

The HTML report needs **pandoc**. `run_analysis.R` looks on PATH, then in `RSTUDIO_PANDOC`, then
in the copy bundled with RStudio
(`C:\Program Files\RStudio\resources\app\bin\quarto\bin\tools`) or Quarto. If it finds no pandoc,
it still writes every figure and table and prints a note.

## Run

```powershell
$R = "C:\Program Files\R\R-4.6.2\bin\Rscript.exe"

# fake run that follows docs/run_outputs.md -> runs/fake-r-test/
& $R analysis/make_fake_run.R

# full analysis -> analysis/output/<run_id>/{figures,tables,report.html}
& $R analysis/run_analysis.R fake-r-test            # B = 500 bootstrap resamples (default)
& $R analysis/run_analysis.R                         # run id from runs/latest.txt
& $R analysis/run_analysis.R <run_id> --B=1000 --seed=1 --no-report

# tests
& $R analysis/run_tests.R
```

Run location: by default `<repo>/runs/<run_id>`. Set `$env:MA685_RUN_DIR` to override it. The value
can be one run folder (it has `manifest.json`) or a `runs/` root. A relative path is resolved
against the repo root. `MA685_BOOT_B` sets the default B.

`analysis/output/` is gitignored, as is `runs/`. The outputs contain row-level information, so
keep them out of git.

## Layout

| file | purpose |
|---|---|
| `R/load_run.R` | find and read a run folder, and validate required columns and values (fails clearly); v2: splits off dx_check rows and reads class_probs / decision_support / clean_vs_messy / normalization_report |
| `R/dx_metrics.R` | dx_check point metrics: macro AUROC/AUPRC, multiclass Brier, log loss, top-label ECE, top-k, agreement metrics, agreement table, confusion matrix |
| `R/dx_analysis.R` | dx_check analysis: paired patient-cluster bootstrap (models x data variants), support_prob reliability, agreement levels, per-class, confusion, top-k, subgroups, clean vs messy, normalization tables, and their figures |
| `R/metrics.R` | fast AUROC/AUPRC/Brier/threshold metrics, ROC and PR points |
| `R/compare_models.R` | patient-level cluster bootstrap CIs, DeLong vs logreg, comparison table, ROC/PR and forest plots |
| `R/calibration.R` | calibration intercept/slope, O/E, ICI, decile + loess calibration plots |
| `R/decision_curves.R` | decision curve analysis (dcurves) |
| `R/fairness.R` | subgroup metrics, small-cell suppression (< 11 patients), subgroup calibration plots |
| `R/explain_plots.R` | importance bars (within method), SHAP-style beeswarm (per model and scale), PDP lines |
| `R/theme.R` | ggplot theme and the fixed model → colour map (all colours from wesanderson) |
| `run_analysis.R` | entry point |
| `report.Rmd` | HTML report (rmarkdown) built from the saved figures and tables |
| `make_fake_run.R` | fake run generator for development |
| `tests/testthat/` | tests: bootstrap CI, suppression, loader validation (v1 and v2), dx metrics |

## Methods notes

- **CIs:** a percentile bootstrap that resamples `patient_id` with all of that patient's index
  events (B = 500 by default). It covers every task × model × split. All models of a task × split
  share the same resamples, so the CI for ΔAUROC vs logreg is paired.
- **Sensitivity/specificity:** a prediction is positive when `y_prob >= threshold`, using the
  threshold stored in `thresholds.json`.
- **DeLong** (`pROC::roc.test`, paired) runs on `test_random` only. It ignores the clustering of
  repeat visits within a patient, so its p-values are anti-conservative. The bootstrap ΔAUROC CI is
  the cluster-aware alternative.
- **Fairness:** a subgroup with fewer than 11 distinct patients is fully suppressed. When fewer than
  11 patients in a subgroup have the outcome, or fewer than 11 lack it, every metric derived from
  the outcome is also suppressed.
- **Importance:** values are only compared within a method. Permutation importance is the one
  method drawn side by side for all models. Local contributions are on the log-odds scale for
  logreg, lgbm and ebm, and on the probability scale for rf, so each model gets its own beeswarm
  axis.

## dx_check (round 2, primary task)

`run_analysis.R` analyses dx_check first, and `report.Rmd` shows it as the first section. Every output
file starts with `dx_`.

- **Data.**
  - dx_check rows of `predictions.parquet` (`y_true`/`y_prob` null) plus `class_probs.parquet`. These
    are required whenever dx rows exist.
  - Both files carry `split_key` and `train_variant`. Older v2 runs without them fall back to
    `patient_id` / `data_variant`, with a warning.
  - Cells are model × split × train variant → test variant: clean→clean, messy→messy, and clean→messy
    on the test splits.
  - `decision_support.json`, `clean_vs_messy.parquet` (with `split`) and `normalization_report.json` are
    optional. When one is missing, the related outputs are skipped with a warning.
  - The binary tasks keep their v1 behaviour, and only their `data_variant == "clean"` rows are used.
- **Patients = `split_key`.** It is the same person across data variants; messy `patient_id`s are raw site
  ids. The bootstrap resamples split_keys, and small-cell patient counts count split_keys.
- **Metric definitions are those of `src/ma685/evaluate.py`:**
  - Macro AUROC/AUPRC: one-vs-rest, averaged over classes with both outcomes (0 < n_pos < n).
  - Multiclass Brier: sum over classes, range 0–2.
  - Log loss: probabilities clipped at 1e-15.
  - Top-k: classes sorted by probability, ties broken by class order (stable `argsort(-P)`).
  - Top-label ECE: 10 bins [a, b) via `floor(conf * 10)`, capped at 9.
  - Agreement metrics: in-scope events only (`support_prob` not null), using the **stored**
    `agreement_level`.
  - `dx_python_metrics_crosscheck.csv` compares every R point estimate with `metrics.parquet` and
    `clean_vs_messy.parquet`. It is 0 up to floating point on the fake run.
- **Scope.** Every table reports `out_of_scope_share` and `initial_correct_in_scope`, the initial-diagnosis
  correct rate among in-scope visits. The raw rate, which counts out-of-scope visits as incorrect, is not
  reported.
- **Comparison** (`dx_comparison_table.{csv,md}`, `dx_comparison_long.csv`, `dx_forest_*.png`):
  - All metrics get patient-cluster bootstrap 95% CIs for every cell, clean→messy included. All cells of
    a split share each resample.
  - The paired contrasts `messy->messy - clean->clean` and `clean->messy - clean->clean` are in
    `dx_contrasts_bootstrap.csv`.
  - ECE is biased upward under resampling, so its percentile CI can lie above the estimate.
- **Reliability** (`dx_support_calibration.csv`, `dx_reliability_*.png`): `support_prob` vs `initial_correct`,
  with calibration intercept/slope, O/E, ICI and ECE. The agreement thresholds are drawn as dotted lines.
- **Agreement levels** (`dx_agreement_levels.csv`): n, share and observed correctness (Wilson CI) per level.
- **Per-class / confusion / top-k** (clean→clean and messy→messy cells):
  - `dx_per_class.csv` + figure (classes with < 11 patients are suppressed).
  - `dx_confusion_default_model.csv` + heatmap. It is row-normalized, and cells with 1–10 events show "<11".
    The default model is `decision_support.json` `model`, else manifest `default_model`, else the lowest
    clean oof log loss.
  - `dx_topk.csv` + figure (k = 1..5).
- **Subgroups** (`dx_fairness_subgroups.csv`): top-1/top-3, agreement AUROC, alert rate when correct, flag
  rate when incorrect, out-of-scope share and in-scope correct rate. Small-cell rule: < 11 patients
  suppresses the whole row. When < 11 patients had a correct (or an incorrect) in-scope initial
  diagnosis, the agreement metrics are also suppressed.
- **Clean vs messy** (`dx_clean_vs_messy.csv`, `dx_clean_vs_messy_<split>.png`):
  - The grid values come from Python, with deltas vs clean→clean.
  - R adds CIs per cell and paired CIs for the deltas.
  - Normalization tables come from `normalization_report.json`: per-field auto/review/unmapped, accuracy
    vs truth, unmapped terms seen ≥ 11 times, date ambiguity, and a lossless flattened copy.
- **Checks.** `dx_consistency.csv` checks the stored `pred_class` against the class_probs arg-max, and the
  stored levels against the thresholds. Mismatches on charts with completeness below the warning level
  are expected, because of the completeness adjustment.
