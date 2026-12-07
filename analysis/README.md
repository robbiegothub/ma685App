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
| `R/load_run.R` | find and read a run folder, and validate required columns and values (fails clearly) |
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
| `tests/testthat/` | tests: bootstrap CI, suppression, loader validation |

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
