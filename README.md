# MA685 clinical risk-prediction app: modeling back end

Research prototype for MA685 coursework. **Not for clinical use.**

Two prediction tasks share one pipeline:
- **`ed_admit_triage`**: will this ED visit end in hospital admission? Predicted at triage + 60 min.
- **`readmit30_discharge`**: unplanned readmission within 30 days. Predicted at discharge.

Four models sit behind one interface: elastic-net logistic regression, random forest, LightGBM, and an Explainable Boosting Machine (a GAM). Python handles data, features, models and the API. R handles statistics, model comparison, fairness and all figures.

**Before touching any real data, read [`DATA_HANDLING.md`](DATA_HANDLING.md).**

## Repository map

| Path | What it is |
|---|---|
| `docs/design_doc_draft.md` | Paste-ready technical design section for the group design doc |
| `docs/design_notes.md` | Bullet notes behind the design doc (architecture diagram in Mermaid) |
| `docs/data_contract.md` | Data dictionary (generated from `src/ma685/contract/spec.py`) |
| `docs/api_contract.md`, `docs/api_schemas/` | JSON API for the front-end team |
| `docs/run_outputs.md` | The files a training run writes (the Python → R hand-off) |
| `docs/public_datasets.md` | MIMIC-IV demo, full MIMIC, Synthea: access terms and fit |
| `config/tasks.yaml` | Task definitions: cutoffs, labels, exclusions, leakage allow/deny lists |
| `config/models.yaml` | Search spaces, CV settings, calibration, threshold policies |
| `data/synthetic/generate.py` | Synthetic patient generator (clean or `--dirty`) |
| `src/ma685/io/adapter.py` | `load_raw()`: the ONLY place that changes when real data arrives |
| `src/ma685/quality/` | Cleaning rules, quarantine, data-quality report |
| `src/ma685/cohort/` | Index events and labels (`tasks.py`), leakage guard (`asof.py`) |
| `src/ma685/features/` | Feature builder, comorbidity groupings |
| `src/ma685/models/` | `RiskModel` interface + the 4 models |
| `src/ma685/train.py` | End-to-end training run |
| `src/ma685/api/` | FastAPI app, schemas, mock and model-backed services |
| `analysis/` | R analysis (renv), report |
| `tests/` | Contract, quality, leakage, model interface, API, end-to-end |

## Setup (Windows PowerShell)

Python 3.11 is required, because 3.12+ may lack wheels for the ML packages.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -e .
```

R 4.6 (R is not on PATH on our machines, so call it by full path):

```powershell
$R = "C:\Program Files\R\R-4.6.2\bin\Rscript.exe"
Set-Location analysis; & $R -e "renv::restore(prompt = FALSE)"; Set-Location ..
```

HTML reports need pandoc. The R script finds the copy bundled with RStudio automatically.

## Run end to end on synthetic data

One command does everything. Add `-Quick` for a smoke run of about 8 minutes; the full nested CV takes about 20 minutes on a laptop.

```powershell
.\scripts\run_end_to_end.ps1 -Quick
```

Or step by step:

```powershell
# 1. Generate synthetic data (optional: training generates it in memory if missing). Add --dirty for rough data.
.\.venv\Scripts\python.exe data\synthetic\generate.py --n-patients 5000 --seed 685 --out data\synthetic\output

# 2. Train both tasks x 4 models. Writes runs\<run_id>\ and runs\latest.txt
.\.venv\Scripts\python.exe -m ma685 train --quick

# 3. Statistics, figures, HTML report -> analysis\output\<run_id>\report.html
& "C:\Program Files\R\R-4.6.2\bin\Rscript.exe" analysis\run_analysis.R

# 4. Serve the trained models at http://127.0.0.1:8000/docs
.\.venv\Scripts\python.exe -m ma685 serve
```

Useful variants:
- `python -m ma685 train --tasks ed_admit_triage --models logreg lgbm` trains a subset.
- `python -m ma685 train --dirty --quick` trains on rough synthetic data through the lenient quality path. The data-quality report is saved as `runs\<id>\quality_report.json`.
- `python -m ma685 export-contract` and `python -m ma685 export-schemas` regenerate the docs after changing the contract or the API models. Tests fail if they are stale.

## For the front-end team

Start the API in mock mode. It needs no trained model and returns realistic fixtures:

```powershell
.\.venv\Scripts\python.exe -m ma685 serve --mock
```

Endpoints, examples and semantics are in [`docs/api_contract.md`](docs/api_contract.md). Interactive docs are at `http://127.0.0.1:8000/docs`. Without `--mock`, the server loads the newest run in `runs/`. If there is none, it falls back to mocks and logs a warning.

## Deploy

The RN front end deploys to **Streamlit Community Cloud** as a single app with entrypoint `frontend/app.py` and Python 3.11. The FastAPI app runs in-process ("embedded mode"), so no separate API server is needed. It serves the committed model bundle in `deploy/model/` (built with `scripts/build_deploy_bundle.py`, synthetic data only, aggregate files only) or, without one, example responses labelled "Demo mode". Cloud dependencies are `frontend/requirements.txt` and `packages.txt`.

Step-by-step setup, model updates, rollback and troubleshooting: [`docs/deployment.md`](docs/deployment.md).

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not slow"   # fast suite, about 1 minute
.\.venv\Scripts\python.exe -m pytest                 # includes the end-to-end training test
& "C:\Program Files\R\R-4.6.2\bin\Rscript.exe" analysis\run_tests.R
```

What the tests guard:
- **Contract:** schemas, vocabularies, referential integrity, and that the generated doc is current.
- **Quality:** every injected dirty-data problem is caught and counted, and lenient mode never crashes.
- **Leakage:** strict `known_time < cutoff` (ties excluded), result time rather than order time, denied current-visit tables, the index-field allowlist, the readmission label and planned-admission exclusion, features unchanged when post-cutoff data is altered, and the leak screen catching label proxies and informative missingness.
- **Models:** all 4 share the interface (tune, fit, calibrated predict, additive explanations, save/load).
- **API:** schemas, mocks, errors, and the trained-model service.
- **End to end:** no patient in both train and test, and no leakage signature in AUROC.

## When the real data arrives

1. Put it OUTSIDE this repo and OneDrive, in storage the data-use agreement allows. Set `MA685_DATA_DIR`.
2. Implement `load_raw("real")` in `src/ma685/io/adapter.py`: map source columns and codes onto the contract (`docs/data_contract.md`). Nothing else should need to change.
3. Run with the lenient quality path and read the data-quality report first.
4. Revisit every **ASSUMPTION** in `config/tasks.yaml` and `docs/design_notes.md` §12 (open questions).
