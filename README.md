# MA685 Assessment 5: 30-day readmission risk at admission

**Current app (`frontend/app.py`).** Upload `HospitalAdmissions_2026.csv` in the sidebar; the app then:

1. shows a data summary (rows, columns, missing values, impossible values, readmissions);
2. drops every column not known at admission (allow-list in `frontend/readmit_core.py`) and lists why;
3. trains four models through one interface (`RiskModel.fit / predict / predict_proba`): elastic-net logistic
   regression, random forest, LightGBM and an explainable boosting machine, tested on patients never seen in training
   (split by `patient_id`);
4. compares them in one table and names the best (highest test AUROC);
5. scores a new patient from a form (or a batch CSV): risk, top reasons, values against normal ranges, changes since
   the previous stay, recommendations, and a printable HTML report;
6. asks Claude for a plain-language summary of aggregate results only (the exact JSON sent is shown).

```powershell
.venv\Scripts\python.exe -m pip install anthropic
.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

AI summary needs `ANTHROPIC_API_KEY` (environment variable locally, or a Streamlit Cloud secret). The earlier RN
diagnosis-check app is kept in `frontend/rn_app_legacy.py`; the notes below describe that earlier work.

---

# MA685 clinical decision-support app: diagnosis check for ED nurses

Research prototype for MA685 coursework. **Not for clinical use. Synthetic data only.**

**Primary task: `dx_check`.** An RN enters chart data and the diagnosis given for the current ED visit. The app returns
*decision support*, never a verdict:

- how well the chart supports the diagnosis (well supported / uncertain / not well supported)
- the three most likely alternatives
- plain-language evidence
- a completeness warning
- "please confirm" notes for anything it had to interpret, such as typos, abbreviations or ambiguous dates

The model reads the chart only and never sees the proposed diagnosis. It predicts the confirmed final diagnosis group: 10 common ED groups plus "other".

**Messy data.** A normalization layer (`src/ma685/normalize/`) maps raw extracts and RN free text onto the data
contract:

- column mapping confirmed by a human
- synonyms, typos and abbreviations, each with a confidence score
- per-column date-format inference
- units
- duplicates

Every decision is recorded in a provenance table and a review queue.

**Secondary tasks** (round 1, unchanged): `ed_admit_triage` (admission, predicted at triage + 60 min) and
`readmit30_discharge` (30-day readmission, predicted at discharge).

**Models.** Four models sit behind one interface: elastic-net logistic regression, random forest, LightGBM, and an Explainable Boosting
Machine (a GAM). Python handles data, normalization, features, models, the API and the Streamlit front end. R
handles statistics, model comparison, fairness and all figures.

**Latest full run** (`runs/20261207-213426-full-r2`, synthetic), dx_check results on the random test split for LightGBM, the default model:

| Measure | Value |
|---|---|
| Macro AUROC | 0.911 |
| Top-1 / top-3 accuracy | 0.600 / 0.872 |
| AUROC for telling correct from incorrect initial diagnoses | 0.759 |
| Correct diagnoses flagged | 8.4 % |

On the messy extract after normalization the cost is small (macro AUROC 0.907). Details: `docs/design_notes.md` §20.

**Before touching any real data, read [`DATA_HANDLING.md`](DATA_HANDLING.md).**

## Repository map

| Path | What it is |
|---|---|
| `docs/design_doc_draft.md` | Paste-ready technical design section for the group design doc |
| `docs/design_notes.md` | Bullet notes behind the design doc: architecture, label definition, risks (§18), results (§20), reviewer findings (§21) |
| `docs/sample_data_quality_report.md` | What the normalizer did to the messy synthetic extract, scored against the truth key |
| `docs/deployment.md` | Streamlit Community Cloud setup, model updates, rollback |
| `docs/data_contract.md` | Data dictionary (generated from `src/ma685/contract/spec.py`) |
| `docs/api_contract.md`, `docs/api_schemas/` | JSON API for the front-end team |
| `docs/run_outputs.md` | The files a training run writes (the Python → R hand-off) |
| `docs/public_datasets.md` | MIMIC-IV demo, full MIMIC, Synthea: access terms and fit |
| `config/tasks.yaml` | Task definitions: cutoffs, labels, exclusions, leakage allow/deny lists |
| `config/diagnosis_targets.yaml` | The pool of 15 ED diagnosis groups (ICD-10 prefixes), N = 10 targets |
| `config/decision_support.yaml` | Agreement-level policy (alert budget, precision target), completeness, disclaimer |
| `config/normalization.yaml`, `config/column_map.yaml`, `config/review_decisions.csv` | Match thresholds, the column map a human confirms, saved review decisions |
| `data/vocab/` | Curated vocabularies: diagnoses (ICD-10, groups, synonyms), meds, labs, allergens, abbreviations |
| `config/models.yaml` | Search spaces, CV settings, calibration, threshold policies |
| `data/synthetic/generate.py` | Synthetic patient generator (clean, `--dirty`, or `--messy` two-site raw extract plus truth key) |
| `src/ma685/normalize/` | Messy data → contract: columns, terms, dates, units, duplicates, provenance, review queue |
| `src/ma685/decision.py` | Agreement levels, alternatives, evidence text, completeness |
| `src/ma685/io/adapter.py` | `load_raw()`: the ONLY place that changes when real data arrives |
| `src/ma685/quality/` | Cleaning rules, quarantine, data-quality report |
| `src/ma685/cohort/` | Index events and labels (`tasks.py`), leakage guard (`asof.py`) |
| `src/ma685/features/` | Feature builder, comorbidity groupings |
| `src/ma685/models/` | `RiskModel` interface + the 4 models |
| `src/ma685/train.py` | End-to-end training run |
| `src/ma685/api/` | FastAPI app (`/check-diagnosis`, `/vocab/search`, `/normalize/preview`, `/predict`), schemas, mocks |
| `frontend/` | Streamlit RN app (tablet-friendly, nothing persists between sessions) |
| `deploy/model/` | Committed model bundle the deployed app serves (aggregate files only) |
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

## Try the RN app (one command)

```powershell
.\scripts\demo.ps1
```

This starts the API on :8000 and the Streamlit app on :8501, then opens the browser. The API serves the newest trained run, or example responses if there is no run. Pass `-Mock` to force example responses. To try it, pick an example patient and press **Check diagnosis**: the "Messy" example (proposed "decompensated cirhosis") shows the typo, abbreviation and date handling. Ctrl+C stops both servers.

**Patient files.** Under **Upload a patient file (CSV or JSON)** you can load a whole patient at once. The uploader appears only after you tick "synthetic data only". The file fills the form, and you still review it and press **Check diagnosis**. The CSV has one row per item (`section,name,value,unit,time,detail`); download the **CSV template** or the **Messy CSV example** from the same panel. A JSON file saved with **Save entry (JSON)** loads back exactly. The format is described in `frontend/upload.py`.

## Run end to end on synthetic data

One command does everything: generate, train all three tasks, the R report and the tests. Add `-Quick` for a smoke run (about 10 minutes). The full
nested CV of all three tasks takes about an hour on a laptop.

```powershell
.\scripts\run_end_to_end.ps1 -Quick
```

Or step by step:

```powershell
# 1. Generate synthetic data (optional: training generates it in memory if missing). Add --dirty for rough data.
.\.venv\Scripts\python.exe data\synthetic\generate.py --n-patients 5000 --seed 685 --out data\synthetic\output

#    Messy two-site raw extract + truth key, for the clean-vs-messy comparison:
.\.venv\Scripts\python.exe data\synthetic\generate.py --messy --n-patients 5000 --seed 685 --out data\synthetic\output_messy

# 2. Train 3 tasks x 4 models. Writes runs\<run_id>\ and runs\latest.txt
.\.venv\Scripts\python.exe -m ma685 train --quick
#    The full run behind the reported results (dx_check on clean AND messy data, about 1 hour):
.\.venv\Scripts\python.exe -m ma685 train --tasks dx_check ed_admit_triage readmit30_discharge --variants clean messy --messy-path data\synthetic\output_messy

# 3. Statistics, figures, HTML report -> analysis\output\<run_id>\report.html
& "C:\Program Files\R\R-4.6.2\bin\Rscript.exe" analysis\run_analysis.R

# 4. Serve the trained models at http://127.0.0.1:8000/docs
.\.venv\Scripts\python.exe -m ma685 serve
```

Useful variants:
- `python -m ma685 train --tasks ed_admit_triage --models logreg lgbm` trains a subset.
- `python -m ma685 train --dirty --quick` trains on rough synthetic data through the lenient quality path. The data-quality report is saved as `runs\<id>\quality_report.json`.
- `python -m ma685.normalize run <raw dir> --out <dir> [--truth <truth dir>]` normalizes an extract on its own and writes provenance, the review queue and the report.
- `python scripts\build_deploy_bundle.py` copies the newest run's dx_check model into `deploy/model/` for the deployed app.
- `python -m ma685 export-contract` and `python -m ma685 export-schemas` regenerate the docs after changing the contract or the API models. Tests fail if they are stale.

## For the front-end team

Start the API in mock mode. It needs no trained model and returns realistic fixtures:

```powershell
.\.venv\Scripts\python.exe -m ma685 serve --mock
```

The RN app is in `frontend/` and calls `POST /check-diagnosis`. Endpoints, examples and semantics are in [`docs/api_contract.md`](docs/api_contract.md). Interactive docs are at `http://127.0.0.1:8000/docs`. Without `--mock`, the server loads the newest run in `runs/`. If there is none, it falls back to mocks and logs a warning.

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
- **Leakage (dx_check):** the current visit's diagnoses (initial and final) and complications never reach the features. Changing the proposed or final diagnosis leaves the features unchanged. A backdated problem-list entry tied to the visit is denied. An RN-entered history row echoing the proposed diagnosis is dropped.
- **Normalization:** synonyms, typos, abbreviations, negation, mixed and ambiguous dates, units, BP strings, censored and pending labs, duplicates, and failing loudly on an unmapped required column. Accuracy is checked against the messy generator's truth key.
- **Models:** all 4 share the interface (tune, fit, calibrated binary and multi-class predict, additive per-class explanations, save/load).
- **Decision support:** thresholds come from OOF data only, completeness lowers the level, out-of-scope proposals get no score, and the evidence text is checked.
- **API and front end:** schemas, mocks, errors, the trained-model service, and Streamlit AppTest (load an example, submit, results render).
- **Deploy bundle:** refuses row-level files and non-synthetic runs.
- **End to end:** no patient in both train and test, the same split across the clean and messy variants, and no leakage signature.

## Plugging in a mock dataset (one flat CSV)

Follow [`docs/mock_data_runbook.md`](docs/mock_data_runbook.md):

1. `check-data` proposes what each column means and reports which tasks the file supports.
2. A person confirms `config/flat_map.yaml`.
3. `split-flat` turns the file into per-table files.
4. `train --source raw ... --synthetic` trains on them.
5. The bundle build puts the model into the deployed app.

## When the real data arrives

1. Put it OUTSIDE this repo and OneDrive, in storage the data-use agreement allows. Set `MA685_DATA_DIR`.
2. Run `python -m ma685 suggest-columns <raw dir>`. A person then confirms every row of `config/column_map.yaml`; until they do, the normalizer refuses to run. Then implement `load_raw("real")` in `src/ma685/io/adapter.py` through `normalize_extract`.
3. Read the normalization report and work through `review_queue.csv` by frequency, before training. `docs/sample_data_quality_report.md` shows what to expect.
4. Revisit every **ASSUMPTION** in `config/tasks.yaml` and `docs/design_notes.md` §12 (open questions).
