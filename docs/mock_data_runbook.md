# Runbook: plugging in the mock data (one flat CSV)

For a synthetic "mock" dataset delivered as **one large CSV**, one row per visit, with labs, vitals, diagnoses,
medications and so on in columns. It ends with the deployed app serving a model trained on that file.
Commands are PowerShell from the repository root. `py` means `.\.venv\Scripts\python.exe`.

Expected time: about 30 minutes of hands-on work (mostly step 2), plus training. Training takes about 10 minutes
in `--quick` mode and about 1 to 2 hours for the full run, depending on rows.

## 0. Put the file in place
```powershell
New-Item -ItemType Directory -Force data\external\mock | Out-Null
Copy-Item <path>\mock.csv data\external\mock\mock.csv
```
`data/external/` is gitignored, so the file and everything derived from it stay out of git. Under 100 MB is
fine: a 40 MB, 89,000-row test file split in 17 s and was cleaned in under 2 minutes.

## 1. Dry run: propose the column roles and see what the file supports
```powershell
py -m ma685 check-data data\external\mock\mock.csv
```
This writes `config/flat_map.yaml` (column names only, no values) and prints, for example:
```
File: mock.csv: 14,777 rows, 4,325 patients, 47 columns (47 used)
  READY      dx_check: dx:initial filled in 97% of rows; dx:final_principal filled in 98% of rows
  READY      ed_admit_triage: ED disposition filled in 100% of rows
  NOT READY  readmit30_discharge: linked admission in 0% of rows; 1.00 visits per patient
  labs: 17 columns, NO times -> not used unless lab_time_fallback is set
```

## 2. Review `config/flat_map.yaml` (the one human step)
For every column, check the `role` and set `status: confirmed` (or `ignored`). Roles are listed at the top
of `src/ma685/normalize/flat.py`. Check these first:

- **IDs:** `patient_id` (repeats across a patient's visits) and `encounter_id` (one per row). Without a
  patient ID every row becomes its own patient, so there are no prior visits and no readmissions.
- **`encounters.start_time`:** the visit arrival. It is required, and every time fallback is anchored on it.
- **Diagnoses:**
  - `dx:initial` is the working diagnosis the nurse checks.
  - `dx:final_principal` is the confirmed diagnosis (the label). Several diagnoses per cell are fine: the first is principal, the rest become secondary.
  - `dx:problem_list` is past history.
  - A diagnosis column with an unclear role is proposed at confidence 0.5. Fix it.
- **Labs:** `lab:<name>` plus `code` (the matched test) and `unit`.
  - A unit marked `unit_method: inferred from values: confirm` was inferred from the values. Check it.
  - A lab with no unit gets one flagged value per row in the review queue. Add `unit:` to the column to avoid that.
- **Admission columns** (`admission.start_time`, `admission.end_time`, `admission.discharge_disposition`) create a linked inpatient stay. The readmission task needs these and repeat patients.
- **`settings`:**

  | Setting | Default | Meaning |
  |---|---|---|
  | `list_separator` | detected | splits "Lasix; metoprolol" |
  | `date_format_hint` | none | `MDY` or `DMY` if dates such as 03/04/2025 are ambiguous |
  | `initial_dx_time_fallback` | `none` | **Without a working-diagnosis time column, dx_check cannot train.** `arrival+60m` (or `triage+30m`) assumes the working diagnosis was recorded then. Write the assumption in the design notes. |
  | `lab_time_fallback` | `none` | Labs without a time column are not used. `arrival` or `triage` assumes every result was back by then. That is optimistic: say so in the write-up. |
  | `vital_time_fallback` | `triage` | One set of vitals per row = triage vitals |

Run `check-data` again (it keeps your edits) until the tasks you need say READY. Use `--repropose` to start over.
For synthetic data only, `--auto-confirm` confirms every proposal, for a first quick look.

## 3. Split into per-table files
```powershell
py -m ma685 split-flat data\external\mock\mock.csv --out data\external\mock\split
```
This writes `data/external/mock/split/flat/*.csv` and a confirmed `column_map.yaml`. Read the `!` warnings:
missing times, empty tables, unused in-visit medications.

## 4. Quick training run
```powershell
py -m ma685 train --source raw --path data\external\mock\split --column-map data\external\mock\split\column_map.yaml --synthetic --quick --models logreg lgbm --tag mock-quick
```
`--synthetic` labels the run `synthetic_external`. That is what allows step 7. **Never use it for real
patient data.**

Then check the run folder `runs/<id>/`:

- **`normalization_report.md`:** % auto-accepted, sent to review, or unmapped per field.
- **`review_queue.csv`:** the values a person should confirm. Work through them by frequency
  (`n_same_raw`), and record decisions in `config/review_decisions.csv` so they are reapplied.
- **The log lines per task:** index events, the leak screen, metrics. A task with no usable events is
  listed under `skipped_tasks` in `manifest.json`.

## 5. Full run
```powershell
py -m ma685 train --source raw --path data\external\mock\split --column-map data\external\mock\split\column_map.yaml --synthetic --tag mock-full
```
Run it in a terminal that can stay open. It takes about 1 to 2 hours.

## 6. R report
```powershell
& "C:\Program Files\R\R-4.6.2\bin\Rscript.exe" analysis\run_analysis.R
```
The report is written to `analysis\output\<run_id>\report.html`.

## 7. Put the model in the app
```powershell
py scripts\build_deploy_bundle.py --extra-model logreg
git add deploy\model config\flat_map.yaml
git commit -m "Deploy model trained on the mock data"
git push
```
Then **reboot the app** (share.streamlit.io → the app's ⋮ menu → Reboot app) and check that the status line
names the new run id. If anything looks wrong, roll back with the steps in `docs/deployment.md`.

## Troubleshooting
- **"flat map is not ready"** lists every column still `proposed`, unknown roles, and roles claimed twice.
- **`dx_check` skipped or very few events:** there is no working-diagnosis time. Set `initial_dx_time_fallback`.
  Also check that the working-diagnosis column really is the initial diagnosis.
- **The leak screen fails a task:** one feature alone predicts the outcome too well (AUROC above 0.92 for
  dx_check). Usually it is a post-visit field mapped as a visit field, such as a discharge column mapped to the
  ED visit. Fix the role. If it is clinically legitimate (for example lipase for pancreatitis), add it with a
  reason to `leak_screen.allowlist` in `config/tasks.yaml`.
- **Many dates flagged as ambiguous:** set `date_format_hint`.
- **A lab is missing after cleaning:** check its `code` in the flat map. Short headers such as "Na" are matched
  to `sodium` there; the raw text "Na" would otherwise read as a missing value.
