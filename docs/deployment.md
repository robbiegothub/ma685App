# Deploying the RN app to Streamlit Community Cloud

One Streamlit app, one process, no separate API server. Research prototype, synthetic data only, not for
clinical use.

## How it works

- **Entrypoint:** `frontend/app.py`.
- **Embedded API.** On Streamlit Cloud the front end does not call a server over the network. It runs the same
  FastAPI app (`ma685.api.app.create_app`) in-process through `fastapi.testclient.TestClient`
  (`frontend/api_client.py`, "embedded mode"). Every request and response still passes the app's own
  validation, so the HTTP contract (`docs/api_contract.md`) is unchanged. The app and its service are built
  once per process (`st.cache_resource`) and shared by all sessions.
- **How the mode is chosen** (settings come from Streamlit secrets first, then environment variables):
  1. `MA685_API_MODE=embedded` or `http`: that mode, always.
  2. Otherwise, if `MA685_API_URL` is set, use `http` to that server.
  3. Otherwise, on Streamlit Community Cloud (the repo is checked out under `/mount/src/`), use `embedded`.
  4. Otherwise (local), use `http` if an API answers at `http://127.0.0.1:8000/health` within 0.5 s, else
     `embedded`. `scripts/demo.ps1` sets `MA685_API_URL`, so it keeps using the two-server setup.
- **Which model is served** (embedded mode):
  - If `deploy/model/` holds a model bundle (`models/dx_check__*.joblib`), the app serves `/check-diagnosis`
    from it: the real normalizer, the feature builder with the leakage guard, the trained model, and decision
    support.
  - Otherwise, or if the bundle fails to load, it serves the mock engine. The header then shows
    **"Demo mode: example responses."**
  - The binary round-1 endpoints (`/predict`, `/explain`) are not used by the app. With a dx-only bundle they
    return 404. They never crash the app.
- **What the cloud installs:**
  - `frontend/requirements.txt`. Community Cloud uses the dependency file next to the entrypoint before the
    one at the repo root. It is a slim, serving-only set with the same pins as the root `requirements.txt`. It
    leaves out shap, numba, llvmlite and pytest.
  - `packages.txt` at the repo root, with `libgomp1`. This is the OpenMP runtime that LightGBM loads.
  - `.streamlit/config.toml` at the repo root. It forces the light theme, turns off usage stats, hides
    tracebacks from viewers and hides the developer toolbar.
  - The `ma685` package is imported from `src/`, not pip-installed.
  - Locally, nothing changes: `pip install -r requirements.txt -e .` still installs everything.

### Privacy and safety in the deployed app

- Nothing is written to disk at runtime and nothing persists between sessions. Entries live only in the
  browser session (`st.session_state`).
- **Patient-file upload** (CSV or JSON) is read in memory only and never written to disk. The uploader appears only
  after the user ticks "This file contains synthetic (invented) data only". The 1 MB limit
  (`.streamlit/config.toml`) and a 2,000-row limit apply. The file only fills the form; nothing is submitted
  until the user presses Check diagnosis. Keep the app **private** (invited emails) while upload is on.
- Request bodies are never logged. httpx request logging is turned off, and the Streamlit log level is `warning`.
- These notices are always on screen:
  - The banner "Demo: synthetic data only. Do not enter real patient information."
  - A footer pinned to the bottom of the window: "Decision support only; clinical judgment decides."
- No secrets are needed. The optional settings below can go in the app's **Secrets** box (TOML) or in
  environment variables. None of them is secret:

  | Setting | Default | Effect |
  |---|---|---|
  | `MA685_API_MODE` | auto | `embedded` / `http` / `auto` (rules above) |
  | `MA685_API_URL` | unset | Use an external API over HTTP instead of embedding it |
  | `MA685_MOCK` | unset | `1` forces the mock engine even if a bundle exists |
  | `MA685_DX_RUN_DIR` | `deploy/model` | Folder of the model bundle |

## Step by step (done by you: the agents cannot create accounts or sign in)

1. **Sign in.** Go to <https://share.streamlit.io> and choose "Continue with GitHub", using the GitHub
   account that has **admin** access to `robbiegothub/ma685App`. Community Cloud requires admin permission
   on the repository to deploy from it.
2. **Grant private-repo access.** The repo is private, so this step is required.
   1. In the workspace, click your GitHub username (upper left), then **Settings** → **Linked accounts**.
   2. Under "Source control", click **Connect here**, then **Authorize streamlit**.
   3. If the repo belongs to an organization, click **Grant** (or **Request**) for that organization in the
      GitHub prompt before authorizing.
3. **Make sure `main` has everything the app needs:**
   - `frontend/`, `src/ma685/` (including `normalize/` and `decision.py`)
   - `config/`, `data/vocab/*.csv`
   - `frontend/requirements.txt`, `packages.txt`, `.streamlit/config.toml`
   - optionally `deploy/model/`

   `data/vocab/external/` (the CMS ICD-10-CM file) is gitignored and optional, so it is not on the cloud.
   Free-text diagnosis matching then uses the curated vocabulary only.
4. **New app.** Click **Create app** → **Yup, I have an app** and fill in:
   - Repository: `robbiegothub/ma685App`
   - Branch: `main`
   - Main file path: `frontend/app.py`
   - App URL: optional, e.g. `ma685-dx-check`
5. **Advanced settings:**
   - **Python version: 3.11.** The default is 3.12; we develop and pin on 3.11. You cannot change this after
     deploying without deleting and redeploying the app.
   - Leave Secrets empty, or add the settings above.
   - Click **Save**.
6. **Deploy.** The first build installs `packages.txt`, then `frontend/requirements.txt`, which takes a few
   minutes. Watch the log under **Manage app** (lower right of the app).
7. **Check it works.**
   1. Open the app and confirm the header says "API connected in-process, embedded in this app".
   2. Click **Messy**, then **Check diagnosis**. You should see an agreement badge.
   3. Without a bundle, the header also shows "Demo mode: example responses".
8. **Sharing.**
   - **Who can see it:** an app deployed from a **private** repo is **private**. Only the workspace's
     developers can view it until you invite people.
   - **Inviting viewers:** click **Share** (upper right) → enter a teammate's email → **Invite**. You can also
     use App settings → **Sharing**. Invited viewers sign in with Google if the email is a Google account,
     otherwise with a one-time emailed link.
   - **Public vs private:** the **Share** dialog can make the app public ("anyone with the link"). Keep it
     private unless the course requires otherwise. Even then, it is synthetic-data only and says so on every
     screen.
   - **Free-tier limit:** *"You are only allowed one private app at a time."* To deploy a second app from a
     private repo, you must make the first one public or delete it. Source:
     <https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app> (checked 2026-12-07).

## Updating the model

1. Train (synthetic data): `.\.venv\Scripts\python.exe -m ma685 train --tasks dx_check` (plus your usual
   flags). This writes `runs\<run_id>\` and `runs\latest.txt`.
2. Build the bundle:
   ```powershell
   .\.venv\Scripts\python.exe scripts\build_deploy_bundle.py                    # runs\latest.txt (or newest run with dx_check models)
   .\.venv\Scripts\python.exe scripts\build_deploy_bundle.py --run runs\<run_id> --model lgbm --extra-model logreg
   ```
   It copies **only** these files into `deploy/model/`, replacing the old bundle:
   - the default `dx_check` model (plus one optional extra model of 5 MB or less)
   - `manifest.json` and `decision_support.json`
   - `thresholds.json` (dx_check entries only)
   - `metrics.json` (dx_check point estimates)
   - `dx_targets.json`, if the run has it
   - `BUNDLE.md`: source run id, git commits, data source = synthetic, file hashes, and the statement that the
     bundle contains no patient data

   It refuses:
   - row-level files (predictions, features, class_probs, shap, pdp, review queues, provenance, quarantine
     tables, any `.parquet` or `.csv`)
   - JSON that contains row identifiers
   - models that store a multi-row table
   - non-synthetic runs
   - bundles over 25 MB (`--max-mb`)

   It warns if one model is over 15 MB. It also warns if a bundled model needs a package that
   `frontend/requirements.txt` lacks: an `rf` model needs `shap`, which is left out to keep the app small.
3. Check the bundle locally, without an API server:
   ```powershell
   $env:MA685_API_MODE = "embedded"; .\.venv\Scripts\python.exe -m streamlit run frontend\app.py
   ```
   The header should show "trained model, run <run_id>", and there should be no "Demo mode" notice.
4. Commit and push:
   ```powershell
   git add deploy/model
   git commit -m "Update deploy model bundle (<run_id>)"
   git push
   ```
   `.gitignore` admits only `deploy/model/*.json`, `deploy/model/BUNDLE.md` and
   `deploy/model/models/dx_check__*.joblib`. `runs/` stays ignored.
5. Streamlit Cloud picks up the push and updates the app. Changes to the dependency files trigger a full
   reinstall. If the old model still shows, click **Reboot app** in the app's menu: the model is cached per
   process.

## Rolling back

- **To a previous bundle:**
  ```powershell
  git log -- deploy/model
  git checkout <good-commit> -- deploy/model
  git commit -m "Roll back deploy model bundle"
  git push
  ```
  Or `git revert <bad-commit>`, then push.
- **To demo mode** (no model): delete `deploy/model/`, commit and push. Or set `MA685_MOCK = "1"` in the app's
  Secrets, which needs no commit, then reboot the app.
- **To a previous app version:** revert the offending commit on `main`, then push. Each push redeploys.

## Troubleshooting

- **Reboot after every push that changes Python code or the model bundle.** On a push, Streamlit Cloud reruns
  `frontend/app.py`, but modules already imported (the `ma685` package) can stay in memory. The app then runs
  a mix of old and new code. Seen on 2026-12-08: the new service returned 4 fields that the old in-memory
  schema rejected, and every check failed with "service returned an invalid CheckDiagnosisResponse: 4
  validation error(s)". Fix: share.streamlit.io → the app's ⋮ menu → **Reboot app** (about 1 minute).
  The embedded service is cached by bundle contents, so a new bundle alone is picked up without a reboot.
- **"Demo mode: example responses" banner although `deploy/model/` is committed:** the line under the banner
  ("Why: ...") says what the app saw: no bundle folder, or the bundle failed to load and why. A 500 error's
  "Technical details" list the response fields that failed validation (field names only, never values).

- **Dependency install fails:**
  - Open **Manage app** → logs.
  - Check that Python 3.11 was chosen. Every pin in `frontend/requirements.txt` is tested on 3.11; on another
    version, delete and redeploy with 3.11.
  - The apt step (`packages.txt`) occasionally fails on Community Cloud's side. Reboot and retry. If it keeps
    failing and the bundled model is not LightGBM, you can delete `packages.txt`. `libgomp1` is only for
    LightGBM.
- **`ModuleNotFoundError: ma685`:** `src/` must be in the repo. `frontend/api_client.py` adds it to
  `sys.path`, because the package is not pip-installed on the cloud.
- **"Demo mode" shows although a bundle is committed:** the bundle failed to load, and the log shows why
  ("model bundle ... failed to load"). Typical causes:
  - A package the model needs is missing from `frontend/requirements.txt`, e.g. `shap` for `rf`.
  - `libgomp1` is missing for LightGBM.
  - The bundle was built with a different `ma685` code version than the one on `main`.
- **Memory:**
  - Community Cloud gives an app roughly 690 MB to 2.7 GB of memory, up to 2 CPU cores and 50 GB of storage
    ([docs](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)). Treat these limits
    as subject to change.
  - Locally, the embedded app uses about 220 MB in demo mode.
  - Keep the bundle small, with one model. If you see "over its resource limits", reboot the app and bundle
    a smaller model.
- **Cold starts:**
  - Apps sleep after 12 hours without traffic. Anyone with access can wake one with "Yes, get this app back
    up!", which takes about a minute.
  - The first request after a start also loads the model and vocabularies (spinner "Loading the
    decision-support service...").
  - Visit the app shortly before a demo.
- **Changing the Python version** requires deleting and redeploying the app (same repo, branch, entrypoint
  and subdomain).

## Sources (checked 2026-12-07)

- Dependency file location and precedence: <https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies>
- Deploy flow, Advanced settings, Python 3.12 default: <https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy>
- Working directory = repo root; `.streamlit/config.toml` at the root: <https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization>
- Private repos and organization access: <https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account>
- Sharing, private apps, one-private-app limit: <https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app>
- Reboot, sleep after 12 h, redeploy on push: <https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app>
- Changing the Python version: <https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python>
- Secrets (root keys are also environment variables): <https://docs.streamlit.io/develop/concepts/connections/secrets-management>
