# Deployment model bundle (dx_check)

Built by `scripts/build_deploy_bundle.py`. Read by the Streamlit app (frontend/api_client.py) through
`ModelService(run_dir=deploy/model)`. Research prototype, not for clinical use.

- Source run: `20261207-213426-full-r2` (created 2026-12-08T02:36:03.146126+00:00)
- Git commit of the training run: `5661894`
- Git commit when bundled: `5661894d01444ad2d46063cc89aae1839327e920-dirty`
- Bundled: 2026-12-08T03:43:31+00:00
- Data source: **synthetic** (synthetic data only)
- Default model: `lgbm`; also bundled: logreg
- Extra packages the models need: lightgbm

**This bundle contains no patient data.** It holds trained model files fitted on synthetic data and
aggregate metadata only (thresholds, metric point estimates, the manifest). Row-level outputs
(predictions, features, class probabilities, SHAP values, review queues) are refused by the build script.

| file | bytes | sha256 |
|---|---:|---|
| `decision_support.json` | 9073 | `0424822bdb6e8178` |
| `dx_targets.json` | 1177 | `d1bb594ed6f1b364` |
| `manifest.json` | 11970 | `b22a9dba6eabb379` |
| `metrics.json` | 52746 | `7324829eeb6486cd` |
| `models/dx_check__lgbm.joblib` | 2989742 | `92c703fcf6770e94` |
| `models/dx_check__logreg.joblib` | 164054 | `da1c54e858f4abbc` |
| `thresholds.json` | 698 | `95b6819b1cfa11aa` |

Total: 3.08 MB (limit 25 MB).
