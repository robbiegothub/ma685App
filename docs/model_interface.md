# Model interface v2 (shared contract, round 2)

All 4 models (`logreg`, `rf`, `lgbm`, `ebm`) implement `RiskModel` (`src/ma685/models/base.py`), now for
binary AND multi-class tasks. The API, training loop and tests use only this interface.

```python
class RiskModel:
    name: str                       # logreg | rf | lgbm | ebm
    explain_method: str             # linear | treeshap | ebm
    explain_scale: str              # logodds | probability (rf)
    classes_: list[str]             # binary tasks: [0, 1]; dx_check: target group ids + "other"

    def tune(X, y, groups, search_space, n_iter, inner_folds, scoring) -> dict   # patient-grouped CV
    def fit(X, y, groups) -> RiskModel                # calibrator fit on grouped OOF scores, then refit on all
    def predict_proba(X) -> np.ndarray                # (n, K) CALIBRATED, rows sum to 1, column order = classes_
    def predict(X) -> np.ndarray                      # binary only: (n,) P(positive)  [unchanged from v1]
    def contributions(X, target_class=None) -> (DataFrame n x features, base (n,), Xt)
        # additive on the model's raw scale for `target_class` (multi-class: that class's logit / softmax
        # margin for logreg/lgbm/ebm; probability for rf). Binary: positive class, as in v1.
    def explain(X, top_k=5, target_class=None) -> list[dict]   # same dict shape as v1 + "target_class"
    def global_explanation() -> DataFrame              # feature, importance, method (+ class for per-class methods)
    def save(path) / load(path)
```

- Multi-class calibration: **temperature scaling** fit on patient-grouped out-of-fold logits (1 parameter,
  keeps the ranking, so top-k alternatives don't change). Binary: Platt, as in v1.
- Class imbalance: `class_weight="balanced"` (logreg, rf), LightGBM `class_weight="balanced"`, EBM
  sample weights; then recalibrate.
- Contributions for a class must reproduce that class's raw model output on `explain_scale`
  (tested, as in v1).
- Decision support (`src/ma685/decision.py`, used by the API): turns `predict_proba` +
  `contributions(target_class=proposed)` + completeness + normalization notes into the
  `/check-diagnosis` response (see `src/ma685/api/dx_schemas.py`).
