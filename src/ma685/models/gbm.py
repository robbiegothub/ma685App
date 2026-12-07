"""Model 3: gradient boosting (LightGBM). Missing values are handled natively (no imputation)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

from .base import RiskModel, make_preprocessor


class LightGBMModel(RiskModel):
    name = "lgbm"
    explain_method = "treeshap"
    explain_scale = "logodds"
    # Measured on dx_check (~4k rows x 323 features): 1 thread is faster than all cores; parallelism comes
    # from the CV folds / search candidates instead.
    max_clf_threads = 1

    def build_estimator(self, X):
        multi = self.n_classes > 2
        clf = LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                             # binary: is_unbalance (v1, unchanged); multi-class: balanced class weights
                             is_unbalance=not multi, class_weight="balanced" if multi else None,
                             random_state=self.random_state, n_jobs=self.max_clf_threads, verbose=-1)
        return Pipeline([("pre", make_preprocessor(X, scale=False, impute_numeric=False, one_hot=True)), ("clf", clf)])

    def _raw_scores(self, Xt):
        booster = self.estimator_.named_steps["clf"].booster_
        return booster.predict(Xt.to_numpy(dtype=float), raw_score=True)

    def _contributions(self, Xt, pos):
        clf = self.estimator_.named_steps["clf"]
        c = clf.booster_.predict(Xt.to_numpy(dtype=float), pred_contrib=True)  # exact TreeSHAP, raw scale
        p = Xt.shape[1]
        if c.shape[1] != p + 1:  # multi-class: one (p + 1) block per class
            c = c[:, pos * (p + 1):(pos + 1) * (p + 1)]
        return pd.DataFrame(c[:, :-1], columns=Xt.columns), c[:, -1]

    def global_explanation(self):
        clf = self.estimator_.named_steps["clf"]
        gain = clf.booster_.feature_importance(importance_type="gain")
        names = self.estimator_.named_steps["pre"].get_feature_names_out()
        return pd.DataFrame({"feature": names, "importance": gain / max(gain.sum(), 1e-12), "method": "gain"})
