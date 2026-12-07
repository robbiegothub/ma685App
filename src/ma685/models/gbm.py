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

    def build_estimator(self, X):
        clf = LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, is_unbalance=True,
                             random_state=self.random_state, n_jobs=self.n_jobs, verbose=-1)
        return Pipeline([("pre", make_preprocessor(X, scale=False, impute_numeric=False, one_hot=True)), ("clf", clf)])

    def _contributions(self, Xt):
        clf = self.estimator_.named_steps["clf"]
        c = clf.booster_.predict(Xt.to_numpy(dtype=float), pred_contrib=True)  # exact TreeSHAP, log-odds
        return pd.DataFrame(c[:, :-1], columns=Xt.columns), c[:, -1]

    def global_explanation(self):
        clf = self.estimator_.named_steps["clf"]
        gain = clf.booster_.feature_importance(importance_type="gain")
        names = self.estimator_.named_steps["pre"].get_feature_names_out()
        return pd.DataFrame({"feature": names, "importance": gain / max(gain.sum(), 1e-12), "method": "gain"})
