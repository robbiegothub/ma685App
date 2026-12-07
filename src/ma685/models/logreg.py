"""Model 1: elastic-net logistic regression, the interpretable baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .base import RiskModel, make_preprocessor


class LogRegModel(RiskModel):
    name = "logreg"
    explain_method = "linear"
    explain_scale = "logodds"

    def build_estimator(self, X):
        clf = LogisticRegression(solver="saga", l1_ratio=0.5, C=0.1, class_weight="balanced",
                                 max_iter=3000, tol=1e-3, random_state=self.random_state)
        return Pipeline([("pre", make_preprocessor(X, scale=True, impute_numeric=True, one_hot=True)), ("clf", clf)])

    def _contributions(self, Xt):
        clf = self.estimator_.named_steps["clf"]
        coef = pd.Series(clf.coef_[0], index=Xt.columns)
        centered = Xt - self.background_mean_[Xt.columns]
        base = float(clf.intercept_[0] + (self.background_mean_[Xt.columns] * coef).sum())
        return centered * coef, np.array(base)

    def global_explanation(self):
        clf = self.estimator_.named_steps["clf"]
        names = self.estimator_.named_steps["pre"].get_feature_names_out()
        return pd.DataFrame({"feature": names, "importance": clf.coef_[0], "method": "coef"})
