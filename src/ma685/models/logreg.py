"""Model 1: elastic-net logistic regression (multinomial for multi-class), the interpretable baseline."""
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

    def _raw_scores(self, Xt):
        return self.estimator_.named_steps["clf"].decision_function(Xt)

    def _contributions(self, Xt, pos):
        """Linear terms (x - background mean) * coef for one class; base = that class's logit at the mean.
        Binary: the single coefficient row (positive class)."""
        clf = self.estimator_.named_steps["clf"]
        row = 0 if clf.coef_.shape[0] == 1 else pos
        coef = pd.Series(clf.coef_[row], index=Xt.columns)
        mean = self.background_mean_[Xt.columns]
        base = float(clf.intercept_[row] + (mean * coef).sum())
        return (Xt - mean) * coef, np.array(base)

    def global_explanation(self):
        clf = self.estimator_.named_steps["clf"]
        names = list(self.estimator_.named_steps["pre"].get_feature_names_out())
        if clf.coef_.shape[0] == 1:
            return pd.DataFrame({"feature": names, "importance": clf.coef_[0], "method": "coef"})
        parts = [pd.DataFrame({"feature": names, "importance": clf.coef_[i], "method": "coef",
                               "class": self.classes_[int(k)]})
                 for i, k in enumerate(clf.classes_)]
        return pd.concat(parts, ignore_index=True)
