"""Model 4: Explainable Boosting Machine, a GAM with optional pairwise interactions (InterpretML).

Why this as the 4th model: its inductive bias differs from the others (additive shape
functions, not trees or a linear model), it is as interpretable as LR while capturing nonlinearity
(e.g. U-shaped vitals), and it gives exact per-feature contributions. Imbalance is handled by the
threshold policy and calibration (no class weights).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.pipeline import Pipeline

from .base import RiskModel, make_preprocessor


class EBMModel(RiskModel):
    name = "ebm"
    explain_method = "ebm"
    explain_scale = "logodds"

    def build_estimator(self, X):
        clf = ExplainableBoostingClassifier(interactions=5, max_bins=256, learning_rate=0.03,
                                            outer_bags=8, random_state=self.random_state,
                                            n_jobs=self.n_jobs if self.n_jobs > 0 else -2)
        # numeric NaN handled natively; categoricals kept as strings (EBM bins them itself)
        return Pipeline([("pre", make_preprocessor(X, scale=False, impute_numeric=False, one_hot=False)), ("clf", clf)])

    def _contributions(self, Xt):
        clf = self.estimator_.named_steps["clf"]
        scores = clf.eval_terms(Xt)
        return pd.DataFrame(scores, columns=list(clf.term_names_)), np.array(clf.intercept_[0])

    def contributions(self, X):
        contrib, base, Xt = super().contributions(X)
        return contrib, base, Xt  # interaction terms ("a & b") have no single feature value

    def global_explanation(self):
        clf = self.estimator_.named_steps["clf"]
        return pd.DataFrame({"feature": list(clf.term_names_), "importance": clf.term_importances(),
                             "method": "ebm_term"})
