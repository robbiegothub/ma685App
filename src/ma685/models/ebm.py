"""Model 4: Explainable Boosting Machine, a GAM with optional pairwise interactions (InterpretML).

Why this as the 4th model: its inductive bias differs from the others (additive shape
functions, not trees or a linear model), it is as interpretable as LR while capturing nonlinearity
(e.g. U-shaped vitals), and it gives exact per-feature contributions. Binary: imbalance is handled by the
threshold policy and calibration (no class weights, v1). Multi-class: balanced sample weights, then
temperature scaling.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from .base import RiskModel, make_preprocessor

# NaN is handled natively (we do not use EBM's own plots); multi-class pairs are kept in the model.
warnings.filterwarnings("ignore", message="Missing values detected")
warnings.filterwarnings("ignore", message="For multiclass we cannot currently visualize pairs")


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

    def _fit_params(self, y_enc):
        if self.n_classes > 2:
            return {"clf__sample_weight": compute_sample_weight("balanced", y_enc)}
        return {}

    def _raw_scores(self, Xt):
        return self.estimator_.named_steps["clf"].decision_function(Xt)

    def _contributions(self, Xt, pos):
        clf = self.estimator_.named_steps["clf"]
        scores = clf.eval_terms(Xt)
        intercept = np.atleast_1d(clf.intercept_)
        if np.ndim(scores) == 3:  # multi-class: n x terms x K
            return pd.DataFrame(scores[:, :, pos], columns=list(clf.term_names_)), np.array(intercept[pos])
        # interaction terms ("a & b") have no single feature value
        return pd.DataFrame(scores, columns=list(clf.term_names_)), np.array(intercept[0])

    def global_explanation(self):
        clf = self.estimator_.named_steps["clf"]
        return pd.DataFrame({"feature": list(clf.term_names_), "importance": clf.term_importances(),
                             "method": "ebm_term"})
