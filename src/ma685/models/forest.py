"""Model 2: random forest."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from .base import RiskModel, make_preprocessor


class RandomForestModel(RiskModel):
    name = "rf"
    explain_method = "treeshap"
    explain_scale = "probability"   # sklearn RF outputs probabilities; TreeSHAP is additive on that scale

    def build_estimator(self, X):
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=10, max_features="sqrt",
                                     class_weight="balanced_subsample", n_jobs=self.n_jobs,
                                     random_state=self.random_state)
        return Pipeline([("pre", make_preprocessor(X, scale=False, impute_numeric=True, one_hot=True)), ("clf", clf)])

    def _contributions(self, Xt, pos):
        """TreeSHAP on the probability of the class at position ``pos`` (binary: positive class)."""
        explainer = shap.TreeExplainer(self.estimator_.named_steps["clf"])
        sv = explainer.shap_values(Xt.to_numpy(dtype=float), check_additivity=False)
        sv = sv[..., pos] if np.ndim(sv) == 3 else sv[pos]
        base = np.atleast_1d(explainer.expected_value)[pos]
        return pd.DataFrame(sv, columns=Xt.columns), np.array(base)

    def global_explanation(self):
        clf = self.estimator_.named_steps["clf"]
        names = self.estimator_.named_steps["pre"].get_feature_names_out()
        return pd.DataFrame({"feature": names, "importance": clf.feature_importances_, "method": "impurity"})
