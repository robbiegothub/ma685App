"""Shared model interface. The API, the training loop and the tests only use this.

Every model is an sklearn Pipeline ('pre' -> 'clf') plus a post-hoc calibrator:
  fit      -> calibrator fit on patient-grouped out-of-fold scores, then pipeline refit on all data
  predict  -> calibrated probability of the positive class
  tune     -> randomized search, patient-grouped inner CV
  explain  -> per-row top-k contributions (JSON-ready dicts)
Imputation, scaling and encoding live inside 'pre', so they are refit inside every CV fold.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..features.build import categorical_columns, numeric_columns

EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def to_distributions(space: dict) -> dict:
    """YAML search space -> scipy distributions / lists for RandomizedSearchCV."""
    out = {}
    for name, spec in space.items():
        (kind, args), = spec.items()
        if kind == "choice":
            out[name] = list(args)
        elif kind == "uniform":
            out[name] = stats.uniform(*args)
        elif kind == "loguniform":
            out[name] = stats.loguniform(*args)
        elif kind == "randint":
            out[name] = stats.randint(*args)
        else:
            raise ValueError(f"unknown distribution {kind} for {name}")
    return out


def make_preprocessor(X: pd.DataFrame, scale: bool, impute_numeric: bool, one_hot: bool) -> ColumnTransformer:
    num, cat = numeric_columns(X), categorical_columns(X)
    num_steps = []
    if impute_numeric:
        num_steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)))
    if scale:
        num_steps.append(("scale", StandardScaler()))
    num_pipe = Pipeline(num_steps) if num_steps else "passthrough"
    cat_steps = [("impute", SimpleImputer(strategy="constant", fill_value="missing"))]
    if one_hot:
        cat_steps.append(("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                                  sparse_output=False)))
    ct = ColumnTransformer([("num", num_pipe, num), ("cat", Pipeline(cat_steps), cat)],
                           verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")


class RiskModel(ABC):
    name: str = "base"
    explain_method: str = "linear"   # linear | treeshap | ebm
    explain_scale: str = "logodds"   # logodds | probability

    def __init__(self, params: dict | None = None, random_state: int = 685, calibration: str = "sigmoid",
                 calibration_folds: int = 3, n_jobs: int = -1):
        self.params = dict(params or {})
        self.random_state = random_state
        self.calibration = calibration
        self.calibration_folds = calibration_folds
        self.n_jobs = n_jobs
        self.estimator_: Pipeline | None = None
        self.calibrator_ = None
        self.feature_names_in_: list[str] = []

    # ---------------------------------------------------------------- to implement
    @abstractmethod
    def build_estimator(self, X: pd.DataFrame) -> Pipeline:
        """Unfitted Pipeline with steps 'pre' and 'clf'."""

    @abstractmethod
    def _contributions(self, Xt: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Per-row contributions on the transformed design matrix, plus base value(s)."""

    @abstractmethod
    def global_explanation(self) -> pd.DataFrame:
        """Model-native global importance: columns feature, importance, method."""

    # ---------------------------------------------------------------- shared behaviour
    def _estimator(self, X):
        est = self.build_estimator(X)
        if self.params:
            est.set_params(**self.params)
        return est

    def fit(self, X: pd.DataFrame, y, groups) -> "RiskModel":
        y = np.asarray(y).astype(int)
        groups = np.asarray(groups)
        self.feature_names_in_ = list(X.columns)
        est = self._estimator(X)
        # Out-of-fold scores (patient-grouped) -> calibrator. The final model never scores its own training rows.
        oof = np.full(len(y), np.nan)
        cv = StratifiedGroupKFold(self.calibration_folds, shuffle=True, random_state=self.random_state)
        for tr, te in cv.split(X, y, groups):
            m = clone(est).fit(X.iloc[tr], y[tr])
            oof[te] = m.predict_proba(X.iloc[te])[:, 1]
        self.calibrator_ = self._fit_calibrator(oof, y)
        self.estimator_ = est.fit(X, y)
        Xt = self.estimator_.named_steps["pre"].transform(X)
        self.background_mean_ = Xt.mean(numeric_only=True)
        return self

    def _fit_calibrator(self, scores, y):
        if self.calibration == "isotonic":
            return IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(scores, y)
        return LogisticRegression(C=1e6).fit(logit(scores).reshape(-1, 1), y)

    def predict_uncalibrated(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict_proba(X[self.feature_names_in_])[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        s = self.predict_uncalibrated(X)
        if isinstance(self.calibrator_, IsotonicRegression):
            return self.calibrator_.predict(s)
        return self.calibrator_.predict_proba(logit(s).reshape(-1, 1))[:, 1]

    def tune(self, X: pd.DataFrame, y, groups, search_space: dict, n_iter: int = 10, inner_folds: int = 3,
             scoring: str = "roc_auc") -> dict:
        search = RandomizedSearchCV(
            self.build_estimator(X), to_distributions(search_space), n_iter=n_iter, scoring=scoring,
            cv=StratifiedGroupKFold(inner_folds, shuffle=True, random_state=self.random_state),
            random_state=self.random_state, n_jobs=self.n_jobs, refit=False, error_score="raise")
        search.fit(X, np.asarray(y).astype(int), groups=np.asarray(groups))
        self.params = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
        return {"best_params": self.params, "best_inner_score": float(search.best_score_),
                "search_space": search_space, "n_iter": n_iter, "inner_folds": inner_folds, "scoring": scoring}

    def contributions(self, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        """(contributions, base_values, transformed feature values), all row-aligned with X."""
        Xt = self.estimator_.named_steps["pre"].transform(X[self.feature_names_in_])
        contrib, base = self._contributions(Xt)
        contrib.index = X.index
        Xt.index = X.index
        return contrib, np.broadcast_to(np.asarray(base, dtype=float), (len(X),)), Xt

    def explain(self, X: pd.DataFrame, top_k: int = 5) -> list[dict]:
        contrib, base, Xt = self.contributions(X)
        out = []
        for i, idx in enumerate(X.index):
            row = contrib.loc[idx]
            top = row.reindex(row.abs().sort_values(ascending=False).index[:top_k])
            feats = []
            for f, c in top.items():
                v = Xt.loc[idx, f] if f in Xt.columns else None
                if isinstance(v, (np.floating, float)) and np.isnan(v):
                    v = None
                elif isinstance(v, np.generic):
                    v = v.item()
                feats.append({"feature": f, "value": v, "contribution": float(c),
                              "direction": "increases_risk" if c > 0 else "decreases_risk"})
            out.append({"index_id": idx, "base_value": float(base[i]), "method": self.explain_method,
                        "scale": self.explain_scale, "top_features": feats})
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "RiskModel":
        return joblib.load(path)
