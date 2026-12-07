"""Shared model interface v2 (docs/model_interface.md). The API, the training loop and the tests only use this.

Every model is an sklearn Pipeline ('pre' -> 'clf') plus a post-hoc calibrator, for binary AND multi-class:
  fit            -> calibrator fit on patient-grouped out-of-fold scores, then pipeline refit on all data
                    (binary: Platt on the OOF logit; multi-class: temperature scaling on the OOF logits)
  predict_proba  -> (n, K) calibrated probabilities, column order = classes_
  predict        -> binary only: calibrated P(positive), shape (n,)  [unchanged from v1]
  tune           -> randomized search, patient-grouped inner CV (multi-class scoring: neg log loss)
  contributions  -> additive per-feature contributions for one class on the model's raw scale
  explain        -> per-row top-k contributions (JSON-ready dicts)
Imputation, scaling and encoding live inside 'pre', so they are refit inside every CV fold.

Internally the classifier is always fit on integer-coded labels 0..K-1 (index into ``classes_``). A fold
model that did not see a rare class gets probability ~0 for it (columns are re-mapped, rows renormalized).
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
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


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature T minimizing the NLL of softmax(logits / T). One parameter: keeps the class ranking."""
    logits, y = np.asarray(logits, dtype=float), np.asarray(y).astype(int)
    rows = np.arange(len(y))

    def nll(log_t):
        z = logits / np.exp(log_t)
        z = z - z.max(axis=1, keepdims=True)
        return float(-(z[rows, y] - np.log(np.exp(z).sum(axis=1))).mean())

    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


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


def full_proba(est, X, n_classes: int) -> np.ndarray:
    """(n, K) probabilities of a fitted estimator trained on integer labels, even if it saw fewer classes."""
    p = np.asarray(est.predict_proba(X), dtype=float)
    cls = np.asarray(est.classes_).astype(int)
    if len(cls) == n_classes and np.array_equal(cls, np.arange(n_classes)):
        return p
    out = np.full((p.shape[0], n_classes), EPS)
    out[:, cls] = np.maximum(p, EPS)
    return out / out.sum(axis=1, keepdims=True)


def _with_clf_threads(est: Pipeline, n: int) -> Pipeline:
    """Copy of the pipeline with the classifier's thread count set to n (if it has one). Results do not
    depend on it; only speed does."""
    est = clone(est)
    clf = est.named_steps["clf"]
    if "n_jobs" in clf.get_params() and not isinstance(clf, LogisticRegression):  # deprecated no-op there
        est.set_params(clf__n_jobs=n)
    return est


class NegLogLoss:
    """Picklable multi-class scorer (neg log loss over ALL K classes, robust to classes missing in a fold)."""

    def __init__(self, n_classes: int):
        self.n_classes = n_classes

    def __call__(self, est, X, y) -> float:
        p = np.clip(full_proba(est, X, self.n_classes), EPS, 1)
        p = p / p.sum(axis=1, keepdims=True)
        return float(np.mean(np.log(p[np.arange(len(y)), np.asarray(y).astype(int)])))


class RiskModel(ABC):
    name: str = "base"
    explain_method: str = "linear"   # linear | treeshap | ebm
    explain_scale: str = "logodds"   # logodds | probability
    max_clf_threads: int = 64        # cap on the classifier's own threads in parallel CV folds
    class_weighted: bool = True      # multi-class fit uses balanced class weights (prior shift undone at calibration)

    def __init__(self, params: dict | None = None, random_state: int = 685, calibration: str = "sigmoid",
                 calibration_folds: int = 3, n_jobs: int = -1):
        self.params = dict(params or {})
        self.random_state = random_state
        self.calibration = calibration
        self.calibration_folds = calibration_folds
        self.n_jobs = n_jobs
        self.estimator_: Pipeline | None = None
        self.calibrator_ = None
        self.temperature_: float | None = None
        self.log_prior_shift_ = 0.0
        self.feature_names_in_: list[str] = []
        self.classes_: list = [0, 1]

    # ---------------------------------------------------------------- to implement
    @abstractmethod
    def build_estimator(self, X: pd.DataFrame) -> Pipeline:
        """Unfitted Pipeline with steps 'pre' and 'clf'. ``self.n_classes`` is set before this is called."""

    @abstractmethod
    def _contributions(self, Xt: pd.DataFrame, pos: int) -> tuple[pd.DataFrame, np.ndarray]:
        """Contributions on the transformed design matrix for the estimator's class POSITION ``pos`` (binary:
        pos = 1, the positive class), plus base value(s), additive on ``explain_scale``."""

    @abstractmethod
    def global_explanation(self) -> pd.DataFrame:
        """Model-native global importance: columns feature, importance, method (+ class if per class)."""

    def _raw_scores(self, Xt: pd.DataFrame) -> np.ndarray:
        """Multi-class raw output on ``explain_scale``, (n, K_est) in estimator class order."""
        if self.explain_scale == "probability":
            return self.estimator_.named_steps["clf"].predict_proba(Xt)
        raise NotImplementedError

    def _fit_params(self, y_enc: np.ndarray) -> dict:
        """Extra fit parameters (e.g. sample weights), arrays aligned with y. Default none."""
        return {}

    # ---------------------------------------------------------------- classes
    @property
    def n_classes(self) -> int:
        return len(self.classes_)

    @property
    def is_multiclass(self) -> bool:
        return self.n_classes > 2

    def _set_classes(self, y, classes=None) -> np.ndarray:
        """Fix ``classes_`` and return integer-coded labels."""
        y = np.asarray(y)
        if classes is None:
            vals = pd.unique(pd.Series(y))
            if pd.Series(y).dtype.kind in "biuf" and set(np.asarray(vals).tolist()) <= {0, 1}:
                classes = [0, 1]
            else:
                classes = sorted(vals.tolist(), key=str)
        classes = list(classes)
        lookup = {c: i for i, c in enumerate(classes)}
        try:
            enc = np.array([lookup[v] for v in y.tolist()], dtype=int)
        except KeyError as e:
            raise ValueError(f"label {e.args[0]!r} not in classes {classes}") from None
        self.classes_ = classes
        return enc

    def _encode(self, y) -> np.ndarray:
        lookup = {c: i for i, c in enumerate(self.classes_)}
        return np.array([lookup[v] for v in np.asarray(y).tolist()], dtype=int)

    def class_index(self, target_class) -> int:
        """Index of ``target_class`` in classes_ (binary: None -> positive class)."""
        if target_class is None:
            if self.is_multiclass:
                raise ValueError("multi-class model: target_class is required here")
            return 1
        if target_class in self.classes_:
            return self.classes_.index(target_class)
        for i, c in enumerate(self.classes_):  # tolerate 1 vs "1"
            if str(c) == str(target_class):
                return i
        raise KeyError(f"unknown class {target_class!r}; classes: {self.classes_}")

    def _est_pos(self, k: int) -> int:
        """Position of class index k among the classes the final estimator actually saw."""
        est_cls = [int(c) for c in self.estimator_.named_steps["clf"].classes_]
        if k not in est_cls:
            raise ValueError(f"class {self.classes_[k]!r} was absent from the training data")
        return est_cls.index(k)

    # ---------------------------------------------------------------- shared behaviour
    def _estimator(self, X):
        est = self.build_estimator(X)
        if self.params:
            est.set_params(**self.params)
        return est

    def fit(self, X: pd.DataFrame, y, groups, classes: list | None = None) -> "RiskModel":
        y_enc = self._set_classes(y, classes)
        groups = np.asarray(groups)
        self.feature_names_in_ = list(X.columns)
        est = self._estimator(X)
        fit_kw = self._fit_params(y_enc)
        # Out-of-fold scores (patient-grouped) -> calibrator. The final model never scores its own training rows.
        oof = np.full((len(y_enc), self.n_classes), np.nan)
        cv = StratifiedGroupKFold(self.calibration_folds, shuffle=True, random_state=self.random_state)
        splits = list(cv.split(X, y_enc, groups))
        n_par = 1 if self.n_jobs == 1 else len(splits)
        fold_est = _with_clf_threads(est, min(self.max_clf_threads, max(1, (os.cpu_count() or 1) // n_par))) if n_par > 1 else est

        def one(tr, te):
            m = clone(fold_est).fit(X.iloc[tr], y_enc[tr], **{k: v[tr] for k, v in fit_kw.items()})
            return te, full_proba(m, X.iloc[te], self.n_classes)

        for te, p in Parallel(n_jobs=n_par)(delayed(one)(tr, te) for tr, te in splits):
            oof[te] = p
        if self.is_multiclass:
            # Balanced class weights tilt every class's log-probability by -log(weight); undo that with the
            # training class frequencies (a fixed offset, no fitted parameter), then fit the temperature.
            freq = np.bincount(y_enc, minlength=self.n_classes) / len(y_enc)
            self.log_prior_shift_ = np.log(np.clip(freq, EPS, 1) * self.n_classes)
            self.calibrator_ = None
            self.temperature_ = fit_temperature(self._calibration_logits(oof), y_enc)
        else:
            self.calibrator_ = self._fit_calibrator(oof[:, 1], y_enc)
        self.estimator_ = est.fit(X, y_enc, **fit_kw)
        Xt = self.estimator_.named_steps["pre"].transform(X)
        self.background_mean_ = Xt.mean(numeric_only=True)
        return self

    def _fit_calibrator(self, scores, y):
        if self.calibration == "isotonic":
            return IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(scores, y)
        return LogisticRegression(C=1e6).fit(logit(scores).reshape(-1, 1), y)

    def _calibration_logits(self, proba_uncal: np.ndarray) -> np.ndarray:
        """Multi-class: log uncalibrated probabilities + prior shift (undoes balanced class weights).
        Calibrated = softmax(these / temperature_), so the ranking of these logits is kept."""
        shift = self.log_prior_shift_ if self.class_weighted else 0.0
        return np.log(np.clip(proba_uncal, EPS, 1)) + shift

    def predict_proba_uncalibrated(self, X: pd.DataFrame) -> np.ndarray:
        """(n, K) uncalibrated probabilities, column order = classes_."""
        return full_proba(self.estimator_, X[self.feature_names_in_], self.n_classes)

    def predict_uncalibrated(self, X: pd.DataFrame) -> np.ndarray:
        """Binary: (n,) uncalibrated P(positive) [v1]. Multi-class: (n, K)."""
        p = self.predict_proba_uncalibrated(X)
        return p if self.is_multiclass else p[:, 1]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """(n, K) CALIBRATED probabilities, rows sum to 1, column order = classes_."""
        if self.is_multiclass:
            return softmax(self._calibration_logits(self.predict_proba_uncalibrated(X)) / (self.temperature_ or 1.0))
        p = self.predict(X)
        return np.column_stack([1 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Binary only: calibrated P(positive), shape (n,)."""
        if self.is_multiclass:
            raise ValueError("multi-class model: use predict_proba(X) (columns = classes_)")
        s = self.predict_uncalibrated(X)
        if isinstance(self.calibrator_, IsotonicRegression):
            return self.calibrator_.predict(s)
        return self.calibrator_.predict_proba(logit(s).reshape(-1, 1))[:, 1]

    def tune(self, X: pd.DataFrame, y, groups, search_space: dict, n_iter: int = 10, inner_folds: int = 3,
             scoring: str | None = "roc_auc", classes: list | None = None) -> dict:
        y_enc = self._set_classes(y, classes)
        scorer, scoring_name = scoring, scoring
        if self.is_multiclass and scoring in (None, "roc_auc", "neg_log_loss"):
            scorer, scoring_name = NegLogLoss(self.n_classes), "neg_log_loss"
        # params already set on the model (fixed settings) apply to every candidate; the search overrides them
        est = self._estimator(X)
        if self.n_jobs != 1:   # candidates run in parallel: one thread each (no oversubscription)
            est = _with_clf_threads(est, 1)
        search = RandomizedSearchCV(
            est, to_distributions(search_space), n_iter=n_iter, scoring=scorer,
            cv=StratifiedGroupKFold(inner_folds, shuffle=True, random_state=self.random_state),
            random_state=self.random_state, n_jobs=self.n_jobs, refit=False, error_score="raise")
        search.fit(X, y_enc, groups=np.asarray(groups), **self._fit_params(y_enc))
        best = {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()}
        self.params = {**self.params, **best}
        return {"best_params": best, "best_inner_score": float(search.best_score_),
                "search_space": search_space, "n_iter": n_iter, "inner_folds": inner_folds, "scoring": scoring_name}

    # ---------------------------------------------------------------- explanations
    def raw_output(self, X: pd.DataFrame, target_class=None) -> np.ndarray:
        """(n,) raw model output for ``target_class`` on ``explain_scale`` (what contributions add up to).
        Binary: logit (or probability for rf) of the uncalibrated P(positive), as in v1."""
        if not self.is_multiclass:
            p = self.predict_uncalibrated(X)
            return p if self.explain_scale == "probability" else logit(p)
        Xt = self.estimator_.named_steps["pre"].transform(X[self.feature_names_in_])
        return np.asarray(self._raw_scores(Xt))[:, self._est_pos(self.class_index(target_class))]

    def contributions(self, X: pd.DataFrame, target_class=None) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        """(contributions, base_values, transformed feature values), all row-aligned with X.

        Additive on ``explain_scale`` for ``target_class``: binary -> positive class (v1); multi-class ->
        that class's logit (logreg/lgbm/ebm) or probability (rf). Multi-class with target_class=None uses
        each row's predicted (argmax) class.
        """
        Xt = self.estimator_.named_steps["pre"].transform(X[self.feature_names_in_])
        if not self.is_multiclass or target_class is not None:
            pos = 1 if not self.is_multiclass else self._est_pos(self.class_index(target_class))
            if not self.is_multiclass and target_class is not None and self.class_index(target_class) == 0:
                raise ValueError("binary models explain the positive class only")
            contrib, base = self._contributions(Xt, pos)
            base = np.broadcast_to(np.asarray(base, dtype=float), (len(X),)).copy()
        else:
            pred = self.predict_proba(X).argmax(axis=1)
            base = np.zeros(len(X))
            values, columns = None, None
            for k in np.unique(pred):
                rows = np.where(pred == k)[0]
                c, b = self._contributions(Xt.iloc[rows], self._est_pos(int(k)))
                if values is None:
                    columns, values = list(c.columns), np.zeros((len(X), c.shape[1]))
                values[rows] = c.to_numpy(dtype=float)
                base[rows] = np.broadcast_to(np.asarray(b, dtype=float), (len(rows),))
            contrib = pd.DataFrame(values, columns=columns)
        contrib = pd.DataFrame(np.asarray(contrib, dtype=float), columns=list(contrib.columns), index=X.index)
        Xt.index = X.index
        return contrib, base, Xt

    def explain(self, X: pd.DataFrame, top_k: int = 5, target_class=None) -> list[dict]:
        contrib, base, Xt = self.contributions(X, target_class)
        if self.is_multiclass:
            if target_class is None:
                tc = [self.classes_[i] for i in self.predict_proba(X).argmax(axis=1)]
            else:
                tc = [target_class] * len(X)
            up, down = "supports", "contradicts"
        else:
            tc, up, down = [self.classes_[1]] * len(X), "increases_risk", "decreases_risk"
        out = []
        for i, idx in enumerate(X.index):
            row = contrib.iloc[i]
            top = row.reindex(row.abs().sort_values(ascending=False).index[:top_k])
            feats = []
            for f, c in top.items():
                v = Xt.iloc[i][f] if f in Xt.columns else None
                if isinstance(v, (np.floating, float)) and np.isnan(v):
                    v = None
                elif isinstance(v, np.generic):
                    v = v.item()
                feats.append({"feature": f, "value": v, "contribution": float(c),
                              "direction": up if c > 0 else down})
            t = tc[i].item() if isinstance(tc[i], np.generic) else tc[i]
            out.append({"index_id": idx, "base_value": float(base[i]), "method": self.explain_method,
                        "scale": self.explain_scale, "target_class": t, "top_features": feats})
        return out

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "RiskModel":
        return joblib.load(path)

    def __setstate__(self, state):  # models pickled before v2 have no classes_/temperature_
        state.setdefault("classes_", [0, 1])
        state.setdefault("temperature_", None)
        state.setdefault("log_prior_shift_", 0.0)
        self.__dict__.update(state)
