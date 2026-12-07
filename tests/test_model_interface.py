"""Every model must honour the same interface (v2: binary AND multi-class), so the API does not care which
one is behind it."""
import json

import numpy as np
import pandas as pd
import pytest

from ma685.models.base import fit_temperature, softmax
from ma685.models.registry import MODELS, make_model

SPACES = {"logreg": {"clf__C": {"choice": [0.1, 1.0]}},
          "rf": {"clf__min_samples_leaf": {"choice": [5, 20]}, "clf__n_estimators": {"choice": [50]}},
          "lgbm": {"clf__num_leaves": {"choice": [7, 15]}, "clf__n_estimators": {"choice": [50]}},
          "ebm": {"clf__interactions": {"choice": [0, 2]}, "clf__outer_bags": {"choice": [2]}}}


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({
        "age": rng.normal(65, 15, n),
        "lab_lactate_last": np.where(rng.random(n) < 0.4, np.nan, rng.gamma(2, 1, n)),
        "n_prior_ed_365d": rng.poisson(1, n).astype(float),
        "chief_complaint": rng.choice(["fever", "dyspnea", "chest_pain", None], n).astype(object),
    })
    lin = 0.04 * (X["age"] - 65) + 0.5 * X["lab_lactate_last"].fillna(1) + 0.3 * X["n_prior_ed_365d"]
    y = (rng.random(n) < 1 / (1 + np.exp(-(lin - 2)))).astype(int)
    groups = rng.integers(0, 250, n)  # repeat visits per patient
    return X, y, groups


CLASSES = ["pneumonia", "heart_failure", "pulmonary_embolism", "other"]


@pytest.fixture(scope="module")
def toy_mc():
    """Small multi-class world: the class depends on labs / vitals / complaint, with a rare class."""
    rng = np.random.default_rng(1)
    n = 900
    X = pd.DataFrame({
        "age": rng.normal(65, 15, n),
        "lab_wbc_max": np.where(rng.random(n) < 0.2, np.nan, rng.gamma(4, 2.2, n)),
        "lab_bnp_last": np.where(rng.random(n) < 0.3, np.nan, rng.lognormal(5, 1.2, n)),
        "vital_temp_max": rng.normal(37.2, 0.8, n),
        "hx_heart_failure": (rng.random(n) < 0.2).astype(int),
        "chief_complaint": rng.choice(["fever", "dyspnea", "chest_pain", None], n).astype(object),
    })
    score = np.column_stack([
        0.25 * X["lab_wbc_max"].fillna(8) + 1.2 * (X["vital_temp_max"] - 37.2) + 0.8 * (X["chief_complaint"] == "fever"),
        np.log(X["lab_bnp_last"].fillna(150)) - 5 + 1.5 * X["hx_heart_failure"],
        0.9 * (X["chief_complaint"] == "chest_pain") - 1.2,                       # rarer class
        np.full(n, 1.8),
    ])
    p = softmax(score.astype(float))
    y = np.array([CLASSES[rng.choice(4, p=row)] for row in p], dtype=object)
    groups = rng.integers(0, 400, n)
    return X, y, groups


@pytest.mark.parametrize("name", list(MODELS))
def test_model_interface(name, toy, tmp_path):
    X, y, groups = toy
    m = make_model(name, n_jobs=1)
    space = SPACES[name]
    info = m.tune(X, y, groups, space, n_iter=2, inner_folds=2)
    assert set(info["best_params"]) == set(space)

    m.fit(X, y, groups)
    assert m.classes_ == [0, 1] and not m.is_multiclass
    p = m.predict(X.iloc[:50])
    assert p.shape == (50,) and np.all((p >= 0) & (p <= 1))
    assert np.corrcoef(m.predict(X), y)[0, 1] > 0.1  # learned something
    P = m.predict_proba(X.iloc[:50])
    assert P.shape == (50, 2)
    np.testing.assert_allclose(P[:, 1], p)
    np.testing.assert_allclose(P.sum(axis=1), 1)

    ex = m.explain(X.iloc[:3], top_k=3)
    assert len(ex) == 3 and len(ex[0]["top_features"]) == 3
    assert ex[0]["scale"] in ("logodds", "probability") and ex[0]["method"] in ("linear", "treeshap", "ebm")
    assert ex[0]["target_class"] == 1
    assert ex[0]["top_features"][0]["direction"] in ("increases_risk", "decreases_risk")
    json.dumps(ex, default=str)  # JSON-serializable for the API

    contrib, base, _ = m.contributions(X.iloc[:20])
    # additivity: contributions + base reproduce the model's raw (uncalibrated) output on its own scale
    raw = m.predict_uncalibrated(X.iloc[:20])
    target = np.log(raw / (1 - raw)) if m.explain_scale == "logodds" else raw
    np.testing.assert_allclose(contrib.sum(axis=1) + base, target, atol=1e-3)
    np.testing.assert_allclose(m.raw_output(X.iloc[:20]), target, atol=1e-6)

    g = m.global_explanation()
    assert {"feature", "importance", "method"} <= set(g.columns) and len(g)

    path = tmp_path / f"{name}.joblib"
    m.save(path)
    np.testing.assert_allclose(type(m).load(path).predict(X.iloc[:10]), m.predict(X.iloc[:10]))


@pytest.mark.parametrize("name", list(MODELS))
def test_model_interface_multiclass(name, toy_mc, tmp_path):
    X, y, groups = toy_mc
    m = make_model(name, n_jobs=1)
    info = m.tune(X, y, groups, SPACES[name], n_iter=2, inner_folds=2, classes=CLASSES)
    assert info["scoring"] == "neg_log_loss" and np.isfinite(info["best_inner_score"])

    m.fit(X, y, groups, classes=CLASSES)
    assert m.classes_ == CLASSES and m.is_multiclass and m.temperature_ > 0
    P = m.predict_proba(X)
    assert P.shape == (len(X), 4)
    np.testing.assert_allclose(P.sum(axis=1), 1, atol=1e-9)
    assert np.all((P >= 0) & (P <= 1))
    # temperature scaling keeps the ranking of the (prior-corrected) uncalibrated logits
    L = m._calibration_logits(m.predict_proba_uncalibrated(X))
    np.testing.assert_array_equal(np.argsort(-P, axis=1), np.argsort(-L, axis=1))
    # learned something: macro one-vs-rest AUROC, and calibrated log loss beats the class-frequency baseline
    from sklearn.metrics import roc_auc_score
    Y = np.array([[c == k for k in CLASSES] for c in y], dtype=int)
    assert np.mean([roc_auc_score(Y[:, j], P[:, j]) for j in range(4)]) > 0.7
    nll = -np.mean(np.log((P * Y).sum(axis=1)))
    nll_prior = -np.mean(np.log((Y.mean(axis=0) * Y).sum(axis=1)))
    assert nll < nll_prior, (nll, nll_prior)
    with pytest.raises(ValueError):
        m.predict(X.iloc[:2])

    # additivity for a target class on the model's raw scale (logit, or probability for rf)
    for tc in ("heart_failure", "pneumonia"):
        contrib, base, Xt = m.contributions(X.iloc[:25], target_class=tc)
        assert contrib.shape[0] == 25 and base.shape == (25,)
        raw = m.raw_output(X.iloc[:25], target_class=tc)
        np.testing.assert_allclose(contrib.sum(axis=1).to_numpy() + base, raw, atol=1e-3)
        if m.explain_scale == "probability":
            np.testing.assert_allclose(raw, m.predict_proba_uncalibrated(X.iloc[:25])[:, CLASSES.index(tc)],
                                       atol=1e-6)
    # logit scale: softmax of the per-class raw outputs gives the uncalibrated probabilities
    if m.explain_scale == "logodds":
        R = np.column_stack([m.raw_output(X.iloc[:25], c) for c in CLASSES])
        np.testing.assert_allclose(softmax(R), m.predict_proba_uncalibrated(X.iloc[:25]), atol=1e-5)

    ex = m.explain(X.iloc[:3], top_k=3, target_class="heart_failure")
    assert ex[0]["target_class"] == "heart_failure" and len(ex[0]["top_features"]) == 3
    assert ex[0]["top_features"][0]["direction"] in ("supports", "contradicts")
    json.dumps(ex, default=str)
    ex_default = m.explain(X.iloc[:3], top_k=2)  # per-row predicted class
    assert all(e["target_class"] in CLASSES for e in ex_default)

    g = m.global_explanation()
    assert {"feature", "importance", "method"} <= set(g.columns) and len(g)

    path = tmp_path / f"{name}_mc.joblib"
    m.save(path)
    np.testing.assert_allclose(type(m).load(path).predict_proba(X.iloc[:10]), P[:10])


def test_fit_with_class_missing_from_a_fold():
    """A class seen only a handful of times must not break calibration folds (columns re-mapped)."""
    rng = np.random.default_rng(3)
    n = 300
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = np.where(X["a"] > 0, "x", "y").astype(object)
    y[:3] = "rare"
    groups = np.arange(n)
    m = make_model("lgbm", n_jobs=1, params={"clf__n_estimators": 30}).fit(X, y, groups, classes=["x", "y", "rare"])
    P = m.predict_proba(X)
    assert P.shape == (n, 3) and np.allclose(P.sum(axis=1), 1)


def test_temperature_scaling_recovers_known_temperature():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, size=(4000, 5))
    y = np.array([rng.choice(5, p=row) for row in softmax(z)])
    # the model reports logits that are 2.5x too confident -> T close to 2.5
    assert abs(fit_temperature(2.5 * z, y) - 2.5) < 0.25
