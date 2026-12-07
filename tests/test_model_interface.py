"""Every model must honour the same interface, so the API does not care which one is behind it."""
import json

import numpy as np
import pandas as pd
import pytest

from ma685.models.registry import MODELS, make_model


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


@pytest.mark.parametrize("name", list(MODELS))
def test_model_interface(name, toy, tmp_path):
    X, y, groups = toy
    m = make_model(name, n_jobs=1)
    space = {"logreg": {"clf__C": {"choice": [0.1, 1.0]}},
             "rf": {"clf__min_samples_leaf": {"choice": [5, 20]}, "clf__n_estimators": {"choice": [50]}},
             "lgbm": {"clf__num_leaves": {"choice": [7, 15]}, "clf__n_estimators": {"choice": [50]}},
             "ebm": {"clf__interactions": {"choice": [0, 2]}, "clf__outer_bags": {"choice": [2]}}}[name]
    info = m.tune(X, y, groups, space, n_iter=2, inner_folds=2)
    assert set(info["best_params"]) == set(space)

    m.fit(X, y, groups)
    p = m.predict(X.iloc[:50])
    assert p.shape == (50,) and np.all((p >= 0) & (p <= 1))
    assert np.corrcoef(m.predict(X), y)[0, 1] > 0.1  # learned something

    ex = m.explain(X.iloc[:3], top_k=3)
    assert len(ex) == 3 and len(ex[0]["top_features"]) == 3
    assert ex[0]["scale"] in ("logodds", "probability") and ex[0]["method"] in ("linear", "treeshap", "ebm")
    json.dumps(ex, default=str)  # JSON-serializable for the API

    contrib, base, _ = m.contributions(X.iloc[:20])
    # additivity: contributions + base reproduce the model's raw (uncalibrated) output on its own scale
    raw = m.predict_uncalibrated(X.iloc[:20])
    target = np.log(raw / (1 - raw)) if m.explain_scale == "logodds" else raw
    np.testing.assert_allclose(contrib.sum(axis=1) + base, target, atol=1e-3)

    g = m.global_explanation()
    assert {"feature", "importance", "method"} <= set(g.columns) and len(g)

    path = tmp_path / f"{name}.joblib"
    m.save(path)
    np.testing.assert_allclose(type(m).load(path).predict(X.iloc[:10]), m.predict(X.iloc[:10]))
