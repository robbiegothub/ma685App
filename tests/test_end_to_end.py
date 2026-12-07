"""Small end-to-end run: synthetic data -> train (quick) -> run folder -> API serving trained models."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ma685 import REPO_ROOT
from ma685.api.app import create_app
from ma685.api.model_service import ModelService
from ma685.train import run

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return run(source="synthetic", models=["logreg", "lgbm"], quick=True, tag="test",
               runs_dir=tmp_path_factory.mktemp("runs"), load_kwargs={"n_patients": 1500, "seed": 7})


def test_run_folder_matches_contract(run_dir):
    for f in ["manifest.json", "predictions.parquet", "metrics.parquet", "thresholds.json", "params.json",
              "global_importance.parquet", "shap.parquet", "pdp.parquet", "quality_report.json"]:
        assert (run_dir / f).exists(), f
    p = pd.read_parquet(run_dir / "predictions.parquet")
    assert set(p["split"]) >= {"oof", "test_random"}
    assert p["y_prob"].between(0, 1).all()
    # no patient in both training (oof) and test predictions
    for task, g in p.groupby("task"):
        assert not set(g.loc[g["split"] == "oof", "patient_id"]) & set(g.loc[g["split"] != "oof", "patient_id"])


def test_no_leak_signature(run_dir):
    """Canary post-cutoff rows would push ED AUROC toward 1.0; a guarded pipeline stays well below."""
    m = pd.read_parquet(run_dir / "metrics.parquet")
    auc = m[(m["metric"] == "auroc") & (m["split"] == "test_random")]
    assert auc["value"].max() < 0.95
    assert auc["value"].min() > 0.6


def test_api_serves_trained_models(run_dir):
    c = TestClient(create_app(ModelService(run_dir)))
    assert c.get("/health").json()["mode"] == "model"
    assert len(c.get("/models").json()) == 4
    req = json.loads((REPO_ROOT / "src/ma685/api/mocks/request_predict_patient_ed.json").read_text())
    r = c.post("/predict", json=req)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["probability"] <= 1 and body["explanation"]["top_features"]
    assert sum(body["n_rows_ignored_after_cutoff"].values()) > 0  # the fixture has post-cutoff rows
