"""Small end-to-end runs: synthetic data -> train (quick) -> run folder -> API serving trained models.

Binary tasks (v1 outputs + API), and dx_check (v2 outputs, clean-vs-messy grid, decision support).
"""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ma685 import REPO_ROOT
from ma685 import decision as D
from ma685.api.app import create_app
from ma685.api.model_service import ModelService
from ma685.models.base import RiskModel
from ma685.train import PRED_COLUMNS, run

pytestmark = pytest.mark.slow
BINARY = ["ed_admit_triage", "readmit30_discharge"]


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return run(source="synthetic", tasks=BINARY, models=["logreg", "lgbm"], quick=True, tag="test",
               runs_dir=tmp_path_factory.mktemp("runs"), load_kwargs={"n_patients": 1500, "seed": 7})


def test_run_folder_matches_contract(run_dir):
    for f in ["manifest.json", "predictions.parquet", "metrics.parquet", "thresholds.json", "params.json",
              "global_importance.parquet", "shap.parquet", "pdp.parquet", "quality_report.json"]:
        assert (run_dir / f).exists(), f
    p = pd.read_parquet(run_dir / "predictions.parquet")
    assert list(p.columns) == PRED_COLUMNS
    assert set(p["split"]) >= {"oof", "test_random"}
    assert p["y_prob"].between(0, 1).all() and (p["data_variant"] == "clean").all()
    assert p["true_class"].isna().all() and p["support_prob"].isna().all()
    # no patient in both training (oof) and test predictions
    for task, g in p.groupby("task"):
        assert not set(g.loc[g["split"] == "oof", "patient_id"]) & set(g.loc[g["split"] != "oof", "patient_id"])
    m = pd.read_parquet(run_dir / "metrics.parquet")
    assert {"data_variant", "train_variant"} <= set(m.columns)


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


# ============================================================================ dx_check
def _check_dx_run(out, variants=("clean",)):
    for f in ["class_probs.parquet", "decision_support.json", "dx_targets.json"]:
        assert (out / f).exists(), f
    man = json.loads((out / "manifest.json").read_text())
    classes = man["dx_classes"]
    assert classes[-1] == "other" and len(classes) >= 3
    ds = json.loads((out / "decision_support.json").read_text())
    assert ds["derived_on"] in ("oof", "config_default") and ds["default_model"] == man["default_model"]
    assert 0 <= ds["uncertain"] <= ds["well_supported"] <= 1
    assert D.load_thresholds(out)["well_supported"] == ds["well_supported"]

    p = pd.read_parquet(out / "predictions.parquet")
    dx = p[p["task"] == "dx_check"]
    assert set(dx["data_variant"]) == set(variants)
    assert dx["y_true"].isna().all() and dx["y_prob"].isna().all()
    assert set(dx["true_class"]) <= set(classes) and set(dx["pred_class"]) <= set(classes)
    ins = dx["proposed_class"] != "out_of_scope"
    assert dx.loc[ins, "support_prob"].between(0, 1).all() and dx.loc[~ins, "support_prob"].isna().all()
    assert set(dx.loc[ins, "agreement_level"]) <= set(D.LEVELS) and dx.loc[~ins, "agreement_level"].isna().all()
    assert ((dx["proposed_class"] == dx["true_class"]).astype(int) == dx["initial_correct"]).all()
    assert dx["top3"].str.split(";").map(len).eq(3).all() and dx["completeness"].between(0, 1).all()
    for v, g in dx.groupby("data_variant"):     # same patient split in every variant
        assert not set(g.loc[g["split"] == "oof", "patient_id"]) & set(g.loc[g["split"] != "oof", "patient_id"])

    cp = pd.read_parquet(out / "class_probs.parquet")
    sums = cp.groupby(["model", "split", "data_variant", "encounter_id"])["prob"].sum()
    np.testing.assert_allclose(sums, 1, atol=1e-6)

    m = pd.read_parquet(out / "metrics.parquet")
    mdx = m[m["task"] == "dx_check"]
    want = {"macro_auroc", "macro_auprc", "brier_multiclass", "log_loss", "ece", "top1_acc", "top3_acc",
            "agreement_auroc", "alert_rate_when_correct", "flag_rate_when_incorrect", "precision_well_supported",
            "n", "n_classes"}
    assert want <= set(mdx["metric"])
    tr = mdx[(mdx["split"] == "test_random") & (mdx["train_variant"] == "clean") & (mdx["data_variant"] == "clean")]
    vals = tr.set_index(["model", "metric"])["value"]
    assert (vals.xs("macro_auroc", level="metric") > 0.6).all()
    assert (vals.xs("top3_acc", level="metric") >= vals.xs("top1_acc", level="metric")).all()

    # the saved model serves predict_proba / evidence for decision support
    feats = pd.read_parquet(out / "features" / "dx_check.parquet")
    model = RiskModel.load(out / "models" / f"dx_check__{man['default_model']}.joblib")
    assert model.classes_ == classes
    row = feats.iloc[[0]]
    from ma685.features.build import align_columns
    X = align_columns(row, model.feature_names_in_)
    proba = model.predict_proba(X)[0]
    target = classes[int(np.argmax(proba))]
    ev = D.evidence(model, X, target_class=target, top_k=4)
    assert ev and all(e["direction"] in ("supports", "contradicts") for e in ev)
    alts = D.alternatives(proba, classes, exclude=target, k=3, displays=D.load_displays())
    assert len(alts) == 3 and target not in {a["group"] for a in alts}
    return man, p, m


def _leak_ceiling(m):
    """Generator data: a leaky pipeline (final diagnosis reaching X) gets top-1 ~0.94; a guarded one stays
    well below, and the support probability cannot separate correct from incorrect initial dx perfectly."""
    dx = m[(m["task"] == "dx_check") & (m["split"].isin(["oof", "test_random"]))
           & (m["train_variant"] == m["data_variant"])]
    v = dx.set_index(["model", "split", "data_variant", "metric"])["value"]
    assert (v.xs("top1_acc", level="metric") < 0.85).all(), v.xs("top1_acc", level="metric")
    assert (v.xs("agreement_auroc", level="metric") < 0.95).all()


def test_dx_check_end_to_end_on_generator_data(tmp_path):
    """dx_check on the synthetic generator's own diagnosis data."""
    from ma685.io.synthetic import generate
    from ma685.quality import clean

    tables = dict(generate(n_patients=1500, seed=11))
    if not (tables["diagnoses"]["dx_role"] == "initial").any():
        pytest.skip("synthetic generator does not produce dx_role='initial' rows yet (dx_check has no index events)")
    tables, _ = clean(tables, strict=True)
    out = run(tables=tables, tasks=["dx_check"], models=["logreg", "lgbm"], quick=True, tag="dxgen",
              runs_dir=tmp_path)
    man, p, m = _check_dx_run(out)
    _leak_ceiling(m)
    assert man["split_key_source"] == "patient_id"
    assert 0 < man["initial_correct_in_scope"]["dx_check"] < 1 and 0 <= man["out_of_scope_share"]["dx_check"] < 1


MESSY = REPO_ROOT / "data" / "synthetic" / "output_messy"


@pytest.fixture(scope="module")
def messy_run(tmp_path_factory):
    """dx_check on the committed clean synthetic data (seed 685, 5000 patients) and the REAL messy loader
    (load_raw('synthetic_messy') on data/synthetic/output_messy, same seed), quick mode, one model."""
    if not (MESSY / "truth" / "values.parquet").exists():
        pytest.skip("no messy synthetic extract (python data/synthetic/generate.py --messy)")
    return run(source="synthetic", tasks=["dx_check"], models=["logreg"], quick=True, tag="messy",
               runs_dir=tmp_path_factory.mktemp("runs"), variants=["clean", "messy"], messy_source=MESSY)


def test_cross_variant_split_is_identical_by_split_key(messy_run):
    man = json.loads((messy_run / "manifest.json").read_text())
    assert man["split_key_source"] == "synthetic_truth_key"
    chk = man["cross_variant_split_check"]["dx_check@messy"]
    assert chk["messy_test_keys_in_clean_train"] == 0
    p = pd.read_parquet(messy_run / "predictions.parquet")
    p = p[p["task"] == "dx_check"]
    own = p[p["train_variant"] == p["data_variant"]]
    keys = {v: (set(g.loc[g["split"] == "oof", "split_key"]), set(g.loc[g["split"] != "oof", "split_key"]))
            for v, g in own.groupby("data_variant")}
    (c_tr, c_te), (m_tr, m_te) = keys["clean"], keys["messy"]
    assert not (m_te & c_tr) and not (c_te & m_tr)          # nobody is test in one variant and train in the other
    both = (c_tr | c_te) & (m_tr | m_te)
    assert len(both) > 1000 and (c_te & both) == (m_te & both)  # same test patients, by split_key
    assert (p["split_key"] != p["patient_id"]).any()            # messy raw ids were mapped
    # the clean -> messy cell is written too
    cm = p[(p["train_variant"] == "clean") & (p["data_variant"] == "messy")]
    assert len(cm) and set(cm["split"]) <= {"test_random", "test_temporal"}
    cp = pd.read_parquet(messy_run / "class_probs.parquet")
    assert {"split_key", "train_variant"} <= set(cp.columns)
    grid = pd.read_parquet(messy_run / "clean_vs_messy.parquet")
    assert set(zip(grid["train_variant"], grid["test_variant"])) == {("clean", "clean"), ("messy", "messy"),
                                                                     ("clean", "messy")}
    assert set(grid["split"]) <= {"test_random", "test_temporal"}
    assert (messy_run / "normalization_report.json").exists()
    _leak_ceiling(pd.read_parquet(messy_run / "metrics.parquet"))
