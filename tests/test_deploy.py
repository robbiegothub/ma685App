"""Deployment tests: embedded API mode, the Streamlit app in embedded mode, and the model bundle.

- The embedded client (FastAPI app in-process via TestClient) returns contract-valid responses.
- frontend/app.py under AppTest in embedded mode: load the messy example, submit, see an agreement badge.
- scripts/build_deploy_bundle.py refuses row-level files, and its output loads in ModelService. The bundle is
  built from a tiny fake run whose dx_check model is trained here on a toy dataset (make_model('logreg')).
Synthetic toy data only.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontend import api_client  # noqa: E402
from frontend.api_client import ApiError, EmbeddedClient  # noqa: E402
from ma685.api import dx_schemas as D  # noqa: E402
from ma685.api import schemas as S  # noqa: E402
from ma685.api.app import create_app  # noqa: E402
from ma685.api.mock import MockService, load_fixture  # noqa: E402
from ma685.api.model_service import ModelService  # noqa: E402

_spec = importlib.util.spec_from_file_location("build_deploy_bundle", ROOT / "scripts" / "build_deploy_bundle.py")
B = importlib.util.module_from_spec(_spec)
sys.modules["build_deploy_bundle"] = B
_spec.loader.exec_module(B)

APP = str(ROOT / "frontend" / "app.py")
EXAMPLES = ["request_check_messy.json", "request_check_out_of_scope.json", "request_check_low_completeness.json"]
SETTINGS = ("MA685_API_MODE", "MA685_API_URL", "MA685_MOCK", "MA685_DX_RUN_DIR", "MA685_RUN_DIR")
CLASSES = ["heart_failure", "liver_decompensation", "pneumonia", "other"]


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch):
    for k in SETTINGS:
        monkeypatch.delenv(k, raising=False)
    api_client.set_client_override(None)
    api_client.reset()
    yield
    api_client.set_client_override(None)
    api_client.reset()


# ============================================================================ mode selection
def test_mode_rules(monkeypatch):
    monkeypatch.setattr(api_client, "on_streamlit_cloud", lambda: False)
    monkeypatch.setattr(api_client, "_local_api_answers", lambda url: False)
    assert api_client.api_mode() == "embedded"                      # nothing local answers
    monkeypatch.setattr(api_client, "_local_api_answers", lambda url: True)
    assert api_client.api_mode() == "http"                          # local API up (demo.ps1, dev)
    monkeypatch.setattr(api_client, "on_streamlit_cloud", lambda: True)
    assert api_client.api_mode() == "embedded"                      # Community Cloud, no URL set
    monkeypatch.setenv("MA685_API_URL", "http://api.example:8000")
    assert api_client.api_mode() == "http"                          # an explicit server wins over auto
    monkeypatch.setenv("MA685_API_MODE", "embedded")
    assert api_client.api_mode() == "embedded"                      # explicit mode wins over everything
    monkeypatch.setenv("MA685_API_MODE", "http")
    monkeypatch.delenv("MA685_API_URL")
    assert api_client.api_mode() == "http" and api_client.api_url() == api_client.DEFAULT_API_URL


def test_get_client_embedded_uses_mock_without_bundle(monkeypatch, tmp_path):
    monkeypatch.setenv("MA685_API_MODE", "embedded")
    monkeypatch.setenv("MA685_DX_RUN_DIR", str(tmp_path / "no-bundle"))
    svc, info = api_client.select_service()
    assert isinstance(svc, MockService) and info["source"] == "mock"
    c = api_client.get_client()
    assert isinstance(c, EmbeddedClient) and "embedded in this app" in c.describe()
    h = S.HealthResponse.model_validate(c.health())
    assert h.mode == "mock" and h.dx_mode == "mock"


# ============================================================================ embedded client contract
@pytest.fixture(scope="module")
def mock_client():
    return EmbeddedClient(create_app(MockService()), {"source": "mock"})


def test_embedded_client_schema_valid(mock_client):
    S.HealthResponse.model_validate(mock_client.health())
    for name in EXAMPLES:
        r = D.CheckDiagnosisResponse.model_validate(mock_client.check_diagnosis(load_fixture(name)))
        assert r.disclaimer and r.request_id
    res = mock_client.vocab_search("dx", "chf", limit=5)
    assert res and len(res) <= 5
    for r in res:
        D.VocabSearchResult.model_validate(r)
    pv = mock_client.normalize_preview("date", "03/04/2025 13:55", date_format_hint="MDY")
    assert D.NormalizePreviewResponse.model_validate(pv).normalized.startswith("2025-03-04")
    D.NormalizePreviewResponse.model_validate(mock_client.normalize_preview("vital", "101.8", unit="F",
                                                                             context="temp"))


def test_embedded_client_maps_errors_like_http(mock_client):
    with pytest.raises(ApiError) as e:
        mock_client.check_diagnosis({"entry": {}})
    assert e.value.kind == "validation" and e.value.status == 422 and isinstance(e.value.detail, list)
    with pytest.raises(ApiError) as e:
        mock_client._request("GET", "/no-such-endpoint")
    assert e.value.kind == "not_implemented"


# ============================================================================ Streamlit app, embedded mode
@pytest.mark.slow
def test_app_embedded_messy_submit(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("MA685_API_MODE", "embedded")
    monkeypatch.setenv("MA685_MOCK", "1")
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    text = "\n".join(str(getattr(el, "value", "")) for kind in ("markdown", "caption", "warning")
                     for el in getattr(at, kind))
    assert "embedded in this app" in text and "API unavailable" not in text
    assert "Demo mode: example responses" in text
    assert "Do not enter real patient information" in text
    assert "Decision support only; clinical judgment decides." in text     # sticky footer + caption
    at.button(key="load_messy").click()
    at.run()
    at.button(key="submit").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    res = at.session_state["result"]
    assert res is not None and at.session_state["result_error"] is None
    D.CheckDiagnosisResponse.model_validate(res)
    badges = [m.value for m in at.markdown if 'class="badge badge-' in str(m.value)]
    assert badges, "no agreement badge rendered"


# ============================================================================ bundle
def _toy_model():
    from ma685.models.registry import make_model

    rng = np.random.default_rng(685)
    n = 160
    y = np.array([CLASSES[i % len(CLASSES)] for i in range(n)])
    X = pd.DataFrame({  # real dx_check feature names, toy values
        "age": rng.normal(62, 12, n),
        "hx_heart_failure": ((y == "heart_failure") & (rng.random(n) < 0.8)).astype(int),
        "hx_liver_decompensation": ((y == "liver_decompensation") & (rng.random(n) < 0.8)).astype(int),
        "hx_pneumonia": ((y == "pneumonia") & (rng.random(n) < 0.8)).astype(int),
        "charlson_score": rng.integers(0, 6, n).astype(float),
    })
    return make_model("logreg", n_jobs=1, calibration_folds=2).fit(X, y, groups=np.arange(n))


def _fake_run(root: Path, model, data_source: str = "synthetic") -> Path:
    run = root / "20261207-120000-toy"
    (run / "models").mkdir(parents=True)
    (run / "features").mkdir()
    model.save(run / "models" / "dx_check__logreg.joblib")
    (run / "manifest.json").write_text(json.dumps({
        "run_id": run.name, "created_utc": "2026-12-07T12:00:00+00:00", "data_source": data_source,
        "git_commit": "0123abc", "default_model": "logreg", "tasks": ["dx_check"]}))
    (run / "decision_support.json").write_text(json.dumps({
        "well_supported": 0.55, "uncertain": 0.25, "derived_on": "oof", "default_model": "logreg",
        "per_model": {"logreg": {"well_supported": 0.55, "uncertain": 0.25, "derived_on": "oof"}}}))
    (run / "thresholds.json").write_text(json.dumps({
        "ed_admit_triage": {"lgbm": {"threshold": 0.3, "policy": "x", "chosen_on": "oof"}},
        "dx_check": {"logreg": {"threshold": 0.55, "well_supported": 0.55, "uncertain": 0.25,
                                "policy": "decision_support", "chosen_on": "oof"}}}))
    (run / "dx_targets.json").write_text(json.dumps({"classes": CLASSES}))
    rows = [("oof", "top1_acc", 0.61), ("test_random", "top1_acc", 0.58), ("test_random", "macro_auroc", 0.8)]
    pd.DataFrame([{"task": "dx_check", "model": "logreg", "split": s, "metric": m, "value": v,
                   "train_variant": "clean", "data_variant": "clean"} for s, m, v in rows]
                 ).to_parquet(run / "metrics.parquet")
    # row-level outputs that must never reach the bundle
    rl = pd.DataFrame({"task": ["dx_check"], "patient_id": ["p1"], "encounter_id": ["e1"], "prob": [0.2]})
    for name in ("predictions.parquet", "class_probs.parquet", "shap.parquet", "features/dx_check.parquet"):
        rl.to_parquet(run / name)
    rl.to_csv(run / "review_queue.csv", index=False)
    return run


@pytest.fixture(scope="module")
def toy_model():
    return _toy_model()


@pytest.fixture
def fake_run(tmp_path, toy_model):
    return _fake_run(tmp_path / "runs", toy_model)


@pytest.mark.parametrize("rel", ["predictions.parquet", "class_probs.parquet", "shap.parquet",
                                 "features/dx_check.parquet", "review_queue.csv", "provenance.parquet",
                                 "quarantine_labs.parquet", "pdp.parquet", "models_messy/dx_check__lgbm.joblib",
                                 "models/ed_admit_triage__lgbm.joblib", "notes.txt", "params.json"])
def test_check_allowed_refuses(rel):
    with pytest.raises(B.RowLevelDataError):
        B.check_allowed(rel)


def test_check_allowed_accepts_bundle_files():
    for rel in ("manifest.json", "decision_support.json", "thresholds.json", "metrics.json", "dx_targets.json",
                "BUNDLE.md", "models/dx_check__lgbm.joblib"):
        B.check_allowed(rel)
    with pytest.raises(B.RowLevelDataError):
        B.check_json("x.json", {"rows": [{"patient_id": "p1"}]})


def test_bundle_refuses_row_level_and_unsafe_runs(fake_run, tmp_path, toy_model):
    out = tmp_path / "bundle"
    out.mkdir()
    (out / "keep.txt").write_text("previous bundle")
    for extra in (("predictions.parquet",), ("class_probs.parquet",), ("features/dx_check.parquet",),
                  ("review_queue.csv",), ("shap.parquet",)):
        with pytest.raises(B.RowLevelDataError):
            B.build_bundle(fake_run, out, extra_files=extra, quiet=True)
    with pytest.raises(B.BundleError, match="over the"):
        B.build_bundle(fake_run, out, max_mb=0.0001, quiet=True)
    assert (out / "keep.txt").read_text() == "previous bundle"          # nothing replaced on failure
    real = _fake_run(tmp_path / "real_runs", toy_model, data_source="real")
    with pytest.raises(B.BundleError, match="only synthetic"):
        B.build_bundle(real, tmp_path / "b2", quiet=True)
    with pytest.raises(B.BundleError, match="not in run"):
        B.build_bundle(fake_run, tmp_path / "b3", model="lgbm", quiet=True)


def test_bundle_contents_and_service_load(fake_run, tmp_path, monkeypatch):
    out = tmp_path / "deploy" / "model"
    s = B.build_bundle(fake_run, out, quiet=True)
    assert s["models"] == ["logreg"] and s["default_model"] == "logreg" and s["total_mb"] < 1
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert files == ["BUNDLE.md", "decision_support.json", "dx_targets.json", "manifest.json", "metrics.json",
                     "models/dx_check__logreg.joblib", "thresholds.json"]
    for p in out.rglob("*"):
        if p.suffix == ".json":
            assert "patient_id" not in p.read_text() and "encounter_id" not in p.read_text()
    assert json.loads((out / "thresholds.json").read_text()).keys() == {"dx_check"}
    md = (out / "BUNDLE.md").read_text()
    assert fake_run.name in md and "0123abc" in md and "synthetic" in md and "contains no patient data" in md

    # 1. ModelService on the bundle folder (what the Streamlit app does)
    svc = ModelService(run_dir=out)
    assert set(svc.dx_models) == {"logreg"} and svc.dx_default == "logreg" and not svc.models
    c = EmbeddedClient(create_app(svc))
    h = S.HealthResponse.model_validate(c.health())
    assert h.mode == "model" and h.run_id == fake_run.name
    infos = [S.ModelInfo.model_validate(m) for m in c._request("GET", "/models", params={"task": "dx_check"})]
    assert len(infos) == 1 and infos[0].is_default and sorted(infos[0].classes) == sorted(CLASSES)
    assert infos[0].metrics.top1_acc == pytest.approx(0.58)                  # from metrics.json (test_random)
    assert infos[0].agreement_thresholds.well_supported == pytest.approx(0.55)
    with pytest.raises(ApiError) as e:                                         # no binary run: 404, no crash
        c._request("POST", "/predict", json=load_fixture("request_predict_patient_ed.json"))
    assert e.value.status == 404

    # 2. the API's own service selection honours MA685_DX_RUN_DIR when there is no binary run
    from ma685.api import model_service as MS

    monkeypatch.setattr(MS, "REPO_ROOT", tmp_path / "empty-repo")
    monkeypatch.setenv("MA685_DX_RUN_DIR", str(out))
    assert ModelService().run_dir == out

    # 3. the front end's selection picks the bundle
    svc2, info = api_client.select_service()
    assert isinstance(svc2, ModelService) and info["source"] == "bundle" and fake_run.name in info["reason"]


def test_broken_bundle_falls_back_to_mock(fake_run, tmp_path, monkeypatch):
    out = tmp_path / "bundle"
    B.build_bundle(fake_run, out, quiet=True)
    (out / "models" / "dx_check__logreg.joblib").write_bytes(b"not a model")
    monkeypatch.setenv("MA685_DX_RUN_DIR", str(out))
    svc, info = api_client.select_service()
    assert isinstance(svc, MockService) and info["source"] == "mock" and "failed to load" in info["reason"]


@pytest.mark.slow
def test_check_diagnosis_through_bundle(fake_run, tmp_path):
    """Full serving path on the bundle: real normalize + features + toy model + decision support."""
    mods, why = ModelService._dx_modules()
    if mods is None:
        pytest.skip(f"ma685.normalize / ma685.decision not importable yet ({why})")
    out = tmp_path / "bundle"
    B.build_bundle(fake_run, out, quiet=True)
    c = EmbeddedClient(create_app(ModelService(run_dir=out)))
    assert c.health()["dx_mode"] == "model"
    for name in EXAMPLES:
        r = D.CheckDiagnosisResponse.model_validate(c.check_diagnosis(load_fixture(name)))
        assert r.model_version == f"{fake_run.name}/dx_check__logreg"
