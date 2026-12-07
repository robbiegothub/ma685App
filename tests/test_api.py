"""HTTP API contract tests against MockService (no trained models needed)."""
import copy

import pytest
from fastapi.testclient import TestClient

from ma685 import DISCLAIMER
from ma685.api import schemas as S
from ma685.api.app import DISCLAIMER_HEADER, SCHEMA_DIR, create_app, render_schemas
from ma685.api.mock import MockService, load_fixture
from ma685.api.service import ALL_TASKS, MODELS, TASKS
from ma685.contract.spec import TABLES

KNOWN = {"ed_admit_triage": ("SYN-P00017", "SYN-E000231"), "readmit30_discharge": ("SYN-P00017", "SYN-E000232")}


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(MockService()))


@pytest.fixture
def patient_request():
    return load_fixture("request_predict_patient_ed.json")


def _ok(r, model=None):
    assert r.status_code == 200, r.text
    assert r.headers[DISCLAIMER_HEADER] == DISCLAIMER
    if model is not None:
        return model.model_validate(r.json())
    return r.json()


# ---------------------------------------------------------------- fixtures
@pytest.mark.parametrize("name,model", [
    ("health.json", S.HealthResponse),
    ("predict_ed.json", S.PredictResponse),
    ("predict_readmit.json", S.PredictResponse),
    ("explain_ed.json", S.ExplainResponse),
    ("explain_readmit.json", S.ExplainResponse),
    ("request_predict_patient_ed.json", S.PredictRequest),
])
def test_fixture_validates(name, model):
    obj = model.model_validate(load_fixture(name))
    if hasattr(obj, "disclaimer"):
        assert obj.disclaimer == DISCLAIMER


def test_models_fixture_covers_every_task_model_with_one_default():
    infos = [S.ModelInfo.model_validate(m) for m in load_fixture("models.json")]
    assert {(m.task, m.model) for m in infos} == {(t, m) for t in ALL_TASKS for m in MODELS}
    assert len(infos) == len(ALL_TASKS) * len(MODELS)
    for t in ALL_TASKS:
        assert sum(m.is_default for m in infos if m.task == t) == 1


def test_encounters_fixture_is_consistent():
    from datetime import datetime

    for e in load_fixture("encounters.json"):
        assert e["task"] in TASKS
        assert S.cutoff_for(e["task"], datetime.fromisoformat(e["index_time"])) == \
            datetime.fromisoformat(e["cutoff_time"])
        assert set(e["n_rows_ignored_after_cutoff"]) == set(S.CUTOFF_FILTERED_GROUPS)


# ---------------------------------------------------------------- endpoints
def test_health(client):
    h = _ok(client.get("/health"), S.HealthResponse)
    assert h.mode == "mock" and h.status == "ok" and h.disclaimer == DISCLAIMER


def test_models(client):
    infos = [S.ModelInfo.model_validate(m) for m in _ok(client.get("/models"))]
    assert len(infos) == 12  # 3 tasks x 4 models (dx_check included)
    dx = _ok(client.get("/models", params={"task": "dx_check"}))
    assert len(dx) == 4 and {m["task"] for m in dx} == {"dx_check"}
    ed = _ok(client.get("/models", params={"task": "ed_admit_triage"}))
    assert len(ed) == 4 and {m["task"] for m in ed} == {"ed_admit_triage"}
    assert client.get("/models", params={"task": "nope"}).status_code == 422


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("model", [None, *MODELS])
def test_predict_known_encounter(client, task, model):
    body = {"task": task, "encounter_id": KNOWN[task][1], "include_explanation": True, "top_k": 3}
    if model:
        body["model"] = model
    r = _ok(client.post("/predict", json=body), S.PredictResponse)
    assert r.task == task and r.disclaimer == DISCLAIMER
    assert r.model == (model or {"ed_admit_triage": "lgbm", "readmit30_discharge": "ebm"}[task])
    assert len(r.explanation.top_features) == 3
    assert r.explanation.scale == ("probability" if r.model == "rf" else "logodds")
    # repeatable, and agrees with /explain for the same encounter
    again = _ok(client.post("/predict", json=body), S.PredictResponse)
    assert again.probability == r.probability
    pid, eid = KNOWN[task]
    ex = _ok(client.get(f"/explain/{pid}", params={"task": task, "encounter_id": eid,
                                                   **({"model": model} if model else {})}), S.ExplainResponse)
    assert ex.probability == r.probability


def test_predict_without_explanation_and_request_id_echo(client):
    r = _ok(client.post("/predict", json={"task": "ed_admit_triage", "encounter_id": "SYN-E000231",
                                          "request_id": "abc-123"}), S.PredictResponse)
    assert r.explanation is None and r.request_id == "abc-123"
    r2 = _ok(client.post("/predict", json={"task": "ed_admit_triage", "encounter_id": "SYN-E000231"}),
             S.PredictResponse)
    assert r2.request_id  # server-generated


def test_predict_new_patient_applies_cutoff(client, patient_request):
    r = _ok(client.post("/predict", json=patient_request), S.PredictResponse)
    assert r.request_id == "fe-demo-001"
    assert r.cutoff_time.isoformat() == "2026-03-14T09:52:00"  # triage + 60 min
    assert r.n_rows_ignored_after_cutoff == {
        "prior_encounters": 0, "diagnoses": 1, "labs": 1, "vitals": 1, "medications": 0,
        "allergies": 0, "complications": 0}
    assert r.missing_feature_groups == ["complications"]
    # different input -> (very likely) different probability; same input -> same probability
    other = copy.deepcopy(patient_request)
    other["patient"]["current_encounter"]["acuity"] = 4
    p1 = r.probability
    p2 = _ok(client.post("/predict", json=other), S.PredictResponse).probability
    assert p1 != p2
    assert _ok(client.post("/predict", json=patient_request), S.PredictResponse).probability == p1


def test_probabilities_vary_across_inputs(client, patient_request):
    cats = set()
    for acuity in range(1, 6):
        for hour in range(10, 22):
            req = copy.deepcopy(patient_request)
            req["patient"]["current_encounter"]["acuity"] = acuity
            req["index_time"] = f"2026-03-14T{hour:02d}:00:00"
            req["patient"]["current_encounter"]["triage_time"] = req["index_time"]
            cats.add(_ok(client.post("/predict", json=req), S.PredictResponse).risk_category)
    assert cats == {"low", "moderate", "high"}


@pytest.mark.parametrize("task", TASKS)
def test_explain_defaults(client, task):
    pid, eid = KNOWN[task]
    r = _ok(client.get(f"/explain/{pid}", params={"task": task}), S.ExplainResponse)
    assert r.encounter_id == eid and len(r.explanation.top_features) == 5 and r.disclaimer == DISCLAIMER
    assert r.explanation.method == {"ed_admit_triage": "treeshap", "readmit30_discharge": "ebm"}[task]


# ---------------------------------------------------------------- errors
def _err(r, status):
    assert r.status_code == status, r.text
    assert r.headers[DISCLAIMER_HEADER] == DISCLAIMER
    return S.ErrorResponse.model_validate(r.json())


@pytest.mark.parametrize("mutate", [
    lambda b: b.pop("task"),
    lambda b: b.update(task="mortality"),
    lambda b: b.update(model="xgboost"),
    lambda b: b.update(top_k=0),
    lambda b: b.update(encounter_id="SYN-E000231"),                      # both sources
    lambda b: b.pop("patient"),                                          # neither source
    lambda b: b.pop("index_time"),                                       # patient without index_time
    lambda b: b.update(index_time="2026-03-14T08:52:00Z"),              # tz-aware
    lambda b: b.update(task="readmit30_discharge"),                      # wrong encounter_type
    lambda b: b.update(unexpected_field=1),                              # extra field
    lambda b: b["patient"]["demographics"].update(sex="F"),              # vocabulary
    lambda b: b["patient"]["current_encounter"].update(acuity=7),        # range
    lambda b: b["patient"]["vitals"][0].update(measure="bp"),            # vocabulary
    lambda b: b["patient"]["demographics"].update(death_time="2026-04-01T00:00:00"),  # label-only
    lambda b: b["patient"]["prior_encounters"][0].pop("encounter_id"),   # prior needs id
])
def test_predict_validation_422(client, patient_request, mutate):
    mutate(patient_request)
    e = _err(client.post("/predict", json=patient_request), 422)
    assert e.error == "validation_error"


def test_predict_index_time_with_encounter_id_422(client):
    _err(client.post("/predict", json={"task": "ed_admit_triage", "encounter_id": "SYN-E000231",
                                       "index_time": "2026-03-14T08:52:00"}), 422)


def test_predict_unknown_encounter_404(client):
    assert _err(client.post("/predict", json={"task": "ed_admit_triage", "encounter_id": "NOPE"}),
                404).error == "not_found"
    # known encounter, wrong task
    _err(client.post("/predict", json={"task": "readmit30_discharge", "encounter_id": "SYN-E000231"}), 404)


def test_explain_errors(client):
    assert _err(client.get("/explain/NOPE", params={"task": "ed_admit_triage"}), 404).error == "not_found"
    _err(client.get("/explain/SYN-P00017", params={"task": "ed_admit_triage", "encounter_id": "SYN-E000232"}), 404)
    _err(client.get("/explain/SYN-P00017"), 422)  # task is required
    _err(client.get("/explain/SYN-P00017", params={"task": "ed_admit_triage", "top_k": 99}), 422)
    _err(client.get("/explain/SYN-P00017", params={"task": "ed_admit_triage", "model": "svm"}), 422)


def test_unknown_route_404(client):
    _err(client.get("/nope"), 404)


def test_cors_preflight(client):
    r = client.options("/predict", headers={"Origin": "http://localhost:5173",
                                            "Access-Control-Request-Method": "POST"})
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"


# ---------------------------------------------------------------- service output is validated
class _BadService(MockService):
    def predict(self, request):
        out = super().predict(request)
        out["risk_category"] = "low" if out["risk_category"] != "low" else "high"
        return out


def test_invalid_service_output_is_500():
    c = TestClient(create_app(_BadService()))
    e = _err(c.post("/predict", json={"task": "ed_admit_triage", "encounter_id": "SYN-E000231"}), 500)
    assert e.error == "internal_error"


# ---------------------------------------------------------------- schema drift
def test_row_models_mirror_contract():
    pairs = {"patients": S.Demographics, "encounters": S.EncounterRecord, "diagnoses": S.DiagnosisRecord,
             "labs": S.LabRecord, "vitals": S.VitalRecord, "medications": S.MedicationRecord,
             "allergies": S.AllergyRecord, "complications": S.ComplicationRecord}
    for table, model in pairs.items():
        t = TABLES[table]
        assert list(model.model_fields) == [n for n in t.field_names() if n not in t.label_only]
        props = model.model_json_schema()["properties"]
        for f in t.fields:
            if f.allowed is not None and f.name in props:
                p = props[f.name]
                enum = p.get("enum") or next(a["enum"] for a in p["anyOf"] if "enum" in a)
                assert tuple(enum) == f.allowed, (table, f.name)


def test_to_contract_tables(patient_request):
    req = S.PredictRequest.model_validate(patient_request)
    tables = req.patient.to_contract_tables()
    assert set(tables) == set(TABLES)
    for name, df in tables.items():
        assert list(df.columns) == TABLES[name].field_names()
        assert (df["patient_id"] == "SYN-NEW-001").all()
    dx = tables["diagnoses"]
    assert dx["encounter_id"].tolist() == ["ENC-OLD-IP-1", "ENC-OLD-IP-1", "ENC-NEW-ED-1"]
    from ma685.contract.schemas import validate_tables
    validate_tables(tables)


def test_api_schemas_up_to_date():
    expected = render_schemas()
    on_disk = {p.name: p.read_text(encoding="utf-8") for p in SCHEMA_DIR.glob("*.json")}
    stale = sorted(n for n in expected if on_disk.get(n) != expected[n])
    extra = sorted(set(on_disk) - set(expected))
    assert not stale and not extra, (
        f"docs/api_schemas is out of date (stale={stale}, extra={extra}). "
        "Run: python -m ma685 export-schemas")
