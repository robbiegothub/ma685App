"""Round-2 API tests: POST /check-diagnosis, GET /vocab/search, POST /normalize/preview.

Part 1 runs against MockService (MA685_MOCK=1 behaviour). Part 2 runs the ModelService path with
monkeypatched stand-ins for ma685.normalize / ma685.decision / the dx_check model, but with the REAL
build_features + AsOfView leakage guard. Part 3 runs fully real once the other agents' packages and a
dx_check run exist (skipped with a reason otherwise).
"""
import copy
import sys
import types
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import ma685
from ma685 import DISCLAIMER
from ma685.api import dx_common as C
from ma685.api import dx_schemas as D
from ma685.api import schemas as S
from ma685.api.app import DISCLAIMER_HEADER, create_app
from ma685.api.mock import MockService, load_fixture
from ma685.api.model_service import (ModelService, count_ignored_after_cutoff, find_dx_run,
                                     pick_dx_default)
from ma685.api.service import MODELS

EXAMPLES = ["request_check_messy.json", "request_check_out_of_scope.json", "request_check_low_completeness.json"]
DX_DISCLAIMER = C.dx_disclaimer()


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(MockService()))


def _ok(r, model=None):
    assert r.status_code == 200, r.text
    assert r.headers[DISCLAIMER_HEADER] == DISCLAIMER
    return model.model_validate(r.json()) if model is not None else r.json()


def _err(r, status):
    assert r.status_code == status, r.text
    return S.ErrorResponse.model_validate(r.json())


def _check(client, body) -> D.CheckDiagnosisResponse:
    return _ok(client.post("/check-diagnosis", json=body), D.CheckDiagnosisResponse)


def _base(proposed="CHF exac", **extra):
    """A clean-ish entry with every key field present before the check time."""
    t = "2026-03-14T09:00:00"
    body = {
        "check_time": "2026-03-14T10:00:00",
        "entry": {
            "demographics": {"age_years": 74, "sex": "female"},
            "current_visit": {"arrival_time": "2026-03-14T08:30:00", "chief_complaint": "dyspnea", "acuity": "2"},
            "proposed_diagnosis": proposed,
            "labs": [{"name": n, "value": v, "unit": u, "result_time": t} for n, v, u in [
                ("wbc", "8.1", "10^3/uL"), ("hgb", "12.9", "g/dL"), ("sodium", "137", "mmol/L"),
                ("potassium", "4.1", "mmol/L"), ("creatinine", "1.0", "mg/dL"), ("glucose", "110", "mg/dL"),
                ("bnp", "1400", "pg/mL")]],
            "vitals": [{"measure": m, "value": v, "time": t} for m, v in [
                ("hr", "96"), ("sbp", "150"), ("rr", "24"), ("spo2", "90"), ("temp", "37.0")]],
            "medications": [{"name": "furosemide", "source": "home", "recorded_time": "2025-11-07T10:00:00"}],
            "history": [{"diagnosis": "heart failure", "recorded_time": "2024-06-20T00:00:00"}],
        },
    }
    body.update(extra)
    return body


# ============================================================================ Part 1: mock mode
@pytest.mark.parametrize("name", EXAMPLES)
def test_example_requests_validate_and_respond(client, name):
    req = load_fixture(name)
    D.CheckDiagnosisRequest.model_validate(req)
    r = _check(client, req)
    assert r.request_id == req["request_id"]
    assert r.disclaimer == DX_DISCLAIMER and r.disclaimer.startswith("Decision support only")
    assert set(r.rows_ignored_after_cutoff) == set(S.CUTOFF_FILTERED_GROUPS)
    assert r.model == "lgbm" and r.model_version.endswith("dx_check__lgbm")
    # never a verdict
    text = r.model_dump_json().lower()
    assert "wrong" not in text and "incorrect" not in text


def test_messy_entry_notes_and_leakage(client):
    r = _check(client, load_fixture("request_check_messy.json"))
    notes = {n.field: n for n in r.normalization_notes}
    cir = notes["history[0].diagnosis"]
    assert cir.status == "review" and "cirhosis" in cir.message and "Please confirm" in cir.message
    assert cir.normalized_value == "DX-CIRR"
    assert notes["medications[0].name"].normalized_value == "RX-4603"          # Lasix -> furosemide
    assert notes["labs[3].value"].status == "review"                            # glucose 7.2 without unit
    assert notes["vitals[5].time"].method == "assumed_time:check_time"          # weight without a time
    assert "not used" in notes["complications[0].description"].message         # current-visit complication
    assert r.needs_confirmation is True and r.heavy_normalization is True
    assert r.in_scope and r.proposed.group == "heart_failure" and r.agreement_level == "well_supported"
    # lactate resulted 10:15 > check 09:40 -> ignored; pending D-dimer is not a cutoff drop
    assert r.rows_ignored_after_cutoff["labs"] == 1
    assert sum(r.rows_ignored_after_cutoff.values()) == 1
    assert r.cutoff_time == "2026-03-14T09:40:00"
    assert all(e.direction in ("supports", "contradicts") for e in r.evidence)
    mags = [abs(e.contribution) for e in r.evidence]
    assert mags == sorted(mags, reverse=True)


def test_low_completeness_warning(client):
    r = _check(client, load_fixture("request_check_low_completeness.json"))
    assert r.completeness.score < C.decision_config()["completeness"]["warn_below"]
    assert r.completeness.warning and "vitals.spo2" in r.completeness.missing_key_fields


def test_low_completeness_moves_level_toward_uncertain(client):
    body = _base()
    e = body["entry"]
    e["labs"] = [{"name": "BNP", "value": "1500", "unit": "pg/mL", "result_time": "2026-03-14T09:00:00"}]
    e["vitals"], e["demographics"] = [], {}
    e["current_visit"] = {"chief_complaint": "SOB"}
    r = _check(client, body)
    assert r.completeness.warning is not None
    assert r.support_probability >= C.config_thresholds()["well_supported"]
    assert r.agreement_level == "uncertain" and r.completeness.confidence_reduced is True
    full = _check(client, _base())
    assert full.completeness.warning is None and full.completeness.confidence_reduced is False


@pytest.mark.parametrize("proposed,group", [("ankle sprain", None), ("syncope", "syncope"),
                                            ("cirrhosis", "chronic_liver_disease"), ("xqzv blorp", None)])
def test_out_of_scope(client, proposed, group):
    r = _check(client, _base(proposed))
    assert r.in_scope is False
    assert r.agreement_level is None and r.agreement_label is None and r.support_probability is None
    assert r.evidence == [] and r.out_of_scope_message == C.out_of_scope_message()
    assert r.proposed.group == group
    assert len(r.alternatives) == 3 and all(a.group != "other" for a in r.alternatives)
    if proposed == "xqzv blorp":
        assert r.needs_confirmation and r.normalization_notes[0].status == "unmapped"


def test_in_scope_varies_with_input_and_is_repeatable(client):
    hf = _check(client, _base("CHF exac"))
    assert hf.in_scope and hf.out_of_scope_message is None
    assert hf.agreement_level == "well_supported" and hf.agreement_label == C.level_labels()["well_supported"]
    again = _check(client, _base("CHF exac", request_id=hf.request_id))
    assert again.model_dump() == hf.model_dump()
    acs = _check(client, _base("NSTEMI"))
    assert acs.proposed.group == "acs" and acs.support_probability < hf.support_probability
    assert acs.agreement_level == "not_well_supported"
    assert hf.alternatives[0].group != "heart_failure"
    assert all(a.probability <= hf.support_probability for a in hf.alternatives)


def test_top_k_and_model_echo(client):
    r = _check(client, _base(top_k_alternatives=5, top_k_evidence=2, model="rf", request_id="x-1"))
    assert len(r.alternatives) == 5 and len(r.evidence) <= 2
    assert r.model == "rf" and r.evidence_scale == "probability" and r.request_id == "x-1"
    assert _check(client, _base()).request_id  # server-generated


def test_leakage_late_rows_are_ignored_and_change_nothing(client):
    base = _base("NSTEMI")
    before = _check(client, base)
    late = copy.deepcopy(base)
    late["entry"]["labs"].append({"name": "troponin", "value": "5000", "unit": "ng/L",
                                  "result_time": "2026-03-14T10:30:00"})            # after check_time
    late["entry"]["labs"].append({"name": "troponin", "value": "6000", "unit": "ng/L",
                                  "result_time": "2026-03-14T10:00:00"})            # exactly at check_time
    late["entry"]["history"].append({"diagnosis": "CAD", "recorded_time": "2026-03-15T00:00:00"})
    after = _check(client, late)
    assert after.rows_ignored_after_cutoff["labs"] == before.rows_ignored_after_cutoff["labs"] + 2
    assert after.rows_ignored_after_cutoff["diagnoses"] == 1
    for f in ("support_probability", "agreement_level", "alternatives", "evidence", "completeness"):
        assert getattr(after, f) == getattr(before, f), f
    # the same troponin known BEFORE the check changes the result
    early = copy.deepcopy(base)
    early["entry"]["labs"].append({"name": "troponin", "value": "5000", "unit": "ng/L",
                                   "result_time": "2026-03-14T09:59:59"})
    assert _check(client, early).support_probability > before.support_probability


def test_rows_without_time_are_used_not_dropped(client):
    base = _base("NSTEMI")
    body = copy.deepcopy(base)
    body["entry"]["labs"].append({"name": "troponin", "value": "5000", "unit": "ng/L"})   # no time
    r = _check(client, body)
    assert sum(r.rows_ignored_after_cutoff.values()) == 0
    assert r.support_probability > _check(client, base).support_probability
    assert any(n.method == "assumed_time:check_time" for n in r.normalization_notes)


def test_date_formats_and_offsets(client):
    body = _base(check_time="14/03/2026 10:00")      # unambiguous DMY
    body["entry"]["labs"][0]["result_time"] = "2026-03-14T14:00:00+00:00"   # 14:00 UTC -> local
    r = _check(client, body)
    assert r.cutoff_time == "2026-03-14T10:00:00"
    _err(client.post("/check-diagnosis", json=_base(check_time="not a date")), 422)


@pytest.mark.parametrize("mutate", [
    lambda b: b["entry"].pop("proposed_diagnosis"),
    lambda b: b["entry"].update(proposed_diagnosis=""),
    lambda b: b.update(unexpected=1),
    lambda b: b["entry"].update(unexpected=1),
    lambda b: b["entry"]["labs"][0].pop("value"),
    lambda b: b["entry"]["demographics"].update(age_years=150),
    lambda b: b.update(model="xgboost"),
    lambda b: b.update(date_format_hint="YMD"),
    lambda b: b.update(top_k_alternatives=0),
    lambda b: b.update(top_k_evidence=21),
    lambda b: b.pop("entry"),
])
def test_check_diagnosis_422(client, mutate):
    body = _base()
    mutate(body)
    e = _err(client.post("/check-diagnosis", json=body), 422)
    assert e.error == "validation_error"


# ---------------------------------------------------------------- vocab + preview (fixture fallback)
@pytest.fixture
def no_real_normalizer(monkeypatch):
    monkeypatch.setattr(C, "_real_normalize", lambda: None)


@pytest.mark.parametrize("domain,q,top", [("dx", "cirh", "DX-CIRR"), ("dx", "I50.9", "DX-HF"),
                                          ("med", "lasix", "RX-4603"), ("lab", "trop", "troponin"),
                                          ("allergen", "pcn", "ALG-PCN")])
def test_vocab_search_fixture(client, no_real_normalizer, domain, q, top):
    res = [D.VocabSearchResult.model_validate(x) for x in
           _ok(client.get("/vocab/search", params={"q": q, "domain": domain, "limit": 3}))]
    assert 1 <= len(res) <= 3 and res[0].concept_id == top and res[0].domain == domain
    assert [x.score for x in res] == sorted((x.score for x in res), reverse=True)


def test_vocab_search_errors(client):
    _err(client.get("/vocab/search", params={"domain": "dx"}), 422)
    _err(client.get("/vocab/search", params={"q": "x", "domain": "drug"}), 422)
    _err(client.get("/vocab/search", params={"q": "x", "limit": 0}), 422)
    assert isinstance(_ok(client.get("/vocab/search", params={"q": "pneumonia"})), list)  # domain defaults to dx


@pytest.mark.parametrize("body,status,normalized", [
    ({"kind": "date", "value": "03/04/2025 14:05"}, "review", "2025-03-04T14:05:00"),
    ({"kind": "date", "value": "03/04/2025", "date_format_hint": "DMY"}, "auto", "2025-04-03T00:00:00"),
    ({"kind": "date", "value": "12 Mar 2023 14:05"}, "auto", "2023-03-12T14:05:00"),
    ({"kind": "dx", "value": "cirhosis"}, "review", "DX-CIRR"),
    ({"kind": "dx", "value": "ESLD"}, "auto", "DX-LIVFAIL"),
    ({"kind": "dx", "value": "CHF (I50.9)"}, "auto", "DX-HF"),
    ({"kind": "med", "value": "Lasix"}, "auto", "RX-4603"),
    ({"kind": "lab_name", "value": "trop"}, "auto", "troponin"),
    ({"kind": "lab_value", "value": "5.6", "unit": "mmol/L", "context": "glucose"}, "auto", "100.9"),
    ({"kind": "lab_value", "value": "pending", "context": "WBC"}, "auto", None),
    ({"kind": "vital", "value": "101.2 F", "context": "temp"}, "auto", "38.44"),
    ({"kind": "vital", "value": "120/80", "context": "BP"}, "auto", "120/80"),
    ({"kind": "vital", "value": "400", "context": "HR"}, "rejected", None),
    ({"kind": "allergen", "value": "PCN"}, "auto", "ALG-PCN"),
    ({"kind": "category", "value": "F", "context": "sex"}, "auto", "female"),
    ({"kind": "category", "value": "ESI 2", "context": "acuity"}, "auto", "2"),
])
def test_normalize_preview_fixture(client, no_real_normalizer, body, status, normalized):
    r = _ok(client.post("/normalize/preview", json=body), D.NormalizePreviewResponse)
    assert r.status == status and r.normalized == normalized and r.raw == body["value"]
    if status == "review" and body["kind"] == "date":
        assert r.warnings
    if body["kind"] == "dx":
        assert r.group and r.group_display and "->" not in r.display
    if normalized == "DX-LIVFAIL":
        assert r.group == "liver_decompensation" and r.group_display == "Decompensated chronic liver disease"


def test_normalize_preview_422(client):
    _err(client.post("/normalize/preview", json={"kind": "colour", "value": "x"}), 422)
    _err(client.post("/normalize/preview", json={"kind": "dx"}), 422)


def test_real_normalizer_is_used_when_importable(client, monkeypatch):
    fake = types.SimpleNamespace(
        search_vocab=lambda q, domain, limit=10: [{"domain": domain, "concept_id": "REAL-1", "preferred_term": q,
                                                   "code": None, "code_system": None, "group": None,
                                                   "matched_on": "preferred", "score": 1.0}],
        preview=lambda req: {"raw": req["value"], "normalized": "REAL", "display": None, "method": "exact",
                             "confidence": 1.0, "status": "auto", "warnings": [], "candidates": []})
    monkeypatch.setattr(C, "_real_normalize", lambda: fake)
    assert _ok(client.get("/vocab/search", params={"q": "abc"}))[0]["concept_id"] == "REAL-1"
    assert _ok(client.post("/normalize/preview", json={"kind": "dx", "value": "abc"}))["normalized"] == "REAL"

    def boom(*a, **k):
        raise RuntimeError("half-built")
    monkeypatch.setattr(C, "_real_normalize", lambda: types.SimpleNamespace(search_vocab=boom, preview=boom))
    # mock mode falls back to fixtures on runtime errors
    assert _ok(client.get("/vocab/search", params={"q": "lasix", "domain": "med"}))[0]["concept_id"] == "RX-4603"


# ---------------------------------------------------------------- models / health / plumbing
def test_models_lists_dx_check(client):
    infos = [S.ModelInfo.model_validate(m) for m in _ok(client.get("/models", params={"task": "dx_check"}))]
    assert {m.model for m in infos} == set(MODELS) and sum(m.is_default for m in infos) == 1
    for m in infos:
        assert m.metrics.top1_acc is not None and m.metrics.auroc is None
        assert m.agreement_thresholds.well_supported == m.threshold
        assert "other" in m.classes


def test_binary_model_info_still_requires_binary_metrics():
    m = load_fixture("models.json")[0]
    m["metrics"]["auroc"] = None
    with pytest.raises(ValueError):
        S.ModelInfo.model_validate(m)


def test_health_reports_dx_mode(client):
    h = _ok(client.get("/health"), S.HealthResponse)
    assert h.dx_mode == "mock" and h.dx_run_id is None


def test_round1_service_without_dx_methods_serves_mock():
    class Old:
        _m = MockService()
        health, list_models, predict, explain = _m.health, _m.list_models, _m.predict, _m.explain
    c = TestClient(create_app(Old()))
    _ok(c.post("/check-diagnosis", json=_base()), D.CheckDiagnosisResponse)


def test_invalid_service_output_is_500():
    class Bad(MockService):
        def check_diagnosis(self, request):
            out = super().check_diagnosis(request)
            out["agreement_level"] = "wrong"
            return out
    e = _err(TestClient(create_app(Bad())).post("/check-diagnosis", json=_base()), 500)
    assert e.error == "internal_error"


# ============================================================================ Part 2: ModelService path (stand-ins)
CLASSES = ["acs", "heart_failure", "pneumonia", "other"]
PROPOSED = {"nstemi": ("DX-NSTEMI", "Non-ST elevation myocardial infarction", "I21.4", "acs"),
            "chf": ("DX-HF", "Heart failure, unspecified", "I50.9", "heart_failure"),
            "ankle sprain": ("DX-SPRAIN", "Sprain of ankle", "S93.409A", None)}


def _fake_normalize_record(entry, check_time, date_format_hint=None):
    """Stand-in for ma685.normalize.normalize_record: clean input only (ISO times, contract codes/units),
    rows without a time -> check_time - 1 s (contract assumed_time rule)."""
    from ma685.contract.schemas import coerce
    from ma685.contract.spec import TABLES

    ct = pd.Timestamp(check_time)
    assumed = ct - pd.Timedelta(seconds=1)
    pid, cur = "__new_patient__", "__current__"
    notes = []

    def t(v, field):
        if v:
            return pd.Timestamp(v)
        notes.append({"field": field, "raw_value": "", "normalized_value": assumed.isoformat(), "display": None,
                      "method": "assumed_time:check_time", "confidence": 1.0, "status": "auto",
                      "message": "No time entered; assumed known at the check time."})
        return assumed

    d, v = entry["demographics"], entry["current_visit"]
    birth = ct - pd.Timedelta(days=365.25 * d["age_years"]) if d.get("age_years") else None
    key = entry["proposed_diagnosis"].lower()
    cid, term, code, group = PROPOSED.get(key, (None, None, None, None))
    raw = {
        "patients": [{"patient_id": pid, "birth_date": birth, "sex": d.get("sex") or "unknown", "race": "unknown",
                      "ethnicity": "unknown", "language": "unknown", "insurance": "unknown",
                      "marital_status": "unknown"}],
        "encounters": [{"encounter_id": cur, "patient_id": pid, "encounter_type": "ed",
                        "start_time": v.get("arrival_time") or assumed, "triage_time": v.get("arrival_time"),
                        "acuity": int(v["acuity"]) if v.get("acuity") else None,
                        "chief_complaint": v.get("chief_complaint")}],
        "diagnoses": [{"row_id": "proposed", "patient_id": pid, "encounter_id": cur, "dx_role": "initial",
                       "dx_text": entry["proposed_diagnosis"], "concept_id": cid, "dx_group": group,
                       "icd_code": code.replace(".", "") if code else None, "icd_version": 10, "seq_num": 1,
                       "recorded_time": ct}],
        "labs": [{"patient_id": pid, "encounter_id": cur, "lab_code": x["name"], "value": float(x["value"]),
                  "unit": x.get("unit") or "", "lab_context": "triage",
                  "result_time": t(x.get("result_time"), f"labs[{i}].result_time")}
                 for i, x in enumerate(entry["labs"])],
        "vitals": [{"patient_id": pid, "encounter_id": cur, "measure": x["measure"], "value": float(x["value"]),
                    "unit": "", "source": "triage", "charttime": t(x.get("time"), f"vitals[{i}].time")}
                   for i, x in enumerate(entry["vitals"])],
        "medications": [], "allergies": [], "complications": [],
    }
    tables = {n: coerce(n, pd.DataFrame(raw[n], columns=TABLES[n].field_names())) for n in TABLES}
    status = "auto" if cid else "unmapped"
    proposed = {"raw": entry["proposed_diagnosis"], "concept_id": cid, "preferred_term": term, "code": code,
                "code_system": "ICD10CM" if code else None, "group": group, "method": "exact" if cid else "none",
                "confidence": 1.0 if cid else 0.0, "status": status, "candidates": []}
    return types.SimpleNamespace(tables=tables, check_time=ct, proposed=proposed, notes=notes,
                                 heavy_normalization=False, provenance=None)


class FakeDxModel:
    """Stand-in RiskModel: logits from troponin / BNP / WBC (NaN = absent)."""
    classes_ = CLASSES
    feature_names_in_ = ["age", "lab_troponin_max", "lab_bnp_max", "lab_wbc_max", "vital_spo2_min"]
    explain_scale = "logodds"

    def _logits(self, X):
        tro = np.nan_to_num(X["lab_troponin_max"].to_numpy(dtype=float), nan=0.0)
        bnp = np.nan_to_num(X["lab_bnp_max"].to_numpy(dtype=float), nan=0.0)
        wbc = np.nan_to_num(X["lab_wbc_max"].to_numpy(dtype=float), nan=0.0)
        return np.column_stack([3.0 * (tro > 14), 3.0 * (bnp > 400), 2.0 * (wbc > 11), np.full(len(X), 0.5)])

    def predict_proba(self, X):
        assert list(X.columns) == self.feature_names_in_
        z = np.exp(self._logits(X))
        return z / z.sum(axis=1, keepdims=True)


def _fake_decision():
    def agreement(p, thresholds, completeness_score, cfg):
        lv = ("well_supported" if p >= thresholds["well_supported"] else
              "uncertain" if p >= thresholds["uncertain"] else "not_well_supported")
        reduced = completeness_score < cfg["completeness"]["warn_below"] and lv != "uncertain"
        lv = "uncertain" if reduced else lv
        return lv, C.level_labels()[lv], reduced

    def completeness(X_row, cfg):
        assert len(X_row) == 1
        have = [c for c in ("lab_wbc_max", "vital_spo2_min") if c in X_row and X_row[c].notna().iloc[0]]
        score = len(have) / 2
        return {"score": score, "missing_key_fields": [c for c in ("lab_wbc_max", "vital_spo2_min") if c not in have],
                "warning": "Key data missing." if score < 0.6 else None}

    def alternatives(proba_row, classes, exclude, k, displays):
        alts = sorted(((c, float(p)) for c, p in zip(classes, proba_row) if c != exclude), key=lambda t: -t[1])
        return [{"group": c, "display": displays.get(c, c), "probability": p} for c, p in alts[:k]]

    def evidence(model, X_row, target_class, top_k):
        v = X_row["lab_troponin_max"].iloc[0]
        if pd.isna(v):
            return []
        c = 1.5 if target_class == "acs" and v > 14 else -0.5
        return [{"feature": "lab_troponin_max", "text": f"Troponin {v:g} ng/L", "value_text": f"{v:g} ng/L",
                 "contribution": c, "direction": "supports" if c > 0 else "contradicts"}][:top_k]

    return types.SimpleNamespace(
        load_thresholds=lambda run_dir, model=None: {"well_supported": 0.55, "uncertain": 0.2, "derived_on": "oof"},
        agreement=agreement, completeness=completeness, alternatives=alternatives, evidence=evidence,
        load_displays=lambda: {"acs": "Acute coronary syndrome", "heart_failure": "Heart failure exacerbation",
                               "pneumonia": "Pneumonia", "other": "Other diagnosis"})


@pytest.fixture
def standins(monkeypatch):
    norm = types.ModuleType("ma685.normalize")
    norm.normalize_record = _fake_normalize_record
    norm.search_vocab = lambda q, domain, limit=10: []
    norm.preview = lambda req: {"raw": req["value"], "method": "none", "confidence": 0.0, "status": "unmapped"}
    dec = types.ModuleType("ma685.decision")
    for k, v in vars(_fake_decision()).items():
        setattr(dec, k, v)
    monkeypatch.setitem(sys.modules, "ma685.normalize", norm)
    monkeypatch.setitem(sys.modules, "ma685.decision", dec)
    monkeypatch.setattr(ma685, "normalize", norm, raising=False)
    monkeypatch.setattr(ma685, "decision", dec, raising=False)


def _service(tmp_path, dx_models):
    s = ModelService.__new__(ModelService)  # no run folder needed
    s.run_dir = tmp_path
    s.manifest = {"run_id": "test-run", "created_utc": "2026-12-01T09:00:00+00:00", "data_source": "synthetic"}
    s.thresholds, s.models, s.features, s.default = {}, {}, {}, {}
    s.metrics = pd.DataFrame(columns=["task", "model", "split", "metric", "value"])
    s.dx_models, s.dx_run_dir, s.dx_manifest = dx_models, tmp_path, dict(s.manifest)
    s.dx_metrics, s.dx_default, s._dx_thr, s._mock_svc = None, "lgbm" if dx_models else None, None, None
    return s


def _ms_body(proposed="NSTEMI", check="2026-03-14T10:00:00"):
    return {"check_time": check, "entry": {
        "demographics": {"age_years": 70, "sex": "male"},
        "current_visit": {"arrival_time": "2026-03-14T08:30:00", "chief_complaint": "chest_pain", "acuity": "2"},
        "proposed_diagnosis": proposed,
        "labs": [{"name": "wbc", "value": "8.0", "unit": "10^3/uL", "result_time": "2026-03-14T09:00:00"},
                 {"name": "troponin", "value": "60", "unit": "ng/L", "result_time": "2026-03-14T09:10:00"}],
        "vitals": [{"measure": "spo2", "value": "97", "time": "2026-03-14T08:40:00"}]}}


def test_model_service_check_diagnosis_standins(standins, tmp_path):
    svc = _service(tmp_path, {"lgbm": FakeDxModel()})
    c = TestClient(create_app(svc))
    h = _ok(c.get("/health"), S.HealthResponse)
    assert h.mode == "model" and h.dx_mode == "model" and h.dx_run_id == "test-run"
    r = _ok(c.post("/check-diagnosis", json=_ms_body()), D.CheckDiagnosisResponse)
    assert r.model_version == "test-run/dx_check__lgbm" and r.in_scope and r.proposed.group == "acs"
    assert r.agreement_level == "well_supported" and r.support_probability > 0.55
    assert r.evidence[0].feature == "lab_troponin_max" and r.evidence[0].direction == "supports"
    assert [a.group for a in r.alternatives] == ["heart_failure", "pneumonia"]   # 'other' and proposed excluded
    assert r.disclaimer == DX_DISCLAIMER and r.cutoff_time == "2026-03-14T10:00:00"
    assert r.rows_ignored_after_cutoff == {g: 0 for g in S.CUTOFF_FILTERED_GROUPS}  # proposed row not counted
    infos = [S.ModelInfo.model_validate(m) for m in _ok(c.get("/models", params={"task": "dx_check"}))]
    assert len(infos) == 1 and infos[0].is_default and infos[0].classes == CLASSES
    _err(c.post("/check-diagnosis", json={**_ms_body(), "model": "ebm"}), 404)


def test_model_service_leakage_guard_is_the_training_guard(standins, tmp_path):
    c = TestClient(create_app(_service(tmp_path, {"lgbm": FakeDxModel()})))
    base = _ms_body("CHF")
    base["entry"]["labs"] = base["entry"]["labs"][:1]  # WBC only: nothing for heart failure yet
    before = _ok(c.post("/check-diagnosis", json=base), D.CheckDiagnosisResponse)
    late = copy.deepcopy(base)
    late["entry"]["labs"] += [
        {"name": "bnp", "value": "3000", "unit": "pg/mL", "result_time": "2026-03-14T10:30:00"},   # after
        {"name": "bnp", "value": "3000", "unit": "pg/mL", "result_time": "2026-03-14T10:00:00"}]   # at cutoff
    after = _ok(c.post("/check-diagnosis", json=late), D.CheckDiagnosisResponse)
    assert after.rows_ignored_after_cutoff["labs"] == 2
    for f in ("support_probability", "agreement_level", "alternatives", "evidence", "completeness"):
        assert getattr(after, f) == getattr(before, f), f
    # same BNP without a time: assumed check_time - 1 s -> used, not counted
    untimed = copy.deepcopy(base)
    untimed["entry"]["labs"].append({"name": "bnp", "value": "3000", "unit": "pg/mL"})
    u = _ok(c.post("/check-diagnosis", json=untimed), D.CheckDiagnosisResponse)
    assert sum(u.rows_ignored_after_cutoff.values()) == 0
    assert u.support_probability > before.support_probability and u.agreement_level == "well_supported"


def test_model_service_out_of_scope_and_low_completeness(standins, tmp_path):
    c = TestClient(create_app(_service(tmp_path, {"lgbm": FakeDxModel()})))
    r = _ok(c.post("/check-diagnosis", json=_ms_body("ankle sprain")), D.CheckDiagnosisResponse)
    assert not r.in_scope and r.agreement_level is None and r.evidence == []
    assert r.out_of_scope_message == C.out_of_scope_message() and len(r.alternatives) == 3
    r = _ok(c.post("/check-diagnosis", json=_ms_body("not a diagnosis")), D.CheckDiagnosisResponse)
    assert not r.in_scope and r.needs_confirmation and r.normalization_notes[0].field == "proposed_diagnosis"
    body = _ms_body()
    body["entry"]["labs"] = body["entry"]["labs"][1:]
    body["entry"]["vitals"] = []
    r = _ok(c.post("/check-diagnosis", json=body), D.CheckDiagnosisResponse)
    assert r.completeness.warning and r.agreement_level == "uncertain" and r.completeness.confidence_reduced


def test_model_service_falls_back_to_mock_without_dx_run(standins, tmp_path):
    c = TestClient(create_app(_service(tmp_path, {})))
    assert _ok(c.get("/health"), S.HealthResponse).dx_mode == "mock"
    r = _ok(c.post("/check-diagnosis", json=_base()), D.CheckDiagnosisResponse)
    assert r.model_version.startswith("mock-")


def test_model_service_falls_back_to_mock_without_packages(tmp_path, monkeypatch):
    monkeypatch.setattr(ModelService, "_dx_modules", staticmethod(lambda: (None, ImportError("not yet"))))
    c = TestClient(create_app(_service(tmp_path, {"lgbm": FakeDxModel()})))
    assert _ok(c.get("/health"), S.HealthResponse).dx_mode == "mock"
    assert _ok(c.post("/check-diagnosis", json=_base()), D.CheckDiagnosisResponse).model_version.startswith("mock-")


def test_pick_dx_default_uses_oof_only():
    rows = [("lgbm", "oof", "top1_acc", 0.60), ("ebm", "oof", "top1_acc", 0.60), ("rf", "oof", "top1_acc", 0.55),
            ("lgbm", "oof", "agreement_auroc", 0.75), ("ebm", "oof", "agreement_auroc", 0.78),
            ("rf", "test_random", "top1_acc", 0.99), ("rf", "test_random", "agreement_auroc", 0.99)]
    m = pd.DataFrame([{"task": "dx_check", "model": a, "split": b, "metric": c, "value": v} for a, b, c, v in rows])
    assert pick_dx_default(m, ["lgbm", "ebm", "rf"]) == "ebm"          # tie on top1 -> agreement_auroc
    assert pick_dx_default(m, ["lgbm", "rf"]) == "lgbm"                 # rf's test metrics are ignored
    assert pick_dx_default(None, ["rf", "logreg"]) == "logreg"          # no metrics -> fixed preference


def test_count_ignored_after_cutoff_strict():
    rec = _fake_normalize_record(_ms_body()["entry"] | {"labs": [
        {"name": "wbc", "value": "8", "result_time": "2026-03-14T09:00:00"},
        {"name": "wbc", "value": "9", "result_time": "2026-03-14T10:00:00"},
        {"name": "wbc", "value": "9", "result_time": "2026-03-14T11:00:00"},
        {"name": "wbc", "value": "9"}]}, "2026-03-14T10:00:00")
    n = count_ignored_after_cutoff(rec.tables, rec.check_time)
    assert n["labs"] == 2 and n["diagnoses"] == 0 and n["prior_encounters"] == 0


# ============================================================================ Part 3: fully real
def test_check_diagnosis_fully_real():
    mods, why = ModelService._dx_modules()
    if mods is None:
        pytest.skip(f"ma685.normalize / ma685.decision not complete yet ({why}); stand-in tests cover the path")
    dx_dir = find_dx_run()
    if dx_dir is None:
        pytest.skip("no dx_check run in runs/ (train one with `python -m ma685 train --tasks dx_check`)")
    svc = ModelService(dx_run_dir=dx_dir)
    c = TestClient(create_app(svc))
    assert _ok(c.get("/health"), S.HealthResponse).dx_mode == "model"
    for name in EXAMPLES:
        r = _ok(c.post("/check-diagnosis", json=load_fixture(name)), D.CheckDiagnosisResponse)
        assert r.disclaimer == DX_DISCLAIMER and not r.model_version.startswith("mock-")
    oos = _ok(c.post("/check-diagnosis", json=load_fixture("request_check_out_of_scope.json")),
              D.CheckDiagnosisResponse)
    assert oos.in_scope is False
    # leakage: a late lab changes nothing but the ignored count
    base = load_fixture("request_check_low_completeness.json")
    before = _ok(c.post("/check-diagnosis", json=base), D.CheckDiagnosisResponse)
    late = copy.deepcopy(base)
    late["entry"].setdefault("labs", []).append({"name": "WBC", "value": "25", "unit": "10^3/uL",
                                                 "result_time": "2026-03-14T12:00:00"})
    after = _ok(c.post("/check-diagnosis", json=late), D.CheckDiagnosisResponse)
    assert after.rows_ignored_after_cutoff["labs"] == before.rows_ignored_after_cutoff["labs"] + 1
    assert after.support_probability == before.support_probability
    assert after.alternatives == before.alternatives
    assert datetime.fromisoformat(after.cutoff_time) == datetime.fromisoformat(before.cutoff_time)


def test_model_service_reads_run_folder_shapes(tmp_path, monkeypatch):
    """Run folder as written by training: declared default model, thresholds.json dx entries, clean/messy
    metric variants, messy models in models_messy/ (not served)."""
    import json as _json

    from ma685.models.base import RiskModel

    (tmp_path / "models").mkdir()
    (tmp_path / "models_messy").mkdir()
    for name in ("lgbm", "logreg"):
        (tmp_path / "models" / f"dx_check__{name}.joblib").write_bytes(b"x")
    (tmp_path / "models_messy" / "dx_check__ebm.joblib").write_bytes(b"x")
    monkeypatch.setattr(RiskModel, "load", staticmethod(lambda p: FakeDxModel()))
    (tmp_path / "manifest.json").write_text(_json.dumps({
        "run_id": "r2", "created_utc": "2026-12-07T12:00:00+00:00", "data_source": "synthetic",
        "default_model": {"ed_admit_triage": "lgbm", "dx_check": "logreg"}}))
    (tmp_path / "thresholds.json").write_text(_json.dumps({"dx_check": {
        name: {"threshold": 0.6, "well_supported": 0.6, "uncertain": 0.25, "policy": "decision_support",
               "chosen_on": "oof"} for name in ("lgbm", "logreg")}}))
    rows = [("lgbm", "oof", "top1_acc", 0.7), ("logreg", "oof", "top1_acc", 0.5),
            ("lgbm", "test_random", "top1_acc", 0.66), ("logreg", "test_random", "top1_acc", 0.52)]
    pd.DataFrame([{"task": "dx_check", "model": a, "split": b, "metric": c, "value": v,
                   "train_variant": tv, "data_variant": dv} for a, b, c, v in rows
                  for tv, dv in (("clean", "clean"), ("messy", "messy"))]
                 ).assign(value=lambda d: np.where(d["train_variant"] == "messy", 0.1, d["value"])
                          ).to_parquet(tmp_path / "metrics.parquet")
    svc = ModelService(run_dir=tmp_path)
    assert set(svc.dx_models) == {"lgbm", "logreg"} and svc.dx_default == "logreg"  # declared default wins
    infos = {m["model"]: S.ModelInfo.model_validate(m) for m in svc.list_models()}
    assert infos["logreg"].is_default and infos["lgbm"].metrics.top1_acc == 0.66   # clean->clean test rows
    assert infos["lgbm"].agreement_thresholds.well_supported == 0.6 and infos["lgbm"].threshold == 0.6
    (tmp_path / "manifest.json").write_text(_json.dumps({"run_id": "r2", "created_utc": "2026-12-07T12:00:00+00:00",
                                                         "data_source": "synthetic"}))
    assert ModelService(run_dir=tmp_path).dx_default == "lgbm"   # no declaration -> best OOF top1 (clean)
