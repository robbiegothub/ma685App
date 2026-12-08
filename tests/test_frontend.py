"""Front-end tests: Streamlit AppTest with the API client replaced by an in-test fake.

The fake validates every request and response against the shared contract (ma685.api.dx_schemas), so the
front end and the API stay in step. The fake is test-only; the app itself never falls back silently.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from frontend import api_client  # noqa: E402
from frontend import entry as E  # noqa: E402
from frontend.api_client import ApiError  # noqa: E402
from ma685.api import dx_schemas as S  # noqa: E402

APP = str(ROOT / "frontend" / "app.py")
DISCLAIMER = ("Decision support only. This tool estimates how well the entered chart supports the diagnosis; "
              "it does not make or rule out diagnoses. Clinical judgment decides.")
TAB_LABELS = ["Demographics", "Current visit + Proposed diagnosis", "Labs", "Vitals", "Medications",
              "Allergies & complications", "History & prior visits"]

VOCAB = [
    ("dx", "C-K7290", "Hepatic failure", "K72.90", "ICD10CM", "liver_decompensation", ["hepatic failure", "liver failure"]),
    ("dx", "C-K7460", "Cirrhosis of liver", "K74.60", "ICD10CM", "chronic_liver_disease", ["cirrhosis", "cirhosis"]),
    ("dx", "C-I509", "Heart failure, unspecified", "I50.9", "ICD10CM", "heart_failure", ["chf", "heart failure"]),
    ("dx", "C-G43909", "Migraine, unspecified", "G43.909", "ICD10CM", None, ["migraine"]),
    ("med", "RX-4603", "furosemide", "4603", "RXNORM", None, ["lasix", "furosemide"]),
    ("allergen", "AL-PCN", "penicillin", None, None, None, ["pcn", "penicillin"]),
    ("lab", "LAB-TROP", "troponin", "6598-7", "LOINC", None, ["trop", "troponin"]),
]


def _respond(model, data):
    """Validate a fake response against the contract model and return plain JSON (like httpx would)."""
    return json.loads(model.model_validate(data).model_dump_json())


class FakeClient:
    """Contract-validating stand-in for frontend.api_client.ApiClient."""

    def __init__(self, check_response: dict | None = None, check_error: ApiError | None = None,
                 health_error: ApiError | None = None):
        self.check_response = check_response
        self.check_error = check_error
        self.health_error = health_error
        self.requests: list[dict] = []
        self.previews: list[dict] = []

    def health(self):
        if self.health_error:
            raise self.health_error
        return {"status": "ok", "version": "0.1.0", "mode": "mock", "run_id": None, "disclaimer": DISCLAIMER}

    def vocab_search(self, domain, q, limit=8):
        q = q.strip().lower()
        out = []
        for d, cid, term, code, system, group, syn in VOCAB:
            if d == domain and (any(q in s or s in q for s in syn) or q in term.lower() or q == (code or "").lower()):
                out.append({"domain": d, "concept_id": cid, "preferred_term": term, "code": code,
                            "code_system": system, "group": group, "matched_on": "synonym", "score": 0.9})
        return [_respond(S.VocabSearchResult, r) for r in out[:limit]]

    def normalize_preview(self, kind, value, unit=None, context=None, date_format_hint=None):
        req = S.NormalizePreviewRequest(kind=kind, value=value, unit=unit, context=context,
                                        date_format_hint=date_format_hint)
        self.previews.append(req.model_dump())
        base = {"raw": value, "method": "exact", "confidence": 1.0, "status": "auto", "warnings": []}
        if kind == "date":
            try:
                dt = pd.to_datetime(value, dayfirst=date_format_hint == "DMY")
            except (ValueError, TypeError):
                return _respond(S.NormalizePreviewResponse, {**base, "status": "unmapped", "confidence": 0.0})
            return _respond(S.NormalizePreviewResponse, {**base, "normalized": dt.isoformat(),
                                                         "display": dt.strftime("%b %d, %Y %H:%M")})
        if kind == "dx" and value.lower() == "decompensated cirhosis":
            cand = self.vocab_search("dx", "hepatic failure")
            return _respond(S.NormalizePreviewResponse, {
                **base, "normalized": "C-K7290", "display": "Hepatic failure (K72.90)", "method": "fuzzy",
                "confidence": 0.88, "status": "review", "candidates": cand})
        if kind == "vital" and (context or "").lower() in ("hr", "heart rate") and E.to_float(value) == 400:
            return _respond(S.NormalizePreviewResponse, {**base, "normalized": "400", "display": "400 /min",
                                                         "warnings": ["implausible: HR 400"]})
        if kind == "lab_value" and (unit or "").lower() == "mmol/l" and (context or "").lower() == "glucose":
            return _respond(S.NormalizePreviewResponse, {**base, "normalized": "142.3", "display": "142 mg/dL",
                                                         "method": "unit_conversion"})
        return _respond(S.NormalizePreviewResponse, {**base, "normalized": value, "display": value})

    def check_diagnosis(self, request):
        S.CheckDiagnosisRequest.model_validate(request)  # the app's payload must match the contract
        self.requests.append(request)
        if self.check_error:
            raise self.check_error
        return _respond(S.CheckDiagnosisResponse, self.check_response)


def messy_response(request_id: str = "fe-test") -> dict:
    return {
        "request_id": request_id, "model": "lgbm", "model_version": "mock/dx_check__lgbm", "in_scope": True,
        "proposed": {"raw": "decompensated cirhosis", "concept_id": "C-K7290", "preferred_term": "Hepatic failure",
                     "icd10": "K72.90", "group": "liver_decompensation",
                     "group_display": "Decompensated chronic liver disease", "match_method": "fuzzy",
                     "match_confidence": 0.86},
        "agreement_level": "uncertain", "agreement_label": "Uncertain: the chart partly supports it",
        "support_probability": 0.41,
        "alternatives": [
            {"group": "gi_bleed", "display": "Gastrointestinal bleeding", "probability": 0.22},
            {"group": "sepsis", "display": "Sepsis", "probability": 0.14},
            {"group": "aki", "display": "Acute kidney injury", "probability": 0.09}],
        "evidence": [
            {"feature": "lab_bilirubin_max", "text": "Bilirubin high (4.2 mg/dL): supports", "value_text": "4.2 mg/dL",
             "contribution": 0.62, "direction": "supports"},
            {"feature": "lab_inr_max", "text": "INR raised (1.9): supports", "value_text": "1.9",
             "contribution": 0.35, "direction": "supports"},
            {"feature": "vital_temp_max", "text": "Fever (38.8 degC): contradicts", "value_text": "38.8 degC",
             "contribution": -0.28, "direction": "contradicts"}],
        "evidence_scale": "logodds",
        "completeness": {"score": 0.85, "missing_key_fields": ["labs.bicarbonate"], "warning": None,
                         "confidence_reduced": False},
        "normalization_notes": [
            {"field": "proposed_diagnosis", "raw_value": "decompensated cirhosis", "normalized_value": "C-K7290",
             "display": "Hepatic failure (K72.90)", "method": "fuzzy", "confidence": 0.88, "status": "review",
             "message": "We read 'decompensated cirhosis' as Hepatic failure (K72.90). Please confirm."},
            {"field": "labs[6].unit", "raw_value": "mmol/L", "normalized_value": "mg/dL", "display": "142 mg/dL",
             "method": "unit_conversion", "confidence": 1.0, "status": "auto",
             "message": "Glucose 7.9 mmol/L converted to 142 mg/dL."}],
        "needs_confirmation": True, "heavy_normalization": True,
        "rows_ignored_after_cutoff": {"labs": 1, "vitals": 0},
        "cutoff_time": "2025-03-04T16:00:00", "disclaimer": DISCLAIMER,
    }


def out_of_scope_response() -> dict:
    r = messy_response()
    r.update(in_scope=False, agreement_level=None, agreement_label=None, support_probability=None, evidence=[],
             needs_confirmation=False, heavy_normalization=False, normalization_notes=[],
             proposed={"raw": "Migraine", "concept_id": "C-G43909", "preferred_term": "Migraine, unspecified",
                       "icd10": "G43.909", "group": None, "group_display": None, "match_method": "exact",
                       "match_confidence": 1.0})
    return r


# ------------------------------------------------------------------ helpers
@pytest.fixture
def use_client():
    def _use(client):
        api_client.set_client_override(client)
        return client
    yield _use
    api_client.set_client_override(None)


def _run(at: AppTest) -> AppTest:
    at.run(timeout=60)
    assert not at.exception, [e.value for e in at.exception]
    return at


def _texts(at: AppTest) -> str:
    parts = []
    for kind in ("markdown", "caption", "info", "warning", "error", "success", "subheader", "title", "header"):
        parts += [str(getattr(el, "value", "")) for el in getattr(at, kind)]
    return "\n".join(parts)


def _app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60)


# ------------------------------------------------------------------ tests
def test_renders_all_sections(use_client):
    use_client(FakeClient(check_response=messy_response()))
    at = _run(_app())
    assert [t.label for t in at.tabs] == TAB_LABELS
    text = _texts(at)
    assert "Demo: synthetic data only" in text
    assert "Decision support only; clinical judgment decides." in text
    labels = {w.label for w in at.text_input} | {w.label for w in at.number_input}
    for lbl in ("Heart rate (beats/min)", "Temperature (degC or degF: select)", "Weight (kg or lb: select)",
                "Respiratory rate (breaths/min)", "SpO2 (%)", "Age (years)",
                "Blood pressure (mmHg, systolic/diastolic)"):
        assert lbl in labels
    for key in ("load_clean", "load_messy", "load_low", "load_oos", "submit", "clear_form"):
        at.button(key=key)  # raises if missing
    assert len(at.data_editor) == 7  # labs, vitals, meds, allergy details, complications, history, prior visits
    assert at.multiselect(key="allergies_selected").label.startswith("Allergies")
    assert at.radio(key="date_hint").value == "MDY"


def test_messy_example_submit_shows_results(use_client):
    fake = use_client(FakeClient(check_response=messy_response()))
    at = _run(_app())
    at.button(key="load_messy").click()
    _run(at)
    # loaded into the form: free text kept, vitals split into fields with units
    assert at.text_input(key="proposed_diagnosis").value == "decompensated cirhosis"
    assert at.text_input(key="vit_bp").value == "150/95"
    assert at.number_input(key="vit_temp").value == pytest.approx(101.8)
    assert at.radio(key="vit_temp_unit").value == "degF"
    text = _texts(at)
    assert "Read as: Hepatic failure (K72.90), confidence 0.88: please confirm" in text
    assert "Parsed: 4 Mar 2025 13:55" in text            # vitals time '03/04/2025 13:55' read as MDY
    assert "Resulted after the check time" in text       # BNP resulted 18:30, check time 16:00
    assert "142 mg/dL" in text                           # glucose mmol/L conversion shown inline

    at.button(key="submit").click()
    _run(at)
    req = fake.requests[-1]
    assert req["check_time"] == "2025-03-04T16:00:00" and req["date_format_hint"] == "MDY"
    ent = req["entry"]
    assert ent["proposed_diagnosis"] == "decompensated cirhosis"
    assert ent["history"][0]["diagnosis"] == "cirhosis"
    assert {"measure": "BP", "value": "150/95", "unit": "mmHg", "time": "03/04/2025 13:55"} in ent["vitals"]
    assert {"measure": "Temp", "value": "101.8", "unit": "F", "time": "03/04/2025 13:55"} in ent["vitals"]
    assert any(l["name"] == "glucose" and l["unit"] == "mmol/L" for l in ent["labs"])
    assert any(l["value"] == "<0.5" for l in ent["labs"]) and any(l["value"] == "pending" for l in ent["labs"])
    assert [a["allergen"] for a in ent["allergies"]] == ["PCN", "sulfa", "shellfish"]

    text = _texts(at)
    assert "Uncertain: the chart partly supports it" in text      # badge text (icon + text + colour)
    assert "41%" in text                                          # support probability
    assert "Gastrointestinal bleeding" in text and "Sepsis" in text and "Acute kidney injury" in text
    assert "Please confirm" in text and "We read 'decompensated cirhosis'" in text
    assert "Decision support only; clinical judgment decides." in text
    ev = at.session_state["evidence_df"]
    assert list(ev["text"])[0] == "Bilirubin high (4.2 mg/dL): supports"
    assert set(ev["direction"]) == {"supports", "contradicts"}
    assert len(at.get("vega_lite_chart")) == 1
    assert len(at.dataframe) >= 1  # evidence table (text alternative to the chart)


def test_out_of_scope_renders(use_client):
    fake = use_client(FakeClient(check_response=out_of_scope_response()))
    at = _run(_app())
    at.button(key="load_oos").click()
    _run(at)
    at.button(key="submit").click()
    _run(at)
    assert fake.requests[-1]["entry"]["proposed_diagnosis"] == "Migraine"
    text = _texts(at)
    assert "Out of scope" in text
    assert "No agreement score" in text
    assert "Decision support only; clinical judgment decides." in text
    assert len(at.get("vega_lite_chart")) == 0


def test_api_error_shows_friendly_message(use_client):
    use_client(FakeClient(check_error=ApiError("unavailable", "could not reach http://127.0.0.1:8000")))
    at = _run(_app())
    at.button(key="load_clean").click()
    _run(at)
    at.button(key="submit").click()
    _run(at)
    errors = " ".join(e.value for e in at.error)
    assert "unavailable right now" in errors and "entries are kept" in errors
    assert at.text_input(key="proposed_diagnosis").value == "Heart failure exacerbation"  # nothing lost


def test_api_down_still_renders_and_warns(use_client):
    use_client(FakeClient(health_error=ApiError("unavailable", "connection refused")))
    at = _run(_app())
    at.button(key="load_messy").click()
    _run(at)
    assert "API unavailable" in _texts(at)
    assert "Parsed: not checked (API unavailable)" in _texts(at)


def test_validation_error_lists_fields(use_client):
    detail = [{"loc": ["body", "entry", "labs", 0, "value"], "msg": "Field required", "type": "missing"}]
    use_client(FakeClient(check_error=ApiError("validation", "HTTP 422", 422, detail)))
    at = _run(_app())
    at.button(key="load_clean").click()
    _run(at)
    at.button(key="submit").click()
    _run(at)
    assert "could not read some of the entries" in " ".join(e.value for e in at.error)
    assert "labs · row 1 · value" in _texts(at)


def test_implausible_vitals_warn_but_do_not_block(use_client):
    fake = use_client(FakeClient(check_response=messy_response()))
    at = _run(_app())
    at.number_input(key="vit_hr").set_value(400.0)
    at.number_input(key="vit_spo2").set_value(104.0)
    at.radio(key="vit_temp_unit").set_value("degC")
    at.number_input(key="vit_temp").set_value(45.0)
    at.text_input(key="proposed_diagnosis").input("pneumonia")
    _run(at)
    warns = " ".join(m.value for m in at.markdown if "fb-warn" in m.value)
    assert "Implausible heart rate 400" in warns
    assert "above 100%" in warns
    assert "Implausible temperature 45" in warns
    at.button(key="submit").click()
    _run(at)
    assert fake.requests, "submit must not be blocked by warnings"
    assert {"measure": "HR", "value": "400", "unit": "/min", "time": None} in fake.requests[-1]["entry"]["vitals"]


# ------------------------------------------------------------------ pure helpers
def test_examples_are_valid_rn_entries():
    for ex in E.list_examples():
        entry, settings = E.load_example(ex["id"])
        S.RNEntry.model_validate(entry)
        assert settings["check_time"]


def test_entry_round_trip_matches_contract():
    for ex in E.list_examples():
        entry, settings = E.load_example(ex["id"])
        form = E.entry_to_form(entry)
        tables = form.pop("tables")
        built, notes = E.build_entry(form, tables)
        S.RNEntry.model_validate(built)
        assert not notes
        assert len(built["vitals"]) == len(entry["vitals"])
        assert len(built["labs"]) == len(entry["labs"])
        req = E.build_request(built, settings["check_time"], "MDY", None, "fe-x")
        S.CheckDiagnosisRequest.model_validate(req)


def test_incomplete_rows_are_skipped_with_note():
    kept, notes = E.rows_from_table("labs", [{"name": "wbc", "value": None}, {"name": None, "value": None},
                                             {"name": "hgb", "value": "9"}])
    assert [r["name"] for r in kept] == ["hgb"] and len(notes) == 1


def test_check_vital_units():
    assert E.check_vital("temp", 101.8, "degC")  # looks like F
    assert not E.check_vital("temp", 101.8, "degF")
    assert E.check_vital("bp", "80/120")         # swapped
    assert not E.check_vital("bp", "150/95")
    assert E.check_vital("spo2", 101)


def test_api_client_maps_errors():
    import httpx

    def handler(request: httpx.Request):
        if request.url.path == "/vocab/search":
            return httpx.Response(404, json={"error": "not_found", "detail": "Not Found"})
        return httpx.Response(422, json={"error": "validation_error", "detail": [{"loc": ["body"], "msg": "x"}]})

    c = api_client.ApiClient("http://test")
    c._http = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    with pytest.raises(ApiError) as e1:
        c.vocab_search("dx", "chf")
    assert e1.value.kind == "not_implemented"
    with pytest.raises(ApiError) as e2:
        c.check_diagnosis({})
    assert e2.value.kind == "validation" and e2.value.status == 422
    down = api_client.ApiClient("http://127.0.0.1:9")  # nothing listens on the discard port
    with pytest.raises(ApiError) as e3:
        down.health()
    assert e3.value.kind == "unavailable"


def test_level_shows_its_confirmation_rate_and_rank(use_client):
    resp = {**messy_response(), "level_confirmation_rate": 0.73, "proposed_rank": 2, "n_classes": 11}
    use_client(FakeClient(check_response=resp))
    at = _run(_app())
    at.button(key="load_messy").click()
    _run(at)
    at.button(key="submit").click()
    _run(at)
    text = _texts(at)
    assert "the final diagnosis matched the proposal <b>73%</b> of the time" in text
    assert "ranked 2 of 11 diagnosis groups" in text


def test_withheld_level_asks_for_confirmation_instead_of_a_badge(use_client):
    reason = "The proposed diagnosis names more than one condition. Enter the one diagnosis given for this visit."
    resp = {**messy_response(), "agreement_level": None, "agreement_label": None, "support_probability": None,
            "evidence": [], "level_withheld_reason": reason}
    use_client(FakeClient(check_response=resp))
    at = _run(_app())
    at.button(key="load_messy").click()
    _run(at)
    at.button(key="submit").click()
    _run(at)
    text = _texts(at)
    assert "No level yet: please confirm the diagnosis" in text and reason in text
    assert "Uncertain: the chart partly supports it" not in text and "Well supported" not in text
    assert len(at.get("vega_lite_chart")) == 0


def test_upload_needs_the_synthetic_only_tick_box(use_client):
    use_client(FakeClient(check_response=messy_response()))
    at = _run(_app())
    text = _texts(at)
    assert "Tick the box to upload a file." in text
    assert len(at.get("file_uploader")) == 0                        # no uploader until confirmed
    at.checkbox(key="upload_ok").check()
    _run(at)
    assert len(at.get("file_uploader")) == 1
    assert "Tick the box to upload a file." not in _texts(at)
    assert len(at.get("download_button")) >= 3                      # CSV template, messy CSV, JSON example
