"""/check-diagnosis on the COMMITTED model bundle (deploy/model): the real serving path the deployed app uses.

Runs on a fresh clone (no runs/ needed). Each test pins a serving rule found in the round-2 review:
date-only times, the proposal echoed through history, old labs, hedged proposals, in-visit treatment,
check-time problems, unit-critical labs, and what the level means (confirmation rate, rank).
"""
import copy

import pytest
from fastapi.testclient import TestClient

from ma685 import REPO_ROOT
from ma685.api.app import create_app
from ma685.api.model_service import ModelService

BUNDLE = REPO_ROOT / "deploy" / "model"
pytestmark = pytest.mark.skipif(not (BUNDLE / "manifest.json").exists(), reason="no committed model bundle")

BASE = {"demographics": {"birth_date": "1950-01-01", "sex": "M"},
        "current_visit": {"arrival_time": "2025-03-04 13:00", "chief_complaint": "shortness of breath",
                          "acuity": "3"},
        "proposed_diagnosis": "COPD exacerbation",
        "vitals": [{"measure": "hr", "value": "104", "time": "2025-03-04 13:10"},
                   {"measure": "spo2", "value": "89", "time": "2025-03-04 13:10"}]}
CHECK = "2025-03-04 16:00"


@pytest.fixture(scope="module")
def client():
    svc = ModelService(run_dir=BUNDLE)
    c = TestClient(create_app(svc))
    assert c.get("/health").json()["dx_mode"] == "model"
    return c


def check(client, entry, check_time=CHECK):
    r = client.post("/check-diagnosis", json={"entry": entry, "check_time": check_time})
    assert r.status_code == 200, r.text
    return r.json()


def with_(**kw):
    e = copy.deepcopy(BASE)
    e.update(kw)
    return e


def notes(body, field_prefix):
    return [n for n in body["normalization_notes"] if n["field"].startswith(field_prefix)]


def test_level_comes_with_its_confirmation_rate_and_rank(client):
    b = check(client, BASE)
    assert b["agreement_level"] in ("well_supported", "uncertain", "not_well_supported")
    assert 0 < b["level_confirmation_rate"] < 1
    assert 1 <= b["proposed_rank"] <= b["n_classes"] == 11
    assert b["level_withheld_reason"] is None


def test_same_day_date_only_history_does_not_echo_the_proposal(client):
    base = check(client, BASE)
    b = check(client, with_(history=[{"diagnosis": "COPD", "recorded_time": "2025-03-04"}]))
    assert b["support_probability"] == pytest.approx(base["support_probability"])
    assert any(n["method"] == "history_echo_not_used" and n["status"] == "review" for n in notes(b, "history"))
    assert b["needs_confirmation"]
    # clearly dated before the visit: genuine history, used
    b2 = check(client, with_(history=[{"diagnosis": "COPD", "recorded_time": "2019-05-01"}]))
    assert b2["support_probability"] > base["support_probability"]


def test_undated_history_of_the_proposal_is_not_used(client):
    base = check(client, BASE)
    b = check(client, with_(history=[{"diagnosis": "COPD"}]))
    assert b["support_probability"] == pytest.approx(base["support_probability"])


def test_date_only_lab_counts_only_after_the_end_of_that_day(client):
    b = check(client, with_(labs=[{"name": "lipase", "value": "900", "unit": "U/L", "result_time": "2025-03-04"}]))
    assert b["rows_ignored_after_cutoff"]["labs"] == 1
    assert not [e for e in b["evidence"] if "ipase" in e["text"]]


def test_old_lab_is_a_previous_result_not_this_visits_value(client):
    b = check(client, with_(labs=[{"name": "creatinine", "value": "3.8", "unit": "mg/dL",
                                   "result_time": "2024-12-01 10:00"}]))
    assert any(n["method"] == "previous_result" for n in notes(b, "labs"))
    assert not [e for e in b["evidence"] if e["feature"].startswith("lab_creatinine_")
                and "prior" not in e["feature"]]


@pytest.mark.parametrize("proposal", ["CHF, not COPD", "pneumonia vs PE", "no CHF", "h/o CHF", "rule out pneumonia",
                                      "CHF or COPD"])
def test_hedged_or_multiple_proposals_get_no_level(client, proposal):
    b = check(client, with_(proposed_diagnosis=proposal))
    assert b["agreement_level"] is None and b["support_probability"] is None and not b["evidence"]
    assert b["level_withheld_reason"] and b["needs_confirmation"]


def test_treatment_given_during_the_visit_is_not_used(client):
    base = check(client, BASE)
    b = check(client, with_(medications=[{"name": "albuterol", "source": "administered",
                                          "recorded_time": "2025-03-04 14:00"},
                                         {"name": "prednisone", "source": "ordered"}]))
    assert b["support_probability"] == pytest.approx(base["support_probability"])
    assert sum(n["method"] == "in_visit_med_not_used" for n in notes(b, "medications")) == 2


def test_unreadable_or_early_check_time_is_flagged(client):
    b = check(client, BASE, "2025-03-04 25:61")
    assert any(n["method"] == "check_time_unreadable" and n["status"] == "review" for n in notes(b, "check_time"))
    b = check(client, BASE, "2025-03-04 10:00")
    assert any(n["method"] == "check_before_arrival" for n in notes(b, "check_time"))


def test_unit_critical_lab_without_unit_is_not_used(client):
    b = check(client, with_(labs=[{"name": "troponin", "value": "0.04", "result_time": "2025-03-04 13:30"}]))
    n = notes(b, "labs[0].value")
    assert n and n[0]["status"] == "review" and "depends on the unit" in n[0]["message"]
    assert not [e for e in b["evidence"] if "roponin" in e["text"] and "not available" not in e["text"]]


def test_prior_visit_on_the_same_day_is_not_used(client):
    b = check(client, with_(prior_visits=[{"visit_type": "ED", "start": "2025-03-04 08:00",
                                           "diagnosis": "COPD exacerbation"}]))
    assert any(n["method"] == "prior_visit_not_before" for n in notes(b, "prior_visits"))
