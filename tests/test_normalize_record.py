"""normalize_record (RN entry from the API) and preview (live front-end feedback)."""
import time

import pandas as pd
import pytest

from ma685.api.dx_schemas import (NormalizationNote, NormalizePreviewRequest, NormalizePreviewResponse, RNEntry)
from ma685.contract.schemas import PROVENANCE_SCHEMA, validate_tables
from ma685.normalize import normalize_record, preview, warm_up

T = pd.Timestamp
CHECK = "2025-03-04 15:00"


def messy_entry(**over) -> dict:
    e = dict(
        demographics={"birth_date": "03/04/1950", "sex": "F", "language": "espanol"},
        current_visit={"arrival_time": "2025-03-04 13:20", "triage_time": "2025-03-04T13:35:00-05:00",
                       "chief_complaint": "SOB x 2 days", "acuity": "ESI 2"},
        proposed_diagnosis="cirhosis",
        labs=[{"name": "WBC", "value": "12.3 H", "unit": "K/uL", "result_time": "2025-03-04 14:00"},
              {"name": "gluc", "value": "5.6", "unit": "mmol/L", "result_time": "2025-03-04 14:00"},
              {"name": "trop", "value": "pending"},
              {"name": "BNP", "value": "<50", "unit": "pg/mL"},
              {"name": "zinc", "value": "80"}],
        vitals=[{"measure": "HR", "value": "400"}, {"measure": "BP", "value": "120/80", "time": "2025-03-04 13:35"},
                {"measure": "temp", "value": "101.2", "unit": "F"}, {"measure": "wt", "value": "150 lbs"}],
        medications=[{"name": "Lasix"}, {"name": "metoprolol 25 mg PO BID", "source": "home"}, {"name": "xyzzy"}],
        allergies=[{"allergen": "PCN", "reaction": "hives"}, {"allergen": "NKDA"}],
        history=[{"diagnosis": "CHF"}, {"diagnosis": "h/o afib"}, {"diagnosis": "E11.9", "recorded_time": "2020-01-01"}],
        complications=[{"description": "fell"}],
        prior_visits=[{"visit_type": "inpatient", "start": "2024-12-01", "end": "2024-12-05", "diagnosis": "PNA"}],
    )
    e.update(over)
    return RNEntry(**e).model_dump()


@pytest.fixture(scope="module")
def rec():
    return normalize_record(messy_entry(), CHECK)


def test_tables_are_contract_valid(rec):
    validate_tables(rec.tables)
    PROVENANCE_SCHEMA.validate(rec.provenance)
    assert rec.check_time == T(CHECK)
    enc = rec.tables["encounters"].set_index("encounter_id")
    cur = enc.loc["__current__"]
    assert (cur.encounter_type, cur.start_time, cur.acuity, cur.chief_complaint) == ("ed", T("2025-03-04 13:20"), 2,
                                                                                      "dyspnea")
    assert cur.triage_time == T("2025-03-04 13:35")               # -05:00 == local EST that day
    assert rec.tables["patients"].iloc[0].patient_id == "__new_patient__"


def test_proposed_diagnosis_row(rec):
    dx = rec.tables["diagnoses"].set_index("row_id")
    p = dx.loc["rn:diagnoses:proposed"]
    assert (p.dx_role, p.seq_num, p.encounter_id, p.recorded_time) == ("initial", 1, "__current__", T(CHECK))
    assert (p.concept_id, p.dx_group, p.dx_text) == ("cirrhosis", "chronic_liver_disease", "cirhosis")
    assert rec.proposed.status == "review"
    note = next(n for n in rec.notes if n["field"] == "proposed_diagnosis")
    assert note["message"] == "We read 'cirhosis' as Cirrhosis of liver (K74.60). Please confirm."


def test_history_and_prior_visits(rec):
    dx = rec.tables["diagnoses"].set_index("row_id")
    h = dx.loc["rn:diagnoses:history:0"]
    assert (h.dx_role, h.concept_id) == ("problem_list", "heart_failure_unspecified") and pd.isna(h.encounter_id)
    assert h.recorded_time == T("2025-03-03 13:20")                 # undated history: arrival - 1 day
    ph = rec.provenance.set_index(["row_id", "field"]).loc[("rn:diagnoses:history:0", "recorded_time")]
    assert (ph.method, ph.status) == ("assumed_time:before_visit", "review")
    assert any(n["message"] == "No date for history item 'CHF'; assumed to be from before this visit. Please confirm."
               for n in rec.notes)
    assert dx.loc["rn:diagnoses:history:1"].concept_id == "afib"    # "h/o afib" in a history list: fine
    assert dx.loc["rn:diagnoses:history:2"].recorded_time == T("2020-01-01 23:59:59")   # date only: end of day (training rule)
    pv = dx.loc["rn:diagnoses:prior:0"]
    assert (pv.dx_role, pv.encounter_id, pv.dx_group) == ("final_principal", "__prior_0__", "pneumonia")
    p = rec.provenance
    assert ((p.method == "assumed_time:check_time") & (p.status == "auto")).sum() >= 6


def test_labs_vitals_values(rec):
    labs = rec.tables["labs"].set_index("lab_code")
    assert labs.loc["wbc", "value"] == 12.3 and labs.loc["wbc", "abnormal_flag"] == "high"
    trop = labs.loc["troponin"]
    assert pd.isna(trop.value) and pd.isna(trop.result_time)          # pending: not a result
    assert labs.loc["bnp", "value"] == 50 and labs.loc["bnp", "result_time"] == T(CHECK) - pd.Timedelta(seconds=1)
    assert abs(labs.loc["glucose", "value"] - 100.9) < 0.1            # "gluc" + mmol/L
    assert "zinc" not in set(rec.tables["labs"]["lab_code"])
    v = rec.tables["vitals"].set_index("row_id")
    assert pd.isna(v.loc["rn:vitals:0", "value"])                     # HR 400
    assert v.loc["rn:vitals:1:sbp", "value"] == 120 and v.loc["rn:vitals:1:dbp", "value"] == 80
    assert abs(v.loc["rn:vitals:2", "value"] - 38.44) < 0.01 and abs(v.loc["rn:vitals:3", "value"] - 68.04) < 0.01


def test_meds_allergies_complications(rec):
    m = rec.tables["medications"]
    assert list(m.drug_name) == ["furosemide", "metoprolol", "xyzzy"]
    assert list(m.drug_class) == ["diuretic", "beta_blocker", "other"]
    a = rec.tables["allergies"]
    assert list(a.allergen) == ["penicillin"]                          # NKDA creates no row
    assert set(m.encounter_id) == {"__current__"}                      # home meds: this visit's med rec
    assert rec.tables["complications"].iloc[0].complication == "fall"


def test_notes_are_rn_friendly_and_schema_valid(rec):
    for n in rec.notes:
        NormalizationNote(**n)
    by = {n["field"]: n for n in rec.notes}
    assert by["vitals[0].value"]["message"].startswith("implausible: HR 400")
    assert "No time given for 'WBC'" not in " ".join(n["message"] for n in rec.notes)   # WBC had a time
    assert any(n["message"] == "No time given for 'Lasix'; treated as current." for n in rec.notes)
    assert by["labs[4].name"]["status"] == "unmapped"
    assert by["demographics.birth_date"]["status"] == "review"       # 03/04/1950 ambiguous
    assert rec.needs_confirmation and rec.heavy_normalization


def test_clean_entry_is_not_heavy_and_hint_resolves_dates():
    e = RNEntry(proposed_diagnosis="pneumonia", demographics={"birth_date": "1950-03-04", "sex": "female"},
                current_visit={"arrival_time": "2025-03-04 13:20", "chief_complaint": "fever"},
                labs=[{"name": "wbc", "value": "15.2", "unit": "10^3/uL", "result_time": "2025-03-04 14:00"}],
                vitals=[{"measure": "hr", "value": "110", "time": "2025-03-04 13:30"}]).model_dump()
    r = normalize_record(e, "2025-03-04 15:00")
    assert not r.heavy_normalization and r.proposed.status == "auto" and not r.needs_confirmation
    e2 = RNEntry(proposed_diagnosis="PE", demographics={"birth_date": "03/04/1950"}).model_dump()
    assert normalize_record(e2, "2025-03-04 15:00", "DMY").tables["patients"].iloc[0].birth_date == T("1950-04-03")


def test_rule_out_proposed_diagnosis_needs_confirmation():
    r = normalize_record(RNEntry(proposed_diagnosis="r/o PE").model_dump(), CHECK)
    assert r.proposed.group == "pulmonary_embolism" and r.proposed.status == "review"
    assert r.needs_confirmation


def test_unmapped_proposed_diagnosis_is_kept_as_text():
    r = normalize_record(RNEntry(proposed_diagnosis="qwerty blah").model_dump(), CHECK)
    row = r.tables["diagnoses"].iloc[0]
    assert row.dx_text == "qwerty blah" and pd.isna(row.dx_group) and r.proposed.status == "unmapped"


def test_default_check_time_is_now_and_record_is_fast():
    warm_up()
    t = time.perf_counter()
    r = normalize_record(messy_entry(), None)
    assert time.perf_counter() - t < 0.3
    assert abs((r.check_time - pd.Timestamp.now(tz="America/New_York").tz_localize(None)).total_seconds()) < 120


@pytest.mark.parametrize("req,normalized,status,warning", [
    ({"kind": "date", "value": "03/04/2025"}, "2025-03-04", "review", "ambiguous date"),
    ({"kind": "date", "value": "03/04/2025", "date_format_hint": "DMY"}, "2025-04-03", "auto", None),
    ({"kind": "dx", "value": "cirhosis"}, "cirrhosis", "review", None),
    ({"kind": "dx", "value": "CHF (I50.9)"}, "heart_failure_unspecified", "auto", None),
    ({"kind": "med", "value": "Lasix"}, "furosemide", "auto", None),
    ({"kind": "lab_name", "value": "trop"}, "troponin", "auto", None),
    ({"kind": "lab_value", "value": "5.6", "unit": "mmol/L", "context": "glucose"}, "100.9", "auto", None),
    ({"kind": "vital", "value": "400", "context": "HR"}, None, "unmapped", "implausible: HR 400"),
    ({"kind": "vital", "value": "101.2", "unit": "F", "context": "temp"}, "38.44", "auto", None),
    ({"kind": "vital", "value": "120/80", "context": "BP"}, "sbp=120;dbp=80", "auto", None),
    ({"kind": "allergen", "value": "PCN"}, "penicillins", "auto", None),
    ({"kind": "category", "value": "F", "context": "sex"}, "female", "auto", None),
    ({"kind": "category", "value": "passed out", "context": "chief_complaint"}, "syncope", "auto", None),
])
def test_preview(req, normalized, status, warning):
    NormalizePreviewRequest(**req)
    out = preview(req)
    NormalizePreviewResponse(**out)
    assert out["status"] == status, out
    if normalized is not None:
        assert out["normalized"] == normalized, out
    if warning:
        assert warning in out["warnings"], out


def test_preview_candidates_for_typos():
    out = preview({"kind": "med", "value": "metformn"})
    assert out["candidates"] and out["candidates"][0]["concept_id"] == "metformin"


def test_history_echo_of_the_proposed_diagnosis_is_not_used_unless_dated_before_the_visit():
    """A history item in the proposed group could describe THIS visit (the proposal echoed back): undated or
    same-day items are dropped with a review note; an item clearly dated before the visit is used."""
    r = normalize_record(RNEntry(proposed_diagnosis="CHF exac", current_visit={"arrival_time": "2025-03-04 13:00"},
                                 history=[{"diagnosis": "CHF"}, {"diagnosis": "HTN", "recorded_time": "2019-05-01"},
                                          {"diagnosis": "heart failure", "recorded_time": "2025-03-04"},
                                          {"diagnosis": "CHF", "recorded_time": "2021-06-01"}]
                                 ).model_dump(), CHECK)
    dropped = [n for n in r.notes if n["method"] == "history_echo_not_used"]
    assert [n["field"] for n in dropped] == ["history[0].diagnosis", "history[2].diagnosis"]
    assert all(n["status"] == "review" for n in dropped)
    used = [n for n in r.notes if n["method"] == "history_echo"]
    assert [n["field"] for n in used] == ["history[3].diagnosis"]
    dx = r.tables["diagnoses"].set_index("row_id")
    assert "rn:diagnoses:history:0" not in dx.index and "rn:diagnoses:history:2" not in dx.index
    assert dx.loc["rn:diagnoses:history:1", "recorded_time"] == T("2019-05-01 23:59:59")
    assert dx.loc["rn:diagnoses:history:3", "recorded_time"] == T("2021-06-01 23:59:59")


def test_complications_current_vs_prior():
    r = normalize_record(RNEntry(
        proposed_diagnosis="sepsis", current_visit={"arrival_time": "2025-03-04 13:00"},
        prior_visits=[{"visit_type": "inpatient", "start": "2025-01-10", "end": "2025-01-15"}],
        complications=[{"description": "delirium", "current_visit": True},
                       {"description": "C diff", "time": "2025-01-12"},
                       {"description": "fall", "time": "2024-06-01"},
                       {"description": "pressure ulcer"}]).model_dump(), CHECK)
    validate_tables(r.tables)
    c = r.tables["complications"].set_index("row_id")
    assert c.loc["rn:complications:0", "encounter_id"] == "__current__"
    assert any(n["method"] == "current_visit_not_used" for n in r.notes)
    assert c.loc["rn:complications:1", "encounter_id"] == "__prior_0__"          # inside the prior stay
    assert pd.isna(c.loc["rn:complications:2", "encounter_id"])                  # no containing RN visit
    assert c.loc["rn:complications:3", "recorded_time"] == T("2025-03-03 13:00")  # undated: before the visit
    p = r.provenance.set_index(["row_id", "field"]).loc[("rn:complications:3", "recorded_time")]
    assert (p.method, p.status) == ("assumed_time:before_visit", "review")


def test_prior_visit_without_end_is_kept():
    r = normalize_record(RNEntry(proposed_diagnosis="PNA", prior_visits=[
        {"visit_type": "ED", "start": "2025-01-10 08:00", "diagnosis": "UTI"}]).model_dump(), CHECK)
    enc = r.tables["encounters"].set_index("encounter_id")
    assert enc.loc["__prior_0__", "end_time"] == T("2025-01-10 08:00")
    note = next(n for n in r.notes if n["field"] == "prior_visits[0].end")
    assert note["method"] == "assumed_time:visit_end" and note["status"] == "review"


def test_partial_bp_string():
    r = normalize_record(RNEntry(proposed_diagnosis="PE", vitals=[{"measure": "BP", "value": "/77",
                                                                   "time": "2025-03-04 13:00"}]).model_dump(), CHECK)
    v = r.tables["vitals"]
    assert list(v.measure) == ["dbp"] and v.value.iloc[0] == 77
