"""Patient-file upload (frontend/upload.py): CSV and JSON -> a validated RNEntry that fills the form."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from frontend import entry as E  # noqa: E402
from frontend import upload as U  # noqa: E402
from ma685.api.dx_schemas import RNEntry  # noqa: E402

EXAMPLES = [ex["id"] for ex in E.list_examples()]


@pytest.mark.parametrize("example", EXAMPLES)
def test_csv_round_trip_is_exact(example):
    ent, settings = E.load_example(example)
    want = RNEntry.model_validate(ent).model_dump()
    got, s, msgs = U.parse_upload("patient.csv", U.entry_to_csv(want, settings).encode())
    assert got == want and msgs == []
    assert s == {k: v for k, v in settings.items() if v}


@pytest.mark.parametrize("example", EXAMPLES)
def test_json_entry_and_full_request_both_load(example):
    ent, settings = E.load_example(example)
    want = RNEntry.model_validate(ent).model_dump()
    got, s, _ = U.parse_upload("p.json", json.dumps(ent).encode())               # "Save entry (JSON)" file
    assert got == want and s == {}
    got, s, _ = U.parse_upload("p.json", json.dumps({"entry": ent, **settings}).encode())   # API request
    assert got == want and s["date_format_hint"] == "MDY"


def test_messy_csv_rows_are_kept_as_typed_and_bad_rows_listed():
    text = "\n".join([
        "Section;Name;Value;Unit;Time;Detail",                     # semicolons, capitalised header
        "settings;date_format;dmy;;;",
        "demographic;sex;F;;;",
        "Visit;chief complaint;SOB;;;",
        "proposed;;CHF exac;;;",
        "lab;trop;0.04;ng/mL;04/03/2025 14:00;",
        "vital;BP;150/95;mmHg;;",
        "meds;Lasix;;;;home",
        "allergy;PCN;hives;;;mod",
        "complication;spont bact peritonitis;;;2024-08-02;current",
        "prior visit;inpt;ascites;;2024-08-01;2024-08-06",
        "labs;;12;;;",                                               # no name
        "imaging;CXR;clear;;;",                                      # unknown section
        "demographics;height;170;;;",                                # unknown field
        ";;;;;",                                                     # blank
    ])
    entry, settings, msgs = U.parse_upload("p.csv", text.encode("utf-8-sig"))
    assert settings == {"date_format_hint": "DMY"}
    assert entry["proposed_diagnosis"] == "CHF exac" and entry["current_visit"]["chief_complaint"] == "SOB"
    assert entry["labs"][0] == {"name": "trop", "value": "0.04", "unit": "ng/mL", "result_time": "04/03/2025 14:00",
                                "order_time": None}
    assert entry["vitals"][0]["value"] == "150/95" and entry["medications"][0]["source"] == "home"
    assert entry["allergies"][0] == {"allergen": "PCN", "reaction": "hives", "severity": "mod", "recorded_time": None}
    assert entry["complications"][0]["current_visit"] is True
    assert entry["prior_visits"][0] == {"visit_type": "inpt", "start": "2024-08-01", "end": "2024-08-06",
                                        "diagnosis": "ascites"}
    assert [m.split(":")[0] for m in msgs] == ["Row 12 skipped", "Row 13 skipped", "Row 14 skipped"]


def test_missing_proposed_diagnosis_still_loads_with_a_note():
    entry, _, msgs = U.parse_upload("p.csv", b"section,name,value\ndemographics,sex,male\n")
    assert entry["proposed_diagnosis"] == "" and any("no proposed diagnosis" in m for m in msgs)


@pytest.mark.parametrize("name,data,match", [
    ("p.xlsx", b"PK\x03\x04", "Upload a .csv or .json"),
    ("p.csv", b"", "empty"),
    ("p.csv", b"name,value\nsex,male\n", "'section' column"),
    ("p.csv", b"section,name,value\nimaging,CXR,clear\n", "No usable rows"),
    ("p.json", b"{not json", "could not be read"),
    ("p.json", b"[1, 2]", "not a list"),
    ("p.json", json.dumps({"proposed_diagnosis": "CHF", "labs": [{"name": "WBC"}]}).encode(), "labs.0.value"),
    ("p.json", json.dumps({"proposed_diagnosis": "CHF", "ssn": "x"}).encode(), "ssn"),
])
def test_unusable_files_give_a_clear_reason(name, data, match):
    with pytest.raises(U.UploadError, match=match):
        U.parse_upload(name, data)


def test_row_limit():
    rows = "section,name,value\n" + "vitals,HR,80\n" * (U.MAX_ROWS + 1)
    with pytest.raises(U.UploadError, match="limit"):
        U.parse_upload("p.csv", rows.encode())
