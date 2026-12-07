"""Column-name mapping: proposals, confirmation, loud failure on unmapped required fields."""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ma685.normalize import (ColumnMapError, load_column_map, suggest_column_map,
                             write_column_map_proposals)

FIX = Path(__file__).parent / "fixtures" / "raw_two_site"


def _write(dirpath: Path, name: str, df: pd.DataFrame):
    dirpath.mkdir(parents=True, exist_ok=True)
    df.to_csv(dirpath / name, index=False)


@pytest.fixture(scope="module")
def proposals():
    return suggest_column_map(FIX)


def _fields(p, site, table):
    return {c: v["field"] for c, v in p["sources"][site][table]["columns"].items()}


def test_fixture_columns_map_correctly(proposals):
    a = _fields(proposals, "site_a", "patients")
    assert a["pt_id"] == "patient_id" and a["DOB"] == "birth_date" and a["Gender"] == "sex" and \
        a["Payer"] == "insurance"
    assert _fields(proposals, "site_b", "patients")["pt_age"] == "age_years"
    assert _fields(proposals, "site_a", "diagnoses")["Dx"] == "dx_text"
    assert _fields(proposals, "site_a", "diagnoses")["DxType"] == "dx_role"
    assert _fields(proposals, "site_b", "diagnoses")["ICD10"] == "icd_code"
    assert _fields(proposals, "site_a", "labs")["ResultDT"] == "result_time"
    assert _fields(proposals, "site_a", "labs")["Lab Result"] == "value"
    w = _fields(proposals, "site_b", "vitals")
    assert w["HeartRate"] == "hr" and w["BP"] == "split:sbp/dbp" and w["TempUnit"] == "unit:temp"
    assert proposals["sources"]["site_b"]["vitals"]["layout"] == "wide"
    assert proposals["sources"]["site_a"]["vitals"]["layout"] == "long"
    for site in proposals["sources"].values():
        for entry in site.values():
            for v in entry["columns"].values():
                assert v["status"] in ("proposed", "ignored")   # never confirmed without a human


def test_per_column_date_formats_detected(proposals):
    assert proposals["sources"]["site_a"]["patients"]["date_formats"]["DOB"] == "%m/%d/%Y"
    assert proposals["sources"]["site_b"]["diagnoses"]["date_formats"]["Recorded"] == "%d/%m/%Y %H:%M"
    assert proposals["sources"]["site_b"]["encounters"]["date_formats"]["Start"] == "ISO8601"
    assert proposals["sources"]["site_b"]["medications"]["date_formats"]["Start"] == "AMBIGUOUS"


def test_fuzzy_names_with_typos_and_value_checks(tmp_path):
    site = tmp_path / "x" / "site_c"
    _write(site, "patients.csv", pd.DataFrame({"PtIdent": ["p1", "p2"], "pt_age": ["67", "45"],
                                               "Gendr": ["F", "M"], "DateOfBrth": ["1950-01-02", "1970-03-04"]}))
    _write(site, "vitals.csv", pd.DataFrame({"PtIdent": ["p1"], "VisitNo": ["v1"], "HeartRte": ["88"],
                                             "BloodPress": ["120/80"], "ObsTime": ["2023-01-01 10:00"]}))
    p = suggest_column_map(tmp_path / "x")
    f = _fields(p, "site_c", "patients")
    assert f["pt_age"] == "age_years" and f["Gendr"] == "sex" and f["DateOfBrth"] == "birth_date"
    v = _fields(p, "site_c", "vitals")
    assert v["HeartRte"] == "hr" and v["BloodPress"] == "split:sbp/dbp"


def test_proposals_must_be_confirmed(tmp_path):
    path = write_column_map_proposals(FIX, tmp_path / "column_map.yaml")
    text = path.read_text(encoding="utf-8")
    assert "status: proposed" in text and "status: confirmed" not in text
    with pytest.raises(ColumnMapError) as e:
        load_column_map(path)
    msg = str(e.value)
    # every missing REQUIRED field is listed, per site and table
    for needle in ("site_a/patients: required field patient_id", "site_b/encounters: required field start_time",
                   "site_a/labs: required field lab_code", "site_b/diagnoses: required field dx_role"):
        assert needle in msg, needle
    cm = load_column_map(path, auto_confirm=True)   # synthetic/demo only
    assert cm.auto_confirmed and cm.fields("site_a", "labs")["lab_code"] == "LabName"


def test_unmapped_required_column_fails_loudly(tmp_path):
    data = yaml.safe_load(write_column_map_proposals(FIX, tmp_path / "cm.yaml", auto_confirm=True)
                          .read_text(encoding="utf-8"))
    cols = data["sources"]["site_b"]["labs"]["columns"]
    cols["Test"]["status"] = "ignored"          # a human rejected the lab-name proposal
    data["sources"]["site_a"]["encounters"]["columns"]["ArrivalDT"]["field"] = None
    with pytest.raises(ColumnMapError) as e:
        load_column_map(data)
    msg = str(e.value)
    assert "site_b/labs: required field lab_code" in msg and "site_a/encounters: required field start_time" in msg


def test_confirmed_entries_survive_regeneration(tmp_path):
    path = tmp_path / "cm.yaml"
    write_column_map_proposals(FIX, path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["sources"]["site_a"]["labs"]["columns"]["LabName"]["status"] = "confirmed"
    data["sources"]["site_a"]["labs"]["columns"]["LabName"]["field"] = "lab_code"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    write_column_map_proposals(FIX, path)
    again = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert again["sources"]["site_a"]["labs"]["columns"]["LabName"]["status"] == "confirmed"


def test_constants_satisfy_required_fields(tmp_path):
    site = tmp_path / "x" / "site_d"
    _write(site, "diagnoses.csv", pd.DataFrame({"MRN": ["p1"], "Problem": ["CHF"]}))
    p = suggest_column_map(tmp_path / "x")
    with pytest.raises(ColumnMapError, match="dx_role"):
        load_column_map(p, auto_confirm=True)
    p["sources"]["site_d"]["diagnoses"]["constants"] = {"dx_role": "problem_list"}
    cm = load_column_map(p, auto_confirm=True)
    assert cm.constants("site_d", "diagnoses") == {"dx_role": "problem_list"}
