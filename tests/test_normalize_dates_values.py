"""Dates (per-column MDY/DMY inference, tz, written months) and values (units, censoring, BP, ranges)."""
import math

import pandas as pd
import pytest

from ma685.normalize import convert, infer_column_format, parse_column, parse_date, parse_value, split_bp
from ma685.normalize.values import canon_unit

T = pd.Timestamp


# ---------------------------------------------------------------------------------------------- dates
@pytest.mark.parametrize("raw,expected,method", [
    ("2023-03-12", T("2023-03-12"), "iso"),
    ("2023-03-12 14:05", T("2023-03-12 14:05"), "iso"),
    ("2023-03-12T14:05:30", T("2023-03-12 14:05:30"), "iso"),
    ("12 Mar 2023 14:05", T("2023-03-12 14:05"), "written_month"),
    ("March 12, 2023 2:05 PM", T("2023-03-12 14:05"), "written_month"),
    ("Mar 4 2025", T("2025-03-04"), "written_month"),
    ("13/04/2025", T("2025-04-13"), "date_format:%d/%m/%Y"),
    ("04/13/2025 08:30", T("2025-04-13 08:30"), "date_format:%m/%d/%Y %H:%M"),
    ("20230312", T("2023-03-12"), "compact_ymd"),
])
def test_parse_date_formats(raw, expected, method):
    ts, m, c, w = parse_date(raw)
    assert ts == expected and m == method and c >= 0.92


def test_timezone_offsets_become_local_naive():
    # 14:05 at UTC-05:00 = 19:05 UTC = 15:05 EDT (DST started that morning in New York)
    ts, m, c, _ = parse_date("2023-03-12T14:05:00-05:00")
    assert ts == T("2023-03-12 15:05") and ts.tzinfo is None and m == "iso+tz"
    assert parse_date("2023-07-01T12:00:00Z")[0] == T("2023-07-01 08:00")
    assert parse_date("2023-01-15 12:00:00+0000")[0] == T("2023-01-15 07:00")


def test_ambiguous_single_value_needs_hint():
    ts, m, c, w = parse_date("03/04/2025")
    assert m.startswith("date_ambiguous") and c < 0.92 and any("ambiguous" in x for x in w)
    assert parse_date("03/04/2025", hint="DMY")[0] == T("2025-04-03")
    assert parse_date("03/04/2025", hint="MDY")[0] == T("2025-03-04")
    assert parse_date("04/04/2025")[2] == 1.0     # day == month: not ambiguous


def test_missing_and_garbage_dates():
    assert pd.isna(parse_date(None)[0]) and parse_date("")[1] == "missing"
    ts, m, c, w = parse_date("pending")
    assert pd.isna(ts) and c == 0.0
    assert pd.isna(parse_date("2023-02-30")[0])
    assert pd.isna(parse_date("01/01/1700")[0])   # implausible year


def test_ddmm_column_inferred_from_unambiguous_rows():
    col = ["13/01/2023", "25/02/2023 10:00", "03/04/2023", "14/05/2023", "28/06/2023", "30/07/2023",
           "05/06/2023", "16/03/2023"]
    info = infer_column_format(col)
    assert info["order"] == "DMY" and info["decided_by"] == "evidence" and info["ambiguous_count"] == 2
    parsed, info, det = parse_column(col)
    assert parsed[2] == T("2023-04-03") and parsed[6] == T("2023-06-05")
    assert det["03/04/2023"][2] >= 0.92   # resolved by the COLUMN decision -> auto


def test_all_ambiguous_column_is_flagged_not_guessed_row_by_row():
    col = ["01/02/2023", "03/04/2023", "05/06/2023", "07/08/2023"]
    info = infer_column_format(col)
    assert info["order"] is None and info["decided_by"] == "undecided" and info["flagged"]
    parsed, info, det = parse_column(col)
    assert all(det[v][1].startswith("date_ambiguous") and det[v][2] < 0.92 for v in col)   # review
    # an explicit hint decides the column
    assert infer_column_format(col, hint="DMY")["order"] == "DMY"


def test_weak_and_conflicting_evidence():
    weak = ["13/01/2023", "02/03/2023"]
    assert infer_column_format(weak)["decided_by"] == "weak_evidence"
    conflict = ["13/01/2023", "01/13/2023", "02/03/2023"]
    info = infer_column_format(conflict)
    assert info["decided_by"] == "conflicting_evidence" and info["flagged"]


def test_mixed_formats_in_one_column():
    col = ["2023-05-01", "12 Mar 2023", "05/14/2023", "05/15/2023", "05/16/2023", "05/17/2023", "05/18/2023",
           "05/01/2023"]
    parsed, info, det = parse_column(col)
    assert info["order"] == "MDY"
    assert list(parsed[:3]) == [T("2023-05-01"), T("2023-03-12"), T("2023-05-14")]
    assert parsed[7] == T("2023-05-01")


# ---------------------------------------------------------------------------------------------- values
def test_special_lab_values():
    assert parse_value("<0.5")["value"] == 0.5 and parse_value("<0.5")["censored"] == "<"
    assert parse_value(">1000")["censored"] == ">" and parse_value(">1000")["method"] == "censored"
    v = parse_value("12.3 H")
    assert v["value"] == 12.3 and v["flag"] == "high"
    for s in ("pending", "see note", "Cancelled", "TNP"):
        v = parse_value(s)
        assert v["not_result"] and v["value"] is None
    assert parse_value("1,234")["value"] == 1234
    assert parse_value("5.6 mmol/L")["unit_text"] == "mmol/L"
    assert parse_value("positive")["non_numeric"]


def test_unit_conversions():
    c = convert("labs", "glucose", 5.6, "mmol/L")
    assert c["unit"] == "mg/dL" and math.isclose(c["value"], 100.9, abs_tol=0.1) and c["confidence"] == 1.0
    c = convert("labs", "creatinine", 88.42, "umol/L")
    assert math.isclose(c["value"], 1.0, abs_tol=0.01)
    c = convert("vitals", "temp", 101.2, "F")
    assert c["unit"] == "degC" and math.isclose(c["value"], 38.44, abs_tol=0.01)
    c = convert("vitals", "weight", 150, "lbs")
    assert c["unit"] == "kg" and math.isclose(c["value"], 68.04, abs_tol=0.01)
    assert math.isclose(convert("labs", "hgb", 130, "g/L")["value"], 13.0)
    assert math.isclose(convert("labs", "bilirubin", 34.2, "umol/L")["value"], 2.0, abs_tol=0.01)
    for u in ("x10^3/uL", "x10^3/µL", "K/uL", "10*3/uL", "thou/uL", "10^9/L"):
        c = convert("labs", "wbc", 12.0, u)
        assert c["value"] == 12.0 and c["unit"] == "10^3/uL" and c["confidence"] == 1.0, u
        assert canon_unit(u) == "10^3/ul"


def test_high_risk_and_missing_units_go_to_review():
    c = convert("labs", "troponin", 0.04, "ng/mL")
    assert c["value"] == 40 and c["confidence"] < 0.92      # conventional vs hs assay: flag
    c = convert("labs", "d_dimer", 250, "ng/mL DDU")
    assert c["value"] == 500 and c["confidence"] < 0.92
    c = convert("labs", "glucose", 105, None)
    assert c["value"] == 105 and c["method"] == "unit_assumed" and c["confidence"] < 0.92
    c = convert("labs", "glucose", 5.6, None)                 # only plausible as mmol/L
    assert math.isclose(c["value"], 100.9, abs_tol=0.1) and c["confidence"] < 0.92
    c = convert("vitals", "temp", 101.2, None)
    assert math.isclose(c["value"], 38.44, abs_tol=0.01) and c["confidence"] < 0.92
    assert convert("vitals", "hr", 88, None)["confidence"] == 1.0   # implicit unit
    c = convert("labs", "glucose", 5.6, "furlongs")
    assert c["value"] is None and c["unit_status"] == "unknown"


def test_impossible_values_are_na_not_clipped():
    for kind, code, v, u in (("vitals", "hr", 400, None), ("vitals", "temp", 45.5, "C"),
                             ("vitals", "weight", 900, "kg"), ("labs", "potassium", 25, "mmol/L")):
        c = convert(kind, code, v, u)
        assert c["value"] is None and c["implausible"], (code, v)


def test_bp_split():
    assert split_bp("120/80") == (120.0, 80.0, None)
    assert split_bp("120 / 80 mmHg") == (120.0, 80.0, "mmHg")
    assert split_bp("120") == (None, None, None)


@pytest.mark.parametrize("raw,expected,missing", [
    ("2016", "2016-01-01", "month and day"),
    ("03/2016", "2016-03-01", "day"),
    ("Mar 2016", "2016-03-01", "day"),
    ("2016-03", "2016-03-01", "day"),
])
def test_partial_dates_never_borrow_todays_month_or_day(raw, expected, missing):
    """dateutil fills absent parts from today: '2016' used to become <today> 2016 (clock-dependent).
    Partial dates read as the first of the period and go to review."""
    from ma685.normalize import parse_date
    ts, _, conf, warns = parse_date(raw)
    assert ts == pd.Timestamp(expected)
    assert conf <= 0.75 and any(f"partial date: {missing} not given" in w for w in warns)


def test_full_written_dates_are_not_flagged_partial():
    from ma685.normalize import parse_date
    ts, method, conf, warns = parse_date("4 Mar 2025 1:55 PM")
    assert ts == pd.Timestamp("2025-03-04 13:55") and conf >= 0.95 and not warns


def test_date_without_a_year_is_unreadable_not_clock_dependent():
    from ma685.normalize import parse_date
    ts, method, conf, _ = parse_date("March 3")
    assert pd.isna(ts) and conf == 0.0


def test_unit_critical_values_need_a_unit_on_the_rn_path():
    r = convert("labs", "troponin", 0.04, None, require_unit=True)
    assert r["value"] is None and r["unit_status"] == "missing" and r["method"] == "unit_required"
    assert convert("labs", "troponin", 0.04, "ng/mL", require_unit=True)["value"] == 40
    assert convert("labs", "wbc", 12.0, None, require_unit=True)["value"] == 12.0   # other labs: unchanged
    assert convert("labs", "troponin", 9.0, None)["value"] == 9.0                    # extract path: unchanged
