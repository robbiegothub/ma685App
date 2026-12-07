"""Quality layer: strict validation, lenient cleaning of injected rough-data problems, the report."""
import json

import numpy as np
import pandas as pd
import pandera.errors as pe
import pytest

from ma685.contract.schemas import validate_tables
from ma685.contract.spec import TABLES
from ma685.io.synthetic import generate
from ma685.quality import ISSUES, PHYSIO_RANGES, QualityReport, clean
from ma685.quality.rules import CONTRACT_LAB_UNITS, CONTRACT_VITAL_UNITS

N = 600

# Every category of rough data the generator injects, and where the report must count it.
EXPECTED = {
    "labs": ["unit_converted", "unknown_unit", "implausible_value", "exact_duplicate", "missing_known_time",
             "date_only_time", "result_before_collect", "collect_before_order", "orphan_patient"],
    "vitals": ["unit_converted", "implausible_value", "exact_duplicate", "near_duplicate", "orphan_patient",
               "orphan_encounter"],
    "diagnoses": ["icd_normalized", "exact_duplicate", "date_only_time"],
    "medications": ["date_only_time", "exact_duplicate", "orphan_patient"],
    "allergies": ["date_only_time"],
    "complications": ["date_only_time"],
    "encounters": ["end_before_start", "vocab_mapped"],
    "patients": ["vocab_mapped", "vocab_unmapped", "possible_duplicate_patient"],
}


@pytest.fixture(scope="module")
def dirty():
    return generate(n_patients=N, seed=685, dirty=True)


@pytest.fixture(scope="module")
def cleaned(dirty):
    return clean(dict(dirty), strict=False)


def test_strict_raises_on_dirty(dirty):
    with pytest.raises((pe.SchemaErrors, ValueError)):
        clean(dict(dirty), strict=True)


def test_strict_passes_clean_data():
    t = generate(n_patients=100, seed=1)
    out, rep = clean(t, strict=True)
    assert rep.strict and rep.rows_out == rep.rows_in and not rep.rows_quarantined


def test_lenient_output_validates(cleaned):
    out, rep = cleaned
    validate_tables(out)
    assert isinstance(rep, QualityReport)
    for name in TABLES:
        assert rep.rows_out[name] + rep.rows_quarantined.get(name, 0) <= rep.rows_in[name]


def test_injection_covers_expected_categories(dirty):
    for table, issues in EXPECTED.items():
        for issue in issues:
            assert dirty.injected.get(table, {}).get(issue, 0) > 0, (table, issue)


def test_every_injected_issue_is_reported(dirty, cleaned):
    _, rep = cleaned
    for table, issues in dirty.injected.items():
        for issue, n in issues.items():
            assert issue in ISSUES
            got = rep.count(table, issue)
            assert got > 0, (table, issue)
            assert got >= 0.9 * n, (table, issue, n, got)


def test_units_harmonized(cleaned):
    out, rep = cleaned
    glu = out["labs"][out["labs"].lab_code == "glucose"]
    assert (glu.unit == "mg/dL").all()
    assert glu.value.dropna().between(*PHYSIO_RANGES["labs"]["glucose"]).all()
    assert glu.value.median() > 60  # mmol/L rows were converted, not left at ~5-7
    temp = out["vitals"][out["vitals"].measure == "temp"]
    assert (temp.unit == "degC").all() and temp.value.dropna().between(30, 43).all()
    assert out["labs"].unit.isin(set(CONTRACT_LAB_UNITS.values())).all()
    assert out["vitals"].unit.isin(set(CONTRACT_VITAL_UNITS.values())).all()


def test_implausible_values_nulled_not_clipped(dirty, cleaned):
    out, rep = cleaned
    for name in ("labs", "vitals"):
        key = "lab_code" if name == "labs" else "measure"
        df = out[name]
        lo = df[key].map({k: v[0] for k, v in PHYSIO_RANGES[name].items()})
        hi = df[key].map({k: v[1] for k, v in PHYSIO_RANGES[name].items()})
        v = df.value
        assert not ((v < lo) | (v > hi)).any()
        # clipping would leave values sitting exactly on the bounds
        assert not ((v == lo) & (df[key] == "hr")).any()
    v = out["vitals"]
    assert not (v.value == 400).any()


def test_duplicates_removed(cleaned):
    out, _ = cleaned
    for name in TABLES:
        assert not out[name].duplicated().any(), name
    dx = out["diagnoses"]
    if dx["row_id"].notna().all():
        assert not dx.duplicated("row_id").any()
    else:
        assert not dx.duplicated(["patient_id", "encounter_id", "dx_role", "icd_code"]).any()


def test_icd_codes_normalized(cleaned):
    out, _ = cleaned
    assert out["diagnoses"].icd_code.str.fullmatch(r"[A-Z0-9]+").all()


def test_timestamp_rules_are_conservative(cleaned):
    out, rep = cleaned
    labs = out["labs"]
    assert not (labs.result_time < labs.collect_time).any()
    assert not (labs.collect_time < labs.order_time).any()
    assert labs.result_time.isna().sum() >= rep.count("labs", "missing_known_time") * 0.9  # kept as NaT
    for name, col in (("labs", "result_time"), ("medications", "recorded_time"), ("diagnoses", "recorded_time")):
        s = out[name][col].dropna()
        assert not (s == s.dt.normalize()).any(), name
    shifted = s[(s.dt.hour == 23) & (s.dt.minute == 59) & (s.dt.second == 59)]
    assert len(shifted) > 0
    enc = out["encounters"]
    assert not (enc.end_time < enc.start_time).any()


def test_end_before_start_quarantines_children(dirty, cleaned):
    out, rep = cleaned
    q = rep.quarantined["encounters"]
    bad = set(q.loc[q._reason == "end_before_start", "encounter_id"])
    assert bad
    for name in ("labs", "vitals", "diagnoses", "medications"):
        assert not out[name].encounter_id.isin(bad).any()
    assert sum(rep.count(n, "parent_encounter_quarantined") for n in TABLES) > 0


def test_vocab_mapped_to_contract(dirty, cleaned):
    out, _ = cleaned
    p = out["patients"]
    assert set(p.sex) <= set(next(f for f in TABLES["patients"].fields if f.name == "sex").allowed)
    raw = dirty["patients"].set_index("patient_id")
    fem = raw.index[raw.sex.isin(["F", "Female", "FEMALE "])]
    assert (p.set_index("patient_id").loc[fem, "sex"] == "female").all()
    adv = raw.index[raw.insurance == "Medicare Advantage"]
    assert (p.set_index("patient_id").loc[adv, "insurance"] == "medicare").all()
    sp = raw.index[raw.language == "spanish "]
    assert (p.set_index("patient_id").loc[sp, "language"] == "spanish").all()


def test_possible_duplicate_patients_flagged_not_merged(dirty, cleaned):
    out, rep = cleaned
    injected_ids = set(dirty["patients"].patient_id) - set(generate(n_patients=N, seed=685)["patients"].patient_id)
    assert injected_ids
    flagged = {pid for g in rep.possible_duplicate_patients for pid in g["patient_ids"]}
    assert injected_ids <= flagged
    assert injected_ids <= set(out["patients"].patient_id)  # not merged away


def test_report_serializes_and_writes(cleaned, tmp_path):
    _, rep = cleaned
    d = json.loads(rep.to_json())
    assert d["counts"] and d["rows_in"] and d["issue_definitions"]
    path = rep.write(tmp_path)
    assert path.exists()
    for name in rep.quarantined:
        q = pd.read_parquet(tmp_path / f"quarantine_{name}.parquet")
        assert "_reason" in q and len(q) == rep.rows_quarantined[name]


def test_clean_data_lenient_changes_nothing():
    t = generate(n_patients=150, seed=2)
    out, rep = clean(t, strict=False)
    assert not rep.rows_quarantined
    for name in TABLES:
        assert len(out[name]) == len(t[name])
    allowed_issues = {"missing_known_time", "possible_duplicate_patient"}
    assert {i for c in rep.counts.values() for i in c} <= allowed_issues


def test_lenient_handles_missing_tables_and_columns():
    t = dict(generate(n_patients=40, seed=8))
    t.pop("allergies")
    t["patients"] = t["patients"].assign(ssn="000").drop(columns=["marital_status"])
    out, rep = clean(t, strict=False)
    validate_tables(out)
    assert rep.count("allergies", "missing_table") == 1
    assert rep.count("patients", "undeclared_column") == 1
    assert rep.count("patients", "missing_column") == 1
    assert (out["patients"].marital_status == "unknown").all()
