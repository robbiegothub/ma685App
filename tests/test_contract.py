import pandas as pd
import pandera.errors as pe
import pytest

from ma685.contract import docgen
from ma685.contract.schemas import SCHEMAS, coerce, empty_table, validate_tables
from ma685.contract.spec import TABLES
from ma685.contract.timing import add_known_time


def tiny_tables():
    t = {name: empty_table(name) for name in TABLES}
    t["patients"] = pd.DataFrame({
        "patient_id": ["p1"], "birth_date": [pd.Timestamp("1950-01-01")], "sex": ["female"],
        "race": ["white"], "ethnicity": ["not_hispanic"], "language": ["english"],
        "insurance": ["medicare"], "marital_status": ["married"], "death_time": [pd.NaT],
    })
    t["encounters"] = pd.DataFrame({
        "encounter_id": ["e1"], "patient_id": ["p1"], "encounter_type": ["ed"],
        "start_time": [pd.Timestamp("2022-01-01 10:00")], "end_time": [pd.Timestamp("2022-01-01 16:00")],
        "triage_time": [pd.Timestamp("2022-01-01 10:10")], "acuity": [3], "chief_complaint": ["fever"],
        "ed_disposition": ["discharged"], "admission_type": [None], "discharge_disposition": [None],
        "linked_ed_encounter_id": [None],
    })
    t["diagnoses"] = pd.DataFrame({
        "patient_id": ["p1"], "encounter_id": ["e1"], "icd_code": ["R509"], "icd_version": [10],
        "seq_num": [1], "recorded_time": [pd.NaT], "dx_role": ["final_principal"],
    })
    return {name: coerce(name, df) for name, df in t.items()}


def test_every_table_has_schema_and_known_time_rule():
    for name, t in TABLES.items():
        assert name in SCHEMAS
        assert t.known_time_rule
        assert "patient_id" in t.field_names()


def test_valid_tables_pass():
    validate_tables(tiny_tables())


def test_bad_vocabulary_fails():
    t = tiny_tables()
    t["patients"].loc[0, "sex"] = "F"  # not in contract vocabulary
    with pytest.raises(pe.SchemaErrors):
        validate_tables(t)


def test_undeclared_column_fails():
    t = tiny_tables()
    t["patients"]["ssn"] = ["000"]
    with pytest.raises(pe.SchemaErrors):
        validate_tables(t)


def test_referential_integrity():
    t = tiny_tables()
    t["diagnoses"].loc[0, "encounter_id"] = "nope"
    with pytest.raises(ValueError, match="unknown encounter_id"):
        validate_tables(t)


def test_diagnosis_known_time_falls_back_to_encounter_end_plus_lag():
    t = add_known_time(validate_tables(tiny_tables()), coding_lag_days=2)
    assert t["diagnoses"]["known_time"].iloc[0] == pd.Timestamp("2022-01-03 16:00")


def test_contract_doc_is_up_to_date():
    path = docgen.REPO_ROOT / "docs" / "data_contract.md"
    assert path.read_text(encoding="utf-8") == docgen.render(), "run: python -m ma685 export-contract"
