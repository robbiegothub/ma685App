"""score_against_truth against a small hand-made truth key (format: docs/raw_sources.md)."""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ma685.normalize import normalize_extract, score_against_truth

FIX = Path(__file__).parent / "fixtures" / "raw_two_site"


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    root = tmp_path_factory.mktemp("messy")
    for site in ("site_a", "site_b"):
        shutil.copytree(FIX / site, root / site)
    truth = root / "truth"
    truth.mkdir()
    cols = {"site_a": {"patients.csv": {"pt_id": "patient_id", "DOB": "birth_date", "Gender": "sex",
                                         "Race": "race", "Ethnicity": "ethnicity", "Language": "language",
                                         "Payer": "insurance", "Marital": "marital_status"},
                       "diagnoses.csv": {"Dx": "dx_text", "DxType": "dx_role"}},
            "site_b": {"vitals.csv": {"HeartRate": "hr", "BP": "split:sbp/dbp", "TempUnit": "unit:temp"},
                       "patients.csv": {"pt_age": "age_years"}}}
    (truth / "columns.yaml").write_text(yaml.safe_dump(cols), encoding="utf-8")
    rows = [
        ("site_a", "diagnoses.csv", 1, "dx_group", "heart_failure"),
        ("site_a", "diagnoses.csv", 1, "icd_code", "I509"),
        ("site_a", "diagnoses.csv", 5, "dx_group", "chronic_liver_disease"),       # "cirhosis" (review)
        ("site_a", "diagnoses.csv", 7, "dx_group", "pneumonia"),                   # conflict: ours = HF (review)
        ("site_a", "diagnoses.csv", 9, "dx_group", "liver_decompensation"),
        ("site_b", "diagnoses.csv", 2, "icd_code", "I50.23"),
        ("site_a", "patients.csv", 6, "birth_date", "1980-01-02"),
        ("site_b", "patients.csv", 6, "birth_date", "1966-06-05"),
        ("site_b", "encounters.csv", 3, "start_time", "2023-05-02 10:00:00"),
        ("site_a", "labs.csv", 4, "value", "100.9"),
        ("site_a", "labs.csv", 6, "value", None),                                   # pending
        ("site_a", "vitals.csv", 3, "value", "38.44"),
        ("site_b", "vitals.csv", 1, "sbp", "152"),
        ("site_b", "vitals.csv", 2, "temp", "37.0"),
        ("site_a", "medications.csv", 1, "drug_name", "furosemide"),
        ("site_a", "labs.csv", 11, "lab_code", "zinc"),                             # not in the contract: unmapped
    ]
    pd.DataFrame(rows, columns=["site", "file", "line", "field", "true_value"]).to_parquet(truth / "values.parquet")
    pd.DataFrame({"group_id": ["g1", "g1", "g2", "g2"], "site": ["site_a", "site_b", "site_a", "site_b"],
                  "patient_id": ["A007", "B002", "A004", "B004"]}).to_csv(truth / "duplicates.csv", index=False)
    load = normalize_extract(root, auto_confirm=True)
    return load, score_against_truth(load, truth)


def test_metrics(scored):
    load, res = scored
    assert res["column_map_accuracy"] == 1.0
    assert res["n_values"] == 16
    assert res["auto_precision"] == 1.0                     # every auto value is right
    assert 0 < res["review_rate"] < 0.5 and res["unmapped_rate"] > 0
    assert res["date_accuracy"] == 1.0
    pf = res["per_field"]
    assert pf["diagnoses.dx_group"]["n"] == 4 and pf["diagnoses.dx_group"]["review_rate"] == 0.5
    assert pf["labs.lab_code"]["unmapped_rate"] == 1.0
    assert res["duplicate_recall"] == 0.5                  # A007/B002 found; A004/B004 not (different DOB/race)


def test_accuracy_lands_in_the_report_json(scored, tmp_path):
    load, res = scored
    load.report.write(tmp_path)
    d = json.loads((tmp_path / "normalization_report.json").read_text(encoding="utf-8"))
    assert set(d["accuracy"]) >= {"auto_precision", "review_rate", "unmapped_rate", "column_map_accuracy",
                                  "date_accuracy"}
    assert d["fields"]["diagnoses.dx_group"]["auto_precision"] == 1.0
    k = "site_b.medications.Start"
    assert d["date_ambiguity"][k]["decided_by"] == "undecided" and d["date_ambiguity"][k]["ambiguous_count"] == 3
    assert all(set(x) == {"field", "term", "count"} for x in d["unmapped_terms"])


def test_scorer_detects_errors(scored):
    load, _ = scored
    truth = Path(load.report.source) / "truth"
    bad = pd.read_parquet(truth / "values.parquet")
    bad.loc[bad.field == "drug_name", "true_value"] = "bumetanide"
    other = truth.parent / "truth_bad"
    other.mkdir(exist_ok=True)
    bad.to_parquet(other / "values.parquet")
    res = score_against_truth(load, other)
    assert res["auto_precision"] < 1.0 and res["per_field"]["medications.drug_name"]["accuracy"] == 0.0
