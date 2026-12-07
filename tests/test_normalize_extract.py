"""End to end: a hand-made messy two-site raw extract -> strictly valid contract tables + provenance."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ma685.contract.schemas import PROVENANCE_SCHEMA, validate_tables
from ma685.contract.spec import TABLES
from ma685.normalize import (apply_review_decisions, load_column_map, normalize_extract,
                             write_column_map_proposals)
from ma685.normalize.dates import parse_date, to_iso
from ma685.quality import clean

FIX = Path(__file__).parent / "fixtures" / "raw_two_site"
T = pd.Timestamp


@pytest.fixture(scope="module")
def load():
    return normalize_extract(FIX, auto_confirm=True)


@pytest.fixture(scope="module")
def cleaned(load):
    return clean(dict(load.tables), strict=False)


def _row(load, table, row_id):
    df = load.tables[table]
    r = df[df.row_id == row_id]
    assert len(r) == 1, (table, row_id)
    return r.iloc[0]


def _prov(load, table, row_id, field):
    p = load.provenance
    r = p[(p.table == table) & (p.row_id == row_id) & (p.field == field)]
    return None if r.empty else r.iloc[0]


def test_strictly_valid_after_quality_clean(load, cleaned):
    out, rep = cleaned
    validate_tables(out)                     # strict contract validation
    assert set(load.tables) == set(TABLES)
    assert len(out["patients"]) == 15 and len(out["encounters"]) == 20
    PROVENANCE_SCHEMA.validate(load.provenance)
    assert load.report.auto_confirmed_columns


def test_nothing_dropped_silently(load, cleaned):
    """Every raw line is a contract row, a normalization-quarantined row, or a quality-quarantined row."""
    out, qrep = cleaned
    for site in ("site_a", "site_b"):
        for table in TABLES:
            raw = pd.read_csv(FIX / site / f"{table}.csv", dtype=str)
            bases = {f"{site}:{table}:{i + 1}" for i in range(len(raw))}
            seen = {":".join(r.split(":")[:3]) for r in load.tables[table]["row_id"]}
            q = load.report.quarantined.get(table)
            qs = set() if q is None else {":".join(str(r).split(":")[:3]) for r in q["row_id"]}
            assert bases <= seen | qs, (site, table, sorted(bases - seen - qs))
            assert load.report.rows_in[f"{site}/{table}.csv"] == len(raw)
    for table in TABLES:   # the contract-level cleaner accounts for the rest
        kept = set(out[table]["row_id"])
        qq = qrep.quarantined.get(table)
        qset = set() if qq is None else set(qq["row_id"])
        assert set(load.tables[table]["row_id"]) <= kept | qset, table


def _raw_lookup(load):
    """{(table, row_id, field): raw string} for single-row mappings (excludes split / wide rows)."""
    out = {}
    cm = load.column_map
    for site, tables in cm.sources.items():
        for table in tables:
            fields = cm.fields(site, table)
            raw = pd.read_csv(FIX / site / f"{table}.csv", dtype=str, keep_default_na=False)
            if table == "vitals":
                continue
            for f, col in fields.items():
                if f not in TABLES[table].field_names() or f in ("patient_id", "encounter_id",
                                                                   "linked_ed_encounter_id"):
                    continue
                for i, v in enumerate(raw[col]):
                    if v.strip():
                        out[(table, f"{site}:{table}:{i + 1}", f)] = v.strip()
    return out


def test_provenance_for_every_changed_value(load):
    prov = {(t, r, f) for t, r, f in zip(load.provenance.table, load.provenance.row_id, load.provenance.field)}
    missing = []
    for (table, rid, f), raw in _raw_lookup(load).items():
        df = load.tables[table]
        row = df[df.row_id == rid]
        if row.empty:
            continue   # quarantined (reported)
        val = row.iloc[0][f]
        if pd.isna(val):
            same = False
        elif isinstance(val, pd.Timestamp):
            ts, method, _, _ = parse_date(raw)
            same = method == "iso" and ts == val
        elif isinstance(val, (int, float, np.integer, np.floating)):
            try:
                same = float(raw.replace(",", "")) == float(val)
            except ValueError:
                same = False
        else:
            same = str(val) == raw
        if not same and (table, rid, f) not in prov:
            missing.append((table, rid, f, raw, val))
    assert not missing, missing[:10]


def test_diagnoses(load):
    d = lambda rid: _row(load, "diagnoses", rid)   # noqa: E731
    assert d("site_a:diagnoses:1").concept_id == "heart_failure_unspecified"   # "CHF exac"
    assert d("site_a:diagnoses:1").dx_role == "initial" and d("site_a:diagnoses:1").dx_text == "CHF exac"
    r = d("site_a:diagnoses:5")                                                  # "cirhosis" (problem list)
    assert (r.concept_id, r.dx_group, r.dx_role, r.icd_code) == ("cirrhosis", "chronic_liver_disease",
                                                                 "problem_list", "K7460")
    assert _prov(load, "diagnoses", "site_a:diagnoses:5", "concept_id").status == "review"
    assert _prov(load, "diagnoses", "site_a:diagnoses:6", "concept_id").method == "negation_or_uncertainty"
    assert _prov(load, "diagnoses", "site_a:diagnoses:7", "concept_id").method == "code_text_conflict"
    assert d("site_a:diagnoses:8").concept_id == "liver_failure"
    assert d("site_a:diagnoses:9").concept_id == "esld" and d("site_a:diagnoses:9").dx_role == "final_principal"
    assert d("site_a:diagnoses:10").dx_group == "liver_decompensation"
    unm = d("site_a:diagnoses:14")
    assert pd.isna(unm.concept_id) and unm.dx_text == "asdfgh qwerty" and pd.isna(unm.icd_code)
    assert _prov(load, "diagnoses", "site_a:diagnoses:14", "concept_id").status == "unmapped"
    b1 = d("site_b:diagnoses:1")                                                 # code only "I509"
    assert (b1.icd_code, b1.dx_group, b1.icd_version) == ("I509", "heart_failure", 10) and pd.isna(b1.dx_text)
    assert d("site_b:diagnoses:2").concept_id == "acute_on_chronic_systolic_hf"   # text + I50.23: code wins
    assert d("site_b:diagnoses:3").icd_code == "I10"                              # "i10"
    assert d("site_b:diagnoses:8").dx_group == "pneumonia"                        # "pnuemonia" + J18.9
    assert d("site_a:diagnoses:2").seq_num == 1                                   # derived (no Seq column)
    assert d("site_b:diagnoses:3").seq_num == 2
    assert d("site_a:diagnoses:6").dx_role == "initial"                           # "ED dx"
    assert d("site_a:diagnoses:8").dx_role == "initial"                           # "Admitting"


def test_dates_tz_and_formats(load):
    e = lambda rid: _row(load, "encounters", rid)   # noqa: E731
    assert e("site_a:encounters:1").start_time == T("2023-03-14 09:05")          # MM/DD/YYYY
    assert e("site_b:encounters:1").start_time == T("2023-03-14 09:05")          # ISO with -04:00
    assert e("site_b:encounters:3").start_time == T("2023-05-02 10:00")          # Z -> New York
    assert e("site_b:encounters:1").end_time == T("2023-03-14 18:30")            # written month
    p = lambda rid: _row(load, "patients", rid)   # noqa: E731
    assert p("site_a:patients:6").birth_date == T("1980-01-02")                  # ambiguous, column = MDY
    assert p("site_b:patients:6").birth_date == T("1966-06-05")                  # ambiguous, column = DMY
    assert _row(load, "diagnoses", "site_b:diagnoses:4").recorded_time == T("2023-05-02 15:00")
    da = load.report.date_formats
    assert da["site_b.patients.BirthDate"]["order"] == "DMY"
    flagged = da["site_b.medications.Start"]
    assert flagged["flagged"] and flagged["order"] is None
    assert _prov(load, "medications", "site_b:medications:1", "start_time").status == "review"


def test_labs_values_units_and_pending(load):
    lab = lambda rid: _row(load, "labs", rid)   # noqa: E731
    r = lab("site_a:labs:1")
    assert (r.lab_code, r.value, r.unit, r.abnormal_flag, r.ref_low, r.ref_high) == \
        ("wbc", 12.3, "10^3/uL", "high", 4.0, 11.0)
    assert lab("site_a:labs:3").value == 0.5 and "censored" in _prov(load, "labs", "site_a:labs:3", "value").method
    g = lab("site_a:labs:4")
    assert g.unit == "mg/dL" and abs(g.value - 100.9) < 0.1 and abs(g.ref_low - 70.3) < 0.1
    assert abs(lab("site_a:labs:5").value - 1.0) < 0.01                          # 88 umol/L creatinine
    dd = lab("site_a:labs:6")                                                      # pending
    assert pd.isna(dd.value) and pd.isna(dd.result_time)
    assert _prov(load, "labs", "site_a:labs:6", "result_time").method == "not_resulted"
    assert pd.isna(lab("site_a:labs:7").value) and pd.isna(lab("site_a:labs:7").result_time)  # see note
    assert pd.isna(lab("site_a:labs:8").value)                                     # K 25: impossible
    assert _prov(load, "labs", "site_a:labs:8", "value").method == "implausible_value"
    assert lab("site_a:labs:10").unit == "ratio"
    assert lab("site_b:labs:2").value == 13.0                                      # Hgb 130 g/L
    assert lab("site_b:labs:4").value == 40 and _prov(load, "labs", "site_b:labs:4", "value").status == "review"
    assert _prov(load, "labs", "site_b:labs:9", "unit").method == "unit_assumed"
    q = load.report.quarantined["labs"]
    assert set(q["row_id"]) == {"site_a:labs:11", "site_b:labs:1"}                 # Zinc, NT-proBNP
    assert set(q["_reason"]) == {"lab_name_unmapped"}
    assert load.report.unit_conversions["labs:glucose:mmol/L->mg/dL"] == 1


def test_vitals_long_wide_bp_units(load):
    v = load.tables["vitals"].set_index("row_id")
    assert v.loc["site_a:vitals:2:sbp", "value"] == 148 and v.loc["site_a:vitals:2:dbp", "value"] == 92
    assert abs(v.loc["site_a:vitals:3", "value"] - 38.44) < 0.01                  # 101.2 F
    assert abs(v.loc["site_a:vitals:5", "value"] - 68.04) < 0.01                  # 150 lbs
    assert pd.isna(v.loc["site_a:vitals:6", "value"])                              # HR 400
    assert v.loc["site_b:vitals:1:sbp", "value"] == 152 and v.loc["site_b:vitals:1:hr", "value"] == 118
    assert abs(v.loc["site_b:vitals:2:temp", "value"] - 37.0) < 0.01               # 98.6 F (wide + unit col)
    assert pd.isna(v.loc["site_b:vitals:6:weight", "value"])                       # 900 kg
    assert v.loc["site_a:vitals:9", "source"] == "repeat" and v.loc["site_a:vitals:8", "source"] == "triage"
    assert load.report.impossible_values["vitals:hr"] == 1 and load.report.impossible_values["vitals:weight"] == 1
    assert _prov(load, "vitals", "site_a:vitals:2:sbp", "value").method.startswith("bp_split")
    assert "site_a:vitals:12" in set(load.report.quarantined["vitals"]["row_id"])   # "Glasgow"


def test_meds_allergies_complications(load):
    m = load.tables["medications"].set_index("row_id")
    assert m.loc["site_a:medications:1", "drug_name"] == "furosemide"
    assert m.loc["site_a:medications:2", "drug_class"] == "beta_blocker"
    assert m.loc["site_a:medications:5", "drug_name"] == "piperacillin-tazobactam"
    assert m.loc["site_a:medications:8", "drug_name"] == "xyzzy plus" and \
        m.loc["site_a:medications:8", "drug_class"] == "other"
    assert m.loc["site_b:medications:7", "drug_name"] == "apixaban"
    a = load.tables["allergies"].set_index("row_id")
    assert a.loc["site_a:allergies:1", "allergen"] == "penicillin"
    assert a.loc["site_b:allergies:4", "allergen_type"] == "drug"
    assert set(load.report.quarantined["allergies"]["_reason"]) == {"no_known_allergies"}
    c = load.tables["complications"].set_index("row_id")
    assert c.loc["site_a:complications:2", "complication"] == "fall"
    assert c.loc["site_b:complications:2", "complication"] == "cdiff"


def test_duplicates_flagged_never_merged(load):
    dups = load.report.duplicates
    conf = dups["conflicting_birthdates"]
    assert len(conf) == 1 and conf[0]["patient_id"] == "A003"
    assert "duplicate_patient_id_conflicting" in load.report.quarantine_counts["patients"]
    groups = [set(g["patient_ids"]) for g in dups["possible_duplicate_patients"]]
    assert {"A007", "B002"} in groups
    pids = set(load.tables["patients"]["patient_id"])
    assert {"A007", "B002"} <= pids                                  # not merged


def test_age_only_birthdate_is_derived_with_review(load):
    p = _row(load, "patients", "site_b:patients:4")
    assert p.birth_date.year == 1953
    assert _prov(load, "patients", "site_b:patients:4", "birth_date").status == "review"


def test_report_outputs(load, tmp_path):
    d = load.report.to_dict()
    for k in ("fields", "unmapped_terms", "date_ambiguity", "unit_conversions", "impossible_values", "duplicates",
              "rows_quarantined"):
        assert k in d
    f = d["fields"]["diagnoses.concept_id"]
    assert set(f) >= {"n", "auto", "review", "unmapped", "auto_precision"} and f["n"] == 35
    assert any(t["term"] == "asdfgh qwerty" for t in d["unmapped_terms"])
    md = load.report.to_markdown()
    assert "Date formats per column" in md and "AMBIGUOUS" not in md
    paths = load.write(tmp_path)
    assert paths["review_queue"] == tmp_path / "review_queue.csv"
    rq = pd.read_csv(paths["review_queue"])
    assert {"candidate_1", "candidate_2", "candidate_3"} <= set(rq.columns)
    assert (rq.status.isin(["review", "unmapped"])).all() and len(rq) == len(load.review_queue)
    assert (tmp_path / "normalization_report.json").exists() and (tmp_path / "provenance.parquet").exists()


def test_review_decisions_are_reapplied(tmp_path):
    dec = tmp_path / "decisions.csv"
    dec.write_text("table,row_id,field,raw_value,decision,corrected_value,reviewer,decided_at,note\n"
                   "diagnoses,*,concept_id,cirhosis,confirmed,,rn1,2026-12-01,typo ok\n"
                   "diagnoses,site_a:diagnoses:7,concept_id,pneumonia (I50.9),confirmed,pneumonia_unspecified,"
                   "rn1,2026-12-01,text right\n"
                   "medications,*,drug_name,xyzzy plus,rejected,,rn1,2026-12-01,not a drug\n", encoding="utf-8")
    load = normalize_extract(FIX, auto_confirm=True, decisions_path=dec)
    p = load.provenance.set_index(["table", "row_id", "field"])
    assert p.loc[("diagnoses", "site_a:diagnoses:5", "concept_id"), "status"] == "confirmed"
    assert p.loc[("diagnoses", "site_a:diagnoses:7", "concept_id"), "status"] == "confirmed"
    assert p.loc[("diagnoses", "site_a:diagnoses:7", "concept_id"), "normalized_value"] == "pneumonia_unspecified"
    assert p.loc[("medications", "site_a:medications:8", "drug_name"), "status"] == "rejected"
    assert "site_a:diagnoses:5" not in set(load.review_queue.row_id)
    # the standalone function does the same on any provenance table
    again = apply_review_decisions(normalize_extract(FIX, auto_confirm=True).provenance, dec)
    assert (again.status == "confirmed").sum() == 2 and (again.status == "rejected").sum() == 1


def test_confirmed_column_map_file_path(tmp_path):
    path = write_column_map_proposals(FIX, tmp_path / "cm.yaml", auto_confirm=True)
    cm = load_column_map(path, auto_confirm=True)
    load = normalize_extract(FIX, cm)
    assert len(load.tables["labs"]) == 22


def test_adapter_raw_and_messy_sources(tmp_path):
    from ma685.io.adapter import NormalizedQualityReport, load_raw
    tables, rep = load_raw("synthetic_messy", path=FIX)
    validate_tables(tables)
    assert isinstance(rep, NormalizedQualityReport) and rep.normalization is not None
    rep.write(tmp_path)
    for f in ("quality_report.json", "normalization_report.json", "review_queue.csv", "provenance.parquet"):
        assert (tmp_path / f).exists(), f
    path = write_column_map_proposals(FIX, tmp_path / "cm.yaml")
    from ma685.normalize import ColumnMapError
    with pytest.raises(ColumnMapError):          # real-data path: proposals must be confirmed by a human
        load_raw("raw", path=FIX, column_map=path)


def test_scales_to_larger_extracts(tmp_path):
    """~6,500 lab rows and ~6,000 vital rows across 2 sites in well under a minute."""
    import shutil
    import time
    big = tmp_path / "big"
    shutil.copytree(FIX, big)
    for site, n in (("site_a", 500), ("site_b", 500)):
        for table in ("labs", "vitals"):
            df = pd.read_csv(big / site / f"{table}.csv", dtype=str, keep_default_na=False)
            pd.concat([df] * n, ignore_index=True).to_csv(big / site / f"{table}.csv", index=False)
    t = time.perf_counter()
    load = normalize_extract(big, auto_confirm=True)
    took = time.perf_counter() - t
    assert len(load.tables["labs"]) > 6000 and took < 60, took


def test_date_only_initial_dx_time_is_not_a_cutoff(load):
    """quality.clean: a date-only INITIAL diagnosis time becomes NaT (date_only_anchor); others move to 23:59:59."""
    t = {k: v.copy() for k, v in load.tables.items()}
    dx = t["diagnoses"]
    ini = dx.index[dx.row_id == "site_a:diagnoses:1"][0]
    hist = dx.index[dx.row_id == "site_a:diagnoses:4"][0]
    dx.loc[ini, "recorded_time"] = T("2023-03-14")
    out, rep = clean(t, strict=False)
    o = out["diagnoses"].set_index("row_id")
    assert pd.isna(o.loc["site_a:diagnoses:1", "recorded_time"]) and rep.count("diagnoses", "date_only_anchor") == 1
    assert o.loc["site_a:diagnoses:4", "recorded_time"] == T("2020-01-15 23:59:59")   # history row: end of day
