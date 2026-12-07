"""Synthetic generator: contract validity, determinism, prevalence, timing and canary leakage rows."""
import json

import numpy as np
import pandas as pd
import pandera.errors as pe
import pytest

from ma685.contract.schemas import validate_tables
from ma685.contract.spec import TABLES
from ma685.io.adapter import load_raw
from ma685.io.synthetic import generate
from ma685.io import synthetic as synth_mod

N = 800


@pytest.fixture(scope="module")
def tables():
    return generate(n_patients=N, seed=685)


def ed_index(t):
    """ed_admit_triage index rows: ED visits, excluding died/LWBS (config/tasks.yaml)."""
    enc = t["encounters"]
    ed = enc[(enc.encounter_type == "ed") & ~enc.ed_disposition.isin(["died", "left_without_being_seen"])].copy()
    ed["cutoff"] = ed.triage_time.fillna(ed.start_time) + pd.Timedelta(minutes=60)
    ed["y"] = ed.ed_disposition == "admitted"
    return ed


def readmit_index(t):
    """readmit30_discharge index rows with label, after the task's exclusions."""
    enc = t["encounters"]
    data_end = enc.start_time.max()
    ip = enc[enc.encounter_type == "inpatient"]
    idx = ip[ip.end_time.notna() & ~ip.discharge_disposition.isin(["died", "hospice", "transfer", "ama"])]
    nonel = ip[ip.admission_type != "elective"][["patient_id", "start_time"]]
    m = idx[["encounter_id", "patient_id", "end_time"]].merge(nonel, on="patient_id", how="left")
    m["hit"] = (m.start_time > m.end_time) & (m.start_time <= m.end_time + pd.Timedelta(days=30))
    idx = idx.set_index("encounter_id")
    idx["y"] = m.groupby("encounter_id").hit.any()
    death = idx.patient_id.map(t["patients"].set_index("patient_id").death_time)
    complete = idx.end_time + pd.Timedelta(days=30) <= data_end
    died = death.notna() & (death <= idx.end_time + pd.Timedelta(days=30)) & ~idx.y
    return idx[complete & ~died]


def test_clean_output_validates_strictly(tables):
    out = validate_tables(tables)
    assert set(out) == set(TABLES)
    for name, df in tables.items():
        assert list(df.columns) == TABLES[name].field_names()
        assert len(df) > 0, name


def test_deterministic_for_seed():
    a = generate(n_patients=150, seed=3)
    b = generate(n_patients=150, seed=3)
    c = generate(n_patients=150, seed=4)
    for name in TABLES:
        pd.testing.assert_frame_equal(a[name], b[name])
    assert not a["labs"]["value"].equals(c["labs"]["value"])


def test_volumes_and_mix(tables):
    enc = tables["encounters"]
    per_pt = enc.encounter_type.value_counts() / N
    assert 2.2 <= per_pt["ed"] <= 4.0           # ~15k ED visits per 5k patients
    assert 0.6 <= per_pt["inpatient"] <= 1.1    # ~4k admissions per 5k patients
    assert per_pt["outpatient"] > 0.5
    ip = enc[enc.encounter_type == "inpatient"]
    assert ip.linked_ed_encounter_id.notna().mean() > 0.7       # most admissions come through the ED
    assert (ip.admission_type == "elective").sum() > 0
    linked = enc.set_index("encounter_id").loc[ip.linked_ed_encounter_id.dropna()]
    assert (linked.ed_disposition == "admitted").all()
    assert tables["patients"].birth_date.isna().mean() < 0.03


def test_prevalence_in_target_range(tables):
    ed = ed_index(tables)
    assert 0.19 <= ed.y.mean() <= 0.31, ed.y.mean()
    ra = readmit_index(tables)
    assert len(ra) > 200
    assert 0.08 <= ra.y.mean() <= 0.20, ra.y.mean()


def test_realistic_timing(tables):
    enc = tables["encounters"]
    ed = enc[enc.encounter_type == "ed"]
    tri_min = (ed.triage_time - ed.start_time).dt.total_seconds() / 60
    assert tri_min.between(5, 30).all()
    los_h = (ed.end_time - ed.start_time).dt.total_seconds() / 3600
    assert los_h.between(0.99, 10.1).all()  # deaths/LWBS can leave after ~1 h; others 2-10 h
    assert los_h[ed.ed_disposition.isin(["admitted", "discharged"])].between(2, 10).all()
    ip = enc[(enc.encounter_type == "inpatient") & enc.end_time.notna()]
    los_d = (ip.end_time - ip.start_time).dt.total_seconds() / 86400
    assert los_d.min() >= 0.5 and los_d.max() <= 16.5
    labs = tables["labs"]
    ok = labs.order_time.notna() & labs.collect_time.notna() & labs.result_time.notna()
    l = labs[ok]
    assert (l.order_time <= l.collect_time).all() and (l.collect_time <= l.result_time).all()
    # discharge meds recorded shortly BEFORE discharge
    md = tables["medications"].merge(enc[["encounter_id", "end_time"]].rename(columns={"end_time": "enc_end"}),
                                     on="encounter_id")
    dc = md[(md.source == "discharge") & md.recorded_time.notna()]
    gap_h = (dc.enc_end - dc.recorded_time).dt.total_seconds() / 3600
    assert gap_h.between(0, 4.01).all()


def test_triage_labs_straddle_the_ed_cutoff(tables):
    ed = ed_index(tables)[["encounter_id", "cutoff"]]
    tl = tables["labs"].merge(ed, on="encounter_id")
    tl = tl[(tl.lab_context == "triage") & tl.result_time.notna()]
    before = (tl.result_time < tl.cutoff).mean()
    assert 0.3 < before < 0.99  # most, not all, triage labs are available at the cutoff


def test_low_acuity_visits_often_have_no_labs(tables):
    ed = ed_index(tables)
    has_lab = ed.encounter_id.isin(tables["labs"].encounter_id)
    assert has_lab[ed.acuity == 5].mean() < has_lab[ed.acuity <= 2].mean() - 0.3


def test_canary_rows_exist_and_leak_the_label(tables):
    ed = ed_index(tables)[["encounter_id", "cutoff", "y"]]
    labs = tables["labs"].merge(ed, on="encounter_id")
    late = labs[labs.result_time >= labs.cutoff]
    vit = tables["vitals"].merge(ed, on="encounter_id")
    late_v = vit[vit.charttime >= vit.cutoff]
    assert len(late) > 100 and len(late_v) > 100
    lac = late[late.lab_code == "lactate"]
    assert lac[lac.y].value.median() > 2.5 * lac[~lac.y].value.median()
    hr = late_v[late_v.measure == "hr"]
    assert hr[hr.y].value.mean() - hr[~hr.y].value.mean() > 15
    # the same measurements BEFORE the cutoff carry a much weaker signal
    early = labs[(labs.result_time < labs.cutoff) & (labs.lab_code == "lactate")]
    assert early[early.y].value.median() < 2.0 * early[~early.y].value.median()


def test_known_time_columns_never_exactly_midnight(tables):
    for name, col in (("labs", "result_time"), ("vitals", "charttime"), ("medications", "recorded_time"),
                      ("diagnoses", "recorded_time"), ("allergies", "recorded_time")):
        s = tables[name][col].dropna()
        assert not (s == s.dt.normalize()).any(), name


def test_dirty_data_fails_strict_and_logs_injections():
    d = generate(n_patients=200, seed=5, dirty=True)
    assert d.injected and all(n > 0 for issues in d.injected.values() for n in issues.values())
    with pytest.raises((pe.SchemaErrors, ValueError)):
        validate_tables(d)


def test_cli_writes_parquet_and_manifest(tmp_path):
    synth_mod._gen.main(["--n-patients", "60", "--seed", "1", "--out", str(tmp_path)])
    for name in TABLES:
        assert (tmp_path / f"{name}.parquet").exists()
    man = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert man["params"]["n_patients"] == 60
    back = {n: pd.read_parquet(tmp_path / f"{n}.parquet") for n in TABLES}
    validate_tables(back)


def test_adapter_synthetic_and_stubs(tmp_path, monkeypatch):
    t, rep = load_raw("synthetic", n_patients=80, seed=2, path=tmp_path)  # empty dir -> generated in memory
    assert rep.strict and set(t) == set(TABLES)
    t2, rep2 = load_raw("synthetic", n_patients=80, seed=2, dirty=True, path=tmp_path)
    assert not rep2.strict and rep2.rows_quarantined
    validate_tables(t2)
    # parquet is used when the manifest matches the requested parameters
    synth_mod.write_tables(generate(n_patients=50, seed=9), tmp_path)
    t3, _ = load_raw("synthetic", n_patients=50, seed=9, path=tmp_path)
    assert len(t3["patients"]) == 50
    monkeypatch.delenv("MA685_DATA_DIR", raising=False)
    with pytest.raises(NotImplementedError, match="MA685_DATA_DIR"):
        load_raw("real")
    with pytest.raises(NotImplementedError):
        load_raw("mimic_demo")
    with pytest.raises(ValueError):
        load_raw("nope")
