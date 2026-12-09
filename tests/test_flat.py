"""One flat CSV -> per-table raw extract (src/ma685/normalize/flat.py): proposals, the confirmed flat map,
explicit time fallbacks, splitting, normalization of the result, and bundling a synthetic_external run."""
import json

import pandas as pd
import pytest
import yaml

from ma685.normalize import flat as F
from ma685.normalize import normalize_extract

N = 40


def _flat(tmp_path, with_dx_time=True, with_lab_time=True):
    rows = []
    for i in range(N):
        pid = f"P{i % 15:03d}"                      # repeat patients: prior visits
        day = 1 + i % 27
        row = {"MRN": pid, "Visit ID": f"V{i:04d}", "DOB": "07/22/1961", "Gender": "F" if i % 2 else "M",
               "Arrival Date/Time": f"03/{day:02d}/2024 13:{i % 60:02d}", "Triage Time": f"03/{day:02d}/2024 14:05",
               "ESI": "ESI 3", "Chief Complaint": "SOB", "ED Dispo": "admitted" if i % 4 == 0 else "discharged",
               "Working Dx": "CHF exac" if i % 3 else "PNA", "Final Diagnosis": "Heart failure; HTN",
               "PMH": "HTN; T2DM", "Home Meds": "Lasix; metoprolol", "ED Meds Given": "furosemide IV",
               "Allergies": "PCN" if i % 5 == 0 else "NKDA",
               "Na": str(135 + i % 6), "Creat mg/dL": f"{1.0 + (i % 5) / 10:.1f}", "WBC": f"{7 + i % 9}",
               "HR": str(80 + i % 30), "BP": f"{120 + i % 20}/{70 + i % 10}", "Temp (F)": "99.1"}
        if with_dx_time:
            row["Working Dx Time"] = f"03/{day:02d}/2024 15:00"
        if with_lab_time:
            row["Lab Result Time"] = f"03/{day:02d}/2024 14:40"
        rows.append(row)
    p = tmp_path / "mock.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def _confirmed_map(tmp_path, csv, **settings):
    out = tmp_path / "flat_map.yaml"
    F.write_flat_map(csv, out, auto_confirm=True)
    m = yaml.safe_load(out.read_text(encoding="utf-8"))
    m["settings"].update(settings)
    out.write_text(yaml.safe_dump(m, sort_keys=False), encoding="utf-8")
    return out, m


def test_proposals_cover_a_typical_flat_file(tmp_path):
    m = F.propose_flat_map(_flat(tmp_path))
    roles = {c: v["role"] for c, v in m["columns"].items()}
    assert roles["MRN"] == "patient_id" and roles["Visit ID"] == "encounter_id"
    assert roles["Arrival Date/Time"] == "encounters.start_time"
    assert roles["Working Dx"] == "dx:initial" and roles["Working Dx Time"] == "dx_time:initial"
    assert roles["Final Diagnosis"] == "dx:final_principal" and roles["PMH"] == "dx:problem_list"
    assert roles["Home Meds"] == "meds:home" and roles["ED Meds Given"] == "meds:administered"
    assert roles["Na"] == "lab:Na" and m["columns"]["Na"]["code"] == "sodium"   # "Na" is not "N/A"
    assert m["columns"]["Creat mg/dL"]["unit"] == "mg/dL" and roles["Creat mg/dL"] == "lab:Creat"
    assert m["columns"]["WBC"]["unit"] == "10^3/uL"                      # inferred once for the column
    assert roles["BP"] == "vital:bp" and m["columns"]["Temp (F)"]["unit"] == "F"
    assert roles["Lab Result Time"] == "lab_time"
    assert all(v["status"] == "proposed" for v in m["columns"].values() if v["role"] != "ignore")


def test_flat_map_must_be_confirmed_and_unambiguous(tmp_path):
    csv = _flat(tmp_path)
    out = tmp_path / "m.yaml"
    F.write_flat_map(csv, out)
    with pytest.raises(F.FlatMapError, match="still 'proposed'"):
        F.load_flat_map(out)
    m = yaml.safe_load(out.read_text(encoding="utf-8"))
    for v in m["columns"].values():
        v["status"] = "confirmed" if v["role"] != "ignore" else "ignored"
    m["columns"]["Triage Time"]["role"] = "encounters.start_time"          # two arrivals
    with pytest.raises(F.FlatMapError, match="more than one column"):
        F.load_flat_map(m)
    m["columns"]["Triage Time"]["role"] = "encounters.triage_time"
    m["columns"]["Arrival Date/Time"]["status"] = "ignored"
    with pytest.raises(F.FlatMapError, match="encounters.start_time"):
        F.load_flat_map(m)


def test_split_then_normalize(tmp_path):
    csv = _flat(tmp_path)
    fmap, _ = _confirmed_map(tmp_path, csv)
    res = F.split_flat(csv, fmap, tmp_path / "x")
    assert res.counts["encounters"] == N and res.counts["patients"] == 15
    dx = pd.read_csv(tmp_path / "x" / "flat" / "diagnoses.csv", dtype=str, keep_default_na=False)
    assert set(dx["dx_role"]) == {"initial", "final_principal", "final_secondary", "problem_list"}
    pl = dx[dx["dx_role"] == "problem_list"]
    assert len(pl) == 15 * 2 and (pl["encounter_id"] == "").all()       # deduplicated per patient
    labs = pd.read_csv(tmp_path / "x" / "flat" / "labs.csv", dtype=str, keep_default_na=False)
    assert "sodium" in set(labs["lab_code"]) and (labs["result_time"] != "").all()
    meds = pd.read_csv(tmp_path / "x" / "flat" / "medications.csv", dtype=str, keep_default_na=False)
    assert set(meds.loc[meds["source"] == "administered", "recorded_time"]) == {""}   # in-visit: not used
    alg = pd.read_csv(tmp_path / "x" / "flat" / "allergies.csv", dtype=str, keep_default_na=False)
    assert set(alg["allergen"]) == {"PCN"}                                # NKDA is not an allergy

    load = normalize_extract(tmp_path / "x", res.column_map_path)
    t = load.tables
    assert len(t["encounters"]) == N                                       # no admission columns in this file
    assert set(t["labs"]["lab_code"]) == {"sodium", "creatinine", "wbc"}
    assert (t["diagnoses"]["dx_role"] == "initial").sum() == N
    assert t["vitals"]["measure"].isin(["sbp", "dbp", "hr", "temp"]).all()
    assert t["vitals"].loc[t["vitals"]["measure"] == "temp", "value"].round(1).eq(37.3).all()   # 99.1 F


def test_missing_times_are_filled_only_by_explicit_settings(tmp_path):
    csv = _flat(tmp_path, with_dx_time=False, with_lab_time=False)
    fmap, _ = _confirmed_map(tmp_path, csv)
    res = F.split_flat(csv, fmap, tmp_path / "a")
    assert any("initial_dx_time_fallback" in w for w in res.warnings)
    assert any("lab_time_fallback" in w for w in res.warnings)
    dx = pd.read_csv(tmp_path / "a" / "flat" / "diagnoses.csv", dtype=str, keep_default_na=False)
    assert (dx.loc[dx["dx_role"] == "initial", "recorded_time"] == "").all()
    labs = pd.read_csv(tmp_path / "a" / "flat" / "labs.csv", dtype=str, keep_default_na=False)
    assert (labs["result_time"] == "").all()                               # no time -> never visible

    fmap2, _ = _confirmed_map(tmp_path, csv, initial_dx_time_fallback="arrival+60m", lab_time_fallback="triage")
    F.split_flat(csv, fmap2, tmp_path / "b")
    dx = pd.read_csv(tmp_path / "b" / "flat" / "diagnoses.csv", dtype=str, keep_default_na=False)
    first = dx[dx["dx_role"] == "initial"].iloc[0]
    assert first["recorded_time"] == "2024-03-01 14:00:00"                 # arrival 13:00 + 60 min
    labs = pd.read_csv(tmp_path / "b" / "flat" / "labs.csv", dtype=str, keep_default_na=False)
    assert (labs["result_time"] != "").all()


def test_check_flat_reports_task_readiness(tmp_path):
    csv = _flat(tmp_path, with_dx_time=False)
    _, m = _confirmed_map(tmp_path, csv)
    rep = F.check_flat(csv, m)
    assert rep["rows"] == N and rep["patients"] == 15
    assert not rep["tasks"]["dx_check"]["ready"]
    assert any("dx_time:initial" in n for n in rep["tasks"]["dx_check"]["notes"])
    assert rep["tasks"]["ed_admit_triage"]["ready"]
    text = F.format_check(rep)
    assert "NOT READY  dx_check" in text and "READY      ed_admit_triage" in text


def test_bundle_accepts_declared_synthetic_external_runs_only(tmp_path):
    import importlib.util
    from ma685 import REPO_ROOT
    spec = importlib.util.spec_from_file_location("bundle", REPO_ROOT / "scripts" / "build_deploy_bundle.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    assert "synthetic_external" in B.SYNTHETIC_SOURCES
    for label in ("raw", "real"):
        run = tmp_path / label
        run.mkdir()
        (run / "manifest.json").write_text(json.dumps({"data_source": label}), encoding="utf-8")
        with pytest.raises(B.BundleError, match="only synthetic runs"):
            B.build_bundle(run, tmp_path / f"out_{label}")
