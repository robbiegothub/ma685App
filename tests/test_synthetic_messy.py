"""Messy raw two-site extract + truth key (docs/raw_sources.md): files, columns, truth coverage,
like-for-like with the clean output, date-format design, messiness, duplicates and determinism."""
import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest
import yaml

from ma685.contract.spec import TABLES
from ma685.io import synthetic as synth_mod
from ma685.io.synthetic import generate, generate_messy_extract

N, SEED = 400, 685
SITES = ("site_a", "site_b")
FILES = ("patients", "encounters", "diagnoses", "labs", "vitals", "medications", "allergies", "complications")
NUMERIC_DATE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})")
messy = synth_mod._gen._load_sibling("messy")


@pytest.fixture(scope="module")
def clean():
    return generate(n_patients=N, seed=SEED)


@pytest.fixture(scope="module")
def extract(tmp_path_factory, clean):
    out = tmp_path_factory.mktemp("messy")
    summary = generate_messy_extract(out, n_patients=N, seed=SEED, mess_rate=0.25, tables=clean)
    raw = {(s, f): pd.read_csv(out / s / f"{f}.csv", dtype=str, keep_default_na=False) for s in SITES for f in FILES}
    vals = pd.read_parquet(out / "truth" / "values.parquet")
    for c in ("site", "file", "field"):
        vals[c] = vals[c].astype(str)
    cols = yaml.safe_load((out / "truth" / "columns.yaml").read_text(encoding="utf-8"))
    return dict(out=out, summary=summary, raw=raw, vals=vals, cols=cols)


def truth(extract, site, file, field):
    v = extract["vals"]
    s = v[(v.site == site) & (v.file == file) & (v.field == field)].set_index("line").true_value
    return s.reindex(range(1, len(extract["raw"][(site, file)]) + 1))


def test_every_file_for_both_sites_and_site_specific_columns(extract):
    out = extract["out"]
    for s in SITES:
        for f in FILES:
            assert (out / s / f"{f}.csv").exists(), (s, f)
            assert len(extract["raw"][(s, f)]) > 0, (s, f)
            assert list(extract["raw"][(s, f)].columns) == [c for c, _ in messy.COLUMNS[(s, f)]]
    for f in FILES:  # column names differ between sites
        assert set(extract["raw"][("site_a", f)].columns) != set(extract["raw"][("site_b", f)].columns)
    for name in ("columns.yaml", "values.parquet", "duplicates.csv", "README.md"):
        assert (out / "truth" / name).exists()
    # truth is kept apart from the raw site folders
    assert not any((out / s / "truth").exists() for s in SITES)
    assert extract["cols"]["site_a"]["vitals"]["layout"] == "wide"
    assert extract["cols"]["site_b"]["vitals"]["layout"] == "long"
    assert extract["cols"]["site_a"]["vitals"]["columns"]["BP"] == "split:sbp/dbp"


def test_truth_key_covers_every_raw_line_with_contract_fields(extract):
    v = extract["vals"]
    assert list(v.columns) == ["site", "file", "line", "field", "true_value"]
    measures = {"hr", "sbp", "dbp", "rr", "spo2", "temp", "pain", "weight"}
    for (s, f), raw in extract["raw"].items():
        sub = v[(v.site == s) & (v.file == f)]
        assert set(sub.line) == set(range(1, len(raw) + 1)), (s, f)
        allowed = set(TABLES[f].field_names())
        if (s, f) == ("site_a", "vitals"):
            allowed |= measures | {f"row_id.{m}" for m in measures}
        assert set(sub.field) <= allowed, (s, f, set(sub.field) - allowed)
    dx = v[v.file == "diagnoses"]
    per_line = dx[dx.field.isin(["dx_group", "icd_code", "dx_role"])].groupby(["site", "line"]).field.nunique()
    assert (per_line == 3).all()
    assert set(dx[dx.field == "dx_role"].true_value) == {"initial", "final_principal", "final_secondary", "problem_list"}


def test_same_patients_and_events_as_clean_output(extract, clean):
    v = extract["vals"]
    rid = v[v.field.str.startswith("row_id")]
    for name, df in clean.items():
        got = set(rid[rid.file == name].true_value.dropna())
        assert got == set(df.row_id), name
    # spot check: a diagnosis truth row matches the clean row it points to
    dxc = clean["diagnoses"].set_index("row_id")
    t = v[(v.file == "diagnoses") & (v.site == "site_b")].pivot(index="line", columns="field", values="true_value")
    t = t.dropna(subset=["row_id"]).head(300)
    assert (t.icd_code.values == dxc.loc[t.row_id, "icd_code"].astype(str).values).all()
    assert (t.dx_group.values == dxc.loc[t.row_id, "dx_group"].astype(str).values).all()


def test_date_formats_inferable_except_the_designed_ambiguous_column(extract):
    for site, files in extract["cols"].items():
        for f, e in files.items():
            raw = extract["raw"][(site, f)]
            for c in e["date_formats"]:
                s = raw[c][raw[c] != ""]
                m = s.str.extract(NUMERIC_DATE).dropna().astype(int)
                unamb = int(((m[0] > 12) | (m[1] > 12)).sum())
                if (site, f, c) == messy.AMBIGUOUS_COLUMN:
                    assert len(m) >= 5 and unamb == 0, (site, f, c)
                elif len(s) >= 30:
                    assert unamb >= 5, (site, f, c)
                if site == "site_a" and len(m):
                    assert (m[0] <= 12).all(), (site, f, c)  # month first
                if site == "site_b" and len(m) and (site, f, c) != messy.AMBIGUOUS_COLUMN:
                    assert (m[1] <= 12).all(), (site, f, c)  # day first


def test_dates_parse_back_to_truth(extract):
    raw = extract["raw"][("site_a", "labs")]
    got = pd.to_datetime(raw.ResultDT.replace("", None), format="%m/%d/%Y %H:%M")
    exp = pd.to_datetime(truth(extract, "site_a", "labs", "result_time").values)
    assert ((got.values == exp) | (pd.isna(got.values) & pd.isna(exp))).all()
    raw = extract["raw"][("site_b", "encounters")]

    def parse_b(x):
        if "T" in x:
            return pd.Timestamp(x).tz_convert("America/New_York").tz_localize(None)
        for fmt in ("%d/%m/%Y %H:%M", "%d %b %Y %H:%M"):
            try:
                return pd.to_datetime(x, format=fmt)
            except ValueError:
                pass
        raise ValueError(x)

    st = raw.start_time
    assert st.str.contains("T").any() and st.str.contains(r"[+-]\d\d:\d\d$|Z$").any()
    assert st.str.contains(r"[A-Z][a-z]{2} \d{4}").any()  # written months
    got = st.map(parse_b)
    exp = pd.to_datetime(truth(extract, "site_b", "encounters", "start_time").values)
    assert (got.values == exp).all()


def test_wide_vitals_bp_temp_weight(extract):
    raw = extract["raw"][("site_a", "vitals")]
    sbp, dbp = truth(extract, "site_a", "vitals", "sbp"), truth(extract, "site_a", "vitals", "dbp")
    both = raw.BP.str.fullmatch(r"\d+/\d+") & sbp.notna().values & dbp.notna().values
    parts = raw.BP[both].str.split("/", expand=True).astype(float)
    assert (parts[0].values == sbp[both.values].astype(float).values).all()
    assert (parts[1].values == dbp[both.values].astype(float).values).all()
    temp_t = truth(extract, "site_a", "vitals", "temp").astype(float)
    f = raw.Temp.str.replace(" F", "", regex=False).replace("", np.nan).astype(float)
    ok = temp_t.notna().values & f.notna().values
    assert np.allclose((f[ok] - 32) * 5 / 9, temp_t[ok], atol=0.06)
    w = raw.Weight[raw.Weight != ""]
    assert w.str.endswith(" lb").any() and w.str.endswith(" kg").any()


def test_messiness_present(extract, clean):
    s = extract["summary"]["messiness"]
    for k in ("diagnoses.text_variant", "diagnoses.text_typo", "diagnoses.text_code", "diagnoses.text_combo",
              "diagnoses.text_unknown", "labs.censored_value", "labs.pending", "labs.alt_unit",
              "labs.value_with_flag", "vitals.temp_F", "vitals.weight_lb", "duplicate_patients",
              "encounters.chief_complaint_noncanonical", "medications.drug_name_noncanonical"):
        assert s.get(k, 0) > 0, k
    assert sum(v for k, v in s.items() if "impossible" in k) > 0
    dx = pd.concat([extract["raw"][(st, "diagnoses")] for st in SITES])
    text = pd.concat([extract["raw"][("site_a", "diagnoses")].Dx, extract["raw"][("site_b", "diagnoses")].DxText])
    assert text.str.contains(r"\([A-Z]\d\d\.\w+\)").any()          # "CHF (I50.9)" style
    assert text.str.fullmatch(r"[a-zA-Z]\d\d\.?\w*").any()          # code only
    assert len(dx) == len(clean["diagnoses"])
    # the liver example family is in the variant list, split between target and history concepts
    liver = {t for c in ("K7290", "K7031") for t in messy.DX_VARIANTS[c]}
    assert {"liver failure", "end-stage liver disease", "ESLD", "decompensated cirrhosis"} <= liver
    assert "stage 4 cirrhosis" in messy.DX_VARIANTS["K7469"]
    labs_b = extract["raw"][("site_b", "labs")]
    assert labs_b.value.str.startswith(("<", ">")).any() and (labs_b.value == "pending").any() or \
        (extract["raw"][("site_a", "labs")]["Lab Result"] == "pending").any()
    glu = labs_b[(labs_b.unit == "mmol/L") & (labs_b.test.isin(messy.LAB_NAMES["glucose"]))]
    tv = truth(extract, "site_b", "labs", "value")
    sel = glu.value.str.fullmatch(r"[\d.]+") & tv.loc[glu.index + 1].notna().values  # impossible -> null truth
    lines = glu.index[sel] + 1
    assert len(lines) > 0
    assert np.allclose(glu.value[sel].astype(float).values * 18.016, tv.loc[lines].astype(float).values, atol=1.0)
    cats = pd.concat([extract["raw"][("site_a", "patients")].Sex, extract["raw"][("site_b", "patients")].gender])
    assert {"F", "Female"} <= set(cats)


def test_duplicate_patients_across_sites(extract):
    d = pd.read_csv(extract["out"] / "truth" / "duplicates.csv", dtype=str, keep_default_na=False)
    assert len(d) >= 4
    g = d.groupby("group_id")
    assert (g.size() == 2).all() and (g.site.nunique() == 2).all() and (g.clean_patient_id.nunique() == 1).all()
    conflict = d[d.conflicting_fields == "birth_date"]
    assert len(conflict) > 0
    v = extract["vals"]
    bd = v[(v.file == "patients") & (v.field == "birth_date")]
    pid = v[(v.file == "patients") & (v.field == "patient_id")]
    for gid, grp in conflict.groupby("group_id"):
        cp = grp.clean_patient_id.iloc[0]
        lines = pid[pid.true_value == cp][["site", "line"]]
        vals = bd.merge(lines, on=["site", "line"]).true_value
        assert vals.nunique() == 2, gid
    for _, r in d.iterrows():  # the raw id is really in that site's patients file
        col = "MRN" if r.site == "site_a" else "pt_id"
        assert (extract["raw"][(r.site, "patients")][col] == r.raw_patient_id).any()


def test_deterministic_and_cli(tmp_path):
    a = generate_messy_extract(tmp_path / "a", n_patients=60, seed=3, mess_rate=0.3)
    generate_messy_extract(tmp_path / "b", n_patients=60, seed=3, mess_rate=0.3)
    for s in SITES:
        for f in FILES:
            ha = hashlib.md5((tmp_path / "a" / s / f"{f}.csv").read_bytes()).hexdigest()
            hb = hashlib.md5((tmp_path / "b" / s / f"{f}.csv").read_bytes()).hexdigest()
            assert ha == hb, (s, f)
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "a" / "truth" / "values.parquet"),
                                  pd.read_parquet(tmp_path / "b" / "truth" / "values.parquet"))
    synth_mod._gen.main(["--n-patients", "40", "--seed", "1", "--messy", "--out", str(tmp_path / "cli")])
    assert (tmp_path / "cli" / "site_b" / "vitals.csv").exists()
    summ = json.loads((tmp_path / "cli" / "truth" / "summary.json").read_text(encoding="utf-8"))
    assert summ["params"]["n_patients"] == 40 and a["rows"]["site_a"]["patients"] > 0
