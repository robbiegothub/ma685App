"""Synthetic generator: contract validity, determinism, prevalence, timing, canary leakage rows and the
dx_check diagnosis structure (signal, roles, timing, initial-vs-final disagreement)."""
import json

import numpy as np
import pandas as pd
import pandera.errors as pe
import pytest
import yaml

from ma685 import REPO_ROOT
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
    pd.testing.assert_frame_equal(a.latent, b.latent)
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


# ------------------------------------------------------------------------------------------------
# dx_check: diagnosis signal, roles, timing, initial-vs-final disagreement
# ------------------------------------------------------------------------------------------------
COMMON = {"pneumonia", "uti", "heart_failure", "copd_asthma", "sepsis", "acs", "aki", "gi_bleed",
          "liver_decompensation", "pulmonary_embolism"}


def _targets():
    raw = yaml.safe_load(open(REPO_ROOT / "config" / "diagnosis_targets.yaml", encoding="utf-8"))
    pool = [g["id"] for g in raw["pool"]]
    return pool, {g["id"]: set(g["confusable_with"]) for g in raw["pool"]}


def dx_index(t):
    """dx_check index rows per docs/data_contract.md: proposed (initial) group, confirmed final group
    (admission final principal if admitted, else ED final principal), cutoff = initial recorded_time."""
    enc, dx = t["encounters"], t["diagnoses"]
    pool, _ = _targets()
    ed = enc[(enc.encounter_type == "ed") & ~enc.ed_disposition.isin(["died", "left_without_being_seen"])]
    ini = dx[(dx.dx_role == "initial") & (dx.seq_num == 1) & dx.recorded_time.notna()].drop_duplicates("encounter_id")
    fp = dx[dx.dx_role == "final_principal"].drop_duplicates("encounter_id").set_index("encounter_id").dx_group
    adm = enc[enc.linked_ed_encounter_id.notna()].set_index("linked_ed_encounter_id").encounter_id
    idx = ed[["encounter_id", "patient_id", "chief_complaint", "acuity", "triage_time", "end_time"]].merge(
        ini[["encounter_id", "dx_group", "recorded_time"]].rename(columns={"dx_group": "init", "recorded_time": "cutoff"}),
        on="encounter_id")
    idx["final"] = idx.encounter_id.map(adm).map(fp).fillna(idx.encounter_id.map(fp))
    idx = idx[idx.final.notna()].reset_index(drop=True)
    to_pool = lambda s: s.where(s.isin(pool), "other")  # noqa: E731
    idx["init_g"], idx["final_g"] = to_pool(idx.init), to_pool(idx.final)
    return idx


def _features(t, idx, leaky=False):
    """Simple chart features. Honest: rows known strictly before the cutoff. Leaky: every row of the visit."""
    key = idx[["encounter_id", "patient_id", "cutoff"]].reset_index()
    X = pd.DataFrame(index=idx.index)
    pats = t["patients"].set_index("patient_id")
    X["age"] = (idx.cutoff - idx.patient_id.map(pats.birth_date)).dt.days / 365.25
    X["female"] = (idx.patient_id.map(pats.sex) == "female").astype(float)
    X["acuity"] = idx.acuity.astype(float)
    X = X.join(pd.get_dummies(idx.chief_complaint.astype(object), prefix="cc").astype(float))
    v = t["vitals"].merge(key, on="encounter_id")
    l = t["labs"].merge(key, on="encounter_id")
    m = t["medications"].merge(key, on="encounter_id")
    if not leaky:
        v, l, m = v[v.charttime < v.cutoff], l[l.result_time < l.cutoff], m[m.recorded_time < m.cutoff]
    X = X.join(v.sort_values("charttime").groupby(["index", "measure"]).value.last().unstack().add_prefix("v_"))
    lab = l.groupby(["index", "lab_code"]).value.agg("max" if leaky else "last").unstack()
    X = X.join(np.log(lab.clip(lower=0.01)).add_prefix("l_"))
    X = X.join(pd.crosstab(m["index"], m.drug_name if leaky else m.drug_class).clip(upper=1).add_prefix("m_"))
    d = t["diagnoses"].merge(key.rename(columns={"encounter_id": "idx_enc"}), on="patient_id")
    kt = d.recorded_time.fillna(d.encounter_id.map(t["encounters"].set_index("encounter_id").end_time))
    d = d[(kt < d.cutoff) & ~(d.encounter_id == d.idx_enc).fillna(False)]
    X = X.join(pd.crosstab(d["index"], d.dx_group.astype(object)).clip(upper=1).add_prefix("h_"))
    X = X.fillna({c: 0.0 for c in X.columns if c.startswith(("m_", "h_", "cc_"))})
    miss = X.isna().astype(float).add_suffix("_na")
    X = X.fillna(X.median()).fillna(0)
    return pd.concat([X, miss.loc[:, miss.sum() > 0]], axis=1)


def _fit_eval(X, idx, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    freq = idx.final_g[idx.final_g != "other"].value_counts()
    top = set(freq.index[:10])
    y = idx.final_g.where(idx.final_g.isin(top), "other").to_numpy()
    prop = idx.init_g.where(idx.init_g.isin(top), "other").to_numpy()
    pids = idx.patient_id.unique()
    test_p = set(np.random.default_rng(seed).choice(pids, len(pids) // 3, replace=False))
    te = idx.patient_id.isin(test_p).to_numpy()
    sc = StandardScaler().fit(X[~te])
    clf = LogisticRegression(max_iter=2000, C=0.5).fit(sc.transform(X[~te]), y[~te])
    P = clf.predict_proba(sc.transform(X[te]))
    cls = list(clf.classes_)
    order = np.argsort(-P, 1)
    yt = y[te]
    top1 = float(np.mean(np.array(cls)[order[:, 0]] == yt))
    top3 = float(np.mean([yt[i] in np.array(cls)[order[i, :3]] for i in range(len(yt))]))
    pp = P[np.arange(len(yt)), [cls.index(c) if c in cls else 0 for c in prop[te]]]
    auc = float(roc_auc_score(prop[te] == yt, pp))
    majority = float(np.mean(yt == pd.Series(y[~te]).mode()[0]))
    return dict(top1=top1, top3=top3, auc=auc, majority=majority)


@pytest.fixture(scope="module")
def big():
    return generate(n_patients=2500, seed=11)


def test_every_ed_visit_has_a_latent_final_group(tables):
    lat = tables.latent
    enc = tables["encounters"]
    assert set(lat.encounter_id) == set(enc.encounter_id[enc.encounter_type == "ed"])
    pool, _ = _targets()
    assert set(lat.final_group) <= set(pool) | {"other"}
    assert 0.20 <= (lat.final_group == "other").mean() <= 0.38


def test_diagnosis_roles_and_rows(tables):
    dx, enc = tables["diagnoses"], tables["encounters"]
    assert set(dx.dx_role) == {"initial", "final_principal", "final_secondary", "problem_list"}
    etype = dx.encounter_id.map(enc.set_index("encounter_id").encounter_type)
    ini = dx[dx.dx_role == "initial"]
    assert (etype[ini.index] == "ed").all() and (ini.seq_num == 1).all()
    assert not ini.duplicated("encounter_id").any()
    pl = dx[dx.dx_role == "problem_list"]
    assert pl.encounter_id.isna().all() and pl.recorded_time.notna().all()
    assert dx.encounter_id.notna()[dx.dx_role != "problem_list"].all()
    # one final principal per encounter; codes unique within an encounter across roles
    fp = dx[dx.dx_role == "final_principal"]
    assert not fp.duplicated("encounter_id").any()
    enc_rows = dx[dx.encounter_id.notna()]
    assert not enc_rows.duplicated(["encounter_id", "dx_role", "icd_code"]).any()
    # across roles a code repeats only when the group has a single code (syncope: R55)
    same = enc_rows[enc_rows.duplicated(["encounter_id", "icd_code"], keep=False)]
    assert set(same.icd_code) <= {"R55"}
    assert dx.dx_text.notna().all() and dx.dx_group.notna().all() and dx.icd_code.notna().all()
    assert dx.row_id.notna().all() and dx.row_id.is_unique


def test_liver_codes_follow_contract(tables):
    dx = tables["diagnoses"]
    liver = dx[dx.dx_group == "liver_decompensation"]
    assert len(liver) > 0
    assert not liver.icd_code.str.startswith("K746").any()  # compensated cirrhosis is history, not the target
    hist = dx[dx.icd_code.str.startswith("K746")]
    assert (hist.dx_group == "chronic_liver_disease").all()
    acs = dx[dx.dx_group == "acs"]
    assert acs.icd_code.str.match(r"^(I21|I22|I24|I200)").all()


def test_dx_groups_come_from_the_vocabulary(tables):
    """The curated vocabulary is the single source of truth for dx_group ids (target and non-target)."""
    from ma685.normalize.vocab import group_for_code
    DX = synth_mod._gen.DX
    pool, _ = _targets()
    for g, codes in DX.GROUP_CODES.items():  # every code emitted for a target group maps to that group
        for c in codes:
            assert group_for_code(c) == g, (g, c, group_for_code(c))
    for d in (DX.OTHER_CODES_BY_CC, DX.SYMPTOM_CODES_BY_CC):  # "other" finals / symptom initials never hit the pool
        for c in {c for v in d.values() for c in v}:
            assert group_for_code(c) not in pool, (c, group_for_code(c))
    dx = tables["diagnoses"]
    assert (dx.dx_group == dx.icd_code.map(group_for_code)).all()
    ids = set(pd.read_csv(REPO_ROOT / "data" / "vocab" / "groups.csv", dtype=str)["group"])
    assert set(DX.icd_to_group(c) for c in DX.all_codes()) <= ids | {"other"}
    assert set(dx.dx_group) <= ids | {"other"}
    old_ids = {"chronic_kidney_disease", "coronary_artery_disease", "symptom_sign", "other_condition",
               "injury_or_external", "chronic_heart_failure", "chronic_lung_disease", "peripheral_vascular_disease"}
    assert not (set(dx.dx_group) & old_ids)


def test_initial_diagnosis_timing(tables):
    dx, enc = tables["diagnoses"], tables["encounters"]
    e = enc.set_index("encounter_id")
    ini = dx[dx.dx_role == "initial"]
    tri, end = ini.encounter_id.map(e.triage_time), ini.encounter_id.map(e.end_time)
    gap = (ini.recorded_time - tri).dt.total_seconds() / 60
    assert (ini.recorded_time > tri).all() and (ini.recorded_time < end).all()
    assert gap.between(10, 40.01).mean() > 0.97
    # no current-visit final diagnosis is known before the initial one (ED finals or admission finals)
    first = ini.set_index("encounter_id").recorded_time
    fin = dx[dx.dx_role.isin(["final_principal", "final_secondary"]) & dx.encounter_id.notna()].copy()
    fin["ed_id"] = fin.encounter_id.map(e.linked_ed_encounter_id).fillna(fin.encounter_id)
    fin["known"] = fin.recorded_time.fillna(fin.encounter_id.map(e.end_time))
    fin["initial"] = fin.ed_id.map(first)
    f = fin[fin.initial.notna()]
    assert len(f) > 100 and (f.known > f.initial).all()
    # admission finals are coded at/after discharge
    adm = fin[fin.encounter_id.map(e.encounter_type) == "inpatient"]
    adm = adm[adm.recorded_time.notna()]
    assert (adm.recorded_time >= adm.encounter_id.map(e.end_time)).all()


def test_final_group_frequency_skew(big):
    idx = dx_index(big)
    pool, _ = _targets()
    freq = idx.final_g[idx.final_g != "other"].value_counts(normalize=False) / len(idx)
    top10 = set(freq.index[:10])
    assert top10 == COMMON
    assert freq.iloc[9] > 1.5 * freq.iloc[10]  # 10th vs 11th clearly separated
    rare = freq[~freq.index.isin(COMMON)]
    assert (rare > 0.008).all() and {"dka", "pancreatitis"} <= set(rare.index)
    non_pool = (~idx.final.isin(pool)).mean()
    assert 0.25 <= non_pool <= 0.35, non_pool


def test_initial_vs_final_disagreement_is_structured(big):
    idx = dx_index(big)
    _, conf = _targets()
    wrong = idx[idx.init_g != idx.final_g]
    rate = len(wrong) / len(idx)
    assert 0.16 <= rate <= 0.24, rate
    pw = wrong[wrong.final_g != "other"]
    in_conf = pw.apply(lambda r: r.init_g in conf[r.final_g], axis=1).mean()
    to_other = (pw.init_g == "other").mean()
    assert in_conf >= 0.6, in_conf
    assert 0.05 <= to_other <= 0.35, to_other
    # out-of-scope pool groups also appear as (wrong) initial diagnoses
    assert wrong.init_g.isin(["dka", "pancreatitis"]).sum() > 0
    # disagreement is more likely when the chart is ambiguous
    lat = big.latent
    hi = lat.ambiguity > lat.ambiguity.median()
    assert lat.initial_wrong[hi].mean() > 1.5 * lat.initial_wrong[~hi].mean()
    # the configurable rate is honoured
    lat2 = generate(n_patients=600, seed=5, initial_error_rate=0.35).latent
    assert 0.30 <= lat2.initial_wrong.mean() <= 0.40


def test_admission_final_sometimes_differs_from_ed_final(big):
    enc, dx = big["encounters"], big["diagnoses"]
    pool, _ = _targets()
    fp = dx[dx.dx_role == "final_principal"].drop_duplicates("encounter_id").set_index("encounter_id").dx_group
    a = enc[enc.linked_ed_encounter_id.notna()]
    g = lambda s: s.where(s.isin(pool), "other")  # noqa: E731
    differs = (g(a.encounter_id.map(fp)) != g(a.linked_ed_encounter_id.map(fp))).mean()
    assert 0.04 <= differs <= 0.13, differs


def test_dx_signal_is_realistic_and_canaries_leak(big):
    """A quick multinomial model on pre-cutoff features beats the majority class clearly but is far from
    perfect; the same model on ALL visit rows (post-cutoff confirmatory labs, treatment) is near-perfect."""
    idx = dx_index(big)
    honest = _fit_eval(_features(big, idx), idx)
    leaky = _fit_eval(_features(big, idx, leaky=True), idx)
    assert honest["top1"] >= honest["majority"] + 0.12, honest
    assert 0.48 <= honest["top1"] <= 0.75, honest
    assert 0.75 <= honest["top3"] <= 0.93, honest
    assert 0.66 <= honest["auc"] <= 0.86, honest
    assert leaky["top1"] >= 0.88 and leaky["top1"] >= honest["top1"] + 0.2, (honest, leaky)
    assert leaky["auc"] >= 0.93, leaky


def test_discriminating_labs_straddle_the_dx_cutoff(tables):
    idx = dx_index(tables)[["encounter_id", "cutoff", "final_g"]]
    labs = tables["labs"].merge(idx, on="encounter_id")
    labs = labs[labs.result_time.notna()]
    before = labs.result_time < labs.cutoff
    assert 0.03 < before.mean() < 0.5
    for code in ("glucose", "troponin", "hgb", "creatinine"):
        assert before[labs.lab_code == code].any(), code  # point-of-care results exist before the check
    late = labs[~before]
    for g, code in (("heart_failure", "bnp"), ("pulmonary_embolism", "d_dimer"), ("acs", "troponin"),
                    ("liver_decompensation", "bilirubin")):
        x = late[late.lab_code == code]
        assert x[x.final_g == g].value.median() > 2.5 * x[x.final_g != g].value.median(), (g, code)


def test_new_labs_and_weight_present(tables):
    assert {"bnp", "d_dimer", "lipase", "bilirubin", "inr"} <= set(tables["labs"].lab_code)
    w = tables["vitals"][tables["vitals"].measure == "weight"]
    assert len(w) > 0 and (w.unit == "kg").all() and w.value.between(30, 250).all()
    for name, df in tables.items():
        assert df.row_id.notna().all() and df.row_id.is_unique, name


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
