"""dx_check leakage rules and labels, on a hand-built world (tests/conftest.py::dx_world)."""
import io
import json

import numpy as np
import pandas as pd
import pytest

from ma685 import REPO_ROOT
from ma685.cohort.asof import AsOfView
from ma685.cohort.tasks import (assign_dx_classes, build_index_events, fit_target_classes, get_task,
                                map_dx_group)
from ma685.features.build import build_features
from ma685.split import LeakSuspected, hashed_test_patients, leak_screen

DX = "dx_check"
TARGETS = ["pneumonia", "heart_failure", "pulmonary_embolism", "syncope"]


def events(tables, targets=TARGETS):
    return build_index_events(tables, get_task(DX), target_classes=targets).set_index("index_id")


def parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf)
    return buf.getvalue()


def copy(tables):
    return {k: v.copy() for k, v in tables.items()}


# ------------------------------------------------------------------ labels, cutoff, exclusions
def test_index_events_cutoff_and_truth(dx_world):
    ix = events(dx_world)
    assert set(ix.index) == {"e1", "e12", "e5"}
    assert ix.loc["e1", "cutoff"] == pd.Timestamp("2022-03-01 10:40")       # initial dx recorded_time
    # admission final (heart failure) beats the ED final (pneumonia)
    assert ix.loc["e1", "true_group"] == "heart_failure" and ix.loc["e1", "truth_source"] == "admission"
    assert ix.loc["e1", "label"] == "heart_failure"
    assert ix.loc["e1", "proposed_class"] == "pneumonia" and ix.loc["e1", "initial_correct"] == 0
    # admission final unmappable -> ED final (pancreatitis); not a target -> other
    assert ix.loc["e12", "true_group"] == "pancreatitis" and ix.loc["e12", "truth_source"] == "ed"
    assert ix.loc["e12", "label"] == "other" and ix.loc["e12", "proposed_class"] == "out_of_scope"
    assert ix.loc["e5", "label"] == "pulmonary_embolism" and ix.loc["e5", "proposed_class"] == "syncope"


def test_exclusions(dx_world):
    ex = build_index_events(dx_world, get_task(DX), target_classes=TARGETS).attrs["exclusions"]
    assert ex["missing_initial_dx"] == 1                      # e7
    assert ex["initial_dx_without_recorded_time"] == 1        # e10
    assert ex["initial_dx_time_outside_visit"] == 1           # e14 (initial dx before arrival)
    assert ex["under_min_age"] == 1                           # e9
    assert ex["ed_disposition_in_died/left_without_being_seen"] == 1   # e8
    assert ex["missing_final_dx"] == 1                        # e6
    assert ex["unmapped_final_dx"] == 1                       # e15 (no final can be mapped)


def test_initial_dx_is_lowest_seq_with_missing_seq_as_one(dx_world):
    t = copy(dx_world)
    dx = t["diagnoses"]
    i = dx.index[(dx["encounter_id"] == "e5") & (dx["dx_role"] == "initial")][0]
    dx.loc[i, "seq_num"] = pd.NA                                          # missing seq counts as 1
    extra = dx.loc[[i]].copy()
    extra[["row_id", "icd_code", "seq_num", "recorded_time"]] = ["dx_seq3", "I269", 3,
                                                                 pd.Timestamp("2022-02-01 20:20")]
    t["diagnoses"] = pd.concat([dx, extra], ignore_index=True)
    ix = events(t)
    assert ix.loc["e5", "proposed_class"] == "syncope"
    assert ix.loc["e5", "cutoff"] == pd.Timestamp("2022-02-01 20:30")


def test_initial_correct_when_groups_match(dx_world):
    t = copy(dx_world)
    dx = t["diagnoses"]
    dx.loc[(dx["encounter_id"] == "e2") & (dx["dx_role"] == "final_principal"), "icd_code"] = "J181"
    ix = events(t)
    assert ix.loc["e1", "label"] == "pneumonia" and ix.loc["e1", "initial_correct"] == 1


def test_label_same_with_or_without_normalizer_dx_group(dx_world):
    """A row without dx_group and the same row with dx_group filled from the vocabulary give the same label."""
    from ma685.normalize.vocab import group_for_code
    base = events(dx_world)
    t = copy(dx_world)
    dx = t["diagnoses"]
    has = dx["icd_code"].notna()
    dx.loc[has, "dx_group"] = dx.loc[has, "icd_code"].map(group_for_code)
    filled = events(t)
    cols = ["label", "true_group", "proposed_group", "proposed_class", "initial_correct"]
    pd.testing.assert_frame_equal(base[cols], filled[cols])
    # curated exception: aspiration pneumonia J69.0 is grouped with pneumonia on every path
    one = pd.DataFrame({"icd_code": ["J690"], "dx_group": [None]})
    assert map_dx_group(one).iloc[0] == "pneumonia" == group_for_code("J69.0")


def test_target_classes_fit_on_given_events_only():
    groups = ["pneumonia"] * 5 + ["sepsis"] * 5 + ["uti"] * 2 + ["acs"] * 2 + ["chronic_liver_disease"] * 9
    # tie sepsis/pneumonia and acs/uti broken by pool order; non-pool groups never chosen; pool order out
    assert fit_target_classes(groups, n_targets=3) == ["pneumonia", "acs", "sepsis"]
    ev = pd.DataFrame({"true_group": ["uti", "sepsis"], "proposed_group": ["uti", None]})
    out = assign_dx_classes(ev, ["sepsis"])
    assert out["label"].tolist() == ["other", "sepsis"]
    assert out["proposed_class"].tolist() == ["out_of_scope", "out_of_scope"]
    assert out["initial_correct"].tolist() == [0, 0]


def test_map_dx_group_prefers_dx_group_then_vocabulary():
    dx = pd.DataFrame({
        "dx_group": [None, "chronic_liver_disease", None, None, None, None, None, ""],
        "icd_code": ["I200", "K7031", "I209", "K7031", "K74.60", "486", None, "e1101"],
        "icd_version": [10, 10, 10, 10, 10, 9, None, 10],
    })
    g = map_dx_group(dx).tolist()
    assert g[0] == "acs"                        # unstable angina
    assert g[1] == "chronic_liver_disease"      # dx_group column wins
    assert g[2] == "cad"                        # stable angina is not ACS (history group)
    assert g[3] == "liver_decompensation"
    assert g[4] == "chronic_liver_disease"      # compensated cirrhosis is history, not the target
    assert pd.isna(g[5])                        # ICD-9 codes are not mapped
    assert pd.isna(g[6])                        # nothing to map: unmappable
    assert g[7] == "dka"                        # empty dx_group falls back to the code; case/dots normalized


# ------------------------------------------------------------------ the leakage guard
def test_no_index_or_admission_diagnosis_reaches_the_view(dx_world):
    cfg = get_task(DX)
    view = AsOfView(dx_world, build_index_events(dx_world, cfg, TARGETS), cfg)
    dx = view.rows("diagnoses")
    e1 = dx[dx["index_id"] == "e1"]
    assert not set(e1["encounter_id"].dropna()) & {"e1", "e2"}       # any role, even early timestamps
    assert set(e1["icd_code"].dropna()) == {"I509", "J449"}           # prior stay + problem list before cutoff
    assert "I269" not in set(e1["icd_code"].dropna())                 # problem list recorded after the cutoff
    enc = view.rows("encounters")
    assert set(enc[enc["index_id"] == "e1"]["encounter_id"]) == {"e0"}   # linked admission never a prior visit


def test_index_encounter_blanks_triage_time_at_or_after_cutoff(dx_world):
    cfg = get_task(DX)
    t = copy(dx_world)
    enc = t["encounters"]
    enc.loc[enc["encounter_id"] == "e1", "triage_time"] = pd.Timestamp("2022-03-01 10:40")   # == cutoff
    enc.loc[enc["encounter_id"] == "e5", "triage_time"] = pd.Timestamp("2022-02-01 20:45")   # after cutoff
    cur = AsOfView(t, build_index_events(t, cfg, TARGETS), cfg).index_encounter().set_index("index_id")
    assert pd.isna(cur.loc["e1", "triage_time"]) and pd.isna(cur.loc["e5", "triage_time"])
    assert cur.loc["e12", "triage_time"] == pd.Timestamp("2022-05-01 10:05")
    assert not {"ed_disposition", "end_time"} & set(cur.columns)


def test_features_from_dx_world(dx_world):
    X, meta, _ = build_features(dx_world, get_task(DX), build_index_events(dx_world, get_task(DX), TARGETS))
    X = X.set_axis(X.index)
    r = X.loc["e1"]
    assert r["lab_wbc_max"] == 15.2 and r["lab_wbc_abnormal"] == 1
    assert np.isnan(r["lab_lactate_last"])                   # resulted exactly at the cutoff
    assert np.isnan(r["lab_bnp_last"])                        # ordered before, resulted after the cutoff
    assert r["lab_bnp_prior_last"] == 450.0                   # prior stay value is history
    assert r["vital_temp_max"] == 38.5 and r["vital_temp_abnormal"] == 1 and r["vital_weight_last"] == 82.0
    assert r["hx_copd_asthma"] == 1 and r["hx_heart_failure"] == 1 and r["hx_heart_failure_n"] == 1
    assert r["hx_chronic_liver_disease"] == 1                 # problem list with dx_group only
    assert r["hx_pulmonary_embolism"] == 0 and r["hx_uti"] == 0     # after cutoff / no known time
    assert r["hx_pneumonia"] == 0 and r["hx_liver_decompensation"] == 0 and r["dx_diabetes"] == 0
    assert r["dx_chf"] == 1 and r["dx_chronic_pulmonary"] == 1
    assert r["med_class_diuretic"] == 1 and r["med_class_antibiotic"] == 0   # home med before, given after
    assert r["allergy_n"] == 1 and r["allergy_severe_any"] == 0
    # history rolls up the vocabulary hierarchy: liver_decompensation -> chronic_liver_disease
    e5 = X.loc["e5"]
    assert e5["hx_liver_decompensation"] == 1 and e5["hx_chronic_liver_disease"] == 1
    for col in ("label", "proposed_class", "initial_correct", "true_group"):
        assert col not in X.columns and col in meta.columns
    assert X.loc["e5", "lab_d_dimer_last"] == 2400.0


def _perturb_dx(tables, episode, initial_time=None):
    """Change every proposed / final / secondary diagnosis of one index visit and its admission, including
    backdated timestamps and different groups."""
    t = copy(tables)
    dx = t["diagnoses"]
    cur = dx["encounter_id"].isin(episode)
    fin = cur & (dx["dx_role"] != "initial")
    dx.loc[fin, "icd_code"] = "N179"
    dx.loc[fin, "dx_group"] = "aki"
    dx.loc[fin, "recorded_time"] = pd.Timestamp("2020-01-01 00:01")       # backdated before everything
    ini = cur & (dx["dx_role"] == "initial")
    dx.loc[ini, "icd_code"] = "I214"
    dx.loc[ini, "dx_group"] = "acs"
    if initial_time is not None:
        dx.loc[ini, "recorded_time"] = initial_time
    extra = dx.iloc[[0]].copy()
    extra[["encounter_id", "dx_role", "icd_code", "recorded_time", "row_id"]] = [
        episode[-1], "final_secondary", "J189", pd.Timestamp("2019-01-01 00:01"), "dx_extra"]
    t["diagnoses"] = pd.concat([dx, extra], ignore_index=True)
    return t


EPISODES = {"e1": ["e1", "e2"], "e12": ["e12", "e13"], "e5": ["e5"]}


@pytest.mark.parametrize("index_id", list(EPISODES))
def test_changing_proposed_or_final_dx_leaves_X_byte_identical(dx_world, index_id):
    """The diagnoses being checked (initial) and predicted (final) of an index visit cannot move a single
    feature of that visit, even when backdated. (They legitimately become history for LATER visits.)"""
    cfg = get_task(DX)
    ix = build_index_events(dx_world, cfg, TARGETS)
    X1, _, _ = build_features(dx_world, cfg, ix)
    row1 = X1.loc[[index_id]]
    ep = EPISODES[index_id]
    for t in (_perturb_dx(dx_world, ep), _perturb_dx(dx_world, ep, initial_time=pd.Timestamp("2020-01-01 00:01"))):
        X2, _, _ = build_features(t, cfg, ix)
        pd.testing.assert_frame_equal(row1, X2.loc[[index_id]], check_exact=True)
        assert parquet_bytes(row1) == parquet_bytes(X2.loc[[index_id]])
    # rebuilding the cohort from the perturbed tables keeps the cutoff and the features; only labels change
    t = _perturb_dx(dx_world, ep)
    ix2 = build_index_events(t, cfg, TARGETS)
    X3, meta3, _ = build_features(t, cfg, ix2)
    assert parquet_bytes(row1) == parquet_bytes(X3.loc[[index_id]])
    assert meta3.set_index("index_id").loc[index_id, "true_group"] == "aki"


def test_problem_list_echo_of_the_proposed_dx_is_denied(dx_world):
    """Proposed 'CHF' plus the same diagnosis on the problem list recorded during the visit (after arrival,
    before the check) or without a time leaves X unchanged."""
    cfg = get_task(DX)
    ix = build_index_events(dx_world, cfg, TARGETS)
    X1, _, _ = build_features(dx_world, cfg, ix)
    t = copy(dx_world)
    dx = t["diagnoses"]
    dx.loc[(dx["encounter_id"] == "e1") & (dx["dx_role"] == "initial"), "icd_code"] = "I509"   # proposed CHF
    echo = dx.iloc[[0]].copy()
    echo = pd.concat([echo] * 3, ignore_index=True)
    echo["row_id"] = ["echo1", "echo2", "echo3"]
    echo["encounter_id"] = pd.array([None, None, None], dtype="string")
    echo["dx_role"] = "problem_list"
    echo["icd_code"] = ["I509", "I5023", "I509"]
    echo["dx_group"] = pd.array([None, "heart_failure", None], dtype="string")
    echo["recorded_time"] = [pd.Timestamp("2022-03-01 10:05"), pd.Timestamp("2022-03-01 10:30"), pd.NaT]
    t["diagnoses"] = pd.concat([dx, echo], ignore_index=True)
    X2, _, _ = build_features(t, cfg, ix)
    pd.testing.assert_frame_equal(X1.loc[["e1"]], X2.loc[["e1"]], check_exact=True)
    # the same rows recorded BEFORE arrival are legitimate history
    t["diagnoses"].loc[t["diagnoses"]["row_id"] == "echo1", "recorded_time"] = pd.Timestamp("2022-02-28 09:00")
    X3, _, _ = build_features(t, cfg, ix)
    assert X3.loc["e1", "hx_heart_failure_n"] == X1.loc["e1", "hx_heart_failure_n"] + 1


def test_post_cutoff_rows_cannot_change_X(dx_world):
    """Every row known at/after the cutoff (labs, vitals, meds, allergies, complications, encounters) can be
    altered without changing X."""
    cfg = get_task(DX)
    ix = build_index_events(dx_world, cfg, TARGETS)
    X1, _, _ = build_features(dx_world, cfg, ix)
    for how in ("min", "max"):
        t = copy(dx_world)
        cut = ix.groupby("patient_id")["cutoff"].agg(how)
        for name, col in [("labs", "result_time"), ("vitals", "charttime")]:
            df = t[name]
            late = df[col].isna() | (df[col] >= df["patient_id"].map(cut))
            df.loc[late, "value"] = 99999.0
        m = t["medications"]
        late = m["recorded_time"].isna() | (m["recorded_time"] >= m["patient_id"].map(cut))
        m.loc[late, ["drug_class", "drug_name", "source"]] = ["opioid", "oxycodone", "home"]
        a = t["allergies"]
        late = a["recorded_time"].isna() | (a["recorded_time"] >= a["patient_id"].map(cut))
        a.loc[late, ["severity", "allergen_type"]] = ["mild", "food"]
        c = t["complications"]
        late = c["recorded_time"].isna() | (c["recorded_time"] >= c["patient_id"].map(cut))
        c.loc[late, "complication"] = "sepsis"
        e = t["encounters"]
        late = (e["end_time"].isna() | (e["end_time"] >= e["patient_id"].map(cut))) & (e["encounter_type"] != "ed")
        e.loc[late, ["admission_type", "discharge_disposition"]] = ["elective", "snf"]
        e.loc[late, "end_time"] = e.loc[late, "end_time"] + pd.Timedelta(days=3)
        X2, _, _ = build_features(t, cfg, ix)
        rows = ix.sort_values("cutoff").drop_duplicates("patient_id")["index_id"] if how == "min" else X1.index
        pd.testing.assert_frame_equal(X1.loc[rows], X2.loc[rows], check_exact=True)


def test_readmission_still_denies_index_stay_diagnoses(mini_world):
    cfg = get_task("readmit30_discharge")
    assert "diagnoses" in cfg.current_encounter_denied_tables
    t = copy(mini_world)
    dx = t["diagnoses"]
    dx.loc[dx["encounter_id"] == "e2", "recorded_time"] = pd.Timestamp("2022-03-02 09:00")   # early stamp
    view = AsOfView(t, build_index_events(t, cfg), cfg)
    rows = view.rows("diagnoses")
    assert "N179" not in set(rows[rows["index_id"] == "e2"]["icd_code"])


# ------------------------------------------------------------------ the API path (real normalizer output)
@pytest.mark.parametrize("fixture", sorted((REPO_ROOT / "src/ma685/api/mocks").glob("request_check_*.json")),
                         ids=lambda p: p.stem)
def test_normalized_rn_entry_proposed_dx_never_reaches_X(fixture):
    from ma685.normalize import normalize_record

    req = json.loads(fixture.read_text(encoding="utf-8"))
    cfg = get_task(DX)

    def features(proposed):
        entry = {**req["entry"], "proposed_diagnosis": proposed}
        rec = normalize_record(entry, req.get("check_time"), req.get("date_format_hint"))
        cur = rec.tables["encounters"].iloc[0]
        ie = pd.DataFrame({"index_id": [cur["encounter_id"]], "patient_id": [cur["patient_id"]],
                           "cutoff": [pd.Timestamp(rec.check_time)], "label": ["other"]})
        X, _, _ = build_features(rec.tables, cfg, ie)
        return X

    X1 = features(req["entry"]["proposed_diagnosis"])
    for other in ("pulmonary embolism", "CHF", "I21.4", "something unmappable"):
        pd.testing.assert_frame_equal(X1, features(other), check_exact=True)


# ------------------------------------------------------------------ leak screen and split
def test_leak_screen_multiclass_reports_class():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.choice(["a", "b", "c"], 600))
    X = pd.DataFrame({"noise": rng.normal(size=600), "proxy_b": (y == "b") + rng.normal(0, 0.05, 600)})
    with pytest.raises(LeakSuspected, match="proxy_b"):
        leak_screen(X, y)
    res = leak_screen(X, y, raise_on_hit=False)
    top = res.iloc[0]
    assert top["feature"] == "proxy_b" and top["class"] == "b"


def _two_proxies(seed=0, n=900):
    rng = np.random.default_rng(seed)
    y = pd.Series(rng.choice(["a", "b", "c"], n))
    lab_b = ((y == "b") * 3 + rng.normal(0, 0.1, n)).where(rng.random(n) < 0.9)
    lab_c = ((y == "c") * 3 + rng.normal(0, 0.1, n))
    return pd.DataFrame({"lab_x_last": lab_b, "lab_y_last": lab_c, "noise": rng.normal(size=n)}), y


def test_leak_screen_allowlist_is_class_scoped():
    X, y = _two_proxies()
    allow_b = [{"feature": "lab_x_last", "class": "b", "reason": "diagnostic test"}]
    # lab_x allowed for class b only; lab_y (class c) still fails
    with pytest.raises(LeakSuspected, match="lab_y_last"):
        leak_screen(X, y, allowlist=allow_b)
    # an entry for the WRONG class does not allow it
    with pytest.raises(LeakSuspected, match="lab_x_last"):
        leak_screen(X[["lab_x_last", "noise"]], y,
                    allowlist=[{"feature": "lab_x_last", "class": "c", "reason": "wrong class"}])
    res = leak_screen(X[["lab_x_last", "noise"]], y, allowlist=allow_b)
    hit = res[(res["feature"] == "lab_x_last") & (res["class"] == "b")]
    assert len(hit) == 1 and bool(hit["allowlisted"].iloc[0])


def test_leak_screen_allowlist_glob_and_missingness():
    X, y = _two_proxies()
    X["lab_x_last"] = X["lab_x_last"].where(y == "b")       # value present only for class b
    allow = [{"feature": "lab_x_*", "class": "b", "reason": "ordered when suspected"},
             {"feature": "lab_y_*", "reason": "diagnostic test"}]
    res = leak_screen(X, y, allowlist=allow)
    miss = res[res["feature"] == "lab_x_last__missing"]
    assert len(miss) and miss.loc[miss["class"] == "b", "allowlisted"].all()
    with pytest.raises(LeakSuspected, match="lab_x_last__missing"):
        leak_screen(X, y, allowlist=allow[1:])


def test_leak_screen_requires_a_reason():
    X, y = _two_proxies()
    with pytest.raises(ValueError, match="reason"):
        leak_screen(X, y, allowlist=[{"feature": "lab_x_last", "class": "b"}])
    with pytest.raises(ValueError, match="reason"):
        leak_screen(X, y, allowlist=[{"feature": "lab_x_last", "reason": "  "}])


def test_leak_screen_screens_categorical_levels():
    rng = np.random.default_rng(4)
    y = pd.Series(rng.choice(["a", "b", "c"], 800))
    cc = np.where(y == "b", "fever", rng.choice(["cough", "pain"], 800)).astype(object)
    X = pd.DataFrame({"chief_complaint": cc, "noise": rng.normal(size=800)})
    with pytest.raises(LeakSuspected, match="chief_complaint=fever"):
        leak_screen(X, y)
    res = leak_screen(X, y, allowlist=[{"feature": "chief_complaint", "class": "b", "reason": "presenting sign"}])
    assert res.loc[res["feature"] == "chief_complaint=fever", "allowlisted"].any()


def test_hashed_split_is_independent_of_the_patient_set():
    ids = [f"p{i}" for i in range(2000)]
    a = hashed_test_patients(ids, 0.25, seed=685)
    b = hashed_test_patients(ids[:700] + ["new1", "new2"], 0.25, seed=685)
    assert 0.2 < len(a) / len(ids) < 0.3
    assert {p for p in ids[:700] if p in a} == {p for p in ids[:700] if p in b}
