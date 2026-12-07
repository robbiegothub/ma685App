"""Leakage rules, tested against a hand-built world with known timestamps."""
import numpy as np
import pandas as pd
import pytest

from ma685.cohort.asof import AsOfView
from ma685.cohort.tasks import TaskConfig, build_index_events, get_task
from ma685.features.build import build_features
from ma685.split import LeakSuspected, leak_screen

ED = "ed_admit_triage"
RA = "readmit30_discharge"


def view_for(tables, task):
    cfg = get_task(task)
    return AsOfView(tables, build_index_events(tables, cfg), cfg)


def test_ed_cutoff_is_triage_plus_60(mini_world):
    ix = build_index_events(mini_world, get_task(ED)).set_index("index_id")
    assert ix.loc["e1", "cutoff"] == pd.Timestamp("2022-03-01 11:10")
    assert ix.loc["e1", "label"] == 1 and ix.loc["e5", "label"] == 0


def test_lab_visibility_uses_result_time_strictly(mini_world):
    labs = view_for(mini_world, ED).rows("labs")
    e1 = labs[labs["index_id"] == "e1"]
    visible = set(zip(e1["lab_code"], e1["value"]))
    assert ("lactate", 2.5) in visible                 # resulted before cutoff
    assert ("troponin", 50.0) not in visible           # resulted exactly AT cutoff -> hidden
    assert ("lactate", 9.9) not in visible             # ordered before cutoff, resulted after -> hidden
    assert ("creatinine", 1.0) not in visible          # unknown result_time -> never visible
    assert ("creatinine", 2.1) in visible              # prior encounter value


def test_post_cutoff_vitals_hidden(mini_world):
    v = view_for(mini_world, ED).rows("vitals")
    assert v[v["index_id"] == "e1"]["value"].tolist() == [120]


def test_current_visit_diagnoses_denied_even_with_early_timestamp(mini_world):
    dx = view_for(mini_world, ED).rows("diagnoses")
    e1 = dx[dx["index_id"] == "e1"]
    assert "J189" not in set(e1["icd_code"])           # current ED dx, timestamp looks early but denied
    assert "I509" in set(e1["icd_code"])               # prior admission dx is fine


def test_index_encounter_never_exposes_disposition(mini_world):
    enc = view_for(mini_world, ED).index_encounter()
    assert "ed_disposition" not in enc.columns and "end_time" not in enc.columns


def test_denied_field_in_allowlist_is_rejected():
    cfg = get_task(ED)
    with pytest.raises(ValueError, match="denied"):
        TaskConfig(**{**cfg.__dict__, "current_encounter_fields": cfg.current_encounter_fields + ["ed_disposition"]})


def test_prior_encounters_exclude_index_and_future(mini_world):
    e = view_for(mini_world, ED).rows("encounters")
    assert set(e[e["index_id"] == "e1"]["encounter_id"]) == {"e0"}


def test_readmission_labels_and_planned_exclusion(mini_world):
    ix = build_index_events(mini_world, get_task(RA)).set_index("index_id")
    assert ix.loc["e2", "label"] == 1      # emergency readmission 14 days later
    assert ix.loc["e3", "label"] == 0
    assert ix.loc["e6", "label"] == 0      # only an ELECTIVE (planned) admission followed
    assert ix.loc["e2", "cutoff"] == pd.Timestamp("2022-03-06 11:00")


def test_readmission_index_stay_final_codes_hidden_by_default(mini_world):
    dx = view_for(mini_world, RA).rows("diagnoses")
    assert "N179" not in set(dx[dx["index_id"] == "e2"]["icd_code"])   # coded at discharge = cutoff
    labs = view_for(mini_world, RA).rows("labs")
    assert 128.0 in set(labs[labs["index_id"] == "e2"]["value"])        # in-stay lab before discharge


def test_features_invariant_to_post_cutoff_perturbation(mini_world):
    """Altering every row that is not visible must not change a single feature value."""
    cfg = get_task(ED)
    X1, _, _ = build_features(mini_world, cfg)
    t2 = {k: v.copy() for k, v in mini_world.items()}
    ix = build_index_events(mini_world, cfg)
    cutoff_by_patient = ix.groupby("patient_id")["cutoff"].min()
    for name, col in [("labs", "result_time"), ("vitals", "charttime")]:
        df = t2[name]
        late = df[col].isna() | (df[col] >= df["patient_id"].map(cutoff_by_patient))
        df.loc[late, "value"] = 99999.0
    X2, _, _ = build_features(t2, cfg)
    pd.testing.assert_frame_equal(X1, X2)


def test_feature_values_from_mini_world(mini_world):
    X, meta, _ = build_features(mini_world, get_task(ED))
    r = X.loc["e1"]
    assert r["lab_lactate_last"] == 2.5 and np.isnan(r["lab_troponin_last"])
    assert r["vital_hr_max"] == 120
    assert r["dx_chf"] == 1 and r["charlson_score"] >= 1
    assert r["n_prior_inpatient_365d"] == 1
    assert "race" not in X.columns and "race" in meta.columns   # race used for fairness only


def test_leak_screen_trips_on_label_proxy():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 2, 500))
    X = pd.DataFrame({"noise": rng.normal(size=500), "proxy": y + rng.normal(0, 0.05, 500)})
    with pytest.raises(LeakSuspected, match="proxy"):
        leak_screen(X, y)
    res = leak_screen(X, y, allowlist=[{"feature": "proxy", "reason": "test"}])
    assert res.iloc[0]["feature"] == "proxy"


def test_leak_screen_catches_informative_missingness():
    rng = np.random.default_rng(1)
    y = pd.Series(rng.integers(0, 2, 500))
    lab = pd.Series(rng.normal(size=500)).where(y == 1)  # drawn only for positives
    with pytest.raises(LeakSuspected, match="__missing"):
        leak_screen(pd.DataFrame({"late_lab": lab}), y)
