"""Decision support (src/ma685/decision.py): thresholds, agreement, completeness, alternatives, evidence."""
import json

import numpy as np
import pandas as pd
import pytest

from ma685 import decision as D
from ma685.api.dx_schemas import Alternative, Completeness, EvidenceItem
from ma685.models.registry import make_model

CFG = D.load_config()
CLASSES = ["pneumonia", "heart_failure", "other"]


# ------------------------------------------------------------------ thresholds
def test_derive_thresholds_meets_targets_on_oof():
    rng = np.random.default_rng(0)
    n = 4000
    correct = (rng.random(n) < 0.7).astype(int)
    s = np.clip(np.where(correct == 1, rng.beta(6, 2, n), rng.beta(2, 5, n)), 0, 1)
    th = D.derive_thresholds(s, correct, CFG)
    assert th["derived_on"] == "oof" and 0 <= th["uncertain"] <= th["well_supported"] <= 1
    a = th["achieved_on_oof"]
    assert a["alert_rate_when_correct"] <= CFG["agreement"]["max_alert_rate_when_correct"] + 1e-9
    assert th["precision_target_met"] and a["precision_well_supported"] >= 0.90
    # the cutoff is the smallest one that reaches the precision target: one step lower would not
    lower = s[s < th["well_supported"]].max()
    assert correct[s >= lower].mean() < 0.90 or (s >= lower).sum() < 10
    assert set(th["labels"]) == set(D.LEVELS)


def test_derive_thresholds_collapses_when_well_supported_below_uncertain():
    rng = np.random.default_rng(1)
    n = 2000
    s = rng.random(n)
    correct = (rng.random(n) < 0.95).astype(int)        # almost all correct: precision met at a low cutoff
    th = D.derive_thresholds(s, correct, CFG)
    assert th["uncertain"] == th["well_supported"]
    assert any("two levels" in w for w in th["warnings"])


def test_derive_thresholds_falls_back_to_config_with_few_cases():
    th = D.derive_thresholds([0.2, 0.9, 0.5], [0, 1, 1], CFG)
    assert th["derived_on"] == "config_default"
    assert (th["well_supported"], th["uncertain"]) == (0.55, 0.20)


def test_derive_thresholds_unreachable_precision_warns():
    rng = np.random.default_rng(2)
    s = rng.random(1000)
    correct = (rng.random(1000) < 0.3).astype(int)       # support carries no signal
    th = D.derive_thresholds(s, correct, CFG)
    assert th["precision_target_met"] is False and th["warnings"]


def test_load_thresholds_default_and_per_model(tmp_path):
    payload = {"well_supported": 0.6, "uncertain": 0.25, "derived_on": "oof", "model": "lgbm",
               "per_model": {"logreg": {"well_supported": 0.5, "uncertain": 0.2, "derived_on": "oof"}}}
    (tmp_path / "decision_support.json").write_text(json.dumps(payload))
    assert D.load_thresholds(tmp_path)["well_supported"] == 0.6
    assert D.load_thresholds(tmp_path, model="logreg")["well_supported"] == 0.5


# ------------------------------------------------------------------ agreement
TH = {"well_supported": 0.6, "uncertain": 0.25}


@pytest.mark.parametrize("p,comp,level,reduced", [
    (0.80, 1.0, "well_supported", False), (0.40, 1.0, "uncertain", False), (0.10, 1.0, "not_well_supported", False),
    (0.80, 0.3, "uncertain", True), (0.10, 0.3, "uncertain", True), (0.40, 0.3, "uncertain", False),
    (0.60, None, "well_supported", False), (0.25, 0.9, "uncertain", False),
])
def test_agreement_levels_and_completeness(p, comp, level, reduced):
    lv, label, red = D.agreement(p, TH, comp, CFG)
    assert (lv, red) == (level, reduced)
    assert label == {x["id"]: x["label"] for x in CFG["agreement"]["levels"]}[level]
    assert "wrong" not in label.lower()


def test_agreement_requires_probability():
    with pytest.raises(ValueError):
        D.agreement(float("nan"), TH, 1.0, CFG)


# ------------------------------------------------------------------ completeness
def test_completeness_counts_key_fields():
    full = {"age": 70.0, "sex": "female", "chief_complaint": "dyspnea", "acuity": 2.0,
            **{f"vital_{m}_last": 1.0 for m in ("hr", "sbp", "rr", "spo2", "temp")},
            **{f"lab_{c}_last": 1.0 for c in ("wbc", "hgb", "sodium", "potassium", "creatinine", "glucose")}}
    c = D.completeness(pd.DataFrame([full]), CFG)
    assert c["score"] == 1.0 and c["missing_key_fields"] == [] and c["warning"] is None
    Completeness(**c)
    sparse = {**{k: np.nan for k in full}, "age": 70.0, "sex": "unknown", "chief_complaint": "chest_pain",
              "vital_hr_max": 110.0}
    c = D.completeness(pd.DataFrame([sparse]), CFG)
    assert c["score"] == pytest.approx(3 / 15)   # age, chief complaint, heart rate of 15 key fields
    assert "vitals.hr" not in c["missing_key_fields"] and "demographics.sex" in c["missing_key_fields"]
    assert "labs.wbc" in c["missing_key_fields"] and c["warning"] and c["confidence_reduced"] is False
    Completeness(**c)


# ------------------------------------------------------------------ alternatives
def test_alternatives_exclude_proposed_and_sort():
    disp = D.load_displays()
    assert disp["heart_failure"] == "Heart failure exacerbation" and "other" in disp
    alts = D.alternatives(np.array([0.5, 0.3, 0.2]), CLASSES, exclude="pneumonia", k=3, displays=disp)
    assert [a["group"] for a in alts] == ["heart_failure", "other"]
    assert alts[0]["display"] == "Heart failure exacerbation" and alts[1]["display"] == D.OTHER_DISPLAY
    for a in alts:
        Alternative(**a)
    assert len(D.alternatives(np.array([0.5, 0.3, 0.2]), CLASSES, None, 2, disp)) == 2


# ------------------------------------------------------------------ evidence
def test_describe_feature_plain_language():
    assert D.describe_feature("lab_wbc_last", 15.2) == ("WBC elevated (15.2 x10^3/uL)", "15.2 x10^3/uL")
    assert D.describe_feature("lab_wbc_max", 15.2)[0] == "WBC elevated (highest 15.2 x10^3/uL)"
    assert D.describe_feature("vital_temp_max", 36.8)[0] == "No fever (temp highest 36.8 degC)"
    assert D.describe_feature("vital_temp_last", 38.9)[0] == "Fever (temp 38.9 degC)"
    assert D.describe_feature("vital_spo2_min", 88.0)[0] == "Low oxygen saturation (lowest 88 %)"
    assert D.describe_feature("lab_d_dimer_last", 2400.0)[0] == "D-dimer elevated (2,400 ng/mL FEU)"
    assert D.describe_feature("lab_bnp_last", np.nan)[0] == "BNP not available"
    assert D.describe_feature("hx_heart_failure", 1)[0] == "History of heart failure"
    assert D.describe_feature("dx_chf", 1)[0] == "History of heart failure"
    assert D.describe_feature("hx_copd_asthma", 0)[0] == "No recorded history of COPD or asthma"
    assert D.describe_feature("chief_complaint", "chest_pain")[0] == "Chief complaint: chest pain"
    assert D.describe_feature("med_class_diuretic", 1)[0] == "Medication list includes diuretic"
    assert D.describe_feature("n_prior_ed_365d", 3)[0] == "3 ED visits in the past 365 days"


@pytest.fixture(scope="module")
def mc_model():
    rng = np.random.default_rng(5)
    n = 700
    X = pd.DataFrame({
        "age": rng.normal(65, 15, n),
        "lab_wbc_max": rng.gamma(4, 2.2, n),
        "lab_bnp_last": np.where(rng.random(n) < 0.3, np.nan, rng.lognormal(5, 1.2, n)),
        "vital_temp_max": rng.normal(37.2, 0.8, n),
        "hx_heart_failure": (rng.random(n) < 0.2).astype(int),
        "insurance": rng.choice(["medicare", "private"], n).astype(object),
        "chief_complaint": rng.choice(["fever", "dyspnea", "chest_pain"], n).astype(object),
    })
    s_pn = 0.3 * X["lab_wbc_max"] + 1.5 * (X["vital_temp_max"] - 37.2)
    s_hf = np.log(X["lab_bnp_last"].fillna(150)) - 4 + 1.5 * X["hx_heart_failure"]
    z = np.column_stack([s_pn - 2.5, s_hf - 1, np.zeros(n)])
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    y = np.array([CLASSES[rng.choice(3, p=r)] for r in p], dtype=object)
    models = {name: make_model(name, n_jobs=1, params=params).fit(X, y, np.arange(n), classes=CLASSES)
              for name, params in [("logreg", {}), ("lgbm", {"clf__n_estimators": 60}),
                                   ("ebm", {"clf__outer_bags": 2, "clf__interactions": 2})]}
    return models, X


@pytest.mark.parametrize("name", ["logreg", "lgbm", "ebm"])
def test_evidence_items(mc_model, name):
    models, X = mc_model
    m = models[name]
    row = X.iloc[[0]].copy()
    row["lab_wbc_max"], row["vital_temp_max"] = 15.2, 36.8
    items = D.evidence(m, row, target_class="pneumonia", top_k=4)
    assert 1 <= len(items) <= 4
    for it in items:
        EvidenceItem(**it)
        assert it["text"].endswith(": " + it["direction"])
        assert (it["contribution"] > 0) == (it["direction"] == "supports")
        assert "wrong" not in it["text"].lower()
        assert it["feature"] != "insurance" and "insurance" not in it["feature"]
    assert sorted([abs(i["contribution"]) for i in items], reverse=True) == [abs(i["contribution"]) for i in items]
    texts = " | ".join(i["text"] for i in items)
    assert "WBC elevated (highest 15.2 x10^3/uL)" in texts or "No fever (temp highest 36.8 degC)" in texts


def test_evidence_contributions_add_up_per_raw_feature(mc_model):
    """One-hot levels and missing indicators collapse onto their raw feature without losing mass."""
    models, X = mc_model
    m = models["logreg"]
    row = X.iloc[[3]]
    items = D.evidence(m, row, target_class="heart_failure", top_k=50)
    contrib, base, _ = m.contributions(row, target_class="heart_failure")
    fmap = D._raw_feature_map(m, contrib.columns)
    clinical = [c for c in contrib.columns if fmap[c] != "insurance"]
    assert sum(i["contribution"] for i in items) == pytest.approx(contrib.iloc[0][clinical].sum(), abs=1e-9)
    assert {i["feature"] for i in items} <= set(m.feature_names_in_)


def test_evidence_collapses_summaries_of_one_measurement():
    """One temperature reading must give one 'Fever' item, not first/min/max copies; prior-visit values and
    unrelated features stay separate; the family's net contribution decides the direction."""
    import pandas as pd
    from ma685.decision import _collapse_measure_families, _measure_family

    assert _measure_family("vital_temp_max") == "vital_temp"
    assert _measure_family("lab_d_dimer_first") == "lab_d_dimer"
    assert _measure_family("hx_heart_failure_n") == "hx_heart_failure"
    assert _measure_family("lab_creatinine_prior_last") == "lab_creatinine_prior_last"
    agg = pd.Series({"vital_temp_first": 0.5, "vital_temp_min": 0.3, "vital_temp_max": 0.6,
                     "lab_wbc_max": 0.4, "lab_wbc_first": -0.1, "lab_creatinine_prior_last": 0.2,
                     "hx_heart_failure": 0.7, "hx_heart_failure_n": 0.2, "lab_bnp_max": -0.3, "lab_bnp_n": 0.3})
    out = _collapse_measure_families(agg)
    assert out["vital_temp_max"] == pytest.approx(1.4) and "vital_temp_first" not in out
    assert out["lab_wbc_max"] == pytest.approx(0.3)
    assert out["lab_creatinine_prior_last"] == pytest.approx(0.2)
    assert out["hx_heart_failure"] == pytest.approx(0.9)
    assert not any(k.startswith("lab_bnp") for k in out.index)   # nets to zero: nothing to show


def test_evidence_phrases_name_the_range_and_prior_values():
    from ma685.decision import describe_feature
    assert describe_feature("vital_sbp_last", 150)[0] == "Systolic BP within 90-160 mmHg (150 mmHg)"
    assert describe_feature("lab_creatinine_prior_last", 2.4)[0].startswith("Previous Creatinine (past year) elevated")
    assert describe_feature("lab_d_dimer_max", None)[0].endswith("not available")


def test_evidence_shows_one_item_per_condition_across_comorbidity_codings():
    """'History of chronic liver disease' (vocab group) and 'History of liver disease' (Charlson) are one item."""
    import pandas as pd
    from ma685.decision import _collapse_measure_families

    agg = pd.Series({"hx_chronic_liver_disease": 1.3, "dx_mild_liver": 0.4, "hx_chronic_liver_disease_n": 0.1,
                     "dx_chf": -0.2, "hx_heart_failure": -0.5, "lab_plt_first": 0.9})
    out = _collapse_measure_families(agg)
    assert set(out.index) == {"hx_chronic_liver_disease", "hx_heart_failure", "lab_plt_first"}
    assert out["hx_chronic_liver_disease"] == pytest.approx(1.8)
    assert out["hx_heart_failure"] == pytest.approx(-0.7)
