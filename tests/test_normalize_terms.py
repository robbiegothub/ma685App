"""Term matching and the curated vocabularies (data/vocab)."""
import csv
import re
import time

import pytest
import yaml

from ma685 import REPO_ROOT
from ma685.contract.spec import DRUG_CLASSES, LAB_CODES, ALLERGEN_TYPES
from ma685.normalize import match_category, match_term, search_vocab
from ma685.normalize.config import target_group_for_code
from ma685.normalize.vocab import get_vocab, icd_key

VOCAB = REPO_ROOT / "data" / "vocab"


def rows(name):
    with open(VOCAB / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------------------------- vocab
def test_vocab_files_have_the_documented_columns():
    cols = {
        "diagnoses.csv": ["concept_id", "preferred_term", "icd10", "group", "specificity", "synonyms",
                          "abbreviations", "grouping_note"],
        "meds.csv": ["rxnorm", "ingredient", "drug_class", "synonyms", "brands"],
        "labs.csv": ["lab_code", "loinc", "preferred_name", "synonyms", "contract_unit", "accepted_units"],
        "allergens.csv": ["allergen_id", "preferred_term", "allergen_type", "rxnorm", "synonyms"],
        "abbreviations.csv": ["abbreviation", "expansion", "domain", "note"],
        "groups.csv": ["group", "display", "parent_group", "note"],
    }
    for name, expected in cols.items():
        with open(VOCAB / name, encoding="utf-8") as f:
            assert next(csv.reader(f)) == expected, name


def test_every_target_group_has_several_concepts_and_groups_exist():
    targets = [g["id"] for g in yaml.safe_load(open(REPO_ROOT / "config" / "diagnosis_targets.yaml"))["pool"]]
    dx = rows("diagnoses.csv")
    groups = {r["group"]: r for r in rows("groups.csv")}
    assert len(targets) == 15
    for t in targets:
        assert t in groups, t
        assert sum(r["group"] == t for r in dx) >= 3, t
    for r in dx:
        assert r["group"] in groups, r["concept_id"]
    for g in groups.values():   # hierarchy closes
        assert not g["parent_group"] or g["parent_group"] in groups
    assert len({r["concept_id"] for r in dx}) == len(dx)
    for needed in ("hypertension", "diabetes", "ckd", "copd_asthma", "heart_failure", "chronic_liver_disease",
                   "arrhythmia", "cad", "obesity", "cancer", "dementia", "cerebrovascular_history", "other"):
        assert any(r["group"] == needed for r in dx), needed


def test_icd_codes_are_well_formed_and_agree_with_target_prefixes():
    # concepts whose group comes from the CONCEPT, not from their code (each explains why in grouping_note)
    allowed_exceptions = {"aspiration_pneumonia", "emphysema", "decompensated_cirrhosis"}
    targets = {g["id"] for g in yaml.safe_load(open(REPO_ROOT / "config" / "diagnosis_targets.yaml"))["pool"]}
    for r in rows("diagnoses.csv"):
        code = r["icd10"]
        if not code:
            assert r["specificity"] == "grouping", r["concept_id"]
            continue
        assert re.fullmatch(r"[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?", code), (r["concept_id"], code)
        tgt = target_group_for_code(code)
        if r["concept_id"] in allowed_exceptions:
            assert r["grouping_note"] and r["group"] != (tgt or "other"), r["concept_id"]
            continue
        if tgt is not None:
            assert r["group"] == tgt, (r["concept_id"], code, r["group"], tgt)
        else:
            assert r["group"] not in targets, (r["concept_id"], code, r["group"])


def test_meds_labs_allergens_use_contract_vocabularies():
    for r in rows("meds.csv"):
        assert r["drug_class"] in DRUG_CLASSES, r
        assert not r["rxnorm"] or r["rxnorm"].isdigit()
    labs = rows("labs.csv")
    assert {r["lab_code"] for r in labs} == set(LAB_CODES)
    for r in labs:
        assert re.fullmatch(r"\d{1,7}-\d", r["loinc"]), r
        assert r["contract_unit"] in r["accepted_units"].split(";")
    for r in rows("allergens.csv"):
        assert r["allergen_type"] in ALLERGEN_TYPES
    meds = {r["ingredient"] for r in rows("meds.csv")}
    for m in ("furosemide", "metoprolol", "lisinopril", "insulin glargine", "metformin", "albuterol", "tiotropium",
              "prednisone", "warfarin", "apixaban", "heparin", "aspirin", "clopidogrel", "atorvastatin",
              "ceftriaxone", "azithromycin", "piperacillin-tazobactam", "vancomycin", "nitrofurantoin",
              "lactulose", "rifaximin", "spironolactone", "pantoprazole", "ondansetron", "morphine", "oxycodone",
              "lorazepam"):
        assert m in meds, m


# ---------------------------------------------------------------------------------------------- liver
@pytest.mark.parametrize("text,concept,group", [
    ("cirrhosis", "cirrhosis", "chronic_liver_disease"),
    ("Cirrhosis of the liver", "cirrhosis", "chronic_liver_disease"),
    ("stage 4 cirrhosis", "cirrhosis", "chronic_liver_disease"),
    ("liver failure", "liver_failure", "liver_decompensation"),
    ("hepatic failure", "liver_failure", "liver_decompensation"),
    ("ESLD", "esld", "liver_decompensation"),
    ("end stage liver disease", "esld", "liver_decompensation"),
    ("decompensated cirrhosis", "decompensated_cirrhosis", "liver_decompensation"),
    ("hepatic encephalopathy", "hepatic_encephalopathy", "liver_decompensation"),
    ("hepatorenal syndrome", "hepatorenal", "liver_decompensation"),
])
def test_liver_synonyms_map_to_specific_concepts(text, concept, group):
    m = match_term(text, "dx")
    assert (m.concept_id, m.group, m.status) == (concept, group, "auto")


def test_cirrhosis_and_liver_failure_stay_distinct_but_grouped():
    V = get_vocab()
    c, f = match_term("cirrhosis", "dx"), match_term("liver failure", "dx")
    assert c.concept_id != f.concept_id and c.code != f.code
    # grouped, not merged: liver_decompensation is a child of chronic_liver_disease
    assert V.groups["liver_decompensation"]["parent_group"] == "chronic_liver_disease"
    assert V.related_groups(c.group, f.group)
    e = match_term("ESLD", "dx")
    assert e.concept_id != f.concept_id and e.group == f.group


def test_typos_go_to_review_not_auto():
    for text, concept, group in [("cirhosis", "cirrhosis", "chronic_liver_disease"),
                                 ("pnuemonia", "pneumonia_unspecified", "pneumonia"),
                                 ("decompensated cirhosis", "decompensated_cirrhosis", "liver_decompensation"),
                                 ("liver falure", "liver_failure", "liver_decompensation"),
                                 ("pyelonephritus", "pyelonephritis", "uti")]:
        m = match_term(text, "dx")
        assert (m.concept_id, m.group) == (concept, group), text
        assert m.status == "review" and m.method == "fuzzy" and 0.75 <= m.confidence < 0.92, (text, m)
        assert m.candidates and m.candidates[0]["concept_id"] == concept


@pytest.mark.parametrize("text", ["asdfgh", "the patient is fine", "zzz", "qwerty uiop", "12345"])
def test_nonsense_is_unmapped_and_kept(text):
    m = match_term(text, "dx")
    assert m.status == "unmapped" and m.concept_id is None and m.raw == text


def test_meaning_flips_are_never_fuzzy_matched():
    m = match_term("hypoglycemai", "dx")
    assert m.concept_id in (None, "hypoglycemia", "t2dm_hypoglycemia")
    m = match_term("hyperkalemai", "dx")
    assert m.concept_id != "hypokalemia"
    assert match_term("hypoglycemia", "dx").concept_id == "hypoglycemia"
    assert match_term("hyperglycemia", "dx").concept_id == "hyperglycemia"


@pytest.mark.parametrize("text,concept", [
    ("CHF", "heart_failure_unspecified"), ("CHF exac", "heart_failure_unspecified"),
    ("HFrEF", "systolic_hf"), ("PNA", "pneumonia_unspecified"), ("UTI", "uti"), ("PE", "pe"),
    ("NSTEMI", "nstemi"), ("STEMI", "stemi"), ("DKA", "dka"), ("AKI", "aki"), ("GIB", "gi_bleed"),
    ("UGIB", "ugib"), ("HTN", "hypertension"), ("DM2", "diabetes_t2"), ("afib", "afib"), ("A-fib", "afib"),
    ("COPD exac", "copd_exacerbation"), ("afib with RVR", "afib"), ("acute on chronic systolic CHF",
                                                                    "acute_on_chronic_systolic_hf"),
    ("RLL pneumonia", "lobar_pneumonia"), ("cellulitis RLE", "cellulitis_rle"),
])
def test_abbreviations_and_synonyms(text, concept):
    m = match_term(text, "dx")
    assert m.concept_id == concept and m.status == "auto", (text, m)


def test_ambiguous_abbreviation_goes_to_review():
    m = match_term("ARF", "dx")   # acute renal failure OR acute respiratory failure
    assert m.status == "review" and len({c["group"] for c in m.candidates}) >= 2


@pytest.mark.parametrize("text", ["I50.9", "i509", "I509", "CHF (I50.9)", "heart failure [I50.9]"])
def test_codes_mixed_with_text(text):
    m = match_term(text, "dx")
    assert m.group == "heart_failure" and icd_key(m.code) == "I509" and m.status == "auto", (text, m)


def test_code_wins_when_consistent_and_specific():
    m = match_term("Heart failure (I50.23)", "dx")
    assert m.concept_id == "acute_on_chronic_systolic_hf" and m.status == "auto"
    m = match_term("decompensated cirrhosis (K74.60)", "dx")   # text is a more specific child concept
    assert m.concept_id == "decompensated_cirrhosis" and icd_key(m.code) == "K7460"


def test_conflicting_code_and_text_go_to_review():
    m = match_term("pneumonia (I50.9)", "dx")
    assert m.status == "review" and m.method == "code_text_conflict"
    assert m.group == "heart_failure"   # code wins, a human confirms
    assert {c["group"] for c in m.candidates} >= {"heart_failure", "pneumonia"}


def test_uncurated_codes_use_target_prefix_with_review():
    """Uncurated codes map only by prefix -> review, with or without the optional CMS file."""
    ext = bool(get_vocab().external_icd)
    m = match_term("J18.8", "dx")
    assert m.group == "pneumonia" and icd_key(m.code) == "J188" and m.status == "review"
    assert m.method == ("icd_code_external" if ext else "icd_prefix")
    m = match_term("pneumonia (J18.8)", "dx")      # text agrees with the code's prefix group
    assert m.group == "pneumonia" and m.status == "auto" and icd_key(m.code) == "J188"
    m = match_term("Z87.891", "dx")
    assert m.status == "review" and m.group == "other"


@pytest.mark.parametrize("code,concept,group", [("K85.9", "acute_pancreatitis", "pancreatitis"),
                                                ("I50", "heart_failure_unspecified", "heart_failure"),
                                                ("J18", "pneumonia_unspecified", "pneumonia"),
                                                ("K74.6", "cirrhosis", "chronic_liver_disease")])
def test_category_header_codes_are_real_codes_with_review(code, concept, group):
    m = match_term(code, "dx")
    assert (m.method, m.concept_id, m.group, m.status) == ("icd_category", concept, group, "review")
    assert icd_key(m.code) == icd_key(code)


def test_group_for_code_is_stable_and_vocab_based():
    from ma685.normalize.vocab import group_for_code
    cases = {"I50.9": "heart_failure", "i509": "heart_failure", "I5022": "heart_failure", "J18.8": "pneumonia",
             "K74.60": "chronic_liver_disease", "K76.82": "liver_decompensation", "I20.9": "cad", "I20.0": "acs",
             "E11.51": "diabetes", "E11.10": "dka", "N18.1": "ckd", "C78.7": "cancer", "R42": "symptom_other",
             "Z87.891": "other", "": "other", None: "other"}
    for code, group in cases.items():
        assert group_for_code(code) == group, code
    # every curated code maps to its canonical concept's group
    V = get_vocab()
    for key, cid in V.domains["dx"].codes.items():
        assert group_for_code(key) == V.domains["dx"].concepts[cid].group


def test_works_without_the_optional_cms_file(monkeypatch, tmp_path):
    from ma685.normalize import terms, vocab
    V = vocab.Vocab(external_dir=tmp_path)   # empty dir: curated vocabulary only
    assert not V.external_icd
    monkeypatch.setattr(terms, "get_vocab", lambda: V)
    terms.clear_caches()
    try:
        m = match_term("J18.8", "dx")
        assert (m.group, m.method, m.status) == ("pneumonia", "icd_prefix", "review")
        assert match_term("K85.9", "dx").method == "icd_category"
        from ma685.normalize.vocab import group_for_code
        assert group_for_code("E11.51") == "diabetes"   # same result without the CMS file
        m = match_term("X99.999", "dx")
        assert m.method == "icd_unknown" and m.status == "review"
        assert match_term("cirhosis", "dx").concept_id == "cirrhosis"
        assert match_term("CHF (I50.9)", "dx").status == "auto"
        assert search_vocab("I50", "dx")[0]["code"].startswith("I50")
    finally:
        terms.clear_caches()


def test_invalid_code_only_when_nothing_starts_with_it():
    m = match_term("X99.999", "dx")
    if get_vocab().external_icd:
        assert m.method == "icd_invalid" and m.status == "unmapped"
    else:
        assert m.status != "auto"


def test_decompensated_cirrhosis_group_comes_from_concept_not_code():
    m = match_term("decompensated cirhosis", "dx")
    assert (m.concept_id, m.group, m.status) == ("decompensated_cirrhosis", "liver_decompensation", "review")
    note = get_vocab().concept("dx", "decompensated_cirrhosis").note
    assert "CONCEPT" in note and "chronic_liver_disease" in note
    assert match_term("K74.60", "dx").group == "chronic_liver_disease"


@pytest.mark.parametrize("text", ["r/o PE", "rule out PE", "?PE", "? sepsis", "no evidence of pneumonia",
                                  "possible pneumonia", "PE vs pneumonia"])
def test_negation_and_uncertainty_cues_go_to_review(text):
    m = match_term(text, "dx")
    assert m.status == "review" and m.method.startswith("negation_or_uncertainty"), (text, m)


def test_history_cue_review_unless_problem_list():
    assert match_term("h/o CHF", "dx").status == "review"
    m = match_term("h/o CHF", "dx", role="problem_list")
    assert m.concept_id == "heart_failure_unspecified" and m.status == "auto"
    assert match_term("hx of stroke", "dx").concept_id == "stroke_history"
    assert match_term("history of PE", "dx").concept_id == "history_pe"


def test_acs_contract_decision_and_no_I64():
    assert match_term("unstable angina", "dx").group == "acs"
    assert match_term("angina", "dx").group == "cad"
    assert match_term("I20.9", "dx").group == "cad"
    assert not any(r["icd10"].startswith("I64") for r in rows("diagnoses.csv"))


def test_urosepsis_has_no_code_and_is_never_auto():
    m = match_term("urosepsis", "dx")
    assert m.group == "sepsis" and m.code is None and m.status == "review"


# ---------------------------------------------------------------------------------------------- other domains
@pytest.mark.parametrize("text,ing,cls", [
    ("Lasix", "furosemide", "diuretic"), ("furosemide 40 mg IV", "furosemide", "diuretic"),
    ("metoprolol tartrate 25 mg PO BID", "metoprolol", "beta_blocker"), ("Zosyn", "piperacillin-tazobactam",
                                                                         "antibiotic"),
    ("Eliquis", "apixaban", "anticoagulant"), ("ASA 81 mg", "aspirin", "antiplatelet"),
    ("Lantus", "insulin glargine", "insulin"), ("4603", "furosemide", "diuretic"),
])
def test_medications(text, ing, cls):
    m = match_term(text, "med")
    assert (m.concept_id, m.group, m.status) == (ing, cls, "auto"), (text, m)


def test_med_typo_review_and_ambiguous_ms():
    m = match_term("metformn", "med")
    assert m.concept_id == "metformin" and m.status == "review"
    assert match_term("MS", "med").status == "review"


@pytest.mark.parametrize("text,code", [("WBC", "wbc"), ("trop", "troponin"), ("hs-TnI", "troponin"),
                                       ("Na", "sodium"), ("K", "potassium"), ("Creat", "creatinine"),
                                       ("D-dimer", "d_dimer"), ("T bili", "bilirubin"), ("PT/INR", "inr"),
                                       ("2160-0", "creatinine"), ("Lactic acid", "lactate"), ("BNP", "bnp")])
def test_labs(text, code):
    m = match_term(text, "lab")
    assert m.concept_id == code and m.status == "auto", (text, m)


def test_nt_probnp_is_not_bnp():
    m = match_term("NT-proBNP", "lab")
    assert m.concept_id is None and m.status == "unmapped"


@pytest.mark.parametrize("text,aid,typ", [("PCN", "penicillins", "drug"), ("adhesive tape", "adhesive", "other"), ("sulfa", "sulfonamide_antibiotics", "drug"),
                                          ("NSAIDs", "nsaids", "drug"), ("codeine", "codeine", "drug"),
                                          ("latex", "latex", "environmental"), ("peanuts", "peanut", "food"),
                                          ("shellfish", "shellfish", "food"),
                                          ("iodine contrast", "iodinated_contrast", "drug")])
def test_allergens(text, aid, typ):
    m = match_term(text, "allergen")
    assert (m.concept_id, m.group, m.status) == (aid, typ, "auto")


def test_categories():
    assert match_category("patients.sex", "F").concept_id == "female"
    assert match_category("encounters.chief_complaint", "passed out").concept_id == "syncope"
    assert match_category("encounters.chief_complaint", "burning urination").concept_id == "urinary_symptoms"
    assert match_category("encounters.chief_complaint", "red swollen leg").concept_id == "skin_infection"
    assert match_category("encounters.chief_complaint", "coffee ground emesis").concept_id == "gi_bleeding"
    assert match_category("encounters.chief_complaint", "vomiting blood").status == "auto"
    m = match_category("encounters.chief_complaint", "itchy toes")
    assert m.concept_id == "other" and m.status == "unmapped"
    assert match_category("dx_role", "Working").concept_id == "initial"
    assert match_category("dx_role", "Discharge Diagnosis").concept_id == "final_principal"
    assert match_category("dx_role", "Problem list").concept_id == "problem_list"
    assert match_category("measure", "HeartRate").concept_id == "hr"


# ---------------------------------------------------------------------------------------------- search
def test_search_vocab_shape_and_ranking():
    from ma685.api.dx_schemas import VocabSearchResult
    res = search_vocab("cirr", "dx")
    assert res and res[0]["concept_id"] in ("cirrhosis", "decompensated_cirrhosis")
    for r in res:
        VocabSearchResult(**r)
    assert search_vocab("I50", "dx", 3)[0]["matched_on"] == "code"
    assert search_vocab("lasix", "med")[0]["concept_id"] == "furosemide"
    assert search_vocab("CHF", "dx")[0]["concept_id"] == "heart_failure_unspecified"
    assert search_vocab("pnuemonia", "dx")[0]["group"] == "pneumonia"
    assert search_vocab("", "dx") == []


def test_matching_is_fast():
    t = time.perf_counter()
    for i in range(300):
        match_term(f"pnuemonia{i % 7}", "dx")
        search_vocab(f"hep{i % 5}", "dx")
    assert time.perf_counter() - t < 6.0


@pytest.mark.parametrize("text,domain,concept", [
    ("Troponin I HS", "lab", "troponin"), ("GLUCOSE, POC", "lab", "glucose"), ("Lactic acid, whole blood", "lab", "lactate"),
    ("Prothrombin INR", "lab", "inr"), ("zofran 4mg ODT", "med", "ondansetron"), ("heparin gtt", "med", "heparin"),
    ("Ventolin HFA", "med", "albuterol"), ("lispro sliding scale", "med", "insulin lispro"),
    ("NS bolus 1L", "med", "sodium chloride"), ("Flomax", "med", "tamsulosin"), ("Aricept", "med", "donepezil"),
    ("fluticasone/salmeterol", "med", "fluticasone-salmeterol"), ("unwell", "dx", "malaise"),
])
def test_messy_extract_spellings(text, domain, concept):
    m = match_term(text, domain)
    assert m.concept_id == concept and m.status == "auto", (text, m)


def test_ambiguous_med_abbreviations_review():
    assert match_term("CTX 1 g", "med").status == "review"
    assert match_term("dex 10mg", "med").status == "review"


def test_exact_cms_description_when_available():
    V = get_vocab()
    if not V.external_icd:
        pytest.skip("optional CMS file not present")
    m = match_term("Benign prostatic hyperplasia without lower urinary tract symptoms", "dx")
    assert icd_key(m.code) == "N400" and m.method == "icd_description_external" and m.status == "review"
