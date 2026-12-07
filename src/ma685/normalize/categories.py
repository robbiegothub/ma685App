"""Free text -> contract categorical vocabularies (sex, chief_complaint, dispositions, dx_role, measure, ...).

Allowed values always come from the contract (src/ma685/contract/spec.py), so additions there are picked up.
Order: exact -> curated synonym (quality.rules.SYNONYMS + EXTRA below) -> keyword (complaints, complications)
-> fuzzy (review) -> fallback level unknown/other (status unmapped; the raw text stays in provenance).
"""
from __future__ import annotations

import re
from functools import lru_cache

from rapidfuzz import process
from rapidfuzz.distance import OSA

from ..contract.spec import DX_ROLES, TABLES, VITAL_MEASURES
from ..quality.rules import SYNONYMS as QUALITY_SYNONYMS
from .config import conf, load_config, review_conf, status_for
from .terms import Match
from .text import clean_str, compact, norm_text


def _k(s: str) -> str:
    return "_".join(norm_text(s).replace("/", " / ").split()).replace("_/_", "/")


# Extra synonyms (keys are free text; normalized at load). Values must be allowed contract values.
EXTRA: dict[str, dict[str, str]] = {
    "sex": {"female": "female", "f": "female", "fem": "female", "woman": "female", "girl": "female",
            "male": "male", "m": "male", "man": "male", "boy": "male", "x": "other", "non binary": "other",
            "nonbinary": "other", "intersex": "other", "other": "other", "u": "unknown", "unk": "unknown",
            "unknown": "unknown", "not recorded": "unknown", "declined": "unknown"},
    "race": {"white or caucasian": "white", "wht": "white", "w": "white", "caucasian": "white",
             "blk": "black", "aa": "black", "african american": "black", "black african american": "black",
             "b": "black", "asian indian": "asian", "chinese": "asian", "filipino": "asian", "vietnamese": "asian",
             "korean": "asian", "japanese": "asian", "south asian": "asian", "east asian": "asian",
             "native american": "other", "american indian": "other", "alaska native": "other",
             "pacific islander": "other", "native hawaiian": "other", "multiple": "other", "mixed": "other",
             "other race": "other", "hispanic": "other", "unknown": "unknown", "unk": "unknown",
             "refused": "unknown", "not reported": "unknown", "declined": "unknown"},
    "ethnicity": {"hisp": "hispanic", "latinx": "hispanic", "latina": "hispanic", "latino": "hispanic",
                  "hispanic latino": "hispanic", "hispanic or latino": "hispanic", "y": "hispanic", "yes": "hispanic",
                  "non hispanic": "not_hispanic", "not hispanic": "not_hispanic", "nonhispanic": "not_hispanic",
                  "not hispanic or latino": "not_hispanic", "n": "not_hispanic", "no": "not_hispanic",
                  "non hispanic or latino": "not_hispanic", "nh": "not_hispanic", "non hisp": "not_hispanic",
                  "unknown": "unknown", "refused": "unknown"},
    "language": {"english": "english", "en": "english", "eng": "english", "en us": "english",
                 "spanish": "spanish", "es": "spanish", "spa": "spanish", "espanol": "spanish", "sp": "spanish",
                 "french": "other", "chinese": "other", "mandarin": "other", "cantonese": "other",
                 "portuguese": "other", "haitian creole": "other", "creole": "other", "vietnamese": "other",
                 "russian": "other", "arabic": "other", "korean": "other", "polish": "other", "italian": "other",
                 "asl": "other", "sign language": "other", "cape verdean": "other", "somali": "other",
                 "hindi": "other", "other": "other"},
    "insurance": {"mcr": "medicare", "mcare": "medicare", "medicare a b": "medicare", "medicare a": "medicare",
                  "medicare b": "medicare", "medicare hmo": "medicare", "mcd": "medicaid", "mcaid": "medicaid",
                  "masshealth": "medicaid", "medicaid hmo": "medicaid", "state medicaid": "medicaid",
                  "commercial": "private", "bcbs": "private", "blue cross blue shield": "private",
                  "united": "private", "uhc": "private", "united healthcare": "private", "cigna": "private",
                  "aetna": "private", "harvard pilgrim": "private", "tufts": "private", "employer": "private",
                  "private insurance": "private", "self pay": "self_pay", "selfpay": "self_pay",
                  "self-pay": "self_pay", "uninsured": "self_pay", "no insurance": "self_pay", "cash": "self_pay",
                  "free care": "other", "va": "other", "tricare": "other", "champus": "other",
                  "workers comp": "other", "workers compensation": "other", "other": "other"},
    "marital_status": {"single": "single", "s": "single", "never married": "single", "married": "married",
                       "m": "married", "partnered": "married", "domestic partner": "married",
                       "life partner": "married", "divorced": "divorced", "d": "divorced", "separated": "divorced",
                       "legally separated": "divorced", "widowed": "widowed", "w": "widowed", "widow": "widowed",
                       "widower": "widowed", "mar": "married", "spouse": "married",
                       "u": "unknown", "unk": "unknown", "unknown": "unknown"},
    "encounter_type": {"ed": "ed", "er": "ed", "emergency": "ed", "emergency department": "ed",
                       "emergency room": "ed", "ed visit": "ed", "emerg": "ed", "e": "ed", "inpatient": "inpatient",
                       "ip": "inpatient", "inp": "inpatient", "admission": "inpatient", "admit": "inpatient",
                       "hospital admission": "inpatient", "i": "inpatient", "outpatient": "outpatient",
                       "op": "outpatient", "outpt": "outpatient", "clinic": "outpatient", "office": "outpatient",
                       "office visit": "outpatient", "ambulatory": "outpatient", "o": "outpatient",
                       "clinic visit": "outpatient", "telehealth": "outpatient", "inpt": "inpatient", "emer": "ed",
                       "er visit": "ed", "ed visit": "ed", "emergency visit": "ed", "opd": "outpatient"},
    "ed_disposition": {"admit": "admitted", "admitted": "admitted", "admitted to floor": "admitted",
                       "admit to icu": "admitted", "admitted to icu": "admitted", "inpatient": "admitted",
                       "discharged": "discharged", "home": "discharged", "dc": "discharged",
                       "d/c": "discharged", "discharge": "discharged", "discharged home": "discharged",
                       "released": "discharged", "transferred": "transferred", "transfer": "transferred",
                       "xfer": "transferred", "lwbs": "left_without_being_seen",
                       "left without being seen": "left_without_being_seen", "eloped": "left_without_being_seen",
                       "left before seen": "left_without_being_seen", "walked out": "left_without_being_seen",
                       "expired": "died", "deceased": "died", "death": "died", "dead": "died", "died": "died",
                       "ama": "other", "left ama": "other", "against medical advice": "other",
                       "d/c home": "discharged", "dc home": "discharged", "discharge home": "discharged"},
    "admission_type": {"emergency": "emergency", "er": "emergency", "emergent": "emergency",
                       "ew emer": "emergency", "direct emer": "emergency", "ed admit": "emergency",
                       "urgent": "urgent", "elective": "elective", "planned": "elective", "scheduled": "elective",
                       "surgical same day admission": "elective", "emer": "emergency", "urg": "urgent",
                       "e": "emergency", "u": "urgent", "elec": "elective"},
    "discharge_disposition": {"home": "home", "discharged home": "home", "home self care": "home",
                              "home or self care": "home", "self care": "home", "home health": "home_health",
                              "hh": "home_health", "home with services": "home_health",
                              "home health care": "home_health", "vna": "home_health", "snf": "snf",
                              "skilled nursing": "snf", "skilled nursing facility": "snf", "nursing home": "snf",
                              "nursing facility": "snf", "rehab": "rehab", "irf": "rehab", "acute rehab": "rehab",
                              "inpatient rehab": "rehab", "rehabilitation": "rehab", "ama": "ama",
                              "against medical advice": "ama", "left ama": "ama", "transfer": "transfer",
                              "transferred": "transfer", "acute care transfer": "transfer",
                              "other hospital": "transfer", "hospice": "hospice", "hospice home": "hospice",
                              "hospice facility": "hospice", "expired": "died", "died": "died",
                              "deceased": "died", "death": "died", "home w/ hhc": "home_health",
                              "home with hhc": "home_health", "hhc": "home_health", "home w hhc": "home_health",
                              "routine": "home", "routine discharge": "home"},
    "abnormal_flag": {"h": "high", "high": "high", "hi": "high", "l": "low", "low": "low", "lo": "low",
                      "n": "normal", "normal": "normal", "nl": "normal", "wnl": "normal", "hh": "critical",
                      "ll": "critical", "c": "critical", "crit": "critical", "critical": "critical",
                      "critical high": "critical", "critical low": "critical", "panic": "critical",
                      "panic high": "critical", "panic low": "critical"},
    "lab_context": {"triage": "triage", "protocol": "triage", "triage protocol": "triage",
                    "standing order": "triage", "nurse protocol": "triage", "ordered": "ordered",
                    "order": "ordered", "clinician": "ordered", "physician order": "ordered", "ed order": "ordered",
                    "provider order": "ordered", "outpatient": "outpatient", "clinic": "outpatient",
                    "office": "outpatient", "outpatient lab": "outpatient", "op": "outpatient",
                    "ed protocol": "triage", "triage order": "triage", "rn protocol": "triage"},
    "vitals.source": {"triage": "triage", "initial": "triage", "first": "triage", "arrival": "triage",
                      "intake": "triage", "repeat": "repeat", "reassessment": "repeat", "recheck": "repeat",
                      "re check": "repeat", "follow up": "repeat", "subsequent": "repeat", "serial": "repeat",
                      "reassess": "repeat", "re assess": "repeat", "re-assessment": "repeat"},
    "medications.source": {"home": "home", "home med": "home", "home medication": "home", "med rec": "home",
                           "medication reconciliation": "home", "pta": "home", "prior to admission": "home",
                           "home list": "home", "outpatient med": "home", "ordered": "ordered", "order": "ordered",
                           "inpatient order": "ordered", "active order": "ordered", "administered": "administered",
                           "given": "administered", "mar": "administered", "admin": "administered",
                           "dispensed": "administered", "pyxis": "administered", "dose given": "administered",
                           "discharge": "discharge", "discharge prescription": "discharge", "rx": "discharge",
                           "prescription": "discharge", "new prescription": "discharge",
                           "discharge med": "discharge", "dc rx": "discharge", "d/c rx": "discharge",
                           "discharge rx": "discharge"},
    "allergen_type": {"drug": "drug", "medication": "drug", "med": "drug", "rx": "drug",
                      "pharmaceutical": "drug", "drug allergy": "drug", "food": "food", "dietary": "food",
                      "food allergy": "food", "environmental": "environmental", "env": "environmental",
                      "environment": "environmental", "other": "other"},
    "severity": {"mild": "mild", "low": "mild", "minor": "mild", "moderate": "moderate", "mod": "moderate",
                 "medium": "moderate", "severe": "severe", "sev": "severe", "high": "severe",
                 "life threatening": "severe", "anaphylaxis": "severe", "serious": "severe",
                 "unknown": "unknown", "unk": "unknown", "not specified": "unknown"},
    "dx_role": {"working": "initial", "working dx": "initial", "working diagnosis": "initial", "ed dx": "initial",
                "ed diagnosis": "initial", "admitting": "initial", "admitting dx": "initial",
                "admitting diagnosis": "initial", "admission dx": "initial", "admission diagnosis": "initial",
                "provisional": "initial", "preliminary": "initial", "initial": "initial", "impression": "initial",
                "clinical impression": "initial", "triage dx": "initial", "initial dx": "initial",
                "final": "final_principal", "principal": "final_principal", "primary": "final_principal",
                "discharge": "final_principal", "discharge dx": "final_principal",
                "discharge diagnosis": "final_principal", "final dx": "final_principal",
                "principal dx": "final_principal", "primary dx": "final_principal",
                "final diagnosis": "final_principal", "final principal": "final_principal",
                "principal diagnosis": "final_principal", "secondary": "final_secondary",
                "secondary dx": "final_secondary", "additional": "final_secondary",
                "final secondary": "final_secondary", "other dx": "final_secondary",
                "secondary diagnosis": "final_secondary", "comorbidity": "final_secondary",
                "history": "problem_list", "problem list": "problem_list", "problem": "problem_list",
                "pmh": "problem_list", "past medical history": "problem_list", "hx": "problem_list",
                "chronic": "problem_list", "medical history": "problem_list", "final - primary": "final_principal",
                "final primary": "final_principal", "prin": "final_principal", "sec": "final_secondary",
                "pl": "problem_list", "ed impression": "initial", "ed dx impression": "initial"},
    "measure": {"heart rate": "hr", "heartrate": "hr", "hr": "hr", "pulse": "hr", "p": "hr", "pulse rate": "hr",
                "bpm": "hr", "blood pressure": "bp", "bp": "bp", "nibp": "bp", "bp mmhg": "bp",
                "arterial pressure": "bp", "sbp": "sbp", "systolic": "sbp", "systolic bp": "sbp",
                "systolic blood pressure": "sbp", "bp systolic": "sbp", "dbp": "dbp", "diastolic": "dbp",
                "diastolic bp": "dbp", "diastolic blood pressure": "dbp", "bp diastolic": "dbp",
                "respiratory rate": "rr", "resp rate": "rr", "rr": "rr", "resp": "rr", "respirations": "rr",
                "resprate": "rr", "breaths": "rr", "spo2": "spo2", "o2 sat": "spo2", "o2sat": "spo2",
                "sao2": "spo2", "pulse ox": "spo2", "pulse oximetry": "spo2", "oxygen saturation": "spo2",
                "sat": "spo2", "sats": "spo2", "o2 saturation": "spo2", "spo2 %": "spo2", "temperature": "temp",
                "temp": "temp", "t": "temp", "tmax": "temp", "oral temp": "temp", "temp f": "temp",
                "temp c": "temp", "body temperature": "temp", "pain": "pain", "pain score": "pain",
                "pain scale": "pain", "pain level": "pain",
                "pain 0-10": "pain", "pain 0 10": "pain", "pain score 0-10": "pain", "weight": "weight", "wt": "weight",
                "body weight": "weight", "weight kg": "weight", "weight lbs": "weight", "weight lb": "weight"},
}

# Synonyms that are plausible but not certain -> review.
REVIEW_SYNONYMS: dict[str, dict[str, str]] = {
    "encounter_type": {"observation": "inpatient", "obs": "inpatient", "observation stay": "inpatient"},
    "ed_disposition": {"obs": "admitted", "observation": "admitted"},
    "discharge_disposition": {"ltc": "snf", "long term care": "snf", "ltach": "rehab"},
}

KEYWORDS: dict[str, list[tuple[str, str]]] = {
    "chief_complaint": [
        *[(p, "gi_bleeding") for p in ("melena", "hematemesis", "coffee ground emesis", "coffee ground",
                                       "black stool", "black stools", "black tarry stool", "bloody stool",
                                       "blood in stool", "brbpr", "rectal bleeding", "gi bleed", "gi bleeding",
                                       "vomiting blood", "hematochezia", "tarry stool", "bloody vomit")],
        *[(p, "syncope") for p in ("syncope", "passed out", "fainted", "fainting", "syncopal", "near syncope",
                                   "presyncope", "loss of consciousness", "loc", "collapsed", "collapse")],
        *[(p, "urinary_symptoms") for p in ("dysuria", "burning urination", "burning with urination",
                                            "burning on urination", "painful urination", "urinary frequency",
                                            "urinary urgency", "hematuria", "uti symptoms", "urinary", "uti",
                                            "foul smelling urine", "flank pain", "urinary retention")],
        *[(p, "skin_infection") for p in ("red swollen leg", "red swollen", "swollen red", "red leg",
                                          "skin infection", "cellulitis", "abscess", "wound infection",
                                          "redness", "warm red", "infected wound", "boil")],
        *[(p, "hyperglycemia") for p in ("hyperglycemia", "high blood sugar", "high sugar", "elevated glucose",
                                         "elevated blood sugar", "blood sugar high", "glucose high", "dka",
                                         "high glucose", "hyperglycemic")],
        *[(p, "chest_pain") for p in ("chest pain", "cp", "chest pressure", "chest tightness",
                                      "chest discomfort", "angina")],
        *[(p, "dyspnea") for p in ("sob", "shortness of breath", "dyspnea", "difficulty breathing",
                                   "short of breath", "breathing problem", "respiratory distress", "doe",
                                   "wheezing", "cant breathe", "trouble breathing", "breathless")],
        *[(p, "abdominal_pain") for p in ("abdominal pain", "abd pain", "belly pain", "stomach pain",
                                          "epigastric pain", "ruq pain", "rlq pain", "llq pain", "luq pain",
                                          "stomach ache", "abdominal")],
        *[(p, "nausea_vomiting") for p in ("nausea", "vomiting", "n/v", "nausea and vomiting", "emesis",
                                           "throwing up", "vomited")],
        *[(p, "fever") for p in ("fever", "febrile", "chills", "fevers", "pyrexia", "high temp")],
        *[(p, "fall_injury") for p in ("fall", "fell", "mechanical fall", "injury", "trauma", "mvc",
                                       "laceration", "fracture", "slipped")],
        *[(p, "altered_mental_status") for p in ("ams", "altered mental status", "confusion", "confused",
                                                 "altered", "unresponsive", "lethargic", "lethargy",
                                                 "disoriented", "mental status change")],
        *[(p, "weakness") for p in ("weakness", "weak", "fatigue", "generalized weakness", "malaise", "tired")],
    ],
    "complication": [
        *[(p, "aki") for p in ("aki", "acute kidney injury", "acute renal failure", "arf", "kidney injury")],
        *[(p, "sepsis") for p in ("sepsis", "septic", "septic shock")],
        *[(p, "fall") for p in ("fall", "fell", "inpatient fall", "patient fall")],
        *[(p, "pressure_injury") for p in ("pressure injury", "pressure ulcer", "bedsore", "bed sore",
                                           "decubitus", "decubitus ulcer", "pressure sore")],
        *[(p, "vte") for p in ("dvt", "pe", "vte", "deep vein thrombosis", "pulmonary embolism", "thrombosis",
                               "embolism", "blood clot")],
        *[(p, "delirium") for p in ("delirium", "acute confusion", "confusion", "delirious")],
        *[(p, "cdiff") for p in ("c diff", "cdiff", "c. diff", "clostridium difficile", "c difficile",
                                 "clostridioides difficile", "cdi")],
        *[(p, "surgical_site_infection") for p in ("ssi", "surgical site infection", "wound infection",
                                                   "incision infection", "surgical wound infection")],
        *[(p, "adverse_drug_event") for p in ("ade", "adverse drug event", "adverse drug reaction",
                                              "drug reaction", "medication error", "adr", "drug toxicity",
                                              "overdose", "bleeding on anticoagulation")],
    ],
}


def allowed_values(field: str) -> tuple:
    t, _, f = field.rpartition(".")
    if f == "dx_role":
        return DX_ROLES
    if f == "measure":
        return tuple(VITAL_MEASURES) + ("bp",)
    tables = [t] if t else list(TABLES)
    for name in tables:
        for fl in TABLES[name].fields:
            if fl.name == f and fl.allowed is not None:
                return tuple(fl.allowed)
    raise KeyError(f"no contract vocabulary for field {field!r}")


@lru_cache(maxsize=None)
def _synonyms(field: str) -> tuple[dict, dict]:
    t, _, f = field.rpartition(".")
    allowed = set(allowed_values(field))
    syn = {}
    for k, v in QUALITY_SYNONYMS.get(f, {}).items():
        if v in allowed:
            syn[_k(k.replace("_", " "))] = v
    for src in (EXTRA.get(f, {}), EXTRA.get(field, {})):
        for k, v in src.items():
            if v in allowed:
                syn[_k(k)] = v
    rev = {_k(k): v for k, v in {**REVIEW_SYNONYMS.get(f, {}), **REVIEW_SYNONYMS.get(field, {})}.items()
           if v in allowed}
    return syn, rev


def _fallback(field: str) -> str | None:
    allowed = allowed_values(field)
    if field.rpartition(".")[2] in ("chief_complaint", "complication"):
        return "other"
    return "unknown" if "unknown" in allowed else ("other" if "other" in allowed else None)


def _keyword(field: str, s: str) -> tuple[str | None, list[str], str | None]:
    words = norm_text(s)
    if not words:
        return None, [], None
    padded = f" {words} "
    hits = []
    for phrase, cat in KEYWORDS.get(field.rpartition(".")[2], []):
        p = norm_text(phrase)
        if f" {p} " in padded:
            hits.append((len(p), padded.index(f" {p} "), cat, phrase))
    if not hits:
        return None, [], None
    hits.sort(key=lambda h: (-h[0], h[1]))
    kept = []   # drop hits inside a longer hit ("vomiting" inside "vomiting blood")
    for h in hits:
        if not any(k[1] <= h[1] and h[1] + h[0] <= k[1] + k[0] for k in kept):
            kept.append(h)
    hits = kept
    cats = list(dict.fromkeys(h[2] for h in hits))
    return hits[0][2], cats, hits[0][3]


def _cm(raw, value, method, confidence, candidates=None, warnings=None) -> Match:
    confidence = round(float(confidence), 3)
    return Match(raw=raw, concept_id=value, preferred_term=value, method=method, confidence=confidence,
                 status=status_for(confidence), candidates=[{"value": c} for c in (candidates or [])],
                 warnings=list(warnings or []))


@lru_cache(maxsize=20000)
def _category_cached(field: str, s: str) -> Match:
    allowed = allowed_values(field)
    k = _k(s)
    if k in allowed:
        return _cm(s, k, "exact", conf("exact"))
    syn, rev = _synonyms(field)
    if k in syn:
        return _cm(s, syn[k], "synonym", conf("category_synonym"))
    ck = compact(s)
    for kk, v in syn.items():
        if ck and compact(kk) == ck:
            return _cm(s, v, "synonym", conf("category_synonym"))
    if k in rev:
        return _cm(s, rev[k], "synonym_review", conf("ambiguous_abbreviation"))
    cat, cats, phrase = _keyword(field, s)
    if cat:
        c = conf("category_keyword") if len(cats) == 1 else conf("ambiguous_abbreviation")
        w = [] if len(cats) == 1 else [f"several categories match: {cats}"]
        return _cm(s, cat, "keyword", c, cats, w)
    # fuzzy over allowed values + synonym keys (long strings only)
    if len(ck) >= 4:
        choices = {a.replace("_", " "): a for a in allowed}
        choices.update({kk.replace("_", " "): v for kk, v in syn.items() if len(compact(kk)) >= 4})
        res = process.extract(norm_text(s), list(choices), scorer=OSA.normalized_similarity, limit=3,
                              score_cutoff=0.6)
        if res:
            best, sc, _ = res[0]
            c = min(sc, float(load_config()["fuzzy"]["max_confidence"]))
            if c >= review_conf():
                return _cm(s, choices[best], "fuzzy", c, [choices[r[0]] for r in res])
    fb = _fallback(field)
    return _cm(s, fb, "fallback", 0.0, [], [f"{s!r} is not a known {field.rpartition('.')[2]} value"
                                              + (f"; set to {fb!r}" if fb else "")])


def match_category(field: str, value) -> Match:
    """Map a raw categorical value onto the contract vocabulary of ``field`` ('sex', 'encounters.chief_complaint',
    'vitals.source', 'medications.source', 'dx_role', 'measure', ...). Missing -> concept_id None."""
    s = clean_str(value)
    if s is None:
        return Match(raw="" if value is None else str(value), method="missing", confidence=0.0, status="unmapped")
    import copy
    return copy.copy(_category_cached(field, s))


def parse_acuity(value) -> tuple[int | None, str, float]:
    """'ESI 2', '2', 'II', 'level 3', '2 - emergent' -> 2. Returns (value, method, confidence)."""
    s = clean_str(value)
    if s is None:
        return None, "missing", 0.0
    roman = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5}
    m = re.fullmatch(r"\s*([1-5])(?:\.0+)?\s*", s)
    if m:
        return int(m.group(1)), "exact", 1.0
    t = norm_text(s)
    m = re.search(r"\b(?:esi|level|lvl|acuity|triage|ctas)?\s*([1-5])\b", t)
    if m:
        return int(m.group(1)), "pattern", conf("category_synonym")
    for w in t.split():
        if w in roman:
            return roman[w], "roman_numeral", conf("category_synonym")
    words = {"resuscitation": 1, "emergent": 2, "urgent": 3, "less urgent": 4, "non urgent": 5, "nonurgent": 5}
    for w, v in sorted(words.items(), key=lambda kv: -len(kv[0])):
        if w in t:
            return v, "keyword", conf("ambiguous_abbreviation")
    return None, "unparseable", 0.0
