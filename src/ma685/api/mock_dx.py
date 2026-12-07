"""Mock engine for the round-2 diagnosis check (MA685_MOCK=1, or no trained dx_check run).

It is NOT the model. It is a small, deterministic, rule-based stand-in that behaves like the real
pipeline so the front end can be built against realistic, input-dependent output:

- a mini normalizer over the fixture vocabulary (mocks/vocab.json): exact / synonym / abbreviation /
  ICD code / fuzzy matching with the config/normalization.yaml thresholds, flexible dates (MDY/DMY,
  '12 Mar 2023 14:05', ISO with offsets), units (degF, lb, mmol/L glucose, umol/L creatinine), BP
  '120/80', censored '<0.5', flags '12.3 H', 'pending';
- the leakage guard: rows whose known time is missing or at/after check_time are ignored, counted in
  rows_ignored_after_cutoff, and have NO effect on the scores;
- hand-written clinical rules -> per-group scores -> softmax "probabilities" over 10 mock target
  groups + 'other'; evidence = the rules that moved the proposed group (d log p / d rule);
- completeness, agreement levels and the disclaimer from config/decision_support.yaml.

Synthetic, for UI development only. Probabilities are NOT calibrated and mean nothing clinically.
"""
from __future__ import annotations

import difflib
import functools
import hashlib
import json
import math
import re
from datetime import datetime, timedelta
from typing import Any, Optional

import yaml

from .. import REPO_ROOT
from . import dx_common as C
from .schemas import CUTOFF_FILTERED_GROUPS, InvalidInputError

# Groups the MOCK model "was trained on" (the real list comes from the run's classes_).
MOCK_CLASSES = ("pneumonia", "heart_failure", "copd_asthma", "pulmonary_embolism", "acs", "sepsis", "uti",
                "aki", "gi_bleed", "liver_decompensation", "other")
MOCK_RUN = "mock-20261201-090000"
DEFAULT_MODEL = "lgbm"


# ============================================================================ vocabulary + matching
@functools.lru_cache(maxsize=1)
def _vocab() -> dict:
    from .mock import load_fixture

    return load_fixture("vocab.json")


@functools.lru_cache(maxsize=1)
def _thresholds() -> tuple[float, float]:
    try:
        with open(REPO_ROOT / "config" / "normalization.yaml", encoding="utf-8") as f:
            t = yaml.safe_load(f)["thresholds"]
        return float(t["auto_accept"]), float(t["review"])
    except Exception:  # noqa: BLE001 - mock: fall back to the documented defaults
        return 0.92, 0.75


def _status(conf: float) -> str:
    auto, review = _thresholds()
    return "auto" if conf >= auto else "review" if conf >= review else "unmapped"


def _clean(s: str) -> str:
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9.%/ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip(" .")


_ICD_RE = re.compile(r"\b([A-Za-z]\d{2}(?:\.?[0-9A-Za-z]{1,4})?)\b")
_CODE_SYSTEM = {"dx": "ICD10CM", "med": "RXNORM", "lab": "LOINC", "allergen": "RXNORM"}


def _names(domain: str, e: dict) -> list[tuple[str, str]]:
    """(clean name, kind) for one vocab entry."""
    out = [(_clean(e["preferred_term"]), "preferred")]
    out += [(_clean(s), "synonym") for s in e.get("synonyms", [])]
    out += [(_clean(s), "synonym") for s in e.get("brands", [])]
    out += [(_clean(s), "abbreviation") for s in e.get("abbreviations", [])]
    if domain == "lab":
        out.append((e["lab_code"].replace("_", " "), "preferred"))
    return [(n, k) for n, k in out if n]


def _code(domain: str, e: dict) -> Optional[str]:
    return e.get("icd10") if domain == "dx" else e.get("loinc") if domain == "lab" else e.get("code")


def _result(domain: str, e: dict, matched_on: str, score: float) -> dict:
    """A VocabSearchResult dict."""
    code = _code(domain, e)
    group = e.get("group") if domain == "dx" else e.get("drug_class") if domain == "med" else None
    return {"domain": domain, "concept_id": e.get("concept_id") or e.get("lab_code"),
            "preferred_term": e["preferred_term"], "code": code,
            "code_system": _CODE_SYSTEM[domain] if code else None, "group": group,
            "matched_on": matched_on, "score": round(min(max(score, 0.0), 1.0), 3)}


def search(q: str, domain: str, limit: int = 10) -> list[dict]:
    """Fixture vocabulary search (prefix / substring / code / fuzzy), best first."""
    qc = _clean(q)
    qcode = re.sub(r"[^A-Z0-9]", "", q.upper())
    hits = []
    for e in _vocab()[domain]:
        best, how = 0.0, "fuzzy"
        code = (_code(domain, e) or "").upper()
        if qcode and code and code.replace(".", "").replace("-", "").startswith(qcode) and any(ch.isdigit() for ch in qcode):
            s = 1.0 if code.replace(".", "").replace("-", "") == qcode else 0.92
            best, how = s, "code"
        for name, kind in _names(domain, e):
            if not qc:
                break
            if name == qc:
                s = 1.0
            elif name.startswith(qc):
                s = 0.9 - 0.1 * (1 - len(qc) / len(name))
            elif re.search(rf"\b{re.escape(qc)}", name):
                s = 0.78
            else:
                s = 0.85 * difflib.SequenceMatcher(None, qc, name).ratio()
                if len(qc) >= 3:  # typo in a prefix: 'cirh' -> 'cirrhosis'
                    s = max(s, 0.75 * difflib.SequenceMatcher(None, qc, name[:len(qc) + 1]).ratio())
                if s < 0.55:
                    continue
                kind = "fuzzy"
            if s > best:
                best, how = s, kind
        if best > 0:
            hits.append(_result(domain, e, how, best))
    hits.sort(key=lambda r: (-r["score"], len(r["preferred_term"]), r["preferred_term"]))
    return hits[:limit]


def _group_for_code(code: str) -> Optional[str]:
    dotless = code.upper().replace(".", "")
    best = None
    for g in C.targets_config()["pool"]:
        for p in g["icd10_prefixes"]:
            if dotless.startswith(p) and (best is None or len(p) > best[1]):
                best = (g["id"], len(p))
    return best[0] if best else None


def match(domain: str, raw: str) -> dict:
    """Map free text to a vocabulary concept. Returns a Match-like dict (+ '_entry' for internal use)."""
    raw = raw or ""
    entries = _vocab()[domain]
    out = {"raw": raw, "concept_id": None, "preferred_term": None, "code": None, "code_system": None,
           "group": None, "method": "none", "confidence": 0.0, "status": "unmapped", "candidates": [],
           "_entry": None}

    def take(e: dict, method: str, conf: float) -> dict:
        r = _result(domain, e, method, conf)
        out.update(concept_id=r["concept_id"], preferred_term=r["preferred_term"], code=r["code"],
                   code_system=r["code_system"], group=r["group"], method=method,
                   confidence=round(conf, 3), status=_status(conf), _entry=e)
        return out

    # 1. ICD-10 code in the text (dx only): the code wins when it is known.
    text = raw
    if domain == "dx":
        m = _ICD_RE.search(raw)
        if m and any(ch.isdigit() for ch in m.group(1)):
            code = m.group(1).upper().replace(".", "")
            text = (raw[:m.start()] + raw[m.end():]).replace("()", " ")
            hit = next((e for e in entries if e["icd10"].replace(".", "") == code), None)
            if hit is not None:
                rest = _clean(text)
                conflict = rest and len(rest) > 2 and match(domain, rest)["group"] not in (None, hit["group"])
                take(hit, "icd_pattern", 0.8 if conflict else 0.99)
                out["candidates"] = search(raw, domain, 3)
                return out
            grp = _group_for_code(code)
            if grp is not None and not _clean(text):
                pretty = code[:3] + ("." + code[3:] if len(code) > 3 else "")
                out.update(concept_id=f"ICD10:{pretty}", preferred_term=f"ICD-10 {pretty}", code=pretty,
                           code_system="ICD10CM", group=grp, method="icd_pattern", confidence=0.9,
                           status=_status(0.9))
                return out

    c = _clean(text)
    if not c:
        return out
    # 2. exact / synonym / abbreviation
    for kind, conf, method in (("preferred", 1.0, "exact"), ("synonym", 0.97, "synonym"),
                               ("abbreviation", 0.95, "abbreviation")):
        for e in entries:
            if any(n == c and k == kind for n, k in _names(domain, e)):
                if method == "synonym" and c in [_clean(b) for b in e.get("brands", [])]:
                    method = "brand"
                take(e, method, conf)
                out["candidates"] = search(c, domain, 3)
                return out
    # 3. a known name inside a longer phrase ("pt w/ CHF exacerbation") -> review
    best = None
    for e in entries:
        for n, k in _names(domain, e):
            if (len(n) >= 3 or k == "abbreviation") and re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", c):
                if best is None or len(n) > len(best[1]):
                    best = (e, n)
    if best is not None:
        take(best[0], "partial", 0.86 if len(best[1]) >= 4 else 0.8)
        out["candidates"] = search(c, domain, 3)
        return out
    # 4. fuzzy (typos). Capped below auto-accept, so a typo is always shown for confirmation.
    scored = []
    for e in entries:
        r = max(difflib.SequenceMatcher(None, c, n).ratio() for n, _ in _names(domain, e))
        scored.append((r, e))
    scored.sort(key=lambda t: -t[0])
    out["candidates"] = [_result(domain, e, "fuzzy", 0.9 * r) for r, e in scored[:3] if r > 0.4]
    if scored:
        r, e = scored[0]
        conf = round(0.9 * r, 3)
        if _status(conf) != "unmapped":
            cands = out["candidates"]
            take(e, "fuzzy", conf)
            out["candidates"] = cands
        else:
            out["confidence"] = conf
    return out


# ============================================================================ dates
_MONTHS = "%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y", "%b %d, %Y", "%B %d, %Y", "%d-%b-%Y", "%d-%b-%y"
_TIMES = "", " %H:%M", " %H:%M:%S", " %I:%M %p", " %I:%M%p", " %I %p", " %H%M"


def _strptime_any(s: str, fmts) -> Optional[datetime]:
    for f in fmts:
        for t in _TIMES:
            try:
                return datetime.strptime(s, f + t)
            except ValueError:
                continue
    return None


def parse_when(raw: Optional[str], hint: Optional[str] = None) -> dict:
    """-> {value: datetime|None, method, confidence, status, warnings}."""
    out = {"value": None, "method": "none", "confidence": 0.0, "status": "unmapped", "warnings": []}
    if raw is None or not str(raw).strip():
        return out
    s = re.sub(r"\s+", " ", str(raw).strip())
    try:  # ISO 8601 (with or without offset)
        d = datetime.fromisoformat(s.replace(" Z", "Z"))
        if d.tzinfo is not None:
            d = d.astimezone().replace(tzinfo=None)
            out["warnings"].append("time zone converted to local time")
        out.update(value=d, method="iso", confidence=1.0, status="auto")
        return out
    except ValueError:
        pass
    m = re.match(r"^(\d{4})[/.\-](\d{1,2})[/.\-](\d{1,2})(?:[ T](.+))?$", s)
    if m:
        d = _strptime_any(f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}" +
                          (f" {m.group(4)}" if m.group(4) else ""), ["%Y-%m-%d"])
        if d:
            out.update(value=d, method="date_format:%Y/%m/%d", confidence=0.99, status="auto")
            return out
    m = re.match(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})(?:[ T,]+(.+))?$", s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000 if y < 50 else 1900
        tail = f" {m.group(4)}" if m.group(4) else ""
        if a > 12 and b <= 12:
            order, conf = "DMY", 0.98
        elif b > 12 and a <= 12:
            order, conf = "MDY", 0.98
        elif a > 12 and b > 12:
            out["warnings"].append(f"not a valid date: {raw!r}")
            return out
        elif a == b:
            order, conf = "MDY", 0.99
        elif hint in ("MDY", "DMY"):
            order, conf = hint, 0.95
        else:
            order, conf = "MDY", 0.8
            out["warnings"].append(f"ambiguous date {raw!r}: read as month/day; set date_format_hint "
                                   "to 'DMY' if day comes first")
        mo, da = (a, b) if order == "MDY" else (b, a)
        d = _strptime_any(f"{y:04d}-{mo:02d}-{da:02d}{tail}", ["%Y-%m-%d"])
        if d:
            fmt = "%m/%d/%Y" if order == "MDY" else "%d/%m/%Y"
            out.update(value=d, method=f"date_format:{fmt}", confidence=conf, status=_status(conf))
            return out
    d = _strptime_any(s.replace(",", ", ").replace(" ,", ",").replace(",  ", ", "), _MONTHS) or \
        _strptime_any(s.replace(",", ""), [f.replace(",", "") for f in _MONTHS])
    if d:
        out.update(value=d, method="date_text", confidence=0.97, status="auto")
        return out
    out["warnings"].append(f"could not read date {raw!r}")
    return out


def _fmt_when(d: datetime) -> str:
    return d.strftime("%b %d, %Y %H:%M").replace(" 0", " ", 1)


# ============================================================================ values and units
_PENDING = ("pending", "see note", "not done", "tnp", "cancel", "hemolyzed", "in process")
_FLAGS = re.compile(r"\s*(\(?\b(hh|ll|h|l|high|low|critical|crit|abn|abnormal)\b\)?|\*+)\s*$", re.I)
_PLAUSIBLE_LAB = {"wbc": (0, 500), "hgb": (1, 25), "plt": (0, 2000), "sodium": (90, 200), "potassium": (1, 12),
                  "bicarbonate": (2, 60), "bun": (0, 300), "creatinine": (0.1, 30), "glucose": (10, 2000),
                  "lactate": (0, 30), "troponin": (0, 100000), "albumin": (0.5, 7), "bnp": (0, 50000),
                  "d_dimer": (0, 100000), "lipase": (0, 20000), "bilirubin": (0, 60), "inr": (0.5, 20)}
_PLAUSIBLE_VITAL = {"hr": (20, 300), "sbp": (40, 300), "dbp": (20, 200), "rr": (4, 80), "spo2": (50, 100),
                    "temp": (30, 45), "pain": (0, 10), "weight": (2, 400)}
VITAL_UNITS = {"hr": "/min", "sbp": "mmHg", "dbp": "mmHg", "rr": "/min", "spo2": "%", "temp": "degC",
               "pain": "0-10", "weight": "kg"}
_VITAL_NAMES = {
    "hr": ["hr", "heart rate", "pulse", "p", "pulse rate"], "sbp": ["sbp", "systolic", "systolic bp"],
    "dbp": ["dbp", "diastolic", "diastolic bp"], "bp": ["bp", "blood pressure", "nibp", "b/p"],
    "rr": ["rr", "resp", "resp rate", "respiratory rate", "respirations"],
    "spo2": ["spo2", "o2 sat", "sat", "sats", "pulse ox", "o2 saturation", "oxygen saturation", "spo2 %"],
    "temp": ["temp", "temperature", "t", "tmax"], "pain": ["pain", "pain score"], "weight": ["weight", "wt"],
}


def parse_number(raw: str) -> dict:
    """'12.3 H' / '<0.5' / '>1000' / 'pending' / '101.2 F' -> {value, censored, flag, pending, inline_unit}."""
    s = str(raw).strip()
    out = {"value": None, "censored": None, "flag": None, "pending": False, "inline_unit": None}
    if any(p in s.lower() for p in _PENDING):
        out["pending"] = True
        return out
    fm = _FLAGS.search(s)
    if fm and re.search(r"\d", s[:fm.start()]):
        out["flag"] = fm.group(0).strip().strip("()*").upper() or "*"
        s = s[:fm.start()]
    m = re.match(r"^\s*([<>]=?)?\s*(-?\d+(?:[.,]\d+)?)\s*(.*)$", s)
    if not m:
        return out
    out["censored"] = m.group(1)
    out["value"] = float(m.group(2).replace(",", "."))
    unit = m.group(3).strip()
    out["inline_unit"] = unit or None
    return out


def _unit_key(u: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (u or "").strip().lower().replace("μ", "µ").replace("mcg", "ug"))


def lab_value(lab: dict, raw_value: str, unit: Optional[str]) -> dict:
    """-> {value, unit, method, confidence, status, warnings, pending}. lab = a vocab.json lab entry."""
    pn = parse_number(raw_value)
    res = {"value": None, "unit": lab["contract_unit"], "method": "exact", "confidence": 1.0, "status": "auto",
           "warnings": [], "pending": pn["pending"]}
    if pn["pending"]:
        res.update(method="pending", status="auto", confidence=1.0)
        res["warnings"].append("pending: not a result (ignored)")
        return res
    if pn["value"] is None:
        res.update(method="none", confidence=0.0, status="unmapped")
        res["warnings"].append(f"could not read a number from {raw_value!r}")
        return res
    v = pn["value"]
    methods = []
    if pn["censored"]:
        methods.append("censored")
    u = _unit_key(unit or pn["inline_unit"])
    conv = {_unit_key(k): f for k, f in lab["conversions"].items()}
    if not u:
        # RN often omits units: plausibility heuristics for the classic SI/conventional mix-ups
        if lab["lab_code"] == "glucose" and v < 35:
            v, conf = v * conv["mmol/l"], 0.85
            methods.append("assumed_unit:mmol/L")
            res["warnings"].append("no unit: read as mmol/L")
        elif lab["lab_code"] == "creatinine" and v > 20:
            v, conf = v * conv["umol/l"], 0.85
            methods.append("assumed_unit:umol/L")
            res["warnings"].append("no unit: read as umol/L")
        else:
            conf = 0.95
    elif u in conv or u.replace(" ", "") in {k.replace(" ", "") for k in conv}:
        f = conv.get(u) or next(f for k, f in conv.items() if k.replace(" ", "") == u.replace(" ", ""))
        if f != 1:
            v = v * f
            methods.append("unit_conversion")
        conf = 0.98 if f != 1 else 1.0
    else:
        conf = 0.7
        methods.append("unknown_unit")
        res["warnings"].append(f"unknown unit {unit or pn['inline_unit']!r} for {lab['preferred_term']}")
    lo, hi = _PLAUSIBLE_LAB.get(lab["lab_code"], (-math.inf, math.inf))
    if not lo <= v <= hi:
        res.update(method=";".join(methods) or "exact", confidence=0.0, status="rejected")
        res["warnings"].append(f"implausible: {lab['lab_code']} {round(v, 3):g} {lab['contract_unit']}")
        return res
    res.update(value=round(v, 4), method=";".join(methods) or "exact", confidence=conf, status=_status(conf))
    return res


def vital_measure(raw: str) -> dict:
    c = _clean(raw).replace("%", "").strip()
    for code, names in _VITAL_NAMES.items():
        if c in names:
            return {"measure": code, "method": "exact" if c == code else "abbreviation",
                    "confidence": 1.0 if c == code else 0.96}
    best = max(((difflib.SequenceMatcher(None, c, n).ratio(), code) for code, ns in _VITAL_NAMES.items()
                for n in ns if len(n) > 2), default=(0, None))
    conf = round(0.9 * best[0], 3)
    if _status(conf) == "unmapped":
        return {"measure": None, "method": "none", "confidence": conf}
    return {"measure": best[1], "method": "fuzzy", "confidence": conf}


def vital_values(measure: str, raw_value: str, unit: Optional[str]) -> list[dict]:
    """-> list of {measure, value, unit, method, confidence, status, warnings} (BP gives sbp + dbp)."""
    if measure == "bp" or ("/" in str(raw_value) and measure in ("sbp", "dbp")):
        m = re.match(r"^\s*(\d{2,3})\s*/\s*(\d{2,3})", str(raw_value))
        if not m:
            return [{"measure": "sbp", "value": None, "unit": "mmHg", "method": "none", "confidence": 0.0,
                     "status": "unmapped", "warnings": [f"could not read blood pressure {raw_value!r}"]}]
        rows = [r for code, v in (("sbp", m.group(1)), ("dbp", m.group(2))) for r in vital_values(code, v, "mmHg")]
        return [{**r, "method": "bp_split" if r["method"] == "exact" else r["method"] + ";bp_split",
                 "confidence": min(r["confidence"], 0.99)} for r in rows]
    pn = parse_number(raw_value)
    res = {"measure": measure, "value": None, "unit": VITAL_UNITS[measure], "method": "exact", "confidence": 1.0,
           "status": "auto", "warnings": []}
    if pn["value"] is None:
        res.update(method="none", confidence=0.0, status="unmapped")
        res["warnings"].append(f"could not read a number from {raw_value!r}")
        return [res]
    v = pn["value"]
    u = _unit_key(unit or pn["inline_unit"]).replace("°", "").replace("deg", "").strip()
    method, conf = "exact", 1.0
    if measure == "temp":
        if u in ("f", "fahrenheit") or (not u and v > 45):
            v = (v - 32) * 5 / 9
            method, conf = ("unit_conversion", 0.98) if u else ("assumed_unit:degF", 0.85)
            if not u:
                res["warnings"].append("no unit: read as degF")
        elif u and u not in ("c", "celsius"):
            method, conf = "unknown_unit", 0.7
    elif measure == "weight":
        if u in ("lb", "lbs", "pound", "pounds"):
            v, method, conf = v * 0.45359237, "unit_conversion", 0.98
        elif u and u not in ("kg", "kgs"):
            method, conf = "unknown_unit", 0.7
    lo, hi = _PLAUSIBLE_VITAL[measure]
    if not lo <= v <= hi:
        res.update(method=method, confidence=0.0, status="rejected")
        res["warnings"].append(f"implausible: {measure} {round(v, 1):g} {VITAL_UNITS[measure]}")
        return [res]
    res.update(value=round(v, 2), method=method, confidence=conf, status=_status(conf))
    return [res]


# ============================================================================ categories
_CC = {"dyspnea": ["sob", "shortness of breath", "dyspnea", "difficulty breathing", "cant breathe", "short of breath",
                   "breathing problem", "doe"],
       "chest_pain": ["cp", "chest pain", "chest pressure", "chest tightness"],
       "abdominal_pain": ["abd pain", "abdominal pain", "stomach pain", "belly pain", "rlq pain", "ruq pain", "epigastric pain"],
       "fever": ["fever", "febrile", "fevers", "chills"],
       "fall_injury": ["fall", "fell", "fall injury", "mechanical fall"],
       "altered_mental_status": ["ams", "altered mental status", "confusion", "confused", "altered"],
       "weakness": ["weakness", "weak", "fatigue", "generalized weakness", "malaise"],
       "syncope": ["syncope", "syncopal episode", "passed out", "fainted", "loc", "near syncope"],
       "urinary_symptoms": ["dysuria", "urinary symptoms", "burning urination", "frequency", "urinary frequency",
                            "flank pain", "hematuria"],
       "skin_infection": ["skin infection", "cellulitis", "redness", "abscess", "wound infection", "leg redness"],
       "gi_bleeding": ["gi bleed", "gi bleeding", "melena", "black stools", "hematemesis", "brbpr",
                       "blood in stool", "vomiting blood"],
       "nausea_vomiting": ["n/v", "nv", "nausea", "vomiting", "nausea and vomiting", "nausea vomiting"],
       "hyperglycemia": ["hyperglycemia", "high blood sugar", "high sugar", "elevated glucose", "hyperglycemic"]}
_SEX = {"female": ["f", "female", "woman", "w", "fem"], "male": ["m", "male", "man"],
        "other": ["other", "x", "nonbinary", "non binary"], "unknown": ["unknown", "u", "unk"]}
_VISIT = {"ed": ["ed", "er", "emergency", "emergency department", "ed visit"],
          "inpatient": ["inpatient", "admission", "admitted", "hospital", "hospitalization", "ip"],
          "outpatient": ["outpatient", "clinic", "office", "pcp", "op", "office visit"]}
_COMP = {"aki": ["aki", "acute kidney injury"], "sepsis": ["sepsis", "septic"], "fall": ["fall", "fell"],
         "pressure_injury": ["pressure injury", "pressure ulcer", "bed sore", "decubitus"],
         "vte": ["vte", "dvt", "pe", "blood clot", "thrombosis"], "delirium": ["delirium", "confusion"],
         "cdiff": ["c diff", "cdiff", "c. diff", "clostridium difficile"],
         "surgical_site_infection": ["ssi", "wound infection", "surgical site infection"],
         "adverse_drug_event": ["ade", "adverse drug event", "drug reaction", "medication reaction"]}
_CATEGORY_MAPS = {"chief_complaint": _CC, "sex": _SEX, "visit_type": _VISIT, "complication": _COMP,
                  "language": {"english": ["english", "en", "eng"], "spanish": ["spanish", "es", "espanol"]},
                  "insurance": {"medicare": ["medicare", "mcr"], "medicaid": ["medicaid", "mcd"],
                                "private": ["private", "commercial", "bcbs", "aetna"],
                                "self_pay": ["self pay", "self-pay", "uninsured", "none"]},
                  "med_source": {"home": ["home", "home med"], "ordered": ["ordered", "order"],
                                 "administered": ["administered", "given", "gave", "admin"]}}


def category(field: str, raw: Optional[str]) -> dict:
    """-> {value, method, confidence, status}. Unknown text -> 'other' (chief_complaint) or unmapped."""
    c = _clean(raw or "")
    out = {"value": None, "method": "none", "confidence": 0.0, "status": "unmapped"}
    if not c:
        return out
    table = _CATEGORY_MAPS.get(field, {})
    for value, names in table.items():
        if c == value or c in names:
            conf = 1.0 if c == value else 0.96
            return {"value": value, "method": "exact" if c == value else "abbreviation", "confidence": conf,
                    "status": "auto"}
    for value, names in table.items():  # keyword inside a phrase
        for n in sorted(names, key=len, reverse=True):
            if len(n) >= 3 and re.search(rf"(?<![a-z]){re.escape(n)}(?![a-z])", c):
                return {"value": value, "method": "partial", "confidence": 0.88, "status": _status(0.88)}
    best = max(((difflib.SequenceMatcher(None, c, n).ratio(), v) for v, ns in table.items() for n in ns + [v]
                if len(n) > 2), default=(0, None))
    conf = round(0.9 * best[0], 3)
    if _status(conf) != "unmapped":
        return {"value": best[1], "method": "fuzzy", "confidence": conf, "status": _status(conf)}
    if field in ("chief_complaint", "complication"):
        return {"value": "other", "method": "default_other", "confidence": 0.8, "status": "review"}
    return out


def acuity(raw: Optional[str]) -> dict:
    c = _clean(raw or "")
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    m = re.search(r"\b([1-5])\b", c) or re.search(r"\b(one|two|three|four|five)\b", c)
    if not m:
        return {"value": None, "method": "none", "confidence": 0.0, "status": "unmapped"}
    v = int(m.group(1)) if m.group(1).isdigit() else words[m.group(1)]
    exact = re.fullmatch(r"(esi|esi level|level|triage)? ?[1-5]", c) is not None
    return {"value": v, "method": "exact" if exact else "pattern", "confidence": 1.0 if exact else 0.95,
            "status": "auto"}


# ============================================================================ /normalize/preview
def preview(req: dict) -> dict:
    kind, value, unit, ctx, hint = (req["kind"], req["value"], req.get("unit"), req.get("context"),
                                    req.get("date_format_hint"))
    out = {"raw": value, "normalized": None, "display": None, "method": "none", "confidence": 0.0,
           "status": "unmapped", "warnings": [], "candidates": []}
    if kind == "date":
        d = parse_when(value, hint)
        out.update(method=d["method"], confidence=d["confidence"], status=d["status"], warnings=d["warnings"])
        if d["value"] is not None:
            out.update(normalized=d["value"].isoformat(), display=_fmt_when(d["value"]))
    elif kind in ("dx", "med", "allergen", "lab_name"):
        domain = "lab" if kind == "lab_name" else kind
        m = match(domain, value)
        out.update(method=m["method"], confidence=m["confidence"], status=m["status"], candidates=m["candidates"])
        if m["concept_id"]:
            e = m["_entry"] or {}
            out["normalized"] = e.get("lab_code") if domain == "lab" else m["concept_id"]
            out["display"] = m["preferred_term"] + (f" ({m['code']})" if m["code"] and domain == "dx" else "")
            if domain == "med" and e.get("drug_class"):
                out["display"] += f" [{e['drug_class'].replace('_', ' ')}]"
            if domain == "lab":
                out["display"] += f" [{e['contract_unit']}]"
            if domain == "dx" and m["group"]:
                out["group"] = m["group"]
                out["group_display"] = C.pool_displays().get(m["group"])
        else:
            out["warnings"].append(f"no match for {value!r}" + (" (closest candidates listed)" if m["candidates"] else ""))
    elif kind == "lab_value":
        lab = match("lab", ctx or "")["_entry"] if ctx else None
        if lab is None:
            out["warnings"].append("context must name the lab (e.g. 'glucose') to check the value and unit")
            pn = parse_number(value)
            if pn["value"] is not None:
                out.update(normalized=f"{pn['value']:g}", display=f"{pn['value']:g} {unit or pn['inline_unit'] or ''}".strip(),
                           method="number", confidence=0.7, status="review")
        else:
            r = lab_value(lab, value, unit)
            out.update(method=r["method"], confidence=r["confidence"], status=r["status"], warnings=r["warnings"])
            if r["value"] is not None:
                out.update(normalized=f"{r['value']:.4g}", display=f"{r['value']:.4g} {r['unit']}")
    elif kind == "vital":
        vm = vital_measure(ctx or "") if ctx else {"measure": None}
        if vm["measure"] is None:
            out["warnings"].append("context must name the vital (e.g. 'temp', 'BP') to check the value and unit")
        else:
            rs = vital_values(vm["measure"], value, unit)
            out.update(method=";".join(dict.fromkeys(r["method"] for r in rs)),
                       confidence=min(r["confidence"] for r in rs),
                       warnings=[w for r in rs for w in r["warnings"]])
            st = [r["status"] for r in rs]
            out["status"] = next((s for s in ("rejected", "unmapped", "review") if s in st), "auto")
            if all(r["value"] is not None for r in rs):
                out["normalized"] = "/".join(f"{r['value']:.4g}" for r in rs)
                out["display"] = ", ".join(f"{r['measure']} {r['value']:.4g} {r['unit']}" for r in rs)
    elif kind == "category":
        field = (ctx or "").strip().lower()
        r = acuity(value) if field == "acuity" else category(field, value)
        out.update(method=r["method"], confidence=r["confidence"], status=r["status"])
        if r["value"] is not None:
            out.update(normalized=str(r["value"]), display=str(r["value"]).replace("_", " "))
        if field not in _CATEGORY_MAPS and field != "acuity":
            out["warnings"].append(f"unknown category field {ctx!r}; known: "
                                   + ", ".join(sorted([*_CATEGORY_MAPS, "acuity"])))
    out["confidence"] = round(float(out["confidence"]), 3)
    return out


# ============================================================================ /check-diagnosis (mock)
# (feature, label, weights per group). Lab/vital rules: (code, stat, op, threshold, label, weights).
_LAB_RULES = [
    ("wbc", "max", ">", 11, "WBC elevated", {"pneumonia": .9, "sepsis": 1.0, "uti": .6}),
    ("wbc", "max", "<=", 11, "WBC not elevated", {"pneumonia": -.5, "sepsis": -.6, "uti": -.3}),
    ("hgb", "min", "<", 10, "Hemoglobin low", {"gi_bleed": 1.4, "liver_decompensation": .4, "aki": .2}),
    ("hgb", "min", ">=", 12, "Hemoglobin normal", {"gi_bleed": -.7}),
    ("creatinine", "max", ">", 1.5, "Creatinine elevated", {"aki": 1.6, "sepsis": .3, "heart_failure": .3}),
    ("creatinine", "max", "<=", 1.2, "Creatinine normal", {"aki": -1.2}),
    ("lactate", "max", ">", 2, "Lactate elevated", {"sepsis": 1.3, "gi_bleed": .2}),
    ("troponin", "max", ">", 14, "Troponin elevated", {"acs": 1.8, "pulmonary_embolism": .5, "heart_failure": .4}),
    ("troponin", "max", "<=", 14, "Troponin not elevated", {"acs": -1.2}),
    ("bnp", "max", ">", 400, "BNP elevated", {"heart_failure": 1.8, "pulmonary_embolism": .2}),
    ("bnp", "max", "<", 100, "BNP normal", {"heart_failure": -1.3}),
    ("d_dimer", "max", ">", 500, "D-dimer elevated", {"pulmonary_embolism": 1.5, "sepsis": .2}),
    ("d_dimer", "max", "<=", 500, "D-dimer not elevated", {"pulmonary_embolism": -1.6}),
    ("bilirubin", "max", ">", 2, "Bilirubin elevated", {"liver_decompensation": 1.4}),
    ("inr", "max", ">", 1.5, "INR elevated", {"liver_decompensation": .8, "gi_bleed": .3}),
    ("albumin", "min", "<", 3, "Albumin low", {"liver_decompensation": .6}),
    ("plt", "min", "<", 150, "Platelets low", {"liver_decompensation": .5, "sepsis": .2}),
    ("sodium", "min", "<", 135, "Sodium low", {"heart_failure": .3, "liver_decompensation": .4}),
    ("glucose", "max", ">", 250, "Glucose very high", {"other": .9, "aki": .2}),
    ("lipase", "max", ">", 180, "Lipase elevated", {"other": 1.2}),
    ("bun", "max", ">", 40, "BUN elevated", {"aki": .6, "gi_bleed": .5}),
    ("potassium", "max", ">", 5.5, "Potassium high", {"aki": .7}),
    ("bicarbonate", "min", "<", 18, "Bicarbonate low", {"sepsis": .4, "aki": .4, "other": .4}),
]
_VITAL_RULES = [
    ("temp", "max", ">=", 38, "Fever", {"pneumonia": .9, "sepsis": .9, "uti": .5}),
    ("temp", "max", "<", 37.5, "No fever", {"pneumonia": -.3, "sepsis": -.4, "uti": -.2}),
    ("spo2", "min", "<", 92, "Low oxygen saturation",
     {"pneumonia": .8, "heart_failure": .7, "copd_asthma": .8, "pulmonary_embolism": .8}),
    ("spo2", "min", ">=", 96, "Oxygen saturation normal",
     {"copd_asthma": -.3, "pulmonary_embolism": -.3, "heart_failure": -.2}),
    ("hr", "max", ">", 100, "Heart rate fast", {"sepsis": .5, "pulmonary_embolism": .6, "gi_bleed": .4}),
    ("sbp", "min", "<", 90, "Blood pressure low", {"sepsis": .9, "gi_bleed": .6}),
    ("sbp", "max", ">", 160, "Blood pressure high", {"heart_failure": .4, "acs": .3}),
    ("rr", "max", ">", 22, "Breathing fast", {"pneumonia": .5, "copd_asthma": .5, "pulmonary_embolism": .4, "sepsis": .4}),
]
_CC_RULES = {
    "dyspnea": {"pneumonia": .8, "heart_failure": .9, "copd_asthma": 1.0, "pulmonary_embolism": .7},
    "chest_pain": {"acs": 1.4, "pulmonary_embolism": .6},
    "fever": {"pneumonia": .8, "sepsis": .9, "uti": .6},
    "abdominal_pain": {"gi_bleed": .6, "liver_decompensation": .4, "uti": .3, "other": .4},
    "altered_mental_status": {"sepsis": .6, "liver_decompensation": .6},
    "weakness": {"aki": .5, "gi_bleed": .4, "sepsis": .3},
    "syncope": {"other": .8, "pulmonary_embolism": .3, "gi_bleed": .3},
    "urinary_symptoms": {"uti": 1.5, "sepsis": .3},
    "skin_infection": {"other": 1.0, "sepsis": .4},
    "gi_bleeding": {"gi_bleed": 1.8, "liver_decompensation": .4},
    "nausea_vomiting": {"other": .6, "aki": .2, "liver_decompensation": .2},
    "hyperglycemia": {"other": 1.2, "aki": .3},
}
_MED_RULES = {
    "diuretic": ("Takes a diuretic", {"heart_failure": .7, "liver_decompensation": .3}),
    "bronchodilator": ("Takes an inhaler / bronchodilator", {"copd_asthma": 1.0}),
    "anticoagulant": ("Takes an anticoagulant", {"pulmonary_embolism": -.4, "gi_bleed": .5}),
    "antiplatelet": ("Takes an antiplatelet", {"acs": .3, "gi_bleed": .3}),
    "antibiotic": ("Recent antibiotic", {"uti": .3, "pneumonia": .3}),
    "corticosteroid": ("Takes a corticosteroid", {"copd_asthma": .4}),
    "insulin": ("Takes insulin", {"other": .3, "aki": .1}),
}
_HIST_RULES = {
    "heart_failure": ("History of heart failure", {"heart_failure": 1.2}),
    "copd_asthma": ("History of COPD or asthma", {"copd_asthma": 1.2}),
    "liver_decompensation": ("History of decompensated liver disease", {"liver_decompensation": 1.6, "gi_bleed": .6}),
    "chronic_liver_disease": ("History of cirrhosis / chronic liver disease",
                              {"liver_decompensation": 1.4, "gi_bleed": .6}),
    "pulmonary_embolism": ("History of pulmonary embolism", {"pulmonary_embolism": .5}),
    "acs": ("History of heart attack / ACS", {"acs": .6}),
    "gi_bleed": ("History of GI bleeding", {"gi_bleed": .6}),
    "uti": ("History of UTI", {"uti": .3}),
    "DX-CKD": ("History of chronic kidney disease", {"aki": .5}),
    "DX-CAD": ("History of coronary artery disease", {"acs": .6}),
    "DX-HTN": ("History of hypertension", {"heart_failure": .2, "acs": .2}),
    "DX-T2DM": ("History of diabetes", {"aki": .2, "other": .1}),
    "DX-AFIB": ("History of atrial fibrillation", {"heart_failure": .3}),
}
_COMP_RULES = {"sepsis": ("Complication: sepsis", {"sepsis": .6}), "aki": ("Complication: AKI", {"aki": .6})}
_OPS = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b}
_KEY_LABELS = {"hr": "heart rate", "sbp": "systolic BP", "rr": "respiratory rate", "spo2": "SpO2",
               "temp": "temperature", "wbc": "WBC", "hgb": "hemoglobin", "sodium": "sodium",
               "potassium": "potassium", "creatinine": "creatinine", "glucose": "glucose", "age": "age",
               "sex": "sex", "chief_complaint": "chief complaint", "acuity": "acuity (ESI)"}


class _Notes:
    def __init__(self) -> None:
        self.items: list[dict] = []
        self.n_values = 0
        self.n_nonexact = 0

    def add(self, field: str, raw: Any, normalized: Any, display: Optional[str], method: str, conf: float,
            status: str, message: Optional[str] = None, kind: str = "value", counted: bool = True) -> None:
        exact = method in ("exact", "iso", "none") and status == "auto"
        if counted:
            self.n_values += 1
            self.n_nonexact += 0 if exact else 1
        if exact and status == "auto":
            return
        if method == "none" and status == "auto":
            return
        shown = display or (str(normalized) if normalized is not None else None)
        if message is None:
            if status == "auto":
                message = f"We read '{raw}' as {shown}."
            elif status == "review":
                message = f"We read '{raw}' as {shown}. Please confirm."
            elif status == "rejected":
                message = f"'{raw}' looks implausible and was not used. Please check it."
            else:
                message = f"We could not match '{raw}' to a known {kind}. It was kept as text and not used by the model."
        self.items.append({"field": field, "raw_value": str(raw), "normalized_value": None if normalized is None
                           else str(normalized), "display": shown, "method": method,
                           "confidence": round(float(min(max(conf, 0.0), 1.0)), 3), "status": status,
                           "message": message})

    def count_only(self) -> None:
        self.n_values += 1


def _dx_display(m: dict) -> str:
    return m["preferred_term"] + (f" ({m['code']})" if m.get("code") else "")


ASSUMED_TIME = "assumed_time:check_time"


def _when(notes: _Notes, field: str, raw: Optional[str], hint: Optional[str],
          assume: Optional[datetime] = None) -> Optional[datetime]:
    """Parse a date/time field. Missing or unreadable + `assume` given -> `assume` (check_time - 1 s, the
    contract's assumed_time rule, so the row is used) with a note."""
    if raw is None or not str(raw).strip():
        if assume is None:
            return None
        notes.add(field, "", assume.isoformat(), _fmt_when(assume), ASSUMED_TIME, 1.0, "auto",
                  f"No time was entered for {field.rsplit('.', 1)[0]}; we assumed it was available at the "
                  "check time.", counted=False)
        return assume
    d = parse_when(raw, hint)
    if d["value"] is None:
        if assume is None:
            notes.add(field, raw, None, None, d["method"], d["confidence"], "unmapped",
                      f"We could not read the date/time '{raw}'.")
            return None
        notes.add(field, raw, assume.isoformat(), _fmt_when(assume), ASSUMED_TIME, 0.0, "unmapped",
                  f"We could not read the date/time '{raw}', so we assumed it was available at the check "
                  "time. Please correct it.")
        return assume
    if d["status"] == "auto" and not d["warnings"]:  # unambiguous: no note (routine for RN entry)
        notes.count_only()
        return d["value"]
    msg = None
    if d["status"] == "review":
        msg = (f"We read '{raw}' as {_fmt_when(d['value'])} (month first). Please confirm, or set the "
               "date format to day/month.")
    notes.add(field, raw, d["value"].isoformat(), _fmt_when(d["value"]), d["method"], d["confidence"],
              d["status"], msg)
    return d["value"]


_DATE_KEYS = {"birth_date", "arrival_time", "triage_time", "result_time", "order_time", "time", "recorded_time",
              "start", "end"}
_NUM_DATE = re.compile(r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})")


def _infer_order(entry: dict, extra: Optional[str]) -> tuple[Optional[str], Optional[str], list[str]]:
    """Per-record day/month order from the unambiguous dates (day > 12), like the normalizer does per
    column. -> (order or None, an example unambiguous date, ambiguous date strings)."""
    found: list[str] = [extra] if extra else []

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                if k in _DATE_KEYS and isinstance(v, str):
                    found.append(v)
                else:
                    walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(entry)
    mdy, dmy, ambiguous = [], [], []
    for s in found:
        m = _NUM_DATE.match(s)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if a > 12 >= b:
            dmy.append(s)
        elif b > 12 >= a:
            mdy.append(s)
        elif a != b and a <= 12 and b <= 12:
            ambiguous.append(s)
    if mdy and not dmy:
        return "MDY", mdy[0], ambiguous
    if dmy and not mdy:
        return "DMY", dmy[0], ambiguous
    return None, None, ambiguous


def _visible(t: Optional[datetime], cutoff: datetime) -> bool:
    """The leakage guard, as in training: known strictly before the cutoff."""
    return t is not None and t < cutoff


def _late(t: Optional[datetime], cutoff: datetime) -> int:
    """1 if the row is dropped BECAUSE of the cutoff (known_time >= cutoff), else 0."""
    return int(t is not None and t >= cutoff)


def check(req: dict) -> dict:
    """Mock CheckDiagnosisResponse dict for a CheckDiagnosisRequest dict (request_id already filled)."""
    entry, hint = req["entry"], req.get("date_format_hint")
    model = req.get("model") or DEFAULT_MODEL
    notes = _Notes()
    cfg = C.decision_config()
    if hint is None:
        order, example, ambiguous = _infer_order(entry, req.get("check_time"))
        if order and ambiguous:
            hint = order
            word = "month/day" if order == "MDY" else "day/month"
            notes.add("dates", ", ".join(dict.fromkeys(ambiguous)), order, f"{word} order", "date_format_inferred",
                      0.93, "auto", f"Dates such as {ambiguous[0]} were read as {word}, like {example} elsewhere "
                      "in this entry. Set the date format if they should be read the other way.", counted=False)

    # ---- check time = leakage cutoff
    if req.get("check_time"):
        d = parse_when(req["check_time"], hint)
        if d["value"] is None:
            raise InvalidInputError(f"could not read check_time {req['check_time']!r}")
        cutoff = d["value"]
    else:
        cutoff = datetime.now().replace(microsecond=0)
    assumed = cutoff - timedelta(seconds=1)  # contract: RN rows without a time -> check_time - 1 s
    ignored = {g: 0 for g in CUTOFF_FILTERED_GROUPS}
    feats: dict[str, Any] = {}

    # ---- proposed diagnosis
    pm = match("dx", entry["proposed_diagnosis"])
    if pm["status"] == "unmapped":
        notes.add("proposed_diagnosis", pm["raw"], None, None, pm["method"], pm["confidence"], "unmapped",
                  f"We could not match '{pm['raw']}' to a known diagnosis, so no agreement can be given. "
                  "Please check the spelling or pick a diagnosis from the list.")
    else:
        notes.add("proposed_diagnosis", pm["raw"], pm["concept_id"], _dx_display(pm), pm["method"],
                  pm["confidence"], pm["status"])

    # ---- demographics (static) and current visit (known at triage)
    demo = entry.get("demographics") or {}
    age = None
    if demo.get("birth_date"):
        bd = _when(notes, "demographics.birth_date", demo["birth_date"], hint)
        if bd is not None:
            age = (cutoff - bd).days / 365.25
    if age is None and demo.get("age_years") is not None:
        age = float(demo["age_years"])
    if age is not None:
        feats["age"] = age
    if demo.get("sex"):
        s = category("sex", demo["sex"])
        notes.add("demographics.sex", demo["sex"], s["value"], s["value"], s["method"], s["confidence"], s["status"],
                  kind="sex value")
        if s["value"] in ("female", "male", "other"):
            feats["sex"] = s["value"]
    for f in ("language", "insurance"):
        if demo.get(f):
            r = category(f, demo[f])
            notes.add(f"demographics.{f}", demo[f], r["value"], r["value"], r["method"], r["confidence"],
                      r["status"], kind=f"{f} value")
    visit = entry.get("current_visit") or {}
    for f in ("arrival_time", "triage_time"):
        _when(notes, f"current_visit.{f}", visit.get(f), hint)
    if visit.get("chief_complaint"):
        r = category("chief_complaint", visit["chief_complaint"])
        disp = r["value"].replace("_", " ") if r["value"] else None
        notes.add("current_visit.chief_complaint", visit["chief_complaint"], r["value"], disp, r["method"],
                  r["confidence"], r["status"], kind="chief complaint")
        if r["value"] and r["value"] != "other":
            feats["chief_complaint"] = r["value"]
    if visit.get("acuity"):
        r = acuity(visit["acuity"])
        notes.add("current_visit.acuity", visit["acuity"], r["value"], f"ESI {r['value']}" if r["value"] else None,
                  r["method"], r["confidence"], r["status"], kind="acuity (ESI 1-5)")
        if r["value"]:
            feats["acuity"] = r["value"]

    # ---- labs (known at result_time)
    labs: dict[str, list[tuple[datetime, float]]] = {}
    for i, lab in enumerate(entry.get("labs") or []):
        lm = match("lab", lab["name"])
        if lm["_entry"] is None:
            notes.add(f"labs[{i}].name", lab["name"], None, None, lm["method"], lm["confidence"], "unmapped",
                      kind="lab test")
        else:
            notes.add(f"labs[{i}].name", lab["name"], lm["_entry"]["lab_code"], lm["preferred_term"], lm["method"],
                      lm["confidence"], lm["status"], kind="lab test")
        pending = parse_number(lab["value"])["pending"]
        t = _when(notes, f"labs[{i}].result_time", lab.get("result_time"), hint,
                  assume=None if pending else assumed)
        _when(notes, f"labs[{i}].order_time", lab.get("order_time"), hint)
        val = None
        if lm["_entry"] is not None:
            r = lab_value(lm["_entry"], lab["value"], lab.get("unit"))
            shown = f"{r['value']:.4g} {r['unit']}" if r["value"] is not None else None
            if r["pending"]:
                notes.add(f"labs[{i}].value", lab["value"], None, None, "pending", 1.0, "auto",
                          f"'{lab['value']}' is not a result yet, so this lab is ignored.")
            elif r["status"] == "rejected":
                notes.add(f"labs[{i}].value", lab["value"], None, None, r["method"], 0.0, "rejected",
                          f"{lm['preferred_term']} '{lab['value']} {lab.get('unit') or ''}'".strip()
                          + " is outside the plausible range and was not used. Please check it.")
            else:
                raw = f"{lab['value']} {lab.get('unit') or ''}".strip()
                msg = None
                if "assumed_unit" in r["method"]:
                    su = r["method"].split("assumed_unit:")[1].split(";")[0]
                    msg = (f"No unit was entered for {lm['preferred_term']} {lab['value']}; we read it as {su} "
                           f"({shown}). Please confirm.")
                notes.add(f"labs[{i}].value", raw, r["value"], shown, r["method"], r["confidence"], r["status"],
                          msg, kind="value")
            val = r["value"]
        if pending:  # pending = not resulted = no value and no known time (not a cutoff drop)
            t = None
        if val is not None and _visible(t, cutoff):
            labs.setdefault(lm["_entry"]["lab_code"], []).append((t, val))
        else:
            ignored["labs"] += _late(t, cutoff)

    # ---- vitals (known at time)
    vitals: dict[str, list[tuple[datetime, float]]] = {}
    for i, v in enumerate(entry.get("vitals") or []):
        vm = vital_measure(v["measure"])
        t = _when(notes, f"vitals[{i}].time", v.get("time"), hint, assume=assumed)
        if vm["measure"] is None:
            notes.add(f"vitals[{i}].measure", v["measure"], None, None, "none", vm["confidence"], "unmapped",
                      kind="vital sign")
            ignored["vitals"] += _late(t, cutoff)
            continue
        notes.add(f"vitals[{i}].measure", v["measure"], vm["measure"], vm["measure"], vm["method"], vm["confidence"],
                  _status(vm["confidence"]), kind="vital sign")
        rows = vital_values(vm["measure"], v["value"], v.get("unit"))
        raw = f"{v['value']} {v.get('unit') or ''}".strip()
        if len(rows) == 2 and all(r["status"] == "auto" for r in rows):  # BP split: one note for both
            notes.add(f"vitals[{i}].value", raw, "/".join(f"{r['value']:g}" for r in rows),
                      " / ".join(f"{r['measure']} {r['value']:g}" for r in rows) + " mmHg", "bp_split",
                      min(r["confidence"] for r in rows), "auto")
            for r in rows:
                if _visible(t, cutoff):
                    vitals.setdefault(r["measure"], []).append((t, r["value"]))
                else:
                    ignored["vitals"] += _late(t, cutoff)
            continue
        for r in rows:
            if r["status"] == "rejected":
                notes.add(f"vitals[{i}].value", raw, None, None, r["method"], 0.0, "rejected",
                          f"{v['measure']} '{raw}' is outside the plausible range and was not used. Please check it.")
            else:
                notes.add(f"vitals[{i}].value", raw, r["value"],
                          f"{r['measure']} {r['value']:.4g} {r['unit']}" if r["value"] is not None else None,
                          r["method"], r["confidence"], r["status"], kind="value")
            if r["value"] is not None and _visible(t, cutoff):
                vitals.setdefault(r["measure"], []).append((t, r["value"]))
            else:
                ignored["vitals"] += _late(t, cutoff)

    # ---- medications (known at recorded_time)
    med_classes: set[str] = set()
    for i, med in enumerate(entry.get("medications") or []):
        mm = match("med", med["name"])
        notes.add(f"medications[{i}].name", med["name"], mm["concept_id"],
                  (mm["preferred_term"] + f" [{mm['group'].replace('_', ' ')}]") if mm["concept_id"] else None,
                  mm["method"], mm["confidence"], mm["status"], kind="medication")
        t = _when(notes, f"medications[{i}].recorded_time", med.get("recorded_time"), hint, assume=assumed)
        if _visible(t, cutoff):
            if mm["concept_id"] and mm["status"] != "unmapped":
                med_classes.add(mm["group"])
        else:
            ignored["medications"] += _late(t, cutoff)

    # ---- allergies (known at recorded_time)
    n_allergy = 0
    for i, a in enumerate(entry.get("allergies") or []):
        am = match("allergen", a["allergen"])
        notes.add(f"allergies[{i}].allergen", a["allergen"], am["concept_id"], am["preferred_term"], am["method"],
                  am["confidence"], am["status"], kind="allergen")
        t = _when(notes, f"allergies[{i}].recorded_time", a.get("recorded_time"), hint, assume=assumed)
        if _visible(t, cutoff):
            n_allergy += 1
        else:
            ignored["allergies"] += _late(t, cutoff)

    # ---- history / problem list + prior-visit diagnoses (diagnoses table)
    hist: dict[str, str] = {}   # rule key -> raw text that triggered it

    def use_dx(m: dict, raw: str) -> None:
        if m["status"] == "unmapped" or not m["concept_id"]:
            return
        if m["group"] in _HIST_RULES:
            hist.setdefault(m["group"], raw)
        elif m["concept_id"] in _HIST_RULES:
            hist.setdefault(m["concept_id"], raw)

    for i, h in enumerate(entry.get("history") or []):
        hm = match("dx", h["diagnosis"])
        notes.add(f"history[{i}].diagnosis", h["diagnosis"], hm["concept_id"],
                  _dx_display(hm) if hm["concept_id"] else None, hm["method"], hm["confidence"], hm["status"],
                  kind="diagnosis")
        t = _when(notes, f"history[{i}].recorded_time", h.get("recorded_time"), hint, assume=assumed)
        if _visible(t, cutoff):
            use_dx(hm, h["diagnosis"])
        else:
            ignored["diagnoses"] += _late(t, cutoff)

    n_prior = 0
    for i, pv in enumerate(entry.get("prior_visits") or []):
        vt = category("visit_type", pv["visit_type"])
        notes.add(f"prior_visits[{i}].visit_type", pv["visit_type"], vt["value"], vt["value"], vt["method"],
                  vt["confidence"], vt["status"], kind="visit type")
        _when(notes, f"prior_visits[{i}].start", pv.get("start"), hint)
        end = _when(notes, f"prior_visits[{i}].end", pv.get("end"), hint, assume=assumed)
        known = _visible(end, cutoff)
        if known:
            n_prior += 1
        else:
            ignored["prior_encounters"] += _late(end, cutoff)
        if pv.get("diagnosis"):
            pm2 = match("dx", pv["diagnosis"])
            notes.add(f"prior_visits[{i}].diagnosis", pv["diagnosis"], pm2["concept_id"],
                      _dx_display(pm2) if pm2["concept_id"] else None, pm2["method"], pm2["confidence"],
                      pm2["status"], kind="diagnosis")
            if known:
                use_dx(pm2, pv["diagnosis"])
            else:
                ignored["diagnoses"] += _late(end, cutoff)

    comps: set[str] = set()
    for i, cpl in enumerate(entry.get("complications") or []):
        r = category("complication", cpl["description"])
        shown = (r["value"] or "").replace("_", " ") or None
        if cpl.get("current_visit"):
            # dx_check denies current-visit complications as features; show them back to the RN.
            notes.add(f"complications[{i}].description", cpl["description"], r["value"], shown,
                      "current_visit_not_used", r["confidence"], "auto",
                      f"'{cpl['description']}' happened during this visit. It is shown for reference and is "
                      "not used by the tool.", counted=False)
            _when(notes, f"complications[{i}].time", cpl.get("time"), hint)
            continue
        notes.add(f"complications[{i}].description", cpl["description"], r["value"], shown, r["method"],
                  r["confidence"], r["status"], kind="complication")
        t = _when(notes, f"complications[{i}].time", cpl.get("time"), hint, assume=assumed)
        if _visible(t, cutoff):
            if r["value"]:
                comps.add(r["value"])
        else:
            ignored["complications"] += _late(t, cutoff)

    # ---- "model": rules over VISIBLE data only -> logits -> softmax
    fired: list[dict] = []

    def fire(feature: str, label: str, value_text: Optional[str], weights: dict) -> None:
        fired.append({"feature": feature, "label": label, "value_text": value_text, "weights": weights})

    for code, stat, op, thr, label, w in _LAB_RULES:
        if code in labs:
            vals = [v for _, v in labs[code]]
            v = max(vals) if stat == "max" else min(vals)
            if _OPS[op](v, thr):
                lab_e = next(e for e in _vocab()["lab"] if e["lab_code"] == code)
                fire(f"lab_{code}_{stat}", label, f"{v:g} {lab_e['contract_unit']}", w)
    for code, stat, op, thr, label, w in _VITAL_RULES:
        if code in vitals:
            vals = [v for _, v in vitals[code]]
            v = max(vals) if stat == "max" else min(vals)
            if _OPS[op](v, thr):
                fire(f"vital_{code}_{stat}", label, f"{v:g} {VITAL_UNITS[code]}", w)
    if feats.get("chief_complaint") in _CC_RULES:
        cc = feats["chief_complaint"]
        fire(f"chief_complaint_{cc}", f"Chief complaint: {cc.replace('_', ' ')}", None, _CC_RULES[cc])
    for cls in sorted(med_classes):
        if cls in _MED_RULES:
            fire(f"med_class_{cls}", _MED_RULES[cls][0], None, _MED_RULES[cls][1])
    for key, raw in sorted(hist.items()):
        fire(f"dx_hist_{key.lower().replace('-', '_')}", _HIST_RULES[key][0], f"entered as '{raw}'",
             _HIST_RULES[key][1])
    for cp in sorted(comps):
        if cp in _COMP_RULES:
            fire(f"comp_current_{cp}", _COMP_RULES[cp][0], None, _COMP_RULES[cp][1])
    if feats.get("age", 0) >= 65:
        fire("age", "Age 65 or older", f"{feats['age']:.0f} years",
             {"heart_failure": .3, "acs": .3, "pneumonia": .2})

    visible_key = {"feats": feats, "labs": labs, "vitals": vitals, "meds": sorted(med_classes),
                   "hist": sorted(hist), "comps": sorted(comps), "n_prior": n_prior, "n_allergy": n_allergy}
    seed = hashlib.sha256(json.dumps(visible_key, sort_keys=True, default=str).encode()).digest()
    logits = {}
    for j, cls in enumerate(MOCK_CLASSES):
        jitter = (seed[j] / 255 - 0.5) * 0.3
        logits[cls] = (0.8 if cls == "other" else 0.0) + jitter + sum(f["weights"].get(cls, 0.0) for f in fired)
    mx = max(logits.values())
    ex = {k: math.exp(v - mx) for k, v in logits.items()}
    tot = sum(ex.values())
    proba = {k: v / tot for k, v in ex.items()}

    # ---- completeness (key fields available before the cutoff)
    keys = cfg["completeness"]["key_fields"]
    present = {"vitals": set(vitals), "labs": set(labs),
               "demographics": {k for k in ("age", "sex") if k in feats},
               "current_visit": {k for k in ("chief_complaint", "acuity") if k in feats
                                 or (k == "chief_complaint" and visit.get("chief_complaint"))}}
    missing = [f"{grp}.{k}" for grp, ks in keys.items() for k in ks if k not in present.get(grp, set())]
    n_keys = sum(len(ks) for ks in keys.values())
    score = round((n_keys - len(missing)) / n_keys, 3) if n_keys else 1.0
    warn = score < float(cfg["completeness"]["warn_below"])
    warning = None
    if warn:
        names = ", ".join(_KEY_LABELS.get(m.split(".")[1], m) for m in missing)
        warning = (f"Only {n_keys - len(missing)} of {n_keys} key items are available before the check time "
                   f"(missing: {names}). Treat the result with extra caution.")

    # ---- scope, agreement, alternatives, evidence
    displays = C.pool_displays()
    other = C.other_class()
    group = pm["group"] if pm["status"] != "unmapped" else None
    in_scope = group is not None and group in MOCK_CLASSES and group != other
    k_alt = int(req.get("top_k_alternatives") or cfg.get("alternatives_top_k", 3))
    k_ev = int(req.get("top_k_evidence") or cfg.get("evidence_top_k", 6))
    alts = sorted(((c, p) for c, p in proba.items() if c not in (group, other)), key=lambda t: -t[1])[:k_alt]
    alternatives = [{"group": c, "display": displays.get(c, c), "probability": round(p, 4)} for c, p in alts]

    level = label = support = None
    reduced = False
    evidence: list[dict] = []
    scale = "probability" if model == "rf" else "logodds"
    if in_scope:
        support = proba[group]
        th = C.config_thresholds()
        level = ("well_supported" if support >= th["well_supported"] else
                 "uncertain" if support >= th["uncertain"] else "not_well_supported")
        if warn and level != "uncertain":
            level, reduced = "uncertain", True
        label = C.level_labels()[level]
        disp = displays.get(group, group)
        for f in fired:
            g = f["weights"].get(group, 0.0) - sum(proba[c] * f["weights"].get(c, 0.0) for c in MOCK_CLASSES)
            if scale == "probability":
                g *= support * (1 - support)
            if abs(g) < 0.005:
                continue
            direction = "supports" if g > 0 else "contradicts"
            verb = f"supports {disp}" if g > 0 else f"points away from {disp}"
            vt = f" ({f['value_text']})" if f["value_text"] else ""
            evidence.append({"feature": f["feature"], "text": f"{f['label']}{vt}: {verb}",
                             "value_text": f["value_text"], "contribution": round(g, 4), "direction": direction})
        evidence.sort(key=lambda e: -abs(e["contribution"]))
        evidence = evidence[:k_ev]

    frac = float(cfg["normalization_notes"]["heavy_normalization_fraction"])
    heavy = notes.n_values > 0 and notes.n_nonexact / notes.n_values > frac
    return {
        "request_id": req.get("request_id") or "mock-request",
        "model": model,
        "model_version": f"{MOCK_RUN}/dx_check__{model}",
        "in_scope": in_scope,
        "proposed": {"raw": pm["raw"], "concept_id": pm["concept_id"], "preferred_term": pm["preferred_term"],
                     "icd10": pm["code"] if pm["code_system"] == "ICD10CM" else None, "group": pm["group"],
                     "group_display": displays.get(pm["group"]) if pm["group"] else None,
                     "match_method": pm["method"], "match_confidence": round(float(pm["confidence"]), 3)},
        "agreement_level": level,
        "agreement_label": label,
        "support_probability": round(support, 4) if support is not None else None,
        "alternatives": alternatives,
        "evidence": evidence,
        "evidence_scale": scale,
        "completeness": {"score": score, "missing_key_fields": missing, "warning": warning,
                         "confidence_reduced": reduced},
        "normalization_notes": notes.items,
        "needs_confirmation": any(n["status"] in C.CONFIRM_STATUSES for n in notes.items),
        "heavy_normalization": heavy,
        "rows_ignored_after_cutoff": ignored,
        "cutoff_time": cutoff.isoformat(timespec="seconds"),
        "disclaimer": C.dx_disclaimer(),
        "out_of_scope_message": None if in_scope else C.out_of_scope_message(),
    }
