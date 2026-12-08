"""Lab and vital values: special strings, censoring, flags, units, BP split, physiologic ranges.

Contract units and physiologic ranges come from ``ma685.quality.rules`` (one source of truth).
High-risk conversions (troponin ng/mL -> ng/L, i.e. a conventional assay read on the hs scale; D-dimer DDU ->
FEU) are converted but flagged for review. A missing unit is inferred from the plausible range only with status
review (except where the unit is implicit: heart rate, respiratory rate, SpO2, pain, INR).
"""
from __future__ import annotations

import math
import re

from ..quality.rules import CONTRACT_LAB_UNITS, CONTRACT_VITAL_UNITS, PHYSIO_RANGES
from .config import conf, load_config
from .text import clean_str, norm_text

_NUM = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+]?\.\d+"
_VALUE_RE = re.compile(r"^\s*(<=|>=|<|>|≤|≥|less than|greater than|under|over)?\s*(" + _NUM + r")\s*(.*?)\s*$", re.I)
_FLAG_TOKENS = {"h": "high", "hi": "high", "high": "high", "l": "low", "lo": "low", "low": "low",
                "hh": "critical", "ll": "critical", "c": "critical", "crit": "critical", "critical": "critical",
                "panic": "critical", "*": None, "a": None, "abn": None, "abnormal": None, "n": "normal",
                "normal": "normal"}
_NON_NUMERIC = {"positive", "negative", "pos", "neg", "trace", "detected", "not detected", "reactive",
                "nonreactive", "non reactive", "present", "absent", "normal", "abnormal"}


# ------------------------------------------------------------------------------------------------ units
def canon_unit(u) -> str | None:
    """Canonical unit key: 'x10^3/µL' -> '10^3/ul'; 'mg/dl' -> 'mg/dl'; '°F' -> 'degf'; 'lbs' -> 'lb'."""
    s = clean_str(u)
    if s is None:
        return None
    s = s.lower().replace("µ", "u").replace("μ", "u").replace("mcg", "ug").replace("°", "deg")
    s = re.sub(r"\s+", "", s).replace("(", "").replace(")", "")
    s = s.replace("x10e", "10^").replace("10e", "10^").replace("10*", "10^").replace("x10^", "10^")
    aliases = {
        "k/ul": "10^3/ul", "k/mm3": "10^3/ul", "thou/ul": "10^3/ul", "thou/mm3": "10^3/ul", "10^3/mm3": "10^3/ul",
        "10^9/l": "10^3/ul", "giga/l": "10^3/ul", "cells/ul": "/ul", "/mm3": "/ul", "cells/mm3": "/ul",
        "meq/l": "mmol/l", "iu/l": "u/l", "units/l": "u/l", "unit/l": "u/l",
        "f": "degf", "degf": "degf", "fahrenheit": "degf", "[degf]": "degf", "degreesf": "degf",
        "c": "degc", "degc": "degc", "celsius": "degc", "cel": "degc", "degreesc": "degc",
        "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb", "#": "lb", "[lb_av]": "lb",
        "kg": "kg", "kgs": "kg", "kilogram": "kg", "kilograms": "kg", "g": "g", "gm": "g", "grams": "g",
        "%": "%", "percent": "%", "pct": "%",
        "bpm": "/min", "beats/min": "/min", "beatsperminute": "/min", "/min": "/min", "min-1": "/min",
        "breaths/min": "/min", "br/min": "/min", "rpm": "/min",
        "mmhg": "mmhg", "mm/hg": "mmhg",
        "0-10": "0-10", "/10": "0-10", "score": "0-10", "{score}": "0-10",
        "ratio": "ratio", "{inr}": "ratio", "inr": "ratio", "{ratio}": "ratio",
        "ng/mlfeu": "ng/ml_feu", "ng/ml_feu": "ng/ml_feu", "ug/lfeu": "ng/ml_feu", "ug/mlfeu": "ug/ml_feu",
        "mg/lfeu": "ug/ml_feu", "ng/mlddu": "ng/ml_ddu", "ug/lddu": "ng/ml_ddu", "ug/mlddu": "ug/ml_ddu",
        "mg/lddu": "ug/ml_ddu", "feung/ml": "ng/ml_feu",
    }
    return aliases.get(s, s)


# (code, canonical unit) -> (factor, addend, high_risk). contract = (x + addend) * factor
_C = {
    "wbc": {"10^3/ul": (1, 0, False), "/ul": (0.001, 0, False)},
    "plt": {"10^3/ul": (1, 0, False), "/ul": (0.001, 0, False)},
    "hgb": {"g/dl": (1, 0, False), "g/l": (0.1, 0, False), "mmol/l": (1.611, 0, False)},
    "sodium": {"mmol/l": (1, 0, False)}, "potassium": {"mmol/l": (1, 0, False)},
    "bicarbonate": {"mmol/l": (1, 0, False)},
    "bun": {"mg/dl": (1, 0, False), "mmol/l": (2.801, 0, False)},
    "creatinine": {"mg/dl": (1, 0, False), "umol/l": (1 / 88.42, 0, False)},
    "glucose": {"mg/dl": (1, 0, False), "mmol/l": (18.016, 0, False)},
    "lactate": {"mmol/l": (1, 0, False), "mg/dl": (1 / 9.008, 0, False)},
    "troponin": {"ng/l": (1, 0, False), "pg/ml": (1, 0, False), "ng/ml": (1000, 0, True), "ug/l": (1000, 0, True)},
    "albumin": {"g/dl": (1, 0, False), "g/l": (0.1, 0, False)},
    "bnp": {"pg/ml": (1, 0, False), "ng/l": (1, 0, False), "pmol/l": (3.464, 0, False)},
    "d_dimer": {"ng/ml_feu": (1, 0, False), "ug/ml_feu": (1000, 0, False), "ng/ml_ddu": (2, 0, True),
                "ug/ml_ddu": (2000, 0, True), "ng/ml": (1, 0, True), "ug/ml": (1000, 0, True),
                "mg/l": (1000, 0, True), "ug/l": (1, 0, True)},
    "lipase": {"u/l": (1, 0, False)},
    "bilirubin": {"mg/dl": (1, 0, False), "umol/l": (1 / 17.1, 0, False)},
    "inr": {"ratio": (1, 0, False)},
    "hr": {"/min": (1, 0, False)}, "rr": {"/min": (1, 0, False)},
    "sbp": {"mmhg": (1, 0, False)}, "dbp": {"mmhg": (1, 0, False)},
    "spo2": {"%": (1, 0, False)},
    "temp": {"degc": (1, 0, False), "degf": (5 / 9, -32, False)},
    "pain": {"0-10": (1, 0, False)},
    "weight": {"kg": (1, 0, False), "lb": (0.45359237, 0, False), "g": (0.001, 0, False)},
}
# measures whose unit is implicit (no unit -> contract unit, auto)
IMPLICIT_UNIT = {"hr", "rr", "spo2", "pain", "sbp", "dbp", "inr"}


def contract_unit(kind: str, code: str) -> str | None:
    return (CONTRACT_LAB_UNITS if kind == "labs" else CONTRACT_VITAL_UNITS).get(code)


def physio_range(kind: str, code: str) -> tuple[float, float] | None:
    return PHYSIO_RANGES.get(kind, {}).get(code)


def plausible(kind: str, code: str, v: float | None) -> bool:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return True
    r = physio_range(kind, code)
    return r is None or (r[0] <= v <= r[1])


# ------------------------------------------------------------------------------------------------ values
def _num(s: str) -> float:
    return float(s.replace(",", ""))


def parse_value(raw) -> dict:
    """Parse a raw lab/vital value. Keys: value, censored ('<'|'>'|None), flag, unit_text, not_result,
    non_numeric, method, warnings, raw."""
    out = {"raw": raw, "value": None, "censored": None, "flag": None, "unit_text": None, "not_result": False,
           "non_numeric": False, "method": "numeric", "warnings": []}
    s = clean_str(raw)
    if s is None:
        out["method"] = "missing"
        return out
    low = norm_text(s)
    terms = [norm_text(t) for t in load_config().get("not_a_result_terms", [])]
    if any(low == t or low.startswith(t + " ") for t in terms):
        out.update(not_result=True, method="not_resulted")
        return out
    m = _VALUE_RE.match(s)
    if not m:
        out["method"] = "non_numeric" if low in _NON_NUMERIC else "unparseable"
        out["non_numeric"] = True
        out["warnings"].append(f"non-numeric result {s!r}")
        return out
    comp, num, rest = m.group(1), m.group(2), (m.group(3) or "").strip()
    out["value"] = _num(num)
    if comp:
        c = comp.lower()
        out["censored"] = "<" if c in ("<", "<=", "≤", "less than", "under") else ">"
        out["method"] = "censored"
    # trailing flag / unit text: "12.3 H", "12.3 (H)", "12.3 mg/dL H", "12.3 H mg/dL"
    toks = [t for t in re.split(r"\s+", rest.replace("(", " ").replace(")", " ").strip()) if t]
    unit_toks = []
    flag_only = {"h", "hi", "high", "l", "lo", "low", "hh", "ll", "crit", "critical", "panic", "*", "abn",
                 "abnormal"}
    for t in toks:
        tl = t.lower().strip("[]")
        if tl in flag_only:
            out["flag"] = out["flag"] or _FLAG_TOKENS.get(tl)
            if out["method"] == "numeric":
                out["method"] = "flag_stripped"
        else:
            unit_toks.append(t)
    if unit_toks:
        out["unit_text"] = " ".join(unit_toks)
    return out


#: Values whose meaning depends on the unit even inside the plausible range (troponin 0.04 is normal in ng/L but
#: 40 ng/L if it was ng/mL; D-dimer 1.2 ng/mL vs 1.2 mg/L = 1200; weight 180 kg vs 180 lb). RN entry only:
#: without a unit the value is not used until the unit is given.
UNIT_REQUIRED = frozenset({"troponin", "d_dimer", "weight"})


def convert(kind: str, code: str, value: float | None, unit_raw, ref: tuple | None = None,
            require_unit: bool = False) -> dict:
    """Convert a value to the contract unit and check the physiologic range.

    require_unit (RN path): a missing unit for a UNIT_REQUIRED code leaves the value unused (unit_status
    'missing', method 'unit_required') instead of assuming the contract unit.

    kind: 'labs' | 'vitals'. Returns dict(value, unit, method, confidence, warnings, implausible,
    converted_from, factor, addend, ref_low, ref_high).
    """
    target = contract_unit(kind, code)
    res = {"value": value, "unit": target, "method": "identity", "confidence": 1.0, "warnings": [],
           "implausible": False, "converted_from": None, "factor": 1.0, "addend": 0.0, "unit_status": "ok",
           "ref_low": ref[0] if ref else None, "ref_high": ref[1] if ref else None}
    table = _C.get(code, {})
    cu = canon_unit(unit_raw)
    tgt = canon_unit(target)

    def apply(f, a):
        res["factor"], res["addend"] = f, a
        if value is not None:
            res["value"] = round((value + a) * f, 4)
        if ref:
            res["ref_low"] = None if ref[0] is None else round((ref[0] + a) * f, 4)
            res["ref_high"] = None if ref[1] is None else round((ref[1] + a) * f, 4)

    if cu is None:
        if value is None:
            res["method"] = "unit_filled"
        elif require_unit and code in UNIT_REQUIRED:
            res.update(value=None, method="unit_required", confidence=0.0, unit_status="missing")
            res["warnings"].append(f"no unit for {code}: the value depends on the unit and was not used")
        elif code in IMPLICIT_UNIT:
            res["method"] = "unit_implicit"
        elif code == "temp":
            if value > 50:
                apply(*_C["temp"]["degf"][:2])
                res.update(method="unit_inferred:degF", confidence=0.88, converted_from="degF")
                res["warnings"].append(f"no unit: {value} read as degF")
            else:
                res.update(method="unit_implicit", confidence=conf("category_keyword"))
        elif plausible(kind, code, value):
            res.update(method="unit_assumed", confidence=conf("unit_assumed"))
            res["warnings"].append(f"no unit: assumed {target}")
        else:
            alt = [(u, f) for u, f in table.items() if u != tgt and plausible(kind, code, (value + f[1]) * f[0])]
            if len(alt) == 1:
                u, (f, a, _) = alt[0]
                apply(f, a)
                res.update(method=f"unit_inferred:{u}", confidence=0.78, converted_from=u)
                res["warnings"].append(f"no unit: value only plausible in {u}")
            else:
                res.update(method="unit_assumed", confidence=conf("unit_assumed"))
    elif cu == tgt:
        if clean_str(unit_raw) != target:
            res["method"] = "unit_relabelled"
    elif cu in table:
        f, a, risky = table[cu]
        if (f, a) == (1, 0):
            res["method"] = "unit_relabelled"
        else:
            apply(f, a)
            res["method"] = f"unit_conversion:{clean_str(unit_raw)}->{target}"
            res["converted_from"] = clean_str(unit_raw)
        if risky:
            res["confidence"] = conf("unit_conversion_high_risk")
            res["warnings"].append(f"high-risk unit {clean_str(unit_raw)!r} for {code}: check the assay")
    else:
        res.update(value=None, method="unknown_unit", confidence=0.0, unit_status="unknown")
        res["warnings"].append(f"unknown unit {clean_str(unit_raw)!r} for {code}")
        return res
    res["unit_method"] = res["method"]
    if res["value"] is not None and not plausible(kind, code, res["value"]):
        res["warnings"].append(f"implausible: {code} {res['value']:g} {target}")
        res.update(value=None, implausible=True, method="implausible_value", confidence=0.0)
    return res


def split_bp(raw) -> tuple[float | None, float | None, str | None]:
    """'120/80', '120 / 80 mmHg' -> (120.0, 80.0, unit_text)."""
    s = clean_str(raw)
    if s is None:
        return None, None, None
    m = re.match(r"^\s*(\d{2,3}(?:\.\d+)?)?\s*/\s*(\d{2,3}(?:\.\d+)?)?\s*(.*)$", s)
    if not m or (m.group(1) is None and m.group(2) is None):
        return None, None, None
    # one side may be missing ("/77", "128/"): the other side is still a measurement
    return (None if m.group(1) is None else float(m.group(1)), None if m.group(2) is None else float(m.group(2)),
            (m.group(3).strip() or None))


def parse_ref_range(raw) -> tuple[float | None, float | None]:
    """'3.5-5.0', '3.5 - 5.0', '<5', '>60' -> (low, high)."""
    s = clean_str(raw)
    if s is None:
        return None, None
    m = re.match(r"^\s*(" + _NUM + r")\s*(?:-|–|to)\s*(" + _NUM + r")", s)
    if m:
        return _num(m.group(1)), _num(m.group(2))
    m = re.match(r"^\s*(<=|<)\s*(" + _NUM + r")", s)
    if m:
        return None, _num(m.group(2))
    m = re.match(r"^\s*(>=|>)\s*(" + _NUM + r")", s)
    if m:
        return _num(m.group(2)), None
    return None, None


def to_float(raw) -> float | None:
    s = clean_str(raw)
    if s is None:
        return None
    try:
        return _num(s)
    except ValueError:
        return None
