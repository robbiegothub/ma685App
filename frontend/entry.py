"""Pure helpers: form state <-> RNEntry dict, plausibility checks, example loading.

No Streamlit imports here, so the logic is easy to test. Shapes follow src/ma685/api/dx_schemas.py (RNEntry).
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

EXAMPLES_DIR = Path(__file__).parent / "examples"

# ------------------------------------------------------------------ repeat tables (st.data_editor)
# table name -> ordered columns (RNEntry field names). Values are kept as text: the server normalizes them.
TABLES: dict[str, list[str]] = {
    "labs": ["name", "value", "unit", "result_time", "order_time"],
    "vitals_extra": ["measure", "value", "unit", "time"],
    "medications": ["name", "source", "recorded_time"],
    "allergy_details": ["allergen", "reaction", "severity", "recorded_time"],
    "complications": ["description", "current_visit", "time"],
    "history": ["diagnosis", "recorded_time"],
    "prior_visits": ["visit_type", "start", "end", "diagnosis"],
}
# required columns per table (a row missing one is skipped and reported, never blocks submit)
REQUIRED: dict[str, list[str]] = {
    "labs": ["name", "value"],
    "vitals_extra": ["measure", "value"],
    "medications": ["name"],
    "allergy_details": ["allergen"],
    "complications": ["description"],
    "history": ["diagnosis"],
    "prior_visits": ["visit_type", "start"],
}

BOOL_COLUMNS = {"current_visit"}  # checkbox columns: sent as true/false, never as text

DEMOGRAPHIC_FIELDS = ["birth_date", "age_years", "sex", "race", "ethnicity", "language", "insurance"]
VISIT_FIELDS = ["arrival_time", "triage_time", "chief_complaint", "acuity"]

# ------------------------------------------------------------------ triage vitals form
# form field -> (RN measure label sent to the API, aliases recognised when loading an entry)
FORM_VITALS: dict[str, tuple[str, tuple[str, ...]]] = {
    "hr": ("HR", ("hr", "heart rate", "pulse", "heartrate", "p")),
    "bp": ("BP", ("bp", "blood pressure", "nibp")),
    "rr": ("RR", ("rr", "resp", "resp rate", "respiratory rate", "respirations")),
    "spo2": ("SpO2", ("spo2", "o2 sat", "sat", "sao2", "pulse ox", "o2sat", "spo2 %")),
    "temp": ("Temp", ("temp", "temperature", "t")),
    "weight": ("Weight", ("weight", "wt")),
    "pain": ("Pain", ("pain", "pain score")),
}
TEMP_UNITS = ["degC", "degF"]
WEIGHT_UNITS = ["kg", "lb"]
_TEMP_UNIT_ALIASES = {"c": "degC", "degc": "degC", "°c": "degC", "celsius": "degC",
                      "f": "degF", "degf": "degF", "°f": "degF", "fahrenheit": "degF"}
_WEIGHT_UNIT_ALIASES = {"kg": "kg", "kgs": "kg", "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb"}
_API_UNIT = {"degC": "C", "degF": "F", "kg": "kg", "lb": "lb"}


def canonical_measure(measure: Optional[str]) -> Optional[str]:
    m = (measure or "").strip().lower()
    for key, (_, aliases) in FORM_VITALS.items():
        if m in aliases:
            return key
    if m in ("sbp", "systolic", "dbp", "diastolic"):
        return m[:3] if m in ("sbp", "dbp") else ("sbp" if m == "systolic" else "dbp")
    return None


# ------------------------------------------------------------------ value cleaning
def clean(v: Any) -> Optional[str]:
    """Cell/widget value -> stripped text or None (NaN, None and blanks become None)."""
    if v is None:
        return None
    if isinstance(v, float):
        if math.isnan(v):
            return None
        return fmt_num(v)
    s = str(v).strip()
    return s or None


def _isnan(v: Any) -> bool:
    return isinstance(v, float) and math.isnan(v)


def fmt_num(x: float) -> str:
    return f"{x:g}" if abs(x) < 1e7 else str(x)


def to_float(s: Any) -> Optional[float]:
    try:
        f = float(str(s).strip())
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


# ------------------------------------------------------------------ plausibility (local, unit-aware)
# Physiologically implausible (not merely abnormal) adult ranges. These are warnings only; the server's
# /normalize/preview may add more. Nothing here blocks submitting.
PLAUSIBLE = {
    "hr": (20, 250, "beats/min"),
    "sbp": (50, 260, "mmHg"),
    "dbp": (20, 160, "mmHg"),
    "rr": (4, 60, "breaths/min"),
    "spo2": (50, 100, "%"),
    "temp_degC": (30, 43, "degC"),
    "temp_degF": (86, 109.4, "degF"),
    "weight_kg": (1, 350, "kg"),
    "weight_lb": (2, 770, "lb"),
    "pain": (0, 10, "/10"),
    "age": (0, 120, "years"),
}


def _range_msg(label: str, x: float, key: str) -> Optional[str]:
    lo, hi, unit = PLAUSIBLE[key]
    if x < lo or x > hi:
        return f"Implausible {label} {fmt_num(x)} {unit} (expected {fmt_num(lo)}-{fmt_num(hi)}). Please check."
    return None


def check_vital(measure_key: str, value: Any, unit: Optional[str] = None) -> list[str]:
    """Warnings for one vital. measure_key: hr|bp|rr|spo2|temp|weight|pain|sbp|dbp."""
    out: list[str] = []
    if value is None or (isinstance(value, str) and not value.strip()):
        return out
    if measure_key == "bp":
        parts = str(value).replace(" ", "").split("/")
        if len(parts) != 2 or to_float(parts[0]) is None or to_float(parts[1]) is None:
            return [f"Blood pressure '{value}' should look like 120/80 (systolic/diastolic, mmHg)."]
        sbp, dbp = to_float(parts[0]), to_float(parts[1])
        for lbl, x, k in (("systolic BP", sbp, "sbp"), ("diastolic BP", dbp, "dbp")):
            msg = _range_msg(lbl, x, k)
            if msg:
                out.append(msg)
        if sbp <= dbp:
            out.append("Systolic is not higher than diastolic: were the numbers swapped?")
        return out
    x = to_float(value)
    if x is None:
        return out  # free text such as '101.2 F' is checked by the server preview
    if measure_key == "temp":
        u = _TEMP_UNIT_ALIASES.get((unit or "").strip().lower(), unit)
        if u == "degC" and 86 <= x <= 109.4:
            return [f"Temp {fmt_num(x)} looks like degF but degC is selected. Please check the unit."]
        if u == "degF" and 30 <= x <= 43:
            return [f"Temp {fmt_num(x)} looks like degC but degF is selected. Please check the unit."]
        if u in ("degC", "degF"):
            msg = _range_msg("temperature", x, f"temp_{u}")
            return [msg] if msg else []
        if not (30 <= x <= 43 or 86 <= x <= 109.4):
            return [f"Implausible temperature {fmt_num(x)} (expected 30-43 degC or 86-109 degF)."]
        return []
    if measure_key == "weight":
        u = _WEIGHT_UNIT_ALIASES.get((unit or "").strip().lower(), unit)
        key = f"weight_{u}" if u in ("kg", "lb") else "weight_kg"
        msg = _range_msg("weight", x, key)
        return [msg] if msg else []
    if measure_key in ("hr", "rr", "spo2", "pain", "sbp", "dbp", "age"):
        label = {"hr": "heart rate", "rr": "respiratory rate", "spo2": "SpO2", "pain": "pain score",
                 "sbp": "systolic BP", "dbp": "diastolic BP", "age": "age"}[measure_key]
        if measure_key == "spo2" and x > 100:
            return [f"SpO2 {fmt_num(x)}% is above 100%: not possible. Please check."]
        if measure_key == "spo2" and 0 < x <= 1:
            return [f"SpO2 {fmt_num(x)} looks like a fraction; enter percent (e.g. 94)."]
        msg = _range_msg(label, x, measure_key)
        if msg:
            out.append(msg)
    return out


# ------------------------------------------------------------------ example files
def list_examples() -> list[dict]:
    return json.loads((EXAMPLES_DIR / "index.json").read_text(encoding="utf-8"))


def load_example(example_id: str) -> tuple[dict, dict]:
    """(RNEntry dict, settings dict with check_time and date_format_hint)."""
    for ex in list_examples():
        if ex["id"] == example_id:
            entry = json.loads((EXAMPLES_DIR / ex["file"]).read_text(encoding="utf-8"))
            return entry, {"check_time": ex.get("check_time"), "date_format_hint": ex.get("date_format_hint")}
    raise KeyError(example_id)


# ------------------------------------------------------------------ RNEntry -> form state
def entry_to_form(entry: dict) -> dict:
    """Split an RNEntry dict into form values (flat dict) and table rows (lists of dicts).

    Vitals: the first row of each recognised measure taken at the earliest vitals time goes into the
    triage-vitals form if its value fits the field; all others go to the repeat-vitals table.
    """
    out: dict[str, Any] = {}
    demo = entry.get("demographics") or {}
    for f in DEMOGRAPHIC_FIELDS:
        out[f"demo_{f}"] = demo.get(f)
    if out["demo_age_years"] is not None:
        out["demo_age_years"] = float(out["demo_age_years"])
    cv = entry.get("current_visit") or {}
    for f in VISIT_FIELDS:
        v = cv.get(f)
        out[f"cv_{f}"] = None if v is None else str(v)
    out["proposed_diagnosis"] = entry.get("proposed_diagnosis") or ""

    # vitals
    form = {k: None for k in FORM_VITALS}
    form.update(temp_unit="degC", weight_unit="kg", time=None)
    extra: list[dict] = []
    vitals = entry.get("vitals") or []
    form_time = vitals[0].get("time") if vitals else None
    for row in vitals:
        key = canonical_measure(row.get("measure"))
        placed = False
        if key in FORM_VITALS and form[key] is None and row.get("time") == form_time:
            val = row.get("value")
            if key == "bp":
                form["bp"], placed = val, True
            else:
                x = to_float(val)
                unit = (row.get("unit") or "").strip().lower()
                if x is not None:
                    if key == "temp":
                        u = _TEMP_UNIT_ALIASES.get(unit, "degF" if x > 50 else "degC") if unit else (
                            "degF" if x > 50 else "degC")
                        if u in TEMP_UNITS:
                            form["temp"], form["temp_unit"], placed = x, u, True
                    elif key == "weight":
                        u = _WEIGHT_UNIT_ALIASES.get(unit, "kg") if unit else "kg"
                        if u in WEIGHT_UNITS:
                            form["weight"], form["weight_unit"], placed = x, u, True
                    else:
                        form[key], placed = x, True
        if not placed:
            extra.append({c: row.get(c) for c in TABLES["vitals_extra"]})
    if any(form[k] is not None for k in FORM_VITALS):
        form["time"] = form_time
    for k, v in form.items():
        out[f"vit_{k}"] = v

    # allergies: names to the multiselect, details (if any) to the details table
    allergies = entry.get("allergies") or []
    out["allergies_selected"] = [a["allergen"] for a in allergies if a.get("allergen")]
    details = [{c: a.get(c) for c in TABLES["allergy_details"]} for a in allergies
               if any(a.get(c) for c in ("reaction", "severity", "recorded_time"))]

    tables = {
        "labs": [{c: r.get(c) for c in TABLES["labs"]} for r in entry.get("labs") or []],
        "vitals_extra": extra,
        "medications": [{c: r.get(c) for c in TABLES["medications"]} for r in entry.get("medications") or []],
        "allergy_details": details,
        "complications": [{**{c: r.get(c) for c in TABLES["complications"]},
                           "current_visit": bool(r.get("current_visit", False))}
                          for r in entry.get("complications") or []],
        "history": [{c: r.get(c) for c in TABLES["history"]} for r in entry.get("history") or []],
        "prior_visits": [{c: r.get(c) for c in TABLES["prior_visits"]} for r in entry.get("prior_visits") or []],
    }
    out["tables"] = tables
    return out


# ------------------------------------------------------------------ form state -> RNEntry
def rows_from_table(name: str, rows: list[dict]) -> tuple[list[dict], list[str]]:
    """Clean table rows; return (kept rows, notes about skipped rows). Fully blank rows are dropped quietly."""
    kept, notes = [], []
    for i, r in enumerate(rows):
        row = {c: (bool(r.get(c)) if r.get(c) is not None and not _isnan(r.get(c)) else False)
               if c in BOOL_COLUMNS else clean(r.get(c)) for c in TABLES[name]}
        if not any(v for c, v in row.items() if c not in BOOL_COLUMNS):
            continue
        missing = [c for c in REQUIRED[name] if not row.get(c)]
        if missing:
            notes.append(f"Row {i + 1}: not sent because {', '.join(missing)} is empty.")
            continue
        kept.append(row)
    return kept, notes


def build_entry(form: dict, tables: dict[str, list[dict]]) -> tuple[dict, dict[str, list[str]]]:
    """Form values + table rows -> (RNEntry dict, {group: [notes about skipped rows]})."""
    notes: dict[str, list[str]] = {}
    demo = {}
    for f in DEMOGRAPHIC_FIELDS:
        v = form.get(f"demo_{f}")
        if f == "age_years":
            x = to_float(v)
            if x is not None and 0 <= x <= 120:
                demo[f] = x
            elif x is not None:
                notes.setdefault("demographics", []).append(
                    f"Age {fmt_num(x)} is outside 0-120 years and was not sent.")
        else:
            c = clean(v)
            if c:
                demo[f] = c
    visit = {f: clean(form.get(f"cv_{f}")) for f in VISIT_FIELDS}
    visit = {k: v for k, v in visit.items() if v}

    vitals: list[dict] = []
    vt = clean(form.get("vit_time"))
    for key, (label, _) in FORM_VITALS.items():
        v = form.get(f"vit_{key}")
        if key == "bp":
            c = clean(v)
            if c:
                vitals.append({"measure": label, "value": c, "unit": "mmHg", "time": vt})
            continue
        x = to_float(v)
        if x is None:
            continue
        unit = {"hr": "/min", "rr": "/min", "spo2": "%", "pain": None,
                "temp": _API_UNIT.get(form.get("vit_temp_unit") or "degC"),
                "weight": _API_UNIT.get(form.get("vit_weight_unit") or "kg")}[key]
        vitals.append({"measure": label, "value": fmt_num(x), "unit": unit, "time": vt})

    def _rows(name):
        kept, n = rows_from_table(name, tables.get(name) or [])
        if n:
            notes[name] = n
        return kept

    vitals += _rows("vitals_extra")
    meds = _rows("medications")
    for m in meds:
        m["source"] = m.get("source") or "home"

    details = {(d["allergen"] or "").strip().lower(): d for d in _rows("allergy_details")}
    allergies = []
    seen = set()
    for a in form.get("allergies_selected") or []:
        name = clean(a)
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        d = details.get(name.lower(), {})
        allergies.append({"allergen": name, "reaction": d.get("reaction"), "severity": d.get("severity"),
                          "recorded_time": d.get("recorded_time")})
    for key, d in details.items():  # details for an allergen not in the multiselect are still sent
        if key not in seen:
            allergies.append(d)

    entry = {
        "demographics": demo,
        "current_visit": visit,
        "proposed_diagnosis": clean(form.get("proposed_diagnosis")) or "",
        "labs": _rows("labs"),
        "vitals": vitals,
        "medications": meds,
        "allergies": allergies,
        "history": _rows("history"),
        "complications": [{k: v for k, v in r.items() if not (k == "current_visit" and not v)}
                          for r in _rows("complications")],  # send current_visit only when ticked
        "prior_visits": _rows("prior_visits"),
    }
    return entry, notes


def build_request(entry: dict, check_time: Optional[str], date_format_hint: Optional[str],
                  model: Optional[str], request_id: str) -> dict:
    req = {"entry": entry, "top_k_alternatives": 3, "top_k_evidence": 6, "request_id": request_id}
    if clean(check_time):
        req["check_time"] = clean(check_time)
    if date_format_hint in ("MDY", "DMY"):
        req["date_format_hint"] = date_format_hint
    if model:
        req["model"] = model
    return req


# ------------------------------------------------------------------ dates
def parse_iso(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.replace(tzinfo=None)


def pretty_dt(dt: datetime) -> str:
    """'4 Mar 2025 14:05' (time omitted at midnight)."""
    base = f"{dt.day} {dt.strftime('%b %Y')}"
    return base if (dt.hour, dt.minute, dt.second) == (0, 0, 0) else f"{base} {dt.strftime('%H:%M')}"
