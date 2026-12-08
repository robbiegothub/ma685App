"""Patient-file upload for the RN app: a CSV (one row per item) or a JSON entry -> an RNEntry dict that fills
the form. It never submits: the RN reviews every tab and presses "Check diagnosis". Files are read in memory
only (never written to disk). Synthetic data only.

CSV format (header row required; column names are case-insensitive; extra columns are ignored):

    section,name,value,unit,time,detail

    section             name               value             unit    time              detail
    settings            check_time         2025-03-04 16:00
    settings            date_format        MDY | DMY
    demographics        birth_date|age_years|sex|race|ethnicity|language|insurance   (value)
    current_visit       arrival_time|triage_time|chief_complaint|acuity               (value)
    proposed_diagnosis                     the diagnosis
    labs                lab name           result            unit    result time       order time
    vitals              measure            value (BP 150/95) unit    time
    medications         drug name                                    recorded time     source (home/ordered/...)
    allergies           allergen           reaction                  recorded time     severity
    history             diagnosis                                    recorded time
    complications       description                                  time              'current' if this visit
    prior_visits        visit type         diagnosis                 start             end

Messy values are fine ("cirhosis", "101.8 F", "03/04/2025"): they go through the same normalization as typed
input and come back as "Read as ... please confirm" notes.
"""
from __future__ import annotations

import csv
import io
import json
from typing import Any

from pydantic import ValidationError

MAX_ROWS = 2000
COLUMNS = ["section", "name", "value", "unit", "time", "detail"]

DEMOGRAPHIC_FIELDS = ("birth_date", "age_years", "sex", "race", "ethnicity", "language", "insurance")
VISIT_FIELDS = ("arrival_time", "triage_time", "chief_complaint", "acuity")
SECTION_ALIASES = {
    "settings": "settings", "setting": "settings",
    "demographics": "demographics", "demographic": "demographics", "patient": "demographics",
    "current_visit": "current_visit", "visit": "current_visit", "current visit": "current_visit",
    "proposed_diagnosis": "proposed_diagnosis", "proposed": "proposed_diagnosis", "diagnosis": "proposed_diagnosis",
    "proposed diagnosis": "proposed_diagnosis",
    "labs": "labs", "lab": "labs",
    "vitals": "vitals", "vital": "vitals", "vital signs": "vitals",
    "medications": "medications", "medication": "medications", "meds": "medications", "med": "medications",
    "allergies": "allergies", "allergy": "allergies",
    "history": "history", "problem_list": "history", "problem list": "history",
    "complications": "complications", "complication": "complications",
    "prior_visits": "prior_visits", "prior_visit": "prior_visits", "prior visits": "prior_visits",
    "prior visit": "prior_visits", "visits": "prior_visits",
}
_SECTIONS = {k.replace(" ", "_"): v for k, v in SECTION_ALIASES.items()}   # lookup: lower case, spaces -> _
_YES = {"current", "current_visit", "this visit", "yes", "y", "true", "1"}


class UploadError(ValueError):
    """The file cannot be used at all (wrong type, unreadable, no usable rows). Message is shown to the RN."""


def _s(v: Any) -> str | None:
    if v is None:
        return None
    t = str(v).strip()
    return t or None


def _key(v: Any) -> str:
    return (_s(v) or "").lower().replace("-", "_")


# ------------------------------------------------------------------------------------------------ CSV -> entry
def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise UploadError("The file is not readable text.")


def _reader(text: str) -> csv.DictReader:
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    r = csv.DictReader(io.StringIO(text), dialect=dialect)
    if not r.fieldnames:
        raise UploadError("The CSV has no header row. Download the template to see the format.")
    r.fieldnames = [_key(f).replace(" ", "_") for f in r.fieldnames]
    if "section" not in r.fieldnames:
        raise UploadError("The CSV needs a 'section' column (header: section,name,value,unit,time,detail). "
                          "Download the template to see the format.")
    return r


def csv_to_entry(data: bytes) -> tuple[dict, dict, list[str]]:
    """(RNEntry-shaped dict, settings {check_time, date_format_hint}, messages). Bad rows are skipped and
    listed; only an unusable file raises UploadError."""
    rows = list(_reader(_decode(data)))
    if len(rows) > MAX_ROWS:
        raise UploadError(f"The file has {len(rows)} rows; the limit is {MAX_ROWS}.")
    entry: dict = {"demographics": {}, "current_visit": {}, "proposed_diagnosis": None, "labs": [], "vitals": [],
                   "medications": [], "allergies": [], "history": [], "complications": [], "prior_visits": []}
    settings: dict = {}
    msgs: list[str] = []
    used = 0
    for i, row in enumerate(rows, start=2):           # row 1 is the header
        sec = _SECTIONS.get(_key(row.get("section")).replace(" ", "_"))
        name, value, unit = _s(row.get("name")), _s(row.get("value")), _s(row.get("unit"))
        time, detail = _s(row.get("time")), _s(row.get("detail"))
        if not any((_s(row.get("section")), name, value, unit, time, detail)):
            continue                                   # blank line
        why = None
        if sec is None:
            why = f"unknown section '{_s(row.get('section'))}'"
        elif sec == "settings":
            k = _key(name)
            if k == "check_time" and value:
                settings["check_time"] = value
            elif k in ("date_format", "date_format_hint") and value and value.upper() in ("MDY", "DMY"):
                settings["date_format_hint"] = value.upper()
            else:
                why = f"unknown or empty setting '{name}'"
        elif sec in ("demographics", "current_visit"):
            fields = DEMOGRAPHIC_FIELDS if sec == "demographics" else VISIT_FIELDS
            k = _key(name).replace(" ", "_")
            if k not in fields:
                why = f"unknown {sec.replace('_', ' ')} field '{name}' (use one of: {', '.join(fields)})"
            elif value is None:
                why = f"no value for {k}"
            elif k == "age_years":
                try:
                    entry[sec][k] = float(value)
                except ValueError:
                    why = f"age '{value}' is not a number"
            else:
                entry[sec][k] = value
        elif sec == "proposed_diagnosis":
            dx = value or name
            if dx is None:
                why = "no diagnosis given"
            else:
                if entry["proposed_diagnosis"]:
                    msgs.append(f"Row {i}: a second proposed diagnosis replaced '{entry['proposed_diagnosis']}'.")
                entry["proposed_diagnosis"] = dx
        elif sec == "labs":
            if not name or value is None:
                why = "a lab needs a name and a value"
            else:
                entry["labs"].append({"name": name, "value": value, "unit": unit, "result_time": time,
                                      "order_time": detail})
        elif sec == "vitals":
            if not name or value is None:
                why = "a vital sign needs a measure (name) and a value"
            else:
                entry["vitals"].append({"measure": name, "value": value, "unit": unit, "time": time})
        elif sec == "medications":
            if not name:
                why = "a medication needs a name"
            else:
                entry["medications"].append({"name": name, "source": detail or "home", "recorded_time": time})
        elif sec == "allergies":
            if not name:
                why = "an allergy needs an allergen (name)"
            else:
                entry["allergies"].append({"allergen": name, "reaction": value, "severity": detail,
                                           "recorded_time": time})
        elif sec == "history":
            dx = name or value
            if not dx:
                why = "a history item needs a diagnosis (name)"
            else:
                entry["history"].append({"diagnosis": dx, "recorded_time": time})
        elif sec == "complications":
            desc = name or value
            if not desc:
                why = "a complication needs a description (name)"
            else:
                entry["complications"].append({"description": desc, "time": time,
                                               "current_visit": _key(detail).replace("_", " ") in _YES
                                               or _key(detail) in _YES})
        elif sec == "prior_visits":
            if not name or not time:
                why = "a prior visit needs a visit type (name) and a start (time)"
            else:
                entry["prior_visits"].append({"visit_type": name, "start": time, "end": detail, "diagnosis": value})
        if why:
            msgs.append(f"Row {i} skipped: {why}.")
        else:
            used += 1
    if used == 0:
        raise UploadError("No usable rows were found. Download the template to see the format.")
    return entry, settings, msgs


# ------------------------------------------------------------------------------------------------ JSON -> entry
def json_to_entry(data: bytes) -> tuple[dict, dict, list[str]]:
    """Accepts an entry saved from the app ("Save entry (JSON)") or a full /check-diagnosis request
    ({"entry": ..., "check_time": ..., "date_format_hint": ...})."""
    try:
        obj = json.loads(_decode(data))
    except json.JSONDecodeError as exc:
        raise UploadError(f"The JSON could not be read (line {exc.lineno}): {exc.msg}.") from exc
    if not isinstance(obj, dict):
        raise UploadError("The JSON must be one patient entry (an object), not a list.")
    settings = {}
    if isinstance(obj.get("entry"), dict):
        settings = {k: obj[k] for k in ("check_time",) if _s(obj.get(k))}
        if str(obj.get("date_format_hint") or "").upper() in ("MDY", "DMY"):
            settings["date_format_hint"] = obj["date_format_hint"].upper()
        obj = obj["entry"]
    return obj, settings, []


# ------------------------------------------------------------------------------------------------ validate
def _clean(entry: dict) -> dict:
    """Drop empty optional values so validation messages are about real problems."""
    out = dict(entry)
    for sec in ("demographics", "current_visit"):
        out[sec] = {k: v for k, v in (entry.get(sec) or {}).items() if v is not None and v != ""}
    for sec in ("labs", "vitals", "medications", "allergies", "history", "complications", "prior_visits"):
        out[sec] = [{k: v for k, v in r.items() if v is not None and v != ""} for r in (entry.get(sec) or [])]
    return out


def validate(entry: dict, msgs: list[str]) -> dict:
    """RNEntry-validated dict. A missing proposed diagnosis is allowed (the RN types it in the form); other
    schema problems raise UploadError with the field paths."""
    from ma685.api.dx_schemas import RNEntry

    entry = _clean(entry)
    proposed = _s(entry.get("proposed_diagnosis"))
    if not proposed:
        msgs.append("The file has no proposed diagnosis: enter it on the 'Current visit + Proposed diagnosis' tab.")
    try:
        model = RNEntry.model_validate({**entry, "proposed_diagnosis": proposed or "-"})
    except ValidationError as exc:
        where = "; ".join(f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors()[:6])
        raise UploadError(f"The file does not match the patient-entry format ({where}).") from exc
    out = model.model_dump()
    if not proposed:
        out["proposed_diagnosis"] = ""
    return out


def parse_upload(filename: str, data: bytes) -> tuple[dict, dict, list[str]]:
    """Entry point used by the app: (validated entry dict, settings, messages)."""
    if not data:
        raise UploadError("The file is empty.")
    low = (filename or "").lower()
    if low.endswith(".json"):
        entry, settings, msgs = json_to_entry(data)
    elif low.endswith((".csv", ".txt", ".tsv")):
        entry, settings, msgs = csv_to_entry(data)
    else:
        raise UploadError("Upload a .csv or .json file.")
    return validate(entry, msgs), settings, msgs


# ------------------------------------------------------------------------------------------------ entry -> CSV
def entry_to_csv(entry: dict, settings: dict | None = None) -> str:
    """The CSV form of an entry (used for the downloadable template). csv_to_entry(entry_to_csv(e)) == e."""
    rows: list[list] = []
    st = settings or {}
    if st.get("check_time"):
        rows.append(["settings", "check_time", st["check_time"], "", "", ""])
    if st.get("date_format_hint"):
        rows.append(["settings", "date_format", st["date_format_hint"], "", "", ""])
    for sec, fields in (("demographics", DEMOGRAPHIC_FIELDS), ("current_visit", VISIT_FIELDS)):
        for f in fields:
            v = (entry.get(sec) or {}).get(f)
            if v is not None and v != "":
                rows.append([sec, f, f"{v:g}" if isinstance(v, float) else v, "", "", ""])
    if entry.get("proposed_diagnosis"):
        rows.append(["proposed_diagnosis", "", entry["proposed_diagnosis"], "", "", ""])
    for r in entry.get("labs") or []:
        rows.append(["labs", r["name"], r["value"], r.get("unit"), r.get("result_time"), r.get("order_time")])
    for r in entry.get("vitals") or []:
        rows.append(["vitals", r["measure"], r["value"], r.get("unit"), r.get("time"), ""])
    for r in entry.get("medications") or []:
        rows.append(["medications", r["name"], "", "", r.get("recorded_time"), r.get("source")])
    for r in entry.get("allergies") or []:
        rows.append(["allergies", r["allergen"], r.get("reaction"), "", r.get("recorded_time"), r.get("severity")])
    for r in entry.get("history") or []:
        rows.append(["history", r["diagnosis"], "", "", r.get("recorded_time"), ""])
    for r in entry.get("complications") or []:
        rows.append(["complications", r["description"], "", "", r.get("time"),
                     "current" if r.get("current_visit") else ""])
    for r in entry.get("prior_visits") or []:
        rows.append(["prior_visits", r["visit_type"], r.get("diagnosis"), "", r["start"], r.get("end")])
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLUMNS)
    w.writerows([["" if v is None else v for v in row] for row in rows])
    return buf.getvalue()
