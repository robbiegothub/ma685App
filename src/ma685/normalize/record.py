"""RN entry (api.dx_schemas.RNEntry.model_dump()) -> contract tables, using the SAME value functions as the
extract path (match_term, match_category, parse_date, parse_value, convert, split_bp), so training and serving
clean identically.

Times: rows the RN entered without a time (lab with a value, vital, med, allergy, history item, complication)
are treated as known at check_time minus 1 second (provenance method ``assumed_time:check_time``, status auto,
plus a note). A lab whose value is pending still has no result (no value, no result_time).

Same timing rules as training (quality/clean.py):
- a known-time value given as a date only (midnight) means the END of that day (23:59:59), so a same-day
  date-only row counts only if the check is later than that.
- rows dated before this visit's arrival are previous data: labs and non-home medications go on the prior
  visit that contains them (or on no encounter), not on the current visit.
- medications ordered or given during this visit are not used (treatment follows the working diagnosis).
- a history item in the proposed diagnosis group is used only if it is dated before this visit (else it would
  echo the proposal back); a prior visit on the same day as this visit is not used.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from ..contract.schemas import coerce, empty_table
from ..contract.spec import TABLES
from .categories import match_category, parse_acuity
from .config import heavy_normalization_fraction, load_config, status_for
from .dates import display_date, parse_date, to_iso
from .provenance import ProvLog
from .terms import Match, match_term, search_vocab
from .text import clean_str
from .values import convert, parse_value, split_bp
from .vocab import get_vocab, icd_key

PATIENT_ID = "__new_patient__"
CURRENT = "__current__"
EXACT_METHODS = {"exact", "synonym", "identity", "iso", "numeric", "timestamp", "unit_implicit", "unit_filled",
                 "missing", "date_format", "icd_code", "loinc_code", "rxnorm_code", "flag_stripped"}
MEASURE_LABEL = {"hr": "HR", "sbp": "SBP", "dbp": "DBP", "rr": "RR", "spo2": "SpO2", "temp": "Temp", "pain": "Pain",
                 "weight": "Weight", "bp": "BP"}
DOMAIN_WORD = {"dx": "diagnosis", "med": "medication", "lab": "lab test", "allergen": "allergen"}
KNOWN_TIME_FIELDS = {("labs", "result_time"), ("vitals", "charttime"), ("medications", "recorded_time"),
                     ("allergies", "recorded_time"), ("complications", "recorded_time"),
                     ("diagnoses", "recorded_time")}
END_OF_DAY = pd.Timedelta(hours=23, minutes=59, seconds=59)
IN_VISIT_SOURCES = {"ordered", "administered", "discharge"}
# the proposal names more than one diagnosis ("pneumonia vs PE", "CHF or COPD", "sepsis / UTI")
_MULTI_DX = re.compile(r"\b(vs\.?|versus|or)\b|\s/\s|\bdd[x]?\b|\bddx\b", re.I)
WITHHOLD_METHODS = ("negation_or_uncertainty", "history_cue", "code_text_conflict")


@dataclass
class NormalizedRecord:
    tables: dict
    check_time: pd.Timestamp
    proposed: Match
    notes: list
    heavy_normalization: bool
    provenance: pd.DataFrame
    n_values: int = 0
    n_non_exact: int = 0
    warnings: list = field(default_factory=list)
    proposed_withheld: str | None = None    # why no agreement level should be given (wording needs confirming)

    @property
    def needs_confirmation(self) -> bool:
        return any(n["status"] in ("review", "unmapped") for n in self.notes)


def _exactish(method: str | None) -> bool:
    m = (method or "").split("+")[0].split(":")[0]
    return m in EXACT_METHODS


class _Rec:
    def __init__(self, hint):
        self.hint = hint
        self.prov = ProvLog()
        self.notes: list[dict] = []
        self.n = 0
        self.non_exact = 0

    def track(self, path, table, row_id, fld, raw, normalized, display, method, confidence, status, message=None):
        """Count the value, write provenance, and add an RN note when it was not an exact match."""
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            return
        self.n += 1
        exact = _exactish(method) and status == "auto"
        if not exact:
            self.non_exact += 1
        self.prov.add(table, row_id, fld, raw, normalized, method or "unknown", confidence, status, f"rn:{path}")
        if exact and message is None:
            return
        if message is None:
            message = _message(raw, display, status)
        self.notes.append({"field": path, "raw_value": str(raw), "normalized_value": None if normalized is None
                           else str(normalized), "display": display, "method": method or "unknown",
                           "confidence": round(float(max(0.0, min(1.0, confidence))), 3), "status": status,
                           "message": message})

    def date(self, path, table, row_id, fld, raw):
        if clean_str(raw) is None:
            return None
        ts, method, c, w = parse_date(raw, hint=self.hint)
        if not pd.isna(ts) and (table, fld) in KNOWN_TIME_FIELDS and ts == ts.normalize():
            # training rule (quality/clean.py): a date without a clock time is known at the end of that day
            ts = ts + END_OF_DAY
            if any("partial date" in x for x in w):
                msg = f"'{raw}' is a partial date; we read it as {display_date(ts)}. Please confirm."
            else:
                msg = (f"'{raw}' has a date but no time; it counts as the end of that day, so it is used only if "
                       "the check is later. Add the time to use it earlier.")
            self.track(path, table, row_id, fld, raw, to_iso(ts), display_date(ts), "date_only:end_of_day", c,
                       status_for(c), msg)
            return ts
        st = status_for(c)
        if pd.isna(ts):
            msg = f"We could not read '{raw}' as a date. It was not used."
        elif "ambiguous" in method:
            msg = (f"'{raw}' could be day/month or month/day; we read it as {display_date(ts)}. "
                   "Please confirm or set the date format.")
        else:
            msg = None
        self.track(path, table, row_id, fld, raw, to_iso(ts), display_date(ts), method, c, st, msg)
        return None if pd.isna(ts) else ts

    def term(self, path, table, row_id, fld, raw, domain, role=None) -> Match | None:
        if clean_str(raw) is None:
            return None
        m = match_term(raw, domain, role=role)
        msg = None
        if m.method.startswith(("negation_or_uncertainty", "history_cue")) and m.concept_id:
            msg = (f"'{raw}' contains rule-out, negation or history wording; we read it as {m.display}. "
                   "Please confirm.")
        elif m.status == "unmapped":
            cands = [c for c in (m.candidates or search_vocab(raw, domain, 3)) if c.get("concept_id")][:3]
            hint = f" Did you mean {', '.join(repr(c['preferred_term']) for c in cands)}?" if cands else ""
            msg = (f"We could not match '{raw}' to a known {DOMAIN_WORD[domain]}. It is kept as typed but not "
                   f"used as a coded value.{hint}")
        elif m.method == "code_text_conflict":
            msg = f"The code and the text in '{raw}' disagree; we used {m.display}. Please confirm."
        self.track(path, table, row_id, fld, raw, m.concept_id or m.code, m.display, m.method, m.confidence,
                   m.status, msg)
        return m

    def category(self, path, table, row_id, fld, raw, key):
        if clean_str(raw) is None:
            return None
        m = match_category(key, raw)
        val = m.concept_id
        msg = None
        if m.method == "fallback":
            msg = f"We did not recognise '{raw}' for {fld.replace('_', ' ')}" + (f"; it is recorded as '{val}'."
                                                                                 if val else "; it was not used.")
        self.track(path, table, row_id, fld, raw, val, val, m.method, m.confidence, m.status, msg)
        return val

    def assumed(self, path, table, row_id, fld, what, ts, method="assumed_time:check_time", status="auto",
                message=None):
        c = 1.0 if status == "auto" else 0.80
        self.prov.add(table, row_id, fld, None, to_iso(ts), method, c, status, f"rn:{path}")
        self.notes.append({"field": path, "raw_value": "", "normalized_value": to_iso(ts), "display": display_date(ts),
                           "method": method, "confidence": c, "status": status,
                           "message": message or f"No time given for '{what}'; treated as current."})

    def note(self, path, message, status="auto", method="info"):
        self.notes.append({"field": path, "raw_value": "", "normalized_value": None, "display": None,
                           "method": method, "confidence": 1.0, "status": status, "message": message})


def _message(raw, display, status) -> str:
    if status == "review":
        return f"We read '{raw}' as {display}. Please confirm."
    if status == "unmapped":
        return f"We could not interpret '{raw}'. It is kept as typed but not used."
    return f"We read '{raw}' as {display}."


def _value_note(raw, unit, code, kind, cv, pv) -> tuple[str | None, str]:
    label = MEASURE_LABEL.get(code, code)
    if pv.get("not_result"):
        return f"'{raw}' is not a result yet; the test is treated as not resulted.", "auto"
    if cv is None:
        return f"We could not read '{raw}' as a number. It was not used.", "unmapped"
    if cv["implausible"]:
        return f"implausible: {label} {_fmt(pv['value'])}{(' ' + unit) if unit else ''} is outside the possible range " \
               "and was not used.", "unmapped"
    if cv["unit_status"] == "missing":
        return (f"No unit given for {label} {_fmt(pv['value'])}. Its meaning depends on the unit (e.g. ng/mL vs "
                "ng/L), so it was not used. Please add the unit."), "review"
    if cv["unit_status"] == "unknown":
        return f"Unknown unit '{unit}' for {label}; the value was not used.", "unmapped"
    if cv["converted_from"]:
        return f"We converted {_fmt(pv['value'])} {cv['converted_from']} to {_fmt(cv['value'])} {cv['unit']}" + \
               (". Please confirm." if status_for(cv["confidence"]) != "auto" else "."), status_for(cv["confidence"])
    if cv["method"] == "unit_assumed":
        return f"No unit given for {label} {_fmt(pv['value'])}; we assumed {cv['unit']}. Please confirm.", "review"
    if pv["method"] == "censored":
        return f"'{raw}' is a censored result; we used the limit {_fmt(pv['value'])}.", "auto"
    return None, status_for(cv["confidence"])


def _fmt(v) -> str:
    """Readable number: 38.44, 100.9, 1450, 0.04."""
    v = float(v)
    return f"{v:.0f}" if abs(v) >= 1000 else f"{v:.4g}"


def _now() -> pd.Timestamp:
    tz = load_config()["dates"]["local_timezone"]
    return pd.Timestamp.now(tz=tz).tz_localize(None).floor("s")


def normalize_record(entry: dict, check_time: str | None = None, date_format_hint: str | None = None
                     ) -> NormalizedRecord:
    """Normalize one RN entry (RNEntry.model_dump()) into the 8 contract tables.

    Patient "__new_patient__"; current ED encounter "__current__"; the proposed diagnosis is a diagnoses row
    (dx_role initial, seq_num 1, recorded_time = check_time); history -> problem_list rows (encounter null);
    prior visits -> encounters with their diagnosis as final_principal.
    """
    entry = dict(entry or {})
    R = _Rec(date_format_hint)
    warnings: list[str] = []
    if check_time:
        ct, method, c, w = parse_date(check_time, hint=date_format_hint)
        if pd.isna(ct):
            warnings.append(f"check_time {check_time!r} could not be read; using now")
            ct = _now()
            R.note("check_time", f"We could not read the check time '{check_time}'; the current time "
                                 f"({display_date(ct)}) was used instead. Please enter it again.",
                   status="review", method="check_time_unreadable")
        else:
            R.track("check_time", "encounters", "rn:encounters:current", "check_time", check_time, to_iso(ct),
                    display_date(ct), method, c, status_for(c))
    else:
        ct = _now()
    ct = pd.Timestamp(ct)
    assumed_t = ct - pd.Timedelta(seconds=1)

    # ---- patient
    demo = entry.get("demographics") or {}
    prow = {"row_id": "rn:patients:0", "patient_id": PATIENT_ID}
    bd = R.date("demographics.birth_date", "patients", "rn:patients:0", "birth_date", demo.get("birth_date"))
    if bd is None and demo.get("age_years") is not None:
        bd = (ct - pd.Timedelta(days=365.25 * float(demo["age_years"]))).normalize()
        R.track("demographics.age_years", "patients", "rn:patients:0", "birth_date", str(demo["age_years"]),
                to_iso(bd), display_date(bd), "derived_from_age", 0.95, "auto",
                f"Birth date estimated from age {float(demo['age_years']):g}.")
    prow["birth_date"] = bd
    for f in ("sex", "race", "ethnicity", "language", "insurance"):
        v = R.category(f"demographics.{f}", "patients", "rn:patients:0", f, demo.get(f), f"patients.{f}")
        prow[f] = v or "unknown"
    prow["marital_status"] = "unknown"
    prow["death_time"] = None

    # ---- current encounter
    cv_ = entry.get("current_visit") or {}
    rid = "rn:encounters:current"
    arrival = R.date("current_visit.arrival_time", "encounters", rid, "start_time", cv_.get("arrival_time"))
    triage = R.date("current_visit.triage_time", "encounters", rid, "triage_time", cv_.get("triage_time"))
    start = arrival or triage
    if start is None:
        start = ct - pd.Timedelta(minutes=1)
        R.assumed("current_visit.arrival_time", "encounters", rid, "start_time", "arrival time", start)
    if start > ct:
        R.note("check_time", f"The check time ({display_date(ct)}) is before the arrival time ({display_date(start)}), "
                             "so nothing recorded during this visit can count. Please check both times.",
               status="review", method="check_before_arrival")
    enc = [{"row_id": rid, "encounter_id": CURRENT, "patient_id": PATIENT_ID, "encounter_type": "ed",
            "start_time": start, "end_time": None, "triage_time": triage,
            "acuity": None, "chief_complaint": None, "ed_disposition": None, "admission_type": None,
            "discharge_disposition": None, "linked_ed_encounter_id": None}]
    if clean_str(cv_.get("acuity")) is not None:
        a, m, c = parse_acuity(cv_.get("acuity"))
        R.track("current_visit.acuity", "encounters", rid, "acuity", str(cv_.get("acuity")), a, f"ESI {a}" if a else
                None, m, c, status_for(c), None if a else f"We could not read acuity '{cv_.get('acuity')}' as ESI 1-5.")
        enc[0]["acuity"] = a
    enc[0]["chief_complaint"] = R.category("current_visit.chief_complaint", "encounters", rid, "chief_complaint",
                                           cv_.get("chief_complaint"), "encounters.chief_complaint")

    # ---- diagnoses: proposed, history, prior visits
    dx_rows = []

    def dx_row(row_id, enc_id, role, raw, m: Match | None, recorded, seq=None):
        ok = m is not None and m.status not in ("unmapped", "rejected")
        code = icd_key(m.code) if (m is not None and m.code and m.status != "unmapped") else None
        dx_rows.append({"row_id": row_id, "patient_id": PATIENT_ID, "encounter_id": enc_id, "dx_role": role,
                        "dx_text": clean_str(raw), "concept_id": m.concept_id if ok else None,
                        "dx_group": m.group if ok else None, "icd_code": code,
                        "icd_version": (m.icd_version or 10) if code else None, "seq_num": seq,
                        "recorded_time": recorded})

    proposed = R.term("proposed_diagnosis", "diagnoses", "rn:diagnoses:proposed", "concept_id",
                      entry.get("proposed_diagnosis"), "dx")
    if proposed is None:
        proposed = match_term("", "dx")
    dx_row("rn:diagnoses:proposed", CURRENT, "initial", entry.get("proposed_diagnosis"), proposed, ct, 1)
    withheld = None
    raw_prop = clean_str(entry.get("proposed_diagnosis")) or ""
    if proposed.concept_id and proposed.method.startswith(WITHHOLD_METHODS):
        withheld = ("The proposed diagnosis contains rule-out, negation, history or conflicting wording. Please "
                    "confirm the diagnosis itself before an agreement level is shown.")
    elif raw_prop and _MULTI_DX.search(raw_prop):
        withheld = ("The proposed diagnosis names more than one condition. Enter the one diagnosis given for this "
                    "visit to get an agreement level.")
        R.note("proposed_diagnosis", f"'{raw_prop}' names more than one diagnosis; we read it as "
                                     f"{proposed.display or 'nothing'}. Please enter a single diagnosis.",
               status="review", method="multiple_diagnoses")

    for i, h in enumerate(entry.get("history") or []):
        h = h or {}
        rid_h = f"rn:diagnoses:history:{i}"
        m = R.term(f"history[{i}].diagnosis", "diagnoses", rid_h, "concept_id", h.get("diagnosis"), "dx",
                   role="problem_list")
        t = R.date(f"history[{i}].recorded_time", "diagnoses", rid_h, "recorded_time", h.get("recorded_time"))
        if t is None and m is not None:
            # history without a date predates the visit (contract): (arrival, else check_time) - 1 day, review
            t = (arrival if arrival is not None else ct) - pd.Timedelta(days=1)
            R.assumed(f"history[{i}].recorded_time", "diagnoses", rid_h, "recorded_time", h.get("diagnosis"), t,
                      method="assumed_time:before_visit", status="review",
                      message=f"No date for history item '{h.get('diagnosis')}'; assumed to be from before this "
                              "visit. Please confirm.")
        if m is not None:
            same = bool(m.group and proposed.group and m.group == proposed.group
                        and m.status not in ("unmapped", "rejected"))
            dated_before = h.get("recorded_time") is not None and t is not None and t < start
            if same and not dated_before:
                # not clearly from before this visit: it would echo the proposal back into the chart
                R.note(f"history[{i}].diagnosis", f"History item '{h.get('diagnosis')}' is the proposed diagnosis "
                       "but is not dated before this visit, so it was not used (it may describe this visit). Add the "
                       "date it was first diagnosed to use it.", status="review", method="history_echo_not_used")
                continue
            dx_row(rid_h, None, "problem_list", h.get("diagnosis"), m, t)
            if same:
                R.note(f"history[{i}].diagnosis", f"History includes the proposed diagnosis, dated "
                       f"{display_date(t)} (before this visit). It is used as prior history.", method="history_echo")

    for i, pv in enumerate(entry.get("prior_visits") or []):
        pv = pv or {}
        rid_v = f"rn:encounters:prior:{i}"
        eid = f"__prior_{i}__"
        et = R.category(f"prior_visits[{i}].visit_type", "encounters", rid_v, "encounter_type", pv.get("visit_type"),
                        "encounters.encounter_type")
        st = R.date(f"prior_visits[{i}].start", "encounters", rid_v, "start_time", pv.get("start"))
        en = R.date(f"prior_visits[{i}].end", "encounters", rid_v, "end_time", pv.get("end"))
        if et is None or st is None:
            warnings.append(f"prior_visits[{i}] skipped (visit type or start not readable)")
            continue
        if st.normalize() >= start.normalize():
            R.note(f"prior_visits[{i}].start", f"The prior visit on {display_date(st)} is on or after the day of this "
                   "visit, so it was not used (it may be this visit). Please check the date.", status="review",
                   method="prior_visit_not_before")
            continue
        if en is None:
            en = st
            R.assumed(f"prior_visits[{i}].end", "encounters", rid_v, "end_time", pv.get("visit_type"), en,
                      method="assumed_time:visit_end", status="review",
                      message=f"No end date for the prior {et} visit on {display_date(st)}; we assumed it ended the "
                              "same day. Please add the end date.")
        enc.append({"row_id": rid_v, "encounter_id": eid, "patient_id": PATIENT_ID, "encounter_type": et,
                    "start_time": st, "end_time": en, "triage_time": None, "acuity": None, "chief_complaint": None,
                    "ed_disposition": None, "admission_type": None, "discharge_disposition": None,
                    "linked_ed_encounter_id": None})
        if clean_str(pv.get("diagnosis")) is not None:
            rid_d = f"rn:diagnoses:prior:{i}"
            m = R.term(f"prior_visits[{i}].diagnosis", "diagnoses", rid_d, "concept_id", pv.get("diagnosis"), "dx")
            rec_t = en or st
            if rec_t == rec_t.normalize():      # training rule: date-only diagnosis time = end of that day
                rec_t = rec_t + END_OF_DAY
            dx_row(rid_d, eid, "final_principal", pv.get("diagnosis"), m, rec_t, 1)

    # ---- labs
    lab_rows = []
    for i, lab in enumerate(entry.get("labs") or []):
        lab = lab or {}
        rid_l = f"rn:labs:{i}"
        m = R.term(f"labs[{i}].name", "labs", rid_l, "lab_code", lab.get("name"), "lab")
        if m is None or m.status in ("unmapped", "rejected"):
            continue
        code = m.concept_id
        pv = parse_value(lab.get("value"))
        unit_in = lab.get("unit") if clean_str(lab.get("unit")) else pv["unit_text"]
        cv = None if pv["value"] is None else convert("labs", code, pv["value"], unit_in, require_unit=True)
        msg, st = _value_note(lab.get("value"), unit_in, code, "labs", cv, pv)
        val = None if cv is None else cv["value"]
        c = 1.0 if pv["not_result"] else (0.0 if cv is None or cv["value"] is None else cv["confidence"])
        meth = pv["method"] if cv is None else (cv["method"] if pv["method"] in ("numeric", "flag_stripped")
                                                else f"{pv['method']}+{cv['method']}")
        R.track(f"labs[{i}].value", "labs", rid_l, "value", lab.get("value"), val,
                None if val is None else f"{_fmt(val)} {cv['unit']}", meth, c, st if st else status_for(c), msg)
        rt = R.date(f"labs[{i}].result_time", "labs", rid_l, "result_time", lab.get("result_time"))
        ot = R.date(f"labs[{i}].order_time", "labs", rid_l, "order_time", lab.get("order_time"))
        if pv["not_result"]:
            rt = None   # pending: not a result, no known time
        elif rt is None and pv["value"] is not None:
            rt = assumed_t
            R.assumed(f"labs[{i}].result_time", "labs", rid_l, "result_time", lab.get("name"), rt)
        enc_l = CURRENT
        if rt is not None and rt < start:
            enc_l = _containing_visit(enc, rt)
            R.note(f"labs[{i}].result_time", f"{lab.get('name')} was resulted on {display_date(rt)}, before this "
                   "visit: it is used as a previous result, not as this visit's value.", method="previous_result")
        lab_rows.append({"row_id": rid_l, "patient_id": PATIENT_ID, "encounter_id": enc_l, "lab_code": code,
                         "loinc": m.code if m.method == "loinc_code" else None, "value": val,
                         "unit": (cv["unit"] if cv else None) or get_vocab().concept("lab", code).extra["contract_unit"],
                         "ref_low": None, "ref_high": None, "abnormal_flag": pv.get("flag"),
                         "lab_context": "ordered", "order_time": ot, "collect_time": None, "result_time": rt})

    # ---- vitals
    vit_rows = []
    for i, v in enumerate(entry.get("vitals") or []):
        v = v or {}
        rid_v = f"rn:vitals:{i}"
        meas = R.category(f"vitals[{i}].measure", "vitals", rid_v, "measure", v.get("measure"), "measure")
        if meas is None:
            continue
        t = R.date(f"vitals[{i}].time", "vitals", rid_v, "charttime", v.get("time"))
        if t is None:
            t = assumed_t
            R.assumed(f"vitals[{i}].time", "vitals", rid_v, "charttime", v.get("measure"), t)
        raw = v.get("value")
        if meas == "bp" or (meas in ("sbp", "dbp") and "/" in str(raw)):
            s_, d_, ut = split_bp(raw)
            if s_ is None and d_ is None:
                R.track(f"vitals[{i}].value", "vitals", rid_v, "value", raw, None, None, "unparseable_bp", 0.0,
                        "unmapped", f"We could not read blood pressure '{raw}' (expected e.g. 120/80).")
                continue
            for mm, val in (("sbp", s_), ("dbp", d_)):
                if val is None:
                    continue
                cvv = convert("vitals", mm, val, v.get("unit") or ut)
                msg, st = _value_note(raw, v.get("unit"), mm, "vitals", cvv, {"value": val, "method": "numeric"})
                R.track(f"vitals[{i}].value", "vitals", f"{rid_v}:{mm}", "value", raw, cvv["value"],
                        None if cvv["value"] is None else f"{mm.upper()} {_fmt(cvv['value'])} mmHg", "bp_split",
                        cvv["confidence"] if cvv["value"] is not None else 0.0, st, msg)
                vit_rows.append({"row_id": f"{rid_v}:{mm}", "patient_id": PATIENT_ID, "encounter_id": CURRENT,
                                 "measure": mm, "value": cvv["value"], "unit": cvv["unit"], "source": None,
                                 "charttime": t})
            continue
        pv = parse_value(raw)
        unit_in = v.get("unit") if clean_str(v.get("unit")) else pv["unit_text"]
        cvv = None if pv["value"] is None else convert("vitals", meas, pv["value"], unit_in, require_unit=True)
        msg, st = _value_note(raw, unit_in, meas, "vitals", cvv, pv)
        val = None if cvv is None else cvv["value"]
        c = 0.0 if val is None else cvv["confidence"]
        meth = pv["method"] if cvv is None else cvv["method"]
        R.track(f"vitals[{i}].value", "vitals", rid_v, "value", raw, val,
                None if val is None else f"{_fmt(val)} {cvv['unit']}", meth, c, st if st else status_for(c), msg)
        vit_rows.append({"row_id": rid_v, "patient_id": PATIENT_ID, "encounter_id": CURRENT, "measure": meas,
                         "value": val, "unit": (cvv["unit"] if cvv else None) or _vital_unit(meas), "source": None,
                         "charttime": t})
    if vit_rows:   # same rule as the extract path: first time point of a measure = triage
        vdf = pd.DataFrame(vit_rows)
        first = vdf.groupby("measure")["charttime"].transform("min")
        vdf["source"] = ["triage" if a == b else "repeat" for a, b in zip(vdf["charttime"], first)]
        vit_rows = vdf.to_dict("records")

    # ---- medications
    med_rows = []
    for i, md in enumerate(entry.get("medications") or []):
        md = md or {}
        rid_m = f"rn:medications:{i}"
        m = R.term(f"medications[{i}].name", "medications", rid_m, "drug_name", md.get("name"), "med")
        if m is None:
            continue
        ok = m.status not in ("unmapped", "rejected")
        src = R.category(f"medications[{i}].source", "medications", rid_m, "source", md.get("source") or "home",
                         "medications.source") or "home"
        t = R.date(f"medications[{i}].recorded_time", "medications", rid_m, "recorded_time", md.get("recorded_time"))
        if t is None:
            t = assumed_t
            R.assumed(f"medications[{i}].recorded_time", "medications", rid_m, "recorded_time", md.get("name"), t)
        # home meds are recorded at this visit's reconciliation: linked to __current__, as in the training data
        enc_m = CURRENT
        if src in IN_VISIT_SOURCES:
            if t >= start:
                # in training the cutoff is the initial diagnosis time, before nearly all ED orders: treatment
                # chosen for the working diagnosis would echo it back
                R.note(f"medications[{i}].name", f"'{md.get('name')}' was {src} during this visit. Treatment often "
                       "follows the working diagnosis, so it is not used to assess it.", method="in_visit_med_not_used")
                continue
            enc_m = _containing_visit(enc, t)
            R.note(f"medications[{i}].name", f"'{md.get('name')}' ({src}) is dated {display_date(t)}, before this "
                   "visit: it is used as a previous medication.", method="previous_medication")
        med_rows.append({"row_id": rid_m, "patient_id": PATIENT_ID, "encounter_id": enc_m,
                         "drug_name": m.concept_id if ok else str(md.get("name")).strip().lower(),
                         "drug_class": m.group if ok else "other", "source": src, "start_time": None,
                         "end_time": None, "recorded_time": t})

    # ---- allergies
    al_rows = []
    nk = {x.lower() for x in load_config().get("nkda_terms", [])}
    for i, a in enumerate(entry.get("allergies") or []):
        a = a or {}
        rid_a = f"rn:allergies:{i}"
        raw = clean_str(a.get("allergen"))
        if raw is None:
            continue
        if raw.lower() in nk:
            R.track(f"allergies[{i}].allergen", "allergies", rid_a, "allergen", raw, None, "No known allergies",
                    "no_known_allergies", 1.0, "auto", "No known allergies: no allergy row was created.")
            continue
        m = R.term(f"allergies[{i}].allergen", "allergies", rid_a, "allergen", raw, "allergen")
        ok = m.status not in ("unmapped", "rejected")
        sev = R.category(f"allergies[{i}].severity", "allergies", rid_a, "severity", a.get("severity"),
                         "allergies.severity") or "unknown"
        t = R.date(f"allergies[{i}].recorded_time", "allergies", rid_a, "recorded_time", a.get("recorded_time"))
        if t is None:
            t = assumed_t
            R.assumed(f"allergies[{i}].recorded_time", "allergies", rid_a, "recorded_time", raw, t)
        al_rows.append({"row_id": rid_a, "patient_id": PATIENT_ID,
                        "allergen": m.preferred_term.lower() if ok else raw.lower(),
                        "allergen_type": m.group if ok else "other", "reaction": clean_str(a.get("reaction")),
                        "severity": sev, "recorded_time": t})

    # ---- complications
    comp_rows = []
    for i, cpl in enumerate(entry.get("complications") or []):
        cpl = cpl or {}
        rid_c = f"rn:complications:{i}"
        cat = R.category(f"complications[{i}].description", "complications", rid_c, "complication",
                         cpl.get("description"), "complications.complication")
        if cat is None:
            continue
        t = R.date(f"complications[{i}].time", "complications", rid_c, "recorded_time", cpl.get("time"))
        if cpl.get("current_visit"):
            # this visit: kept on __current__ (the leakage guard denies it as a feature) and shown back
            if t is None:
                t = assumed_t
            R.note(f"complications[{i}].description", f"'{cpl.get('description')}' happened during this visit; it is "
                   "recorded but not used to assess the diagnosis.", method="current_visit_not_used")
            enc_c = CURRENT
        else:
            # prior complication: on the RN prior visit that contains its time (else the latest one before it),
            # otherwise on no encounter; no time -> assumed before this visit (review)
            if t is None:
                t = (arrival if arrival is not None else ct) - pd.Timedelta(days=1)
                R.assumed(f"complications[{i}].time", "complications", rid_c, "recorded_time",
                          cpl.get("description"), t, method="assumed_time:before_visit", status="review",
                          message=f"No date for the prior complication '{cpl.get('description')}'; assumed to be "
                                  "from before this visit. Please confirm.")
            enc_c = _containing_visit(enc, t)
        comp_rows.append({"row_id": rid_c, "patient_id": PATIENT_ID, "encounter_id": enc_c,
                          "complication": cat,
                          "recorded_time": t})

    rows = {"patients": [prow], "encounters": enc, "diagnoses": dx_rows, "labs": lab_rows, "vitals": vit_rows,
            "medications": med_rows, "allergies": al_rows, "complications": comp_rows}
    tables = {t: (coerce(t, pd.DataFrame(r)) if r else empty_table(t)) for t, r in rows.items()}
    for t in TABLES:
        tables.setdefault(t, empty_table(t))
    heavy = R.n > 0 and (R.non_exact / R.n) > heavy_normalization_fraction()
    return NormalizedRecord(tables=tables, check_time=ct, proposed=proposed, notes=R.notes, heavy_normalization=heavy,
                            provenance=R.prov.to_frame(), n_values=R.n, n_non_exact=R.non_exact, warnings=warnings,
                            proposed_withheld=withheld)


def _containing_visit(encounters: list[dict], t) -> str | None:
    """RN prior visit whose [start, end (+1 day)] contains t; otherwise None (contract: encounter_id nullable)."""
    prior = [e for e in encounters if e["encounter_id"] != CURRENT and e["start_time"] is not None]
    for e in prior:
        end = e["end_time"] if e["end_time"] is not None else e["start_time"]
        if e["start_time"] <= t <= end + pd.Timedelta(days=1):
            return e["encounter_id"]
    return None


def _vital_unit(m):
    from ..quality.rules import CONTRACT_VITAL_UNITS
    return CONTRACT_VITAL_UNITS.get(m)


# ------------------------------------------------------------------------------------------------ preview
_CATEGORY_CONTEXT = {"visit_type": "encounters.encounter_type", "encounter_type": "encounters.encounter_type",
                     "chief_complaint": "encounters.chief_complaint", "complaint": "encounters.chief_complaint",
                     "source": "medications.source", "medication_source": "medications.source",
                     "med_source": "medications.source", "vital_source": "vitals.source",
                     "complication": "complications.complication", "severity": "allergies.severity",
                     "allergen_type": "allergies.allergen_type", "dx_role": "dx_role", "measure": "measure"}


def _cands(m: Match, q: str, domain: str) -> list:
    out = [c for c in (m.candidates or []) if c.get("concept_id") and c.get("code_system") in
           (None, "ICD10CM", "RXNORM", "LOINC")]
    if m.status != "auto" and len(out) < 3:
        seen = {c["concept_id"] for c in out}
        out += [c for c in search_vocab(q, domain, 5) if c["concept_id"] not in seen]
    keys = ("domain", "concept_id", "preferred_term", "code", "code_system", "group", "matched_on", "score")
    return [{k: c.get(k) for k in keys} for c in out[:5]]


def preview(req: dict) -> dict:
    """One value as the RN types it -> how it is read. Shaped like api.dx_schemas.NormalizePreviewResponse."""
    kind = req.get("kind")
    raw = "" if req.get("value") is None else str(req.get("value"))
    unit, ctx, hint = req.get("unit"), req.get("context"), req.get("date_format_hint")
    out = {"raw": raw, "normalized": None, "display": None, "method": "unmapped", "confidence": 0.0,
           "status": "unmapped", "warnings": [], "candidates": []}
    if kind == "date":
        ts, method, c, w = parse_date(raw, hint=hint)
        out.update(normalized=to_iso(ts), display=display_date(ts), method=method, confidence=c,
                   status=status_for(c), warnings=["ambiguous date" if "ambiguous" in x else x for x in w])
    elif kind in ("dx", "med", "allergen", "lab_name"):
        domain = "lab" if kind == "lab_name" else kind
        m = match_term(raw, domain)
        norm = m.concept_id or (icd_key(m.code) if m.code else None)
        out.update(normalized=norm, display=m.display, method=m.method, confidence=m.confidence, status=m.status,
                   warnings=list(m.warnings), candidates=_cands(m, raw, domain))
        if m.method.startswith("negation_or_uncertainty"):
            out["warnings"].append("rule-out / negation wording: please confirm")
    elif kind in ("lab_value", "vital"):
        kind_t = "labs" if kind == "lab_value" else "vitals"
        if kind == "lab_value":
            lm = match_term(ctx or "", "lab")
            code = lm.concept_id if lm.status != "unmapped" else None
            if code is None:
                out["warnings"].append("unknown lab name in context; value checked without unit rules")
        else:
            code = match_category("measure", ctx).concept_id if ctx else None
            if code is None and "/" in raw:
                code = "bp"
        if code == "bp" or (code in ("sbp", "dbp") and "/" in raw):
            s_, d_, ut = split_bp(raw)
            if s_ is None or d_ is None:
                out["warnings"].append("could not read blood pressure (expected e.g. 120/80)")
                return out
            parts, warn, c = [], [], 1.0
            for mm, val in (("sbp", s_), ("dbp", d_)):
                cv = convert("vitals", mm, val, unit or ut)
                c = min(c, cv["confidence"] if cv["value"] is not None else 0.0)
                if cv["implausible"]:
                    warn.append(f"implausible: {MEASURE_LABEL[mm]} {_fmt(val)}")
                parts.append(f"{mm}={_fmt(cv['value'])}" if cv["value"] is not None else f"{mm}=NA")
            out.update(normalized=";".join(parts), display=f"{_fmt(s_)}/{_fmt(d_)} mmHg", method="bp_split", confidence=c,
                       status=status_for(c), warnings=warn)
            return out
        pv = parse_value(raw)
        if pv["not_result"]:
            out.update(method="not_resulted", confidence=1.0, status="auto",
                       warnings=["not a result (pending / see note): no value, no result time"])
            return out
        if pv["value"] is None:
            out["warnings"].append(f"could not read {raw!r} as a number")
            return out
        if code is None:
            out.update(normalized=f"{_fmt(pv['value'])}", display=f"{_fmt(pv['value'])}", method=pv["method"],
                       confidence=0.5, status="unmapped")
            return out
        u = unit if clean_str(unit) else pv["unit_text"]
        cv = convert(kind_t, code, pv["value"], u)
        label = MEASURE_LABEL.get(code, code)
        warn = list(cv["warnings"])
        if cv["implausible"]:
            warn = [f"implausible: {label} {_fmt(pv['value'])}" + (f" {u}" if u else "")]
        if pv["censored"]:
            warn.append(f"censored result ({pv['censored']} {_fmt(pv['value'])})")
        c = cv["confidence"] if cv["value"] is not None else 0.0
        out.update(normalized=None if cv["value"] is None else f"{_fmt(cv['value'])}",
                   display=None if cv["value"] is None else f"{_fmt(cv['value'])} {cv['unit']}",
                   method=cv["method"] if pv["method"] == "numeric" else f"{pv['method']}+{cv['method']}",
                   confidence=c, status=status_for(c), warnings=warn)
    elif kind == "category":
        key = _CATEGORY_CONTEXT.get(str(ctx or "").strip().lower(), str(ctx or ""))
        if key in ("acuity", "esi"):
            a, m, c = parse_acuity(raw)
            out.update(normalized=None if a is None else str(a), display=None if a is None else f"ESI {a}", method=m,
                       confidence=c, status=status_for(c))
            return out
        if "." not in key and key in ("sex", "race", "ethnicity", "language", "insurance", "marital_status"):
            key = f"patients.{key}"
        try:
            m = match_category(key, raw)
        except KeyError:
            out["warnings"].append(f"unknown category field {ctx!r}")
            return out
        out.update(normalized=m.concept_id, display=m.concept_id, method=m.method, confidence=m.confidence,
                   status=m.status, warnings=list(m.warnings))
    else:
        out["warnings"].append(f"unknown kind {kind!r}")
    out["confidence"] = round(float(max(0.0, min(1.0, out["confidence"]))), 3)
    return out
