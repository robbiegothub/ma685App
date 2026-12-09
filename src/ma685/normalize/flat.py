"""One large flat CSV (one row per visit, everything in columns) -> the per-table raw extract the normalizer reads.

    python -m ma685 check-data <file.csv>            # propose config/flat_map.yaml + readiness report
    (a person reviews config/flat_map.yaml: role per column, settings; sets status: confirmed)
    python -m ma685 split-flat <file.csv> --out <dir>  # <dir>/flat/*.csv + <dir>/column_map.yaml
    python -m ma685 train --source raw --path <dir> --column-map <dir>/column_map.yaml --synthetic

The splitter does no value cleaning: cells are copied as text into standard per-table files whose headers are
contract field names, so the normalizer (typos, abbreviations, dates, units, review queue, provenance) runs
exactly as for any raw extract. What the splitter decides is STRUCTURE, from the confirmed flat map:

  role per column     meaning
  patient_id          patient identifier (repeats across a patient's visits -> prior visits, readmissions)
  encounter_id        visit identifier (else one visit per row)
  patients.<field>    birth_date | age_years | sex | race | ethnicity | language | insurance | marital_status |
                      death_time
  encounters.<field>  start_time (arrival) | end_time (departure) | triage_time | acuity | chief_complaint |
                      ed_disposition | encounter_type
  admission.<field>   start_time | end_time | admission_type | discharge_disposition  -> a linked inpatient stay
  dx:<role>           diagnosis text/codes; role initial | final_principal | final_secondary | problem_list.
                      Several per cell are split on the list separator. final_principal keeps the first only;
                      the rest become final_secondary.
  dx_time:<role>      time of that diagnosis column (dx_time:initial is the dx_check cutoff)
  lab:<name>          one lab's value ("unit" key = unit if the header carried one)
  lab_time            time all labs of the row were resulted;  lab_time:<name> for one lab
  vital:<measure>     one vital sign (hr, sbp, dbp, bp "120/80", rr, spo2, temp, pain, weight)
  vital_time          time of the row's vitals
  meds:<source>       medication list (home | ordered | administered | discharge)
  allergies           allergy list
  complications       complication list (prior complications)
  ignore              not used

Times the file does not carry are filled only by an explicit setting (flat map `settings`), never guessed:
  lab_time_fallback         none | arrival | triage     (default none: labs without a time are not used)
  vital_time_fallback       none | arrival | triage     (default triage: one set of vitals per row = triage)
  initial_dx_time_fallback  none | arrival+<N>m | triage+<N>m   (default none: no dx_check without it)
  history_time              before_visit (problem list known before arrival; default)
Choosing "arrival" for labs assumes every result was back before the check: on real data that would leak.
"""
from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from .categories import match_category
from .columns import _name_score
from .dates import parse_date
from .terms import match_term

log = logging.getLogger(__name__)

FLAT_MAP_PATH = Path(__file__).resolve().parents[3] / "config" / "flat_map.yaml"
SITE = "flat"
DX_ROLES = ("initial", "final_principal", "final_secondary", "problem_list")
MED_SOURCES = ("home", "ordered", "administered", "discharge")
PATIENT_FIELDS = ("birth_date", "age_years", "sex", "race", "ethnicity", "language", "insurance", "marital_status",
                  "death_time")
ENCOUNTER_FIELDS = ("start_time", "end_time", "triage_time", "acuity", "chief_complaint", "ed_disposition",
                    "encounter_type")
ADMISSION_FIELDS = ("start_time", "end_time", "admission_type", "discharge_disposition")
VITAL_MEASURES = ("hr", "sbp", "dbp", "bp", "rr", "spo2", "temp", "pain", "weight")
DEFAULT_SETTINGS = {"row_is": "ed_visit", "list_separator": ";", "date_format_hint": None,
                    "lab_time_fallback": "none", "vital_time_fallback": "triage",
                    "initial_dx_time_fallback": "none", "history_time": "before_visit"}
_TIME_WORDS = re.compile(r"(^|_)(time|date|dt|datetime|ts|timestamp|at|when|on)($|_)")
_UNIT_IN_HEADER = re.compile(r"\(([^)]+)\)|\[([^\]]+)\]")
_UNIT_SUFFIXES = {"mg_dl": "mg/dL", "mmol_l": "mmol/L", "umol_l": "umol/L", "g_dl": "g/dL", "k_ul": "K/uL",
                  "x10_3_ul": "10^3/uL", "meq_l": "mEq/L", "u_l": "U/L", "ng_l": "ng/L", "ng_ml": "ng/mL",
                  "pg_ml": "pg/mL", "f": "F", "c": "C", "kg": "kg", "lb": "lb", "lbs": "lb", "pct": "%",
                  "percent": "%", "bpm": "/min", "mmhg": "mmHg"}


class FlatMapError(ValueError):
    """The flat map is missing, invalid, or a required role has no confirmed column."""


def column_key(raw: str) -> str:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(raw))
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ------------------------------------------------------------------------------------------------ read
def read_flat(path, nrows: int | None = None) -> pd.DataFrame:
    """Every cell as text; '' for empty. Delimiter sniffed (, ; tab |); encoding utf-8, else cp1252."""
    p = Path(path)
    raw = p.read_bytes()[:65536]
    text = None
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            encoding = enc
            break
        except UnicodeDecodeError:
            continue
    try:
        sep = csv.Sniffer().sniff(text, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    df = pd.read_csv(p, dtype=str, keep_default_na=False, sep=sep, encoding=encoding, nrows=nrows,
                     on_bad_lines="warn")
    df.columns = [str(c).strip() for c in df.columns]
    return df.apply(lambda s: s.str.strip())


def _filled(s: pd.Series) -> pd.Series:
    return s[s != ""]


def _numeric_share(s: pd.Series) -> float:
    v = _filled(s).head(300)
    if v.empty:
        return 0.0
    return float(v.str.match(r"^[<>]?\s*-?\d+(\.\d+)?(\s*[a-zA-Z/%^0-9.]*)?(\s*[HLhl])?$|^\d{2,3}\s*/\s*\d{2,3}$").mean())


def _list_separator(df: pd.DataFrame) -> str:
    counts = {sep: 0 for sep in (";", "|", ",")}
    for c in df.columns:
        v = _filled(df[c]).head(200)
        for sep in counts:
            counts[sep] += int(v.str.contains(re.escape(sep), regex=True).sum())
    best = max(counts, key=counts.get)
    return best if counts[best] else ";"


def _header_unit(raw: str) -> tuple[str, str | None]:
    """'Creatinine (mg/dL)' -> ('Creatinine', 'mg/dL'); 'creat_mg_dl' -> ('creat', 'mg/dL'); 'Temp F' -> ('Temp', 'F')."""
    m = _UNIT_IN_HEADER.search(raw)
    if m:
        return _UNIT_IN_HEADER.sub("", raw).strip(" _-"), (m.group(1) or m.group(2)).strip()
    toks = [t for t in re.split(r"[\s_]+", str(raw).strip()) if t]
    if len(toks) >= 2:
        last = re.sub(r"[^a-z0-9]+", "_", toks[-1].lower()).strip("_")
        if last in _UNIT_SUFFIXES:
            return " ".join(toks[:-1]), _UNIT_SUFFIXES[last]
    key = column_key(raw)
    for suf in sorted(_UNIT_SUFFIXES, key=len, reverse=True):
        if key.endswith("_" + suf) and len(key) > len(suf) + 1:
            return key[: -len(suf) - 1].replace("_", " "), _UNIT_SUFFIXES[suf]
    return raw, None


def _infer_lab_unit(code: str, sample: pd.Series) -> str | None:
    """The contract unit when >= 95% of the column's numeric values are plausible in it and no alternative unit
    fits as well; else None (the person sets the unit in the flat map)."""
    from .values import _C, contract_unit, plausible
    nums = pd.to_numeric(sample.str.extract(r"(-?\d+(?:\.\d+)?)")[0], errors="coerce").dropna().head(500)
    if len(nums) < 10:
        return None
    target = contract_unit("labs", code)
    if not target:
        return None
    ok = float(nums.map(lambda v: plausible("labs", code, v)).mean())
    alts = [float(nums.map(lambda v, f=f: plausible("labs", code, (v + f[1]) * f[0])).mean())
            for u, f in _C.get(code, {}).items() if f[:2] != (1, 0)]
    return target if ok >= 0.95 and all(a < ok for a in alts) else None


# ------------------------------------------------------------------------------------------------ propose
_DX_WORDS = re.compile(r"(^|_)(dx|diag|diagnosis|diagnoses|impression|icd)($|_)")
_DX_ROLE_WORDS = [
    ("initial", re.compile(r"(^|_)(initial|working|ed|admitting|admit|provisional|presumptive|triage|proposed|"
                           r"presenting|first)($|_)")),
    ("final_secondary", re.compile(r"(^|_)(secondary|other|additional|second|dx2|dx_2)($|_)")),
    ("final_principal", re.compile(r"(^|_)(final|discharge|principal|primary|confirmed|dx1|dx_1)($|_)")),
    ("problem_list", re.compile(r"(^|_)(history|hx|pmh|problem|problems|comorbid|comorbidities|chronic|past)($|_)")),
]
_LIST_ROLES = [
    ("meds:administered", re.compile(r"(ed|given|administered|admin|mar)_?(med|meds|medication|drug)|"
                                     r"(med|meds|medication)s?_?(given|administered)")),
    ("meds:ordered", re.compile(r"(ordered|order)_?(med|meds|medication)|(med|meds|medication)s?_?ordered")),
    ("meds:discharge", re.compile(r"discharge_?(med|meds|medication|rx)")),
    ("meds:home", re.compile(r"(^|_)(med|meds|medication|medications|home_med|home_meds|drugs|rx|med_list)($|_)")),
    ("allergies", re.compile(r"(^|_)(allerg|allergy|allergies|nkda)")),
    ("complications", re.compile(r"(^|_)(complication|complications)($|_)")),
    ("dx:problem_list", re.compile(r"(^|_)(pmh|past_medical|medical_history|problem_list|comorbidities|history)($|_)")),
]


def _propose_one(col: str, s: pd.Series) -> dict:
    key = column_key(col)
    sample = _filled(s)
    timeish = bool(_TIME_WORDS.search(key))

    def out(role, conf, method, **kw):
        return {"role": role, "confidence": round(float(conf), 2), "method": method, **kw}

    if sample.empty:
        return out("ignore", 0.0, "empty_column")
    # identifiers
    for role in ("patient_id", "encounter_id"):
        sc = max(_name_score(col, "patients" if role == "patient_id" else "encounters", role), 0)
        if sc >= 0.9:
            return out(role, sc, "name")
    # diagnosis columns and their times
    if _DX_WORDS.search(key) or any(w in key for w in ("pmh", "problem_list", "comorbid")):
        role = next((r for r, rx in _DX_ROLE_WORDS if rx.search(key)), None)
        if timeish:
            return out(f"dx_time:{role or 'initial'}", 0.8 if role else 0.5, "name:dx+time")
        if role:
            return out(f"dx:{role}", 0.9, "name:dx+role")
        return out("dx:final_principal", 0.5, "name:dx (role unclear: confirm)")
    # lab / vital time columns
    if timeish and re.search(r"(^|_)(lab|labs|result|resulted)($|_)", key):
        return out("lab_time", 0.85, "name:lab+time")
    if timeish and re.search(r"(^|_)(vital|vitals|vs)($|_)", key):
        return out("vital_time", 0.85, "name:vital+time")
    # visit arrival = the visit's start (and the anchor for every time fallback)
    if re.search(r"(^|_)(arrival|arrived|arrive|ed_arrival|presentation|presented|check_in|checkin|registration)",
                 key) and timeish | bool(re.search(r"arriv", key)):
        return out("encounters.start_time", 0.95, "name:arrival")
    # patient / encounter / admission fields
    best = (0.0, None)
    for f in PATIENT_FIELDS:
        best = max(best, (_name_score(col, "patients", f), f"patients.{f}"), key=lambda t: t[0])
    for f in ENCOUNTER_FIELDS:
        best = max(best, (_name_score(col, "encounters", f), f"encounters.{f}"), key=lambda t: t[0])
    if re.search(r"(^|_)(admission|admit|inpatient|ip|hospital)($|_)", key):
        sub = ("start_time" if re.search(r"(start|in|admit_time|admission_time|admit_date|admission_date)", key)
               else "end_time" if re.search(r"(end|out|discharge)", key)
               else "admission_type" if "type" in key else
               "discharge_disposition" if re.search(r"(dispo|location|status)", key) else None)
        if sub and (timeish or sub not in ("start_time", "end_time")):
            return out(f"admission.{sub}", 0.75, "name:admission")
    if best[0] >= 0.85:
        return out(best[1], best[0], "name")
    # list columns
    for role, rx in _LIST_ROLES:
        if rx.search(key):
            return out(role, 0.85, "name:list")
    # wide labs and vitals
    base, unit = _header_unit(col)
    num = _numeric_share(s)
    if num >= 0.6:
        mv = match_category("measure", base)
        if mv.concept_id in VITAL_MEASURES and mv.confidence >= 0.85:
            return out(f"vital:{mv.concept_id}", min(mv.confidence, 0.95), "name:vital", **({"unit": unit} if unit else {}))
        if sample.head(50).str.match(r"^\d{2,3}\s*/\s*\d{2,3}").mean() > 0.8:
            return out("vital:bp", 0.9, "values:bp")
        mt = match_term(base, "lab")
        if mt.concept_id and mt.status in ("auto", "review"):
            extra = {"code": mt.concept_id}
            if unit:
                extra["unit"] = unit
            else:   # one decision per column instead of "unit assumed" on every value
                u = _infer_lab_unit(mt.concept_id, sample)
                if u:
                    extra.update(unit=u, unit_method="inferred from values: confirm")
            return out(f"lab:{base}", min(mt.confidence, 0.95), f"name:lab ({mt.concept_id})", **extra)
    if timeish:
        return out("ignore", 0.3, "time column with no role: confirm (is it a lab or vitals time?)")
    return out("ignore", 0.0, "no candidate")


def propose_flat_map(path, nrows: int = 5000) -> dict:
    df = read_flat(path, nrows=nrows)
    cols = {c: _propose_one(c, df[c]) for c in df.columns}
    if any(v["role"] == "admission.start_time" for v in cols.values()):
        # with a linked admission, "discharge ..." columns describe the hospital stay, not the ED visit
        for c, v in cols.items():
            key = column_key(c)
            if "discharge" in key or "disch" in key:
                if _TIME_WORDS.search(key):
                    cols[c] = {**v, "role": "admission.end_time", "confidence": 0.8, "method": "name:discharge+admission"}
                elif re.search(r"(dispo|disposition|location|status|destination)", key):
                    cols[c] = {**v, "role": "admission.discharge_disposition", "confidence": 0.8,
                               "method": "name:discharge+admission"}
    for v in cols.values():
        v["status"] = "ignored" if v["role"] == "ignore" else "proposed"
    settings = dict(DEFAULT_SETTINGS, list_separator=_list_separator(df))
    return {"file": Path(path).name, "settings": settings, "columns": cols}


_HEADER = """# Flat-file map: what each column of ONE flat CSV means (src/ma685/normalize/flat.py lists the roles).
# Written by `python -m ma685 check-data <file.csv>`. A person reviews every row: fix the role if needed and set
# status: confirmed (or ignored). split-flat refuses to run while a used column is still "proposed".
# Times the file does not carry are filled ONLY through the settings below; "none" means "not used".
# Column names only: this file contains no data values.
"""


def write_flat_map(path, out=FLAT_MAP_PATH, auto_confirm: bool = False) -> Path:
    m = propose_flat_map(path)
    if auto_confirm:
        log.warning("flat map auto-confirmed (synthetic data only)")
        for v in m["columns"].values():
            if v["status"] == "proposed":
                v["status"] = "confirmed"
        m["auto_confirmed"] = True
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_HEADER + yaml.safe_dump(m, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def load_flat_map(path=FLAT_MAP_PATH, auto_confirm: bool = False) -> dict:
    p = Path(path) if not isinstance(path, dict) else None
    if p is not None and not p.exists():
        raise FlatMapError(f"flat map not found: {p}. Run: python -m ma685 check-data <file.csv>")
    m = path if isinstance(path, dict) else (yaml.safe_load(p.read_text(encoding="utf-8")) or {})
    cols = m.get("columns") or {}
    if auto_confirm:
        for v in cols.values():
            if v.get("status") == "proposed":
                v["status"] = "confirmed"
    problems = [f"column {c!r}: role {v.get('role')!r} is still 'proposed'" for c, v in cols.items()
                if v.get("status") == "proposed"]
    problems += [f"column {c!r}: unknown role {v.get('role')!r}" for c, v in cols.items()
                 if v.get("status") == "confirmed" and not _valid_role(str(v.get("role")))]
    roles = [v["role"] for v in cols.values() if v.get("status") == "confirmed"]
    if "encounters.start_time" not in roles:
        problems.append("no confirmed column for encounters.start_time (visit arrival time): it is required")
    multi = ("dx:", "lab:", "meds:", "allergies", "complications")
    for r in sorted(set(roles)):
        if r != "ignore" and not r.startswith(multi) and roles.count(r) > 1:
            dup = [c for c, v in cols.items() if v.get("status") == "confirmed" and v.get("role") == r]
            problems.append(f"role {r} is confirmed for more than one column: {dup}")
    if problems:
        raise FlatMapError("flat map is not ready; fix these in the flat map:\n  - " + "\n  - ".join(problems))
    m["settings"] = {**DEFAULT_SETTINGS, **(m.get("settings") or {})}
    return m


def _valid_role(r: str) -> bool:
    if r in ("patient_id", "encounter_id", "lab_time", "vital_time", "allergies", "complications", "ignore"):
        return True
    head, _, tail = r.partition(":") if ":" in r else r.partition(".")
    return ((head == "patients" and tail in PATIENT_FIELDS) or (head == "encounters" and tail in ENCOUNTER_FIELDS)
            or (head == "admission" and tail in ADMISSION_FIELDS) or (head in ("dx", "dx_time") and tail in DX_ROLES)
            or (head in ("lab", "lab_time") and bool(tail)) or (head == "vital" and tail in VITAL_MEASURES)
            or (head == "meds" and tail in MED_SOURCES))


# ------------------------------------------------------------------------------------------------ split
@dataclass
class SplitResult:
    out_dir: Path
    column_map_path: Path
    counts: dict
    warnings: list = field(default_factory=list)


def _offset(base: str | None, spec: str, hint) -> str | None:
    """'arrival+60m' style fallback: base time + N minutes, as ISO text."""
    if not base:
        return None
    m = re.fullmatch(r"(?:arrival|triage)(?:\+(\d+)m)?", spec)
    ts, *_ = parse_date(base, hint=hint)
    if m is None or pd.isna(ts):
        return None
    return (ts + pd.Timedelta(minutes=int(m.group(1) or 0))).isoformat(sep=" ")


def _dedupe(rows: list[dict], key, hint) -> list[dict]:
    """Rows whose key repeats keep the one with the earliest time (recorded_time); key None = always kept."""
    best: dict = {}
    out = []
    for r in rows:
        k = key(r)
        if k is None:
            out.append(r)
            continue
        ts, *_ = parse_date(r.get("recorded_time"), hint=hint) if r.get("recorded_time") else (pd.NaT,)
        if k not in best or (not pd.isna(ts) and (pd.isna(best[k][0]) or ts < best[k][0])):
            best[k] = (ts, r)
    return out + [r for _, r in best.values()]


def split_flat(path, flat_map=FLAT_MAP_PATH, out_dir=None, auto_confirm: bool = False) -> SplitResult:
    """Write <out_dir>/flat/{patients,encounters,diagnoses,labs,vitals,medications,allergies,complications}.csv and
    <out_dir>/column_map.yaml (confirmed: the headers are contract field names)."""
    fm = load_flat_map(flat_map, auto_confirm=auto_confirm)
    st = fm["settings"]
    hint = st.get("date_format_hint")
    sep = st.get("list_separator") or ";"
    by_role: dict[str, list[str]] = {}
    units: dict[str, str] = {}
    codes: dict[str, str] = {}     # lab column -> matched lab code ("Na" would read as a missing value)
    for c, v in fm["columns"].items():
        if v.get("status") == "confirmed" and v["role"] != "ignore":
            by_role.setdefault(v["role"], []).append(c)
            if v.get("unit"):
                units[c] = v["unit"]
            if v.get("code"):
                codes[c] = v["code"]
    df = read_flat(path)
    missing = [c for cols in by_role.values() for c in cols if c not in df.columns]
    if missing:
        raise FlatMapError(f"columns in the flat map but not in the file: {missing}")
    out_dir = Path(out_dir)
    site = out_dir / SITE
    site.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    def col(role):
        return (by_role.get(role) or [None])[0]

    def val(row, role):
        c = col(role)
        return row[c] if c else ""

    def items(cell: str) -> list[str]:
        return [t.strip() for t in str(cell).split(sep) if t.strip()] if cell else []

    if not col("patient_id"):
        warnings.append("no patient_id column: every row is its own patient (no prior visits, no readmissions)")
    if not col("dx:initial"):
        warnings.append("no dx:initial column: the diagnosis check (dx_check) has no index events")
    elif not col("dx_time:initial") and st["initial_dx_time_fallback"] == "none":
        warnings.append("no dx_time:initial column and initial_dx_time_fallback is 'none': dx_check visits will be "
                        "excluded (set e.g. 'arrival+60m' to train it, and state the assumption)")
    lab_cols = [r for r in by_role if r.startswith("lab:")]
    if lab_cols and not col("lab_time") and not any(r.startswith("lab_time:") for r in by_role) \
            and st["lab_time_fallback"] == "none":
        warnings.append(f"{len(lab_cols)} lab columns but no lab time and lab_time_fallback is 'none': labs are not "
                        "used (set 'arrival' only if results were known at arrival)")

    P, ENC, DX, LAB, VIT, MED, ALG, CMP = ([] for _ in range(8))
    seen_pat: dict[str, dict] = {}
    for i, row in enumerate(df.to_dict("records"), start=1):
        pid = val(row, "patient_id") or f"row{i}"
        eid = val(row, "encounter_id") or f"{pid}:v{i}"
        arrival = val(row, "encounters.start_time")
        triage = val(row, "encounters.triage_time")
        pr = seen_pat.setdefault(pid, {"patient_id": pid})
        for f in PATIENT_FIELDS:
            v = val(row, f"patients.{f}")
            if v and not pr.get(f):
                pr[f] = v
        etype = val(row, "encounters.encounter_type") or ("ed" if st["row_is"] == "ed_visit" else "inpatient")
        ENC.append({"encounter_id": eid, "patient_id": pid, "encounter_type": etype, "start_time": arrival,
                    "end_time": val(row, "encounters.end_time"), "triage_time": triage,
                    "acuity": val(row, "encounters.acuity"), "chief_complaint": val(row, "encounters.chief_complaint"),
                    "ed_disposition": val(row, "encounters.ed_disposition"), "admission_type": "",
                    "discharge_disposition": "", "linked_ed_encounter_id": ""})
        adm_start = val(row, "admission.start_time")
        if adm_start:
            ENC.append({"encounter_id": f"{eid}:adm", "patient_id": pid, "encounter_type": "inpatient",
                        "start_time": adm_start, "end_time": val(row, "admission.end_time"), "triage_time": "",
                        "acuity": "", "chief_complaint": "", "ed_disposition": "",
                        "admission_type": val(row, "admission.admission_type") or "emergency",
                        "discharge_disposition": val(row, "admission.discharge_disposition"),
                        "linked_ed_encounter_id": eid})
        # diagnoses
        for role in DX_ROLES:
            for c in by_role.get(f"dx:{role}", []):
                toks = items(row[c])
                t = val(row, f"dx_time:{role}")
                if role == "initial" and not t and st["initial_dx_time_fallback"] != "none":
                    base = arrival if st["initial_dx_time_fallback"].startswith("arrival") else triage
                    t = _offset(base, st["initial_dx_time_fallback"], hint) or ""
                if role == "problem_list" and not t and arrival:
                    ts, *_ = parse_date(arrival, hint=hint)
                    t = "" if pd.isna(ts) else (ts.normalize() - pd.Timedelta(days=1)).date().isoformat()
                for k, tok in enumerate(toks):
                    r = role
                    if role == "final_principal" and k > 0:
                        r = "final_secondary"
                    if role == "initial" and k > 0:
                        continue                       # one working diagnosis per visit
                    DX.append({"patient_id": pid, "encounter_id": "" if role == "problem_list" else eid,
                               "dx_role": r, "dx_text": tok, "seq_num": k + 1, "recorded_time": t})
        # labs
        for role in lab_cols:
            for c in by_role[role]:
                v = row[c]
                if not v:
                    continue
                t = row[col(f"lab_time:{role[4:]}")] if col(f"lab_time:{role[4:]}") else val(row, "lab_time")
                if not t and st["lab_time_fallback"] in ("arrival", "triage"):
                    t = arrival if st["lab_time_fallback"] == "arrival" else (triage or arrival)
                LAB.append({"patient_id": pid, "encounter_id": eid, "lab_code": codes.get(c) or role[4:], "value": v,
                            "unit": units.get(c, ""), "lab_context": "ordered", "result_time": t})
        # vitals (long)
        vt = val(row, "vital_time")
        if not vt and st["vital_time_fallback"] in ("arrival", "triage"):
            vt = (triage or arrival) if st["vital_time_fallback"] == "triage" else arrival
        for role in (r for r in by_role if r.startswith("vital:")):
            for c in by_role[role]:
                if row[c]:
                    VIT.append({"patient_id": pid, "encounter_id": eid, "measure": role[6:], "value": row[c],
                                "unit": units.get(c, ""), "source": "triage", "charttime": vt})
        # lists
        for srcname in MED_SOURCES:
            for c in by_role.get(f"meds:{srcname}", []):
                t = arrival if srcname == "home" else ""      # in-visit treatment has no known time: not used
                for tok in items(row[c]):
                    MED.append({"patient_id": pid, "encounter_id": eid, "drug_name": tok, "source": srcname,
                                "recorded_time": t})
        for c in by_role.get("allergies", []):
            for tok in items(row[c]):
                if tok.lower() not in ("none", "nkda", "nka", "no known allergies"):
                    ALG.append({"patient_id": pid, "allergen": tok, "severity": "unknown", "recorded_time": arrival})
        for c in by_role.get("complications", []):
            for tok in items(row[c]):
                CMP.append({"patient_id": pid, "encounter_id": "", "complication": tok, "recorded_time": ""})
    P = list(seen_pat.values())
    # patient-level lists restated on every visit row: keep one row per patient + item (the earliest)
    DX = _dedupe(DX, lambda r: (r["patient_id"], r["dx_text"].lower()) if r["dx_role"] == "problem_list" else None,
                 hint)
    ALG = _dedupe(ALG, lambda r: (r["patient_id"], r["allergen"].lower()), hint)
    if by_role.get("meds:administered") or by_role.get("meds:ordered"):
        warnings.append("in-visit medication lists have no time and are not used (treatment follows the working "
                        "diagnosis)")

    tables = {"patients": (P, ["patient_id", *PATIENT_FIELDS]),
              "encounters": (ENC, ["encounter_id", "patient_id", "encounter_type", "start_time", "end_time",
                                   "triage_time", "acuity", "chief_complaint", "ed_disposition", "admission_type",
                                   "discharge_disposition", "linked_ed_encounter_id"]),
              "diagnoses": (DX, ["patient_id", "encounter_id", "dx_role", "dx_text", "seq_num", "recorded_time"]),
              "labs": (LAB, ["patient_id", "encounter_id", "lab_code", "value", "unit", "lab_context", "result_time"]),
              "vitals": (VIT, ["patient_id", "encounter_id", "measure", "value", "unit", "source", "charttime"]),
              "medications": (MED, ["patient_id", "encounter_id", "drug_name", "source", "recorded_time"]),
              "allergies": (ALG, ["patient_id", "allergen", "severity", "recorded_time"]),
              "complications": (CMP, ["patient_id", "encounter_id", "complication", "recorded_time"])}
    cm = {"sources": {SITE: {}}, "generated_by": "split_flat", "flat_map_auto_confirmed": bool(fm.get("auto_confirmed"))}
    counts = {}
    for name, (rows, cols) in tables.items():
        frame = pd.DataFrame(rows, columns=cols).fillna("")
        frame.to_csv(site / f"{name}.csv", index=False)
        counts[name] = len(frame)
        entry = {"file": f"{name}.csv",
                 "columns": {c: {"field": c, "confidence": 1.0, "method": "split_flat", "status": "confirmed",
                                 "confirmed_by": "flat map"} for c in cols}}
        if name == "vitals":
            entry["layout"] = "long"
        cm["sources"][SITE][name] = entry
        if not rows:
            warnings.append(f"{name}: no rows (nothing in the flat file maps to it)")
    if hint:
        cm["date_format_hint"] = hint
    cm_path = out_dir / "column_map.yaml"
    cm_path.write_text("# Generated by split-flat from the confirmed flat map; headers are contract fields.\n"
                       + yaml.safe_dump(cm, sort_keys=False), encoding="utf-8")
    return SplitResult(out_dir=out_dir, column_map_path=cm_path, counts=counts, warnings=warnings)


# ------------------------------------------------------------------------------------------------ check
def check_flat(path, flat_map: dict) -> dict:
    """What the file supports, before any training: per task, ready / not ready and why."""
    df = read_flat(path)
    st = {**DEFAULT_SETTINGS, **(flat_map.get("settings") or {})}
    used = {c: v for c, v in (flat_map.get("columns") or {}).items() if v.get("role") != "ignore"}
    by_role: dict[str, list[str]] = {}
    for c, v in used.items():
        by_role.setdefault(v["role"], []).append(c)

    def share(role):
        cols = by_role.get(role) or []
        return float((df[cols[0]] != "").mean()) if cols else 0.0

    n = len(df)
    pid = by_role.get("patient_id", [None])[0]
    n_pat = int(df[pid].nunique()) if pid else n
    tasks = {}
    init_time = bool(by_role.get("dx_time:initial")) or st["initial_dx_time_fallback"] != "none"
    need = {"dx:initial": share("dx:initial"), "dx:final_principal": share("dx:final_principal")}
    why = [f"{r} filled in {v:.0%} of rows" for r, v in need.items()]
    ok = need["dx:initial"] > 0.2 and need["dx:final_principal"] > 0.2 and init_time
    if not init_time:
        why.append("no time for the initial diagnosis (dx_time:initial) and no initial_dx_time_fallback")
    tasks["dx_check"] = {"ready": ok, "notes": why}
    disp = share("encounters.ed_disposition")
    tasks["ed_admit_triage"] = {"ready": disp > 0.5 and share("encounters.start_time") > 0.9,
                                "notes": [f"ED disposition filled in {disp:.0%} of rows"]}
    adm = share("admission.start_time")
    repeat = (n / max(n_pat, 1)) > 1.05
    tasks["readmit30_discharge"] = {"ready": adm > 0.05 and share("admission.end_time") > 0.05 and repeat,
                                    "notes": [f"linked admission in {adm:.0%} of rows",
                                              f"{n / max(n_pat, 1):.2f} visits per patient"
                                              + ("" if repeat else " (need repeat visits for readmissions)")]}
    labs = [r for r in by_role if r.startswith("lab:")]
    lab_time = bool(by_role.get("lab_time")) or any(r.startswith("lab_time:") for r in by_role) \
        or st["lab_time_fallback"] != "none"
    return {"file": Path(path).name, "rows": n, "patients": n_pat, "columns": len(df.columns),
            "columns_used": len(used), "columns_ignored": [c for c in df.columns if c not in used],
            "proposed_not_confirmed": [c for c, v in used.items() if v.get("status") == "proposed"],
            "labs": len(labs), "labs_have_time": lab_time,
            "vitals": len([r for r in by_role if r.startswith("vital:")]),
            "tasks": tasks, "settings": st}


def format_check(rep: dict) -> str:
    lines = [f"File: {rep['file']}: {rep['rows']:,} rows, {rep['patients']:,} patients, {rep['columns']} columns "
             f"({rep['columns_used']} used)", ""]
    for t, v in rep["tasks"].items():
        lines.append(f"  {'READY    ' if v['ready'] else 'NOT READY'}  {t}: " + "; ".join(v["notes"]))
    lines.append("")
    lines.append(f"  labs: {rep['labs']} columns, " + ("times available" if rep["labs_have_time"] else
                 "NO times -> not used unless lab_time_fallback is set"))
    lines.append(f"  vitals: {rep['vitals']} columns")
    if rep["proposed_not_confirmed"]:
        lines.append(f"  to confirm in the flat map: {len(rep['proposed_not_confirmed'])} columns still 'proposed'")
    if rep["columns_ignored"]:
        lines.append(f"  ignored columns ({len(rep['columns_ignored'])}): " + ", ".join(rep["columns_ignored"][:25])
                     + (" ..." if len(rep["columns_ignored"]) > 25 else ""))
    return "\n".join(lines)
