"""Raw column -> contract field mapping (config/column_map.yaml).

``suggest_column_map(raw_dir)`` scores every raw column against every field of its file's table: name
similarity (camelCase split, synonyms per field, rapidfuzz) plus type/value checks (date parse rate, numeric
range, vocabulary hit rate). ``write_column_map_proposals`` writes them with status ``proposed``; a human sets
``confirmed``. ``load_column_map`` fails loudly, listing EVERY required field without a confirmed mapping.
``auto_confirm=True`` is for synthetic tests and demos only and is logged as such.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd
import yaml
from rapidfuzz import fuzz

from ..contract.spec import TABLES
from .categories import match_category
from .config import COLUMN_MAP_PATH, load_config
from .dates import classify, infer_column_format
from .terms import match_term
from .text import clean_str, column_key
from .values import parse_value, split_bp, to_float

log = logging.getLogger(__name__)

TABLE_FILES = {name: f"{name}.csv" for name in TABLES}
WIDE_VITAL_FIELDS = ("hr", "sbp", "dbp", "split:sbp/dbp", "rr", "spo2", "temp", "pain", "weight",
                     "unit:temp", "unit:weight")
AUX_FIELDS = {"patients": ["age_years"], "encounters": ["age_years"], "labs": ["ref_range"]}

S = {  # raw-name synonyms per field (column_key form)
    "patient_id": ["patient_id", "pt_id", "patientid", "patient", "pid", "mrn", "mrn_hash", "person_id",
                   "subject_id", "patient_number", "pat_id", "patient_key", "pt_num", "medical_record_number",
                   "pat_mrn", "patient_mrn"],
    "encounter_id": ["encounter_id", "enc_id", "encounter", "visit_id", "visit", "csn", "encounter_number",
                     "visit_number", "admission_id", "hadm_id", "stay_id", "enc_num", "account_number", "visit_no",
                     "enc_csn", "pat_enc_csn_id"],
    "birth_date": ["birth_date", "dob", "date_of_birth", "birthdate", "birth_dt", "bdate", "birthday", "pt_dob",
                   "birth_dttm"],
    "age_years": ["age", "pt_age", "patient_age", "age_years", "age_yrs", "age_at_visit", "ageyears"],
    "sex": ["sex", "gender", "pt_sex", "sex_code", "administrative_sex", "gender_code", "pt_gender"],
    "race": ["race", "pt_race", "race_desc", "race_code", "race_ethnicity_race"],
    "ethnicity": ["ethnicity", "ethnic_group", "hispanic", "ethnicity_desc", "ethnic", "hispanic_ind"],
    "language": ["language", "preferred_language", "lang", "primary_language", "language_desc", "pref_lang"],
    "insurance": ["insurance", "payer", "primary_payer", "payor", "financial_class", "insurance_type", "coverage",
                  "payer_name", "ins"],
    "marital_status": ["marital_status", "marital", "marital_stat", "mar_status"],
    "death_time": ["death_time", "death_date", "dod", "date_of_death", "deceased_date", "expired_time",
                   "death_dttm", "death_dt"],
    "encounter_type": ["encounter_type", "enc_type", "visit_type", "patient_class", "encounter_class", "class",
                       "setting", "type", "enc_class"],
    "start_time": ["start_time", "admit_time", "admission_time", "arrival_time", "arrival", "admit_dt", "start",
                   "visit_start", "adm_date", "admission_date", "admit_date", "start_dt", "arrival_dttm",
                   "admit_dttm", "visit_date", "arrival_dt", "admit_datetime"],
    "end_time": ["end_time", "discharge_time", "disch_time", "depart_time", "departure", "discharge_date",
                 "disch_dt", "end", "visit_end", "discharge_dttm", "dc_time", "dc_date", "depart_dt", "end_dt",
                 "disch_datetime"],
    "triage_time": ["triage_time", "triage_dt", "triage_dttm", "triage_date", "triaged_at", "triage"],
    "acuity": ["acuity", "esi", "esi_level", "triage_level", "triage_acuity", "acuity_level", "triage_category"],
    "chief_complaint": ["chief_complaint", "cc", "complaint", "reason_for_visit", "presenting_complaint",
                        "chiefcomplaint", "rfv", "presenting_problem", "chief_compl"],
    "ed_disposition": ["ed_disposition", "disposition", "dispo", "ed_dispo", "ed_outcome"],
    "admission_type": ["admission_type", "admit_type", "adm_type", "admission_kind"],
    "discharge_disposition": ["discharge_disposition", "disch_dispo", "discharge_status", "discharge_location",
                              "dc_disposition", "discharge_dispo", "dc_dispo"],
    "linked_ed_encounter_id": ["linked_ed_encounter_id", "ed_encounter_id", "ed_visit_id", "from_ed_visit",
                               "source_ed_visit", "ed_csn", "linked_ed_visit", "parent_encounter_id",
                               "linked_ed_visit_id", "ed_enc_id"],
    "dx_role": ["dx_role", "dx_type", "diagnosis_type", "type", "role", "dx_class", "diag_type",
                "diagnosis_role", "dx_kind"],
    "dx_text": ["dx_text", "dx", "diagnosis", "diagnosis_text", "dx_desc", "diagnosis_description", "dx_name",
                "diagnosis_name", "problem", "description", "impression", "diag", "dx_description"],
    "icd_code": ["icd_code", "icd", "icd10", "icd_10", "dx_code", "diagnosis_code", "code", "icd10_code",
                 "icd_cd", "diag_code"],
    "icd_version": ["icd_version", "icd_ver", "code_version", "version", "coding_system", "icd_vers"],
    "seq_num": ["seq_num", "seq", "sequence", "dx_seq", "priority", "rank", "dx_order", "position", "dx_seq_num",
                "seq_no"],
    "recorded_time": ["recorded_time", "recorded", "entered_time", "entry_time", "documented_time", "noted_date",
                      "recorded_dt", "entry_dt", "documented", "noted_at", "charted_time", "record_time",
                      "entered_dt", "recorded_dttm", "noted_dt"],
    "lab_code": ["lab_code", "lab_name", "lab", "test", "test_name", "component", "component_name", "analyte",
                 "lab_test", "labname", "test_code", "lab_component"],
    "loinc": ["loinc", "loinc_code", "loinc_cd", "loinc_num"],
    "value": ["value", "result", "result_value", "lab_result", "lab_value", "measurement", "reading", "val",
              "num_value", "value_num", "ord_value", "result_num", "obs_value"],
    "unit": ["unit", "units", "uom", "result_unit", "unit_of_measure", "ref_unit", "value_unit", "result_units"],
    "ref_low": ["ref_low", "reference_low", "ref_lo", "normal_low", "range_low", "ref_range_low", "low_ref"],
    "ref_high": ["ref_high", "reference_high", "ref_hi", "normal_high", "range_high", "ref_range_high",
                 "high_ref"],
    "ref_range": ["ref_range", "reference_range", "normal_range", "range", "ref_rng"],
    "abnormal_flag": ["abnormal_flag", "flag", "abn_flag", "abnormal", "result_flag", "hl_flag", "interpretation",
                      "abn"],
    "lab_context": ["lab_context", "context", "draw_context", "order_context", "lab_source", "collection_context"],
    "order_time": ["order_time", "ordered", "order_dt", "order_date", "ordered_time", "order_dttm", "ordered_at"],
    "collect_time": ["collect_time", "collected", "collection_time", "specimen_time", "collect_dt", "draw_time",
                     "specimen_taken", "collection_dttm", "collected_dt", "collection_dt"],
    "result_time": ["result_time", "resulted", "result_dt", "result_date", "resulted_time", "verified_time",
                    "result_dttm", "resulted_at", "final_time", "resulted_dt"],
    "measure": ["measure", "vital", "vital_name", "vital_sign", "measurement_name", "parameter", "vital_type",
                "flowsheet_row", "item", "vital_sign_name"],
    "vitals.source": ["source", "vital_source", "phase", "context", "measurement_context", "vital_context",
                      "set_type"],
    "charttime": ["charttime", "chart_time", "time", "measure_time", "taken_time", "obs_time", "vital_time",
                  "measured_at", "datetime", "timestamp", "date_time", "recorded_time", "taken_at", "chart_dt",
                  "vitals_time", "measured_dt"],
    "drug_name": ["drug_name", "drug", "medication", "med", "med_name", "medication_name", "drug_desc",
                  "order_name", "generic_name", "rx", "meds"],
    "drug_class": ["drug_class", "class", "med_class", "therapeutic_class", "pharm_class"],
    "medications.source": ["source", "med_source", "record_type", "med_type", "type", "order_type", "list_type"],
    "medications.start_time": ["start_time", "start", "start_date", "med_start", "begin", "start_dt"],
    "medications.end_time": ["end_time", "end", "stop", "stop_date", "end_date", "discontinued", "stop_dt",
                             "end_dt"],
    "allergen": ["allergen", "allergy", "allergy_name", "substance", "allergen_name", "agent", "allergies"],
    "allergen_type": ["allergen_type", "allergy_type", "type", "category", "class", "allergen_class"],
    "reaction": ["reaction", "reactions", "manifestation", "reaction_desc", "symptom", "rxn"],
    "severity": ["severity", "sev", "severity_level", "criticality", "allergy_severity"],
    "complication": ["complication", "event", "adverse_event", "complication_type", "event_type", "comp", "hac",
                     "complication_desc"],
    "hr": ["heart_rate", "heartrate", "hr", "pulse", "pulse_rate", "heart_rate_bpm", "hr_bpm"],
    "split:sbp/dbp": ["bp", "blood_pressure", "bloodpressure", "nibp", "bp_mmhg", "bp_reading"],
    "sbp": ["sbp", "systolic", "systolic_bp", "bp_systolic", "sys_bp", "nibp_sys", "sbp_mmhg"],
    "dbp": ["dbp", "diastolic", "diastolic_bp", "bp_diastolic", "dia_bp", "nibp_dia", "dbp_mmhg"],
    "rr": ["rr", "resp_rate", "resprate", "respiratory_rate", "respirations", "resp", "rr_min"],
    "spo2": ["spo2", "o2_sat", "o2sat", "sao2", "pulse_ox", "oxygen_saturation", "sat", "spo2_pct", "o2_saturation"],
    "temp": ["temp", "temperature", "temp_f", "temp_c", "body_temp", "tmp", "temp_value"],
    "pain": ["pain", "pain_score", "pain_scale", "pain_level"],
    "weight": ["weight", "wt", "body_weight", "weight_kg", "weight_lb", "wt_kg", "weight_lbs", "wt_lbs"],
    "unit:temp": ["temp_unit", "temperature_unit", "temp_units", "temp_uom"],
    "unit:weight": ["weight_unit", "wt_unit", "weight_units", "weight_uom"],
}

REQUIRED = {
    "patients": ["patient_id"],
    "encounters": ["encounter_id", "patient_id", "encounter_type", "start_time"],
    "diagnoses": ["patient_id", "dx_role", ("dx_text", "icd_code")],
    "labs": ["patient_id", "lab_code", "value"],
    "vitals": ["patient_id", "encounter_id"],
    "medications": ["patient_id", "drug_name"],
    "allergies": ["patient_id", "allergen"],
    "complications": ["patient_id", "encounter_id", "complication"],
}
REQUIRED_VITALS_LONG = ["measure", "value"]


class ColumnMapError(ValueError):
    """Raised when a required contract field has no confirmed mapping. Lists every problem."""


def table_fields(table: str, layout: str | None = None) -> list[str]:
    fields = [f for f in TABLES[table].field_names() if f != "row_id"] + AUX_FIELDS.get(table, [])
    if table == "vitals" and layout == "wide":
        fields = ["patient_id", "encounter_id", "source", "charttime", *WIDE_VITAL_FIELDS]
    return fields


def _syn(table: str, f: str) -> list[str]:
    return S.get(f"{table}.{f}") or S.get(f) or [f]


def _name_score(raw: str, table: str, f: str) -> float:
    key = column_key(raw)
    ck = key.replace("_", "")
    best = 0.0
    for s in _syn(table, f):
        sk = s.replace("_", "")
        if key == s or ck == sk:
            return 1.0
        sc = fuzz.ratio(ck, sk) / 100.0
        if len(sk) >= 4 and (ck.startswith(sk) or ck.endswith(sk)):
            sc = max(sc, 0.80)
        best = max(best, sc)
    return best


def _value_score(table: str, f: str, sample: pd.Series) -> float | None:
    """Fraction of sample values that look right for the field (None = no value check)."""
    vals = [v for v in sample if clean_str(v) is not None][:300]
    if not vals:
        return None
    n = len(vals)
    spec = {x.name: x for x in TABLES[table].fields}.get(f)
    if f.endswith("_time") or f in ("birth_date", "death_time", "charttime", "start_time", "end_time"):
        ok = sum(classify(v)["family"] not in ("other", "missing") for v in vals)
        return ok / n
    if f in ("patient_id", "encounter_id", "linked_ed_encounter_id"):
        ok = sum(bool(re.fullmatch(r"[A-Za-z0-9_\-:.]{1,40}", str(v).strip())) for v in vals)
        dates = sum(classify(v)["family"] in ("iso", "numeric", "written") for v in vals)
        return max(0.0, ok / n - dates / n)
    if f == "age_years":
        return sum((x := to_float(v)) is not None and 0 <= x <= 120 for v in vals) / n
    if f == "acuity":
        return sum(bool(re.search(r"\b[1-5]\b|^[iv]+$", str(v).strip().lower())) for v in vals) / n
    if f in ("seq_num", "icd_version"):
        return sum((x := to_float(v)) is not None and float(x).is_integer() for v in vals) / n
    if f in ("value",):
        return sum(parse_value(v)["value"] is not None or parse_value(v)["not_result"] for v in vals) / n
    if f in ("ref_low", "ref_high"):
        return sum(to_float(v) is not None for v in vals) / n
    if f in ("hr", "rr", "spo2", "temp", "pain", "weight", "sbp", "dbp"):
        return sum(parse_value(v)["value"] is not None for v in vals) / n
    if f == "split:sbp/dbp":
        return sum(split_bp(v)[0] is not None for v in vals) / n
    uniq = list(dict.fromkeys(str(v).strip() for v in vals))[:60]
    if f == "dx_text":
        return sum(match_term(u, "dx").status != "unmapped" for u in uniq) / len(uniq)
    if f == "icd_code":
        return sum(bool(re.fullmatch(r"\s*[A-Za-z]\d{2}(\.?[0-9A-Za-z]{1,4})?\s*|\s*\d{3}(\.\d{1,2})?\s*", u))
                   for u in uniq) / len(uniq)
    if f == "lab_code":
        return sum(match_term(u, "lab").status != "unmapped" for u in uniq) / len(uniq)
    if f == "drug_name":
        return sum(match_term(u, "med").status != "unmapped" for u in uniq) / len(uniq)
    if f == "allergen":
        return sum(match_term(u, "allergen").status != "unmapped" for u in uniq) / len(uniq)
    if f in ("dx_role", "measure") or (spec is not None and spec.allowed is not None and spec.dtype == "str"):
        key = f"{table}.{f}" if f in ("source", "chief_complaint", "complication") else f
        try:
            return sum(match_category(key, u).method != "fallback" for u in uniq) / len(uniq)
        except KeyError:
            return None
    if f in ("unit", "unit:temp", "unit:weight"):
        return sum(bool(re.fullmatch(r"[A-Za-z%/^*0-9µ°\.\{\} \[\]_]{1,15}", u)) and to_float(u) is None
                   for u in uniq) / len(uniq)
    return None


def _score(raw: str, table: str, f: str, sample: pd.Series) -> tuple[float, str]:
    ns = _name_score(raw, table, f)
    vs = _value_score(table, f, sample) if ns >= 0.45 else None
    if vs is None:
        return ns, "name_exact" if ns == 1.0 else "name_fuzzy"
    score = 0.6 * ns + 0.4 * vs
    if ns == 1.0:
        score = max(score, 0.9 + 0.1 * vs) if vs >= 0.5 else score
    if vs < 0.2:
        score *= 0.7
    return score, ("name_exact" if ns == 1.0 else "name_fuzzy") + "+values"


def _read(path: Path, nrows: int | None = None) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[], nrows=nrows, encoding="utf-8-sig")


def _assign(df: pd.DataFrame, table: str, layout: str | None) -> tuple[dict, float]:
    fields = table_fields(table, layout)
    scores = []
    for col in df.columns:
        for f in fields:
            sc, how = _score(col, table, f, df[col])
            scores.append((sc, col, f, how))
    scores.sort(key=lambda x: -x[0])
    minc = float(load_config()["columns"].get("min_candidate", 0.55))
    used_c, used_f, out = set(), set(), {}
    for sc, col, f, how in scores:
        if col in used_c or f in used_f or sc < minc:
            continue
        out[col] = {"field": f, "confidence": round(float(sc), 3), "method": how}
        used_c.add(col)
        used_f.add(f)
    for col in df.columns:
        if col not in out:
            best = next((s for s in scores if s[1] == col), None)
            out[col] = {"field": None, "confidence": round(float(best[0]), 3) if best else 0.0,
                        "method": "no_candidate", "best_guess": best[2] if best else None}
    total = sum(v["confidence"] for v in out.values() if v["field"])
    return out, total


def _detect_layout(df: pd.DataFrame) -> str:
    long_cols, _ = _assign(df, "vitals", "long")
    wide_cols, _ = _assign(df, "vitals", "wide")
    has_long = any(v["field"] == "measure" for v in long_cols.values()) and \
        any(v["field"] == "value" for v in long_cols.values())
    n_wide = sum(v["field"] in WIDE_VITAL_FIELDS and not str(v["field"]).startswith("unit:")
                 for v in wide_cols.values())
    return "long" if has_long and n_wide < 2 else "wide"


def suggest_column_map(raw_dir, auto_confirm: bool = False) -> dict:
    """Proposals for every <site>/<table>.csv under raw_dir (the truth/ folder is never read).

    Returns {"sources": {site: {table: {file, layout, columns: {raw: {field, confidence, method, status}},
    date_formats: {raw: fmt}, date_decisions: {raw: info}}}}}.
    auto_confirm=True (synthetic tests / demo ONLY) marks proposals at or above columns.auto_accept as confirmed.
    """
    raw_dir = Path(raw_dir)
    cfg = load_config()["columns"]
    out = {"sources": {}}
    for site_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir() and p.name != "truth"
                           and not p.name.startswith(".")):
        site = site_dir.name
        for table, fname in TABLE_FILES.items():
            path = site_dir / fname
            if not path.exists():
                continue
            df = _read(path, nrows=int(cfg.get("sample_rows", 2000)))
            layout = _detect_layout(df) if table == "vitals" else None
            cols, _ = _assign(df, table, layout)
            for col, v in cols.items():
                if v["field"] is None:
                    v["status"] = "ignored"
                elif auto_confirm and v["confidence"] >= float(cfg["auto_accept"]):
                    v["status"] = "confirmed"
                    v["confirmed_by"] = "auto_confirm (synthetic/demo only)"
                else:
                    v["status"] = "proposed"
            entry = {"file": fname, "columns": cols}
            if layout:
                entry["layout"] = layout
            date_cols = [c for c, v in cols.items() if v["field"] and _is_date_field(v["field"])]
            if date_cols:
                full = _read(path)
                entry["date_formats"], entry["date_decisions"] = {}, {}
                for c in date_cols:
                    info = infer_column_format(full[c])
                    entry["date_formats"][c] = info["format"] or ("AMBIGUOUS" if info["flagged"] else None)
                    entry["date_decisions"][c] = {k: info[k] for k in ("decided_by", "ambiguous_count", "flagged")}
            out["sources"].setdefault(site, {})[table] = entry
    if auto_confirm:
        log.warning("column map AUTO-CONFIRMED for %s (synthetic tests / demo only; never for real data)", raw_dir)
        out["auto_confirmed"] = True
    return out


def _is_date_field(f: str) -> bool:
    return f.endswith("_time") or f in ("birth_date", "charttime")


_HEADER = """# Raw column -> contract field mapping, per source and file. Proposals are written by
#   python -m ma685.normalize suggest-columns <raw extract dir>
# and MUST be reviewed by a human: set status to "confirmed" (or fix the field) before loading.
# Loading fails loudly when a REQUIRED contract field has no confirmed mapping. Nothing is guessed silently.
# Wide vitals: value columns map to a measure (hr, temp, ...) or "split:sbp/dbp"; unit columns to unit:<measure>.
# Optional per file: `constants: {field: value}` (e.g. dx_role: problem_list for a problem-list file).
# date_formats: inferred from unambiguous values; "AMBIGUOUS" = flagged, set a strftime format to resolve.
"""


def write_column_map_proposals(raw_dir, path=COLUMN_MAP_PATH, auto_confirm: bool = False,
                               keep_confirmed: bool = True) -> Path:
    """Write proposals in config/column_map.yaml format. Entries already confirmed in an existing file are kept."""
    path = Path(path)
    prop = suggest_column_map(raw_dir, auto_confirm=auto_confirm)
    if keep_confirmed and path.exists():
        old = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for site, tables in (old.get("sources") or {}).items():
            for table, entry in (tables or {}).items():
                new = prop["sources"].setdefault(site, {}).setdefault(table, entry)
                for col, v in (entry.get("columns") or {}).items():
                    if isinstance(v, dict) and v.get("status") == "confirmed":
                        new.setdefault("columns", {})[col] = v
                for k in ("constants", "layout"):
                    if entry.get(k) and k == "constants":
                        new[k] = entry[k]
                for col, fmt in (entry.get("date_formats") or {}).items():
                    if fmt and "%" in str(fmt):
                        new.setdefault("date_formats", {})[col] = fmt
    body = yaml.safe_dump(prop, sort_keys=False, allow_unicode=True, width=120)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_HEADER + body, encoding="utf-8")
    return path


class ColumnMap:
    """Loaded, validated column map."""

    def __init__(self, data: dict, auto_confirmed: bool = False):
        self.data = data
        self.auto_confirmed = auto_confirmed or bool(data.get("auto_confirmed"))

    @property
    def sources(self) -> dict:
        return self.data.get("sources") or {}

    def entry(self, site: str, table: str) -> dict | None:
        return (self.sources.get(site) or {}).get(table)

    def fields(self, site: str, table: str) -> dict:
        """{field: raw column} for confirmed columns."""
        e = self.entry(site, table) or {}
        return {v["field"]: col for col, v in (e.get("columns") or {}).items()
                if isinstance(v, dict) and v.get("field") and v.get("status") == "confirmed"}

    def layout(self, site: str, table: str) -> str | None:
        return (self.entry(site, table) or {}).get("layout")

    def constants(self, site: str, table: str) -> dict:
        return dict((self.entry(site, table) or {}).get("constants") or {})

    def date_format(self, site: str, table: str, col: str) -> str | None:
        fmt = ((self.entry(site, table) or {}).get("date_formats") or {}).get(col)
        return fmt if fmt and "%" in str(fmt) else None

    def to_dict(self) -> dict:
        return self.data


def _validate(cm: ColumnMap) -> None:
    problems = []
    for site, tables in cm.sources.items():
        for table, entry in (tables or {}).items():
            if table not in TABLES:
                problems.append(f"{site}/{table}: unknown contract table")
                continue
            confirmed = cm.fields(site, table)
            consts = cm.constants(site, table)
            proposed = {v.get("field"): (col, v) for col, v in (entry.get("columns") or {}).items()
                        if isinstance(v, dict) and v.get("field")}
            req = list(REQUIRED[table])
            if table == "vitals":
                if (entry.get("layout") or "long") == "long":
                    req += REQUIRED_VITALS_LONG
                elif not any(f in confirmed for f in WIDE_VITAL_FIELDS if not f.startswith("unit:")):
                    problems.append(f"{site}/vitals: wide layout but no confirmed measure column")
            for r in req:
                alts = r if isinstance(r, tuple) else (r,)
                if any(a in confirmed or a in consts for a in alts):
                    continue
                hint = ""
                for a in alts:
                    if a in proposed:
                        col, v = proposed[a]
                        hint = (f" (proposed: column {col!r}, confidence {v.get('confidence')}, "
                                f"status {v.get('status')})")
                problems.append(f"{site}/{table}: required field {' or '.join(alts)} has no confirmed mapping{hint}")
    if problems:
        raise ColumnMapError("column map is not ready; confirm these in config/column_map.yaml "
                             "(nothing is guessed silently):\n  - " + "\n  - ".join(problems))


def load_column_map(path=COLUMN_MAP_PATH, auto_confirm: bool = False) -> ColumnMap:
    """Load and validate a column map (path or dict). Raises ColumnMapError listing every REQUIRED contract
    field without a confirmed mapping. auto_confirm=True (synthetic tests / demo ONLY, logged) treats every
    proposal as confirmed."""
    if isinstance(path, ColumnMap):
        data = path.data
    elif isinstance(path, dict):
        data = path
    else:
        p = Path(path)
        if not p.exists():
            raise ColumnMapError(f"column map not found: {p}. Run: python -m ma685.normalize suggest-columns <dir>")
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not data.get("sources"):
        raise ColumnMapError("column map has no sources; run suggest-columns and confirm the proposals")
    if auto_confirm:
        log.warning("column map: auto_confirm=True -> proposals treated as confirmed (synthetic/demo ONLY)")
        import copy
        data = copy.deepcopy(data)
        for tables in data["sources"].values():
            for entry in (tables or {}).values():
                for v in (entry.get("columns") or {}).values():
                    if isinstance(v, dict) and v.get("field") and v.get("status") == "proposed":
                        v["status"] = "confirmed"
                        v["confirmed_by"] = "auto_confirm (synthetic/demo only)"
    cm = ColumnMap(data, auto_confirmed=auto_confirm)
    _validate(cm)
    return cm
