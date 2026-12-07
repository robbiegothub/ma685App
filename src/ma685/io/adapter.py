"""Source adapters: map any source onto the 8 contract tables, then run the quality layer.

    tables, report = load_raw("synthetic")                 # clean synthetic, strict validation
    tables, report = load_raw("synthetic", dirty=True)     # rough synthetic, lenient cleaning
    tables, report = load_raw("raw", path=<extract dir>, column_map="config/column_map.yaml")
    tables, report = load_raw("synthetic_messy", path="data/synthetic/output_messy")
    tables, report = load_raw("real")                      # raw extract in $MA685_DATA_DIR

"raw", "synthetic_messy" and "real" go through the normalization layer (ma685.normalize.normalize_extract)
and then quality.clean(strict=False). Their report is a ``NormalizedQualityReport``: a QualityReport whose
``write(out)`` also writes provenance.parquet, review_queue.csv and normalization_report.{json,md}; the
NormalizedLoad is available as ``report.normalization``.

Model code reads ONLY the tables returned here. When real data arrives, only this file changes.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

import pandas as pd

from ..contract.spec import TABLES
from ..quality import QualityReport, clean

SOURCES = ("synthetic", "real", "mimic_demo", "raw", "synthetic_messy")
log = logging.getLogger(__name__)


def load_raw(source: str = "synthetic", strict: bool | None = None,
             **kw) -> tuple[dict[str, pd.DataFrame], QualityReport]:
    """Load a source as contract tables and return ``(tables, quality_report)``.

    source="synthetic": kw ``n_patients``, ``seed``, ``start``, ``end``, ``dirty`` are passed to the
        generator; ``path`` overrides the parquet folder (default data/synthetic/output). Parquet is
        read only when its manifest.json matches the requested parameters, else data are generated
        in memory. ``strict`` defaults to True for clean data and False for ``dirty=True``.
    source="raw": kw ``path`` (raw extract dir: one folder per site, docs/raw_sources.md), ``column_map``
        (YAML path, default config/column_map.yaml; must be human-confirmed), ``date_format_hint``
        ('MDY'|'DMY'), ``auto_confirm`` (synthetic/demo ONLY). normalize -> quality.clean(strict=False).
    source="synthetic_messy": like "raw" for a messy synthetic extract (``path``, default
        data/synthetic/output_messy). Without a column_map the proposals are auto-confirmed (logged and
        flagged in the report; synthetic only). The truth/ folder is never read here.
    source="real": the raw extract in env var MA685_DATA_DIR with the confirmed config/column_map.yaml.
    source="mimic_demo": MIMIC-IV / MIMIC-IV-ED demo mapping (not implemented yet).
    """
    if source == "synthetic":
        return _load_synthetic(strict, **kw)
    if source == "real":
        return _load_real(strict, **kw)
    if source == "mimic_demo":
        return _load_mimic_demo(strict, **kw)
    if source == "raw":
        return _load_normalized(strict, **kw)
    if source == "synthetic_messy":
        kw.setdefault("path", Path(__file__).resolve().parents[3] / "data" / "synthetic" / "output_messy")
        if kw.get("column_map") is None:
            kw.setdefault("auto_confirm", True)
        return _load_normalized(strict, **kw)
    raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")


# ------------------------------------------------------------------------------------------------
@dataclass
class NormalizedQualityReport(QualityReport):
    """QualityReport of the contract-level cleaner plus the normalization outputs of the load."""
    normalization: object = field(default=None, repr=False)   # ma685.normalize.NormalizedLoad

    def write(self, out_dir: str | Path) -> Path:
        path = super().write(out_dir)
        if self.normalization is not None:
            self.normalization.write(out_dir)
        return path

    def to_dict(self) -> dict:
        d = super().to_dict()
        if self.normalization is not None:
            n = self.normalization
            d["normalization"] = {"rows_out": n.report.rows_out,
                                  "rows_quarantined": {t: dict(c) for t, c in n.report.quarantine_counts.items()},
                                  "review_queue_rows": int(len(n.review_queue)),
                                  "auto_confirmed_columns": n.report.auto_confirmed_columns}
        return d


def _load_normalized(strict: bool | None, path=None, column_map=None, date_format_hint=None,
                     auto_confirm: bool = False, **kw) -> tuple[dict[str, pd.DataFrame], QualityReport]:
    from ..normalize import normalize_extract

    if kw:
        raise TypeError(f"unexpected arguments for a raw source: {sorted(kw)}")
    if path is None:
        raise ValueError("source='raw' needs path=<raw extract dir>")
    if auto_confirm:
        log.warning("auto_confirm=True: column map proposals are used without human confirmation "
                    "(synthetic/demo only)")
    load = normalize_extract(path, column_map, date_format_hint=date_format_hint, auto_confirm=auto_confirm)
    tables, q = clean(dict(load.tables), strict=bool(strict) if strict is not None else False)
    rep = NormalizedQualityReport(**{f.name: getattr(q, f.name) for f in fields(QualityReport)},
                                  normalization=load)
    return tables, rep


# ------------------------------------------------------------------------------------------------
def _load_synthetic(strict: bool | None, **kw) -> tuple[dict[str, pd.DataFrame], QualityReport]:
    from . import synthetic

    path = Path(kw.pop("path", synthetic.DEFAULT_OUT))
    params = {"n_patients": 5000, "seed": 685, "start": "2019-01-01", "end": "2024-12-31", "dirty": False}
    unknown = set(kw) - set(params)
    if unknown:
        raise TypeError(f"unexpected arguments for source='synthetic': {sorted(unknown)}")
    params.update(kw)
    params = {"n_patients": int(params["n_patients"]), "seed": int(params["seed"]),
              "start": str(params["start"]), "end": str(params["end"]), "dirty": bool(params["dirty"])}
    if strict is None:
        strict = not params["dirty"]
    tables = _read_parquet_if_matching(path, params)
    if tables is None:
        tables = synthetic.generate(**params)
    return clean(dict(tables), strict=strict)


def _read_parquet_if_matching(path: Path, params: dict) -> dict[str, pd.DataFrame] | None:
    manifest = path / "manifest.json"
    if not manifest.exists() or not all((path / f"{n}.parquet").exists() for n in TABLES):
        return None
    try:
        saved = json.loads(manifest.read_text(encoding="utf-8")).get("params", {})
    except (OSError, json.JSONDecodeError):
        return None
    if any(saved.get(k) != v for k, v in params.items()):
        return None
    return {n: pd.read_parquet(path / f"{n}.parquet") for n in TABLES}


# ------------------------------------------------------------------------------------------------
REAL_DATA_ENV = "MA685_DATA_DIR"

# Skeleton of the column/code mapping step for the real extract. Fill in source names when the
# data dictionary arrives; every unmapped source column is dropped (and counted) by the cleaner.
REAL_COLUMN_MAP: dict[str, dict[str, str]] = {
    # contract table: {source column: contract column}
    "patients": {"<MRN_HASH>": "patient_id", "<DOB>": "birth_date", "<SEX>": "sex", "<RACE>": "race",
                 "<ETHNICITY>": "ethnicity", "<LANGUAGE>": "language", "<PAYER>": "insurance",
                 "<MARITAL>": "marital_status", "<DEATH_DTTM>": "death_time"},
    "encounters": {"<CSN>": "encounter_id", "<MRN_HASH>": "patient_id", "<ENC_TYPE>": "encounter_type",
                   "<ADMIT_DTTM>": "start_time", "<DISCH_DTTM>": "end_time", "<TRIAGE_DTTM>": "triage_time",
                   "<ESI>": "acuity", "<CHIEF_COMPLAINT>": "chief_complaint", "<ED_DISPO>": "ed_disposition",
                   "<ADMIT_TYPE>": "admission_type", "<DISCH_DISPO>": "discharge_disposition",
                   "<ED_CSN>": "linked_ed_encounter_id"},
    "labs": {"<COMPONENT>": "lab_code", "<LOINC>": "loinc", "<ORD_NUM_VALUE>": "value",
             "<REFERENCE_UNIT>": "unit", "<ORDER_DTTM>": "order_time", "<SPECIMN_TAKEN_DTTM>": "collect_time",
             "<RESULT_DTTM>": "result_time"},
    # ... vitals, medications, allergies, complications, diagnoses likewise
}
# Source code -> contract code maps (lab components, drug classes, complaint text) also go here;
# the cleaner's vocabulary synonyms (ma685.quality.rules.SYNONYMS) catch common spelling variants.


def _load_real(strict: bool | None, **kw) -> tuple[dict[str, pd.DataFrame], QualityReport]:
    """Real extract adapter (stub).

    Steps to implement, in order:
      1. Read raw files from ``os.environ["MA685_DATA_DIR"]`` (outside the repo; see DATA_HANDLING.md).
      2. Rename columns with ``REAL_COLUMN_MAP``; map source codes to contract vocabularies
         (lab components -> lab_code, med classes -> drug_class, ED complaint text -> chief_complaint).
      3. Convert timestamps to ONE tz-naive local time zone; keep order/collect/result times for labs.
      4. Derive ``lab_context`` (triage protocol vs clinician-ordered vs outpatient) and vital ``source``.
      5. Pseudonymize ids (salted hash) if the extract carries MRNs.
      6. ``return clean(tables, strict=False if strict is None else strict)``.
    """
    data_dir = os.environ.get(REAL_DATA_ENV)
    if data_dir and Path(data_dir).is_dir():
        # Round 2: the real extract goes through the normalization layer with the HUMAN-CONFIRMED column map
        # (config/column_map.yaml); never auto-confirmed.
        kw.pop("auto_confirm", None)
        return _load_normalized(strict, path=data_dir, column_map=kw.pop("column_map", None),
                                date_format_hint=kw.pop("date_format_hint", None), **kw)
    where = f"{REAL_DATA_ENV}={data_dir!r}" if data_dir else f"{REAL_DATA_ENV} is not set"
    raise NotImplementedError(
        "source='real' is not implemented yet (" + where + "). Implement ma685.io.adapter._load_real: "
        "read the extract from MA685_DATA_DIR, rename columns via REAL_COLUMN_MAP, map codes to the "
        "contract vocabularies, convert timestamps to one tz-naive local zone, derive lab_context and "
        "vital source, then call ma685.quality.clean(tables, strict=False). Never copy real data into "
        "the repo (DATA_HANDLING.md)."
    )


def _load_mimic_demo(strict: bool | None, **kw) -> tuple[dict[str, pd.DataFrame], QualityReport]:
    """MIMIC-IV demo + MIMIC-IV-ED demo adapter (stub; nothing is downloaded by this code).

    Planned mapping (MIMIC module.table -> contract table):

    * hosp.patients (subject_id, gender, anchor_age, anchor_year, dod) -> ``patients``. birth_date is
      approximated as anchor_year - anchor_age (de-identified, shifted); race/insurance/language/
      marital_status come from hosp.admissions (most recent admission). dod -> death_time.
    * hosp.admissions (hadm_id, admittime, dischtime, admission_type, discharge_location,
      hospital_expire_flag) -> ``encounters`` rows with encounter_type="inpatient".
      admission_type: ELECTIVE/SURGICAL SAME DAY ADMISSION -> elective, EW EMER./DIRECT EMER. ->
      emergency, URGENT -> urgent, others -> other. discharge_location -> discharge_disposition
      (HOME, HOME HEALTH CARE, SKILLED NURSING FACILITY, REHAB, AGAINST ADVICE, HOSPICE, DIED, ...).
    * ed.edstays (stay_id, subject_id, hadm_id, intime, outtime, disposition) -> ``encounters`` with
      encounter_type="ed"; disposition ADMITTED -> admitted, HOME -> discharged, LEFT WITHOUT BEING
      SEEN -> left_without_being_seen, TRANSFER -> transferred, EXPIRED -> died. edstays.hadm_id gives
      linked_ed_encounter_id on the admission row.
    * ed.triage (stay_id, temperature, heartrate, resprate, o2sat, sbp, dbp, pain, acuity,
      chiefcomplaint) -> ``vitals`` (source="triage", temperature in degF -> converted by the cleaner)
      plus encounters.acuity and chief_complaint (free text -> vocabulary). ed.triage has NO
      timestamp: use edstays.intime as triage_time (ASSUMPTION; flag in the report).
    * ed.vitalsign (stay_id, charttime, ...) -> ``vitals`` (source="repeat").
    * hosp.labevents (itemid, charttime, storetime, valuenum, valueuom, ref_range_lower/upper, flag)
      -> ``labs``: charttime -> collect_time, storetime -> result_time (KNOWN TIME), itemid ->
      lab_code via d_labitems, order_time unavailable (null). lab_context="ordered" (no triage-protocol
      marker in MIMIC; ASSUMPTION). Rows without hadm_id -> outpatient context / null encounter_id.
    * hosp.diagnoses_icd (hadm_id, seq_num, icd_code, icd_version) and ed.diagnosis (stay_id, seq_num,
      icd_code, icd_version) -> ``diagnoses`` (recorded_time null -> falls back to encounter end).
    * hosp.prescriptions (starttime, stoptime, drug) -> ``medications`` source="ordered";
      ed.medrecon (charttime, name, etccode) -> source="home", recorded_time=charttime;
      ed.pyxis (charttime, name) -> source="administered". drug_class from a name/ETC map.
    * allergies: MIMIC-IV has NO allergy table -> ``empty_table("allergies")`` (count in report).
    * complications: none directly; could be derived from hospital-acquired ICD codes (POA not
      available) -> empty table for now.
    """
    raise NotImplementedError(
        "source='mimic_demo' is not implemented yet. See the docstring of "
        "ma685.io.adapter._load_mimic_demo for the MIMIC-IV/MIMIC-IV-ED demo -> contract mapping. "
        "Download the demo yourself (PhysioNet terms apply) and point MA685_DATA_DIR at it."
    )
