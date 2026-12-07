"""Single source of truth for the data contract.

Everything else is generated from or checked against this file:
- ``schemas.py`` builds pandera schemas from it.
- ``docs/data_contract.md`` is generated from it (``python -m ma685 export-contract``).
- The synthetic generator and the adapters must produce tables that match it.

Conventions
-----------
* Tidy/long tables. One row per patient, encounter, measurement, code, etc.
* All timestamps are timezone-naive, in ONE local time zone (the adapter converts).
* Every table that feeds features has a ``known_time`` rule (see ``timing.py``): the time at which a
  row became available to a clinician or system. The leakage guard filters on ``known_time``.
* Missing categorical values use the explicit level ``unknown`` where the field is not nullable.

ASSUMPTION: field names and vocabularies are our design, not the real source's. The real-data
adapter maps source columns and codes onto them.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Field:
    name: str
    dtype: str  # one of: str, int, float, bool, datetime
    description: str
    nullable: bool = False
    units: str | None = None
    allowed: tuple | None = None  # allowed values for categoricals
    value_range: tuple[float, float] | None = None  # inclusive physical range for contract checks
    unique: bool = False


@dataclass(frozen=True)
class Table:
    name: str
    group: str  # input variable group (1-7) from the project brief
    description: str
    fields: tuple[Field, ...]
    known_time_rule: str  # human-readable; implemented in timing.py
    primary_key: tuple[str, ...] = ()
    label_only: tuple[str, ...] = field(default_factory=tuple)  # columns that must never become features

    def field_names(self) -> list[str]:
        return [f.name for f in self.fields]


SEX = ("female", "male", "other", "unknown")
RACE = ("white", "black", "asian", "other", "unknown")
ETHNICITY = ("hispanic", "not_hispanic", "unknown")
LANGUAGE = ("english", "spanish", "other", "unknown")
INSURANCE = ("medicare", "medicaid", "private", "self_pay", "other", "unknown")
MARITAL = ("single", "married", "divorced", "widowed", "unknown")

ENCOUNTER_TYPES = ("ed", "inpatient", "outpatient")
CHIEF_COMPLAINTS = (
    "chest_pain", "dyspnea", "abdominal_pain", "fever", "fall_injury",
    "altered_mental_status", "weakness", "other", "unknown",
)
ED_DISPOSITIONS = ("admitted", "discharged", "transferred", "left_without_being_seen", "died", "other")
DISCHARGE_DISPOSITIONS = ("home", "home_health", "snf", "rehab", "ama", "transfer", "hospice", "died", "other")
ADMISSION_TYPES = ("emergency", "urgent", "elective", "other")

LAB_CODES = (
    "wbc", "hgb", "plt", "sodium", "potassium", "bicarbonate", "bun", "creatinine",
    "glucose", "lactate", "troponin", "albumin",
)
LAB_CONTEXTS = ("triage", "ordered", "outpatient")
ABNORMAL_FLAGS = ("low", "normal", "high", "critical")

VITAL_MEASURES = ("hr", "sbp", "dbp", "rr", "spo2", "temp", "pain")
VITAL_SOURCES = ("triage", "repeat")

DRUG_CLASSES = (
    "anticoagulant", "antiplatelet", "insulin", "oral_hypoglycemic", "opioid", "benzodiazepine",
    "antipsychotic", "antidepressant", "diuretic", "beta_blocker", "ace_arb", "statin",
    "corticosteroid", "immunosuppressant", "antibiotic", "bronchodilator", "ppi", "other",
)
MED_SOURCES = ("home", "ordered", "administered", "discharge")

ALLERGEN_TYPES = ("drug", "food", "environmental", "other")
SEVERITIES = ("mild", "moderate", "severe", "unknown")

COMPLICATIONS = (
    "aki", "sepsis", "fall", "pressure_injury", "vte", "delirium", "cdiff",
    "surgical_site_infection", "adverse_drug_event", "other",
)

PID = Field("patient_id", "str", "Stable pseudonymous patient identifier.")
EID = Field("encounter_id", "str", "Encounter identifier (ED visit, admission, or outpatient visit).")
EID_NULLABLE = Field("encounter_id", "str", "Encounter the row belongs to, if any.", nullable=True)

TABLES: dict[str, Table] = {
    "patients": Table(
        name="patients", group="1. Demographics",
        description="One row per patient. Static demographics. Values as recorded most recently.",
        primary_key=("patient_id",),
        known_time_rule="Treated as known at every cutoff (static). ASSUMPTION: demographics are not "
                        "back-filled from later encounters in a way that encodes outcomes.",
        label_only=("death_time",),
        fields=(
            Field("patient_id", "str", "Stable pseudonymous patient identifier.", unique=True),
            Field("birth_date", "datetime", "Date of birth (may be shifted for de-identification).", nullable=True),
            Field("sex", "str", "Administrative sex.", allowed=SEX),
            Field("race", "str", "Self-reported race (collapsed).", allowed=RACE),
            Field("ethnicity", "str", "Self-reported ethnicity.", allowed=ETHNICITY),
            Field("language", "str", "Preferred language.", allowed=LANGUAGE),
            Field("insurance", "str", "Primary payer.", allowed=INSURANCE),
            Field("marital_status", "str", "Marital status.", allowed=MARITAL),
            Field("death_time", "datetime", "Date/time of death if known. LABEL/CENSORING ONLY.", nullable=True),
        ),
    ),
    "encounters": Table(
        name="encounters", group="7. Prior visits (and index events)",
        description="One row per encounter. ED visits, inpatient admissions, outpatient visits. "
                    "Index events for both tasks come from this table. Prior-visit features are "
                    "derived from it.",
        primary_key=("encounter_id",),
        known_time_rule="As a PRIOR visit: known at end_time (the visit is counted once it is "
                        "finished). For the CURRENT visit, triage fields are known at triage_time "
                        "and all other fields are known at end_time.",
        # Per-task denylists (e.g. ed_disposition for the ED task) live in config/tasks.yaml.
        fields=(
            Field("encounter_id", "str", EID.description, unique=True),
            PID,
            Field("encounter_type", "str", "Encounter type.", allowed=ENCOUNTER_TYPES),
            Field("start_time", "datetime", "ED arrival, admission time, or outpatient visit time."),
            Field("end_time", "datetime", "ED departure or hospital discharge. Null if still open.", nullable=True),
            Field("triage_time", "datetime", "ED triage completion time (ED only).", nullable=True),
            Field("acuity", "int", "Emergency Severity Index, 1 = most urgent (ED only).", nullable=True,
                  units="ESI level", value_range=(1, 5)),
            Field("chief_complaint", "str", "Chief complaint, mapped to a small vocabulary (ED only).",
                  nullable=True, allowed=CHIEF_COMPLAINTS),
            Field("ed_disposition", "str", "ED disposition (ED only). LABEL for ed_admit_triage.",
                  nullable=True, allowed=ED_DISPOSITIONS),
            Field("admission_type", "str", "Admission type (inpatient only). 'elective' = planned.",
                  nullable=True, allowed=ADMISSION_TYPES),
            Field("discharge_disposition", "str", "Discharge disposition (inpatient only).",
                  nullable=True, allowed=DISCHARGE_DISPOSITIONS),
            Field("linked_ed_encounter_id", "str", "ED visit this admission came from (inpatient only).",
                  nullable=True),
        ),
    ),
    "diagnoses": Table(
        name="diagnoses", group="2. Diagnoses",
        description="One row per coded diagnosis per encounter.",
        primary_key=("encounter_id", "icd_code"),
        known_time_rule="recorded_time if present, else the encounter end_time, plus a configurable "
                        "coding_lag (ASSUMPTION: final billing codes are assigned after discharge; "
                        "default lag 0 days, review with real data).",
        fields=(
            PID, EID,
            Field("icd_code", "str", "ICD code without dot, upper case (e.g. I509)."),
            Field("icd_version", "int", "ICD version.", allowed=(9, 10)),
            Field("seq_num", "int", "Diagnosis sequence; 1 = principal.", nullable=True, value_range=(1, 99)),
            Field("recorded_time", "datetime", "When the code was entered, if known.", nullable=True),
        ),
    ),
    "labs": Table(
        name="labs", group="3. Lab results",
        description="One row per lab result. Includes triage (point-of-care or protocol) labs and "
                    "labs ordered later in the visit. Order, collect and result times are all kept "
                    "because the leakage guard needs result_time.",
        known_time_rule="result_time. A lab ORDERED before the cutoff but RESULTED after it is NOT "
                        "available. Rows with a missing result_time are dropped from features.",
        fields=(
            PID, EID_NULLABLE,
            Field("lab_code", "str", "Harmonized lab code.", allowed=LAB_CODES),
            Field("loinc", "str", "LOINC code if available.", nullable=True),
            Field("value", "float", "Numeric result in the contract unit (see units).", nullable=True),
            Field("unit", "str", "Unit after harmonization. Contract units: wbc 10^3/uL, hgb g/dL, "
                                 "plt 10^3/uL, sodium/potassium/bicarbonate mmol/L, bun mg/dL, "
                                 "creatinine mg/dL, glucose mg/dL, lactate mmol/L, troponin ng/L, "
                                 "albumin g/dL."),
            Field("ref_low", "float", "Lower reference limit.", nullable=True),
            Field("ref_high", "float", "Upper reference limit.", nullable=True),
            Field("abnormal_flag", "str", "Source abnormal flag.", nullable=True, allowed=ABNORMAL_FLAGS),
            Field("lab_context", "str", "triage = drawn under a triage protocol, ordered = ordered "
                                        "later by a clinician, outpatient = outside an ED/inpatient visit.",
                  allowed=LAB_CONTEXTS),
            Field("order_time", "datetime", "When the lab was ordered.", nullable=True),
            Field("collect_time", "datetime", "Specimen collection time.", nullable=True),
            Field("result_time", "datetime", "When the result was available. KNOWN TIME.", nullable=True),
        ),
    ),
    "vitals": Table(
        name="vitals", group="4. Vital signs",
        description="One row per vital-sign measurement.",
        known_time_rule="charttime.",
        fields=(
            PID, EID,
            Field("measure", "str", "Vital sign.", allowed=VITAL_MEASURES),
            Field("value", "float", "Value in contract units: hr /min, sbp/dbp mmHg, rr /min, spo2 %, "
                                    "temp degC, pain 0-10.", nullable=True),
            Field("unit", "str", "Unit after harmonization."),
            Field("source", "str", "triage = taken at triage. repeat = later in the visit.", allowed=VITAL_SOURCES),
            Field("charttime", "datetime", "Measurement time. KNOWN TIME.", nullable=True),
        ),
    ),
    "medications": Table(
        name="medications", group="5. Medications",
        description="One row per medication record. home = pre-admission med list or reconciliation. "
                    "ordered/administered = during the encounter. discharge = discharge prescriptions.",
        known_time_rule="recorded_time (when the record was entered, not the start of therapy).",
        fields=(
            PID, EID_NULLABLE,
            Field("drug_name", "str", "Generic drug name, lower case."),
            Field("drug_class", "str", "Therapeutic class (harmonized).", allowed=DRUG_CLASSES),
            Field("source", "str", "Record type.", allowed=MED_SOURCES),
            Field("start_time", "datetime", "Therapy start, if known.", nullable=True),
            Field("end_time", "datetime", "Therapy end, if known.", nullable=True),
            Field("recorded_time", "datetime", "When the record was entered. KNOWN TIME.", nullable=True),
        ),
    ),
    "allergies": Table(
        name="allergies", group="6. Allergies and prior complications",
        description="One row per documented allergy.",
        known_time_rule="recorded_time.",
        fields=(
            PID,
            Field("allergen", "str", "Allergen name, lower case."),
            Field("allergen_type", "str", "Allergen category.", allowed=ALLERGEN_TYPES),
            Field("reaction", "str", "Reaction text, if recorded.", nullable=True),
            Field("severity", "str", "Severity.", allowed=SEVERITIES),
            Field("recorded_time", "datetime", "When documented. KNOWN TIME.", nullable=True),
        ),
    ),
    "complications": Table(
        name="complications", group="6. Allergies and prior complications",
        description="One row per documented complication or adverse event during an encounter.",
        known_time_rule="recorded_time.",
        fields=(
            PID, EID,
            Field("complication", "str", "Complication category.", allowed=COMPLICATIONS),
            Field("recorded_time", "datetime", "When documented. KNOWN TIME.", nullable=True),
        ),
    ),
}
