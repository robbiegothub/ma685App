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
    "altered_mental_status", "weakness",
    # added in round 2 so the diagnosis-check targets have a plausible presenting complaint
    "syncope", "urinary_symptoms", "skin_infection", "gi_bleeding", "nausea_vomiting", "hyperglycemia",
    "other", "unknown",
)
ED_DISPOSITIONS = ("admitted", "discharged", "transferred", "left_without_being_seen", "died", "other")
DISCHARGE_DISPOSITIONS = ("home", "home_health", "snf", "rehab", "ama", "transfer", "hospice", "died", "other")
ADMISSION_TYPES = ("emergency", "urgent", "elective", "other")

LAB_CODES = (
    "wbc", "hgb", "plt", "sodium", "potassium", "bicarbonate", "bun", "creatinine",
    "glucose", "lactate", "troponin", "albumin",
    # added in round 2 to separate the diagnosis-check targets
    "bnp", "d_dimer", "lipase", "bilirubin", "inr",
)
LAB_CONTEXTS = ("triage", "ordered", "outpatient")
ABNORMAL_FLAGS = ("low", "normal", "high", "critical")

VITAL_MEASURES = ("hr", "sbp", "dbp", "rr", "spo2", "temp", "pain", "weight")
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

# Role of a diagnosis row (round 2). The diagnosis-check task compares the INITIAL diagnosis of an ED
# visit (what the RN checks) with the confirmed FINAL principal diagnosis (ground truth).
DX_ROLES = ("initial", "final_principal", "final_secondary", "problem_list")

# Normalization provenance statuses (see PROVENANCE below).
PROVENANCE_STATUSES = ("auto", "review", "unmapped", "rejected", "confirmed")

ROW_ID = Field("row_id", "str", "Stable row identifier assigned by the adapter/normalizer; links the row to "
                                "its normalization provenance. Unique within the table when present.",
               nullable=True)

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
            ROW_ID,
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
            ROW_ID,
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
        description="One row per diagnosis. dx_role says what it is: the INITIAL (working) diagnosis "
                    "given during an ED visit, the FINAL principal/secondary diagnosis of an encounter, "
                    "or a PROBLEM_LIST (history) entry. Free text is kept in dx_text; the normalizer "
                    "fills icd_code/concept_id/dx_group from the vocabulary (data/vocab/diagnoses.csv).",
        primary_key=("row_id",),
        known_time_rule="recorded_time if present, else the encounter end_time, plus a configurable "
                        "coding_lag (ASSUMPTION: final billing codes are assigned after discharge; "
                        "default lag 0 days, review with real data). Diagnoses of the INDEX encounter "
                        "(any role) are never features for any task; for dx_check they are the target "
                        "(final) and the thing being checked (initial).",
        fields=(
            ROW_ID, PID, EID_NULLABLE,
            Field("dx_role", "str", "initial | final_principal | final_secondary | problem_list.", allowed=DX_ROLES),
            Field("dx_text", "str", "Diagnosis as written in the source (raw text), if any.", nullable=True),
            Field("concept_id", "str", "Vocabulary concept (data/vocab/diagnoses.csv), if matched.", nullable=True),
            Field("dx_group", "str", "Modeling group of the concept (e.g. chronic_liver_disease), if matched.",
                  nullable=True),
            Field("icd_code", "str", "ICD code without dot, upper case (e.g. I509). Null if the text could not "
                                     "be coded (it is then in the review queue).", nullable=True),
            Field("icd_version", "int", "ICD version.", allowed=(9, 10), nullable=True),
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
            ROW_ID,
            PID, EID_NULLABLE,
            Field("lab_code", "str", "Harmonized lab code.", allowed=LAB_CODES),
            Field("loinc", "str", "LOINC code if available.", nullable=True),
            Field("value", "float", "Numeric result in the contract unit (see units).", nullable=True),
            Field("unit", "str", "Unit after harmonization. Contract units: wbc 10^3/uL, hgb g/dL, "
                                 "plt 10^3/uL, sodium/potassium/bicarbonate mmol/L, bun mg/dL, "
                                 "creatinine mg/dL, glucose mg/dL, lactate mmol/L, troponin ng/L, "
                                 "albumin g/dL, bnp pg/mL, d_dimer ng/mL FEU, lipase U/L, "
                                 "bilirubin mg/dL (total), inr ratio."),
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
            ROW_ID,
            PID, EID,
            Field("measure", "str", "Vital sign.", allowed=VITAL_MEASURES),
            Field("value", "float", "Value in contract units: hr /min, sbp/dbp mmHg, rr /min, spo2 %, "
                                    "temp degC, pain 0-10, weight kg.", nullable=True),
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
            ROW_ID,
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
            ROW_ID,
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
            ROW_ID,
            PID, EID_NULLABLE,  # null = a prior complication not tied to a known encounter (round 2)
            Field("complication", "str", "Complication category.", allowed=COMPLICATIONS),
            Field("recorded_time", "datetime", "When documented. KNOWN TIME.", nullable=True),
        ),
    ),
}

# --------------------------------------------------------------------------------------------------
# Normalization provenance (round 2). Not one of the 8 clinical tables: it records, for every field
# the normalizer touched, the raw value, the normalized value, how it was matched and how sure we are.
# Every cleaning decision is traceable (and reversible) through (table, row_id, field).
# --------------------------------------------------------------------------------------------------
PROVENANCE = Table(
    name="provenance", group="Normalization provenance",
    description="One row per normalized field value. status: auto = accepted automatically "
                "(confidence >= auto threshold); review = sent to the review queue (kept, used with a "
                "warning); unmapped = no candidate found (kept as raw text, not used as a coded value); "
                "rejected = reviewer rejected the match; confirmed = reviewer confirmed it.",
    known_time_rule="Not a feature table.",
    primary_key=("table", "row_id", "field"),
    fields=(
        Field("table", "str", "Contract table the value belongs to."),
        Field("row_id", "str", "row_id of the normalized row."),
        Field("field", "str", "Contract field name."),
        Field("raw_value", "str", "Value as it appeared in the source (stringified).", nullable=True),
        Field("normalized_value", "str", "Value written to the contract table (stringified).", nullable=True),
        Field("method", "str", "How it was normalized, e.g. exact, abbreviation, synonym, icd_pattern, fuzzy, "
                               "unit_conversion, date_format:%m/%d/%Y, bp_split, censored, column_map."),
        Field("confidence", "float", "0-1 match confidence.", value_range=(0.0, 1.0)),
        Field("status", "str", "Decision status.", allowed=PROVENANCE_STATUSES),
        Field("source", "str", "Source/site and raw column the value came from.", nullable=True),
    ),
)

# Label definitions rendered into docs/data_contract.md.
LABEL_DEFINITIONS = """
### dx_check (primary task, round 2): does the chart support the proposed diagnosis?
- **Index event:** an adult ED visit with an INITIAL diagnosis (`diagnoses.dx_role = initial`; the row with the
  lowest `seq_num`, a missing `seq_num` counts as 1).
- **Proposed diagnosis:** that initial diagnosis, mapped to its modeling group (`dx_group`). It is NEVER a
  model input. It is only compared with the model output.
- **Cutoff (when the RN checks):** the initial diagnosis `recorded_time`. Features use rows with
  `known_time < cutoff` (strict).
- **Ground truth ("confirmed final diagnosis"):** if the visit led to an admission
  (`encounters.linked_ed_encounter_id`), the admission's `final_principal` diagnosis; otherwise the ED
  visit's own `final_principal` diagnosis. If an admitted visit's admission has no final principal
  diagnosis, the ED final principal is used. Mapped to `dx_group`, then to one of the N target classes in
  `config/diagnosis_targets.yaml` or `other`.
- **Excluded:** died in the ED, left without being seen, no final principal diagnosis on either the
  admission or the ED visit, no initial diagnosis, or an initial diagnosis without a `recorded_time`.
- **App vs training cutoff:** in training the cutoff is the initial diagnosis time; in the app it is
  `check_time` (default: now). RN-entered rows without a time are treated as known just before `check_time`
  (provenance method `assumed_time`), so they are used rather than silently dropped. Exception: history
  (problem-list) items without a date are assumed to predate the visit and are flagged for review.
- **RN entry uses the training timing rules** (`normalize/record.py`): a known-time value given as a date
  only counts as the end of that day (23:59:59), as in `quality/clean.py`; labs and non-home medications
  dated before arrival are previous data (prior visit or no encounter), not this visit's values; medications
  ordered, given or prescribed during this visit are not used (treatment follows the working diagnosis); a
  history item in the proposed diagnosis group is used only if dated before this visit; a prior visit on the
  same day as this visit is not used. A proposal with negation, rule-out, history or conflicting wording, or
  naming more than one diagnosis, gets no agreement level until confirmed.
- **Cutoff sanity:** the initial diagnosis time must fall inside the ED visit [arrival, departure]; a
  date-only initial time (no clock time) is not usable as a cutoff and the visit is excluded.
- **Problem-list rows recorded at or after ED arrival** are not features for dx_check (they can echo the
  working diagnosis).
- **Unmappable finals:** a final diagnosis that cannot be mapped to a group (no usable code or text match)
  is skipped; an admitted visit then falls back to the ED final; if neither maps, the visit is excluded.
- **Never features:** any diagnosis row of the index ED visit or its linked admission (initial, final,
  secondary, or problem-list rows attached to those encounters), whatever its timestamp says.
- **ASSUMPTION / label noise:** final diagnoses reflect coding practice and later information; they are
  "confirmed final diagnosis", not ground-truth disease. Initial and final groups disagree in roughly
  15-25% of ED visits (the synthetic generator uses about 20%). Agreement is reported among IN-SCOPE
  visits (proposed group is a modeled class), with the out-of-scope share reported separately.

### ed_admit_triage and readmit30_discharge (secondary tasks, round 1)
See `config/tasks.yaml`: ED disposition = admitted at triage + 60 min; unplanned (non-elective)
readmission within 30 days of discharge.
"""
