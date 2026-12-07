"""Pydantic v2 models: the JSON contract between the HTTP API and the front end.

Row models inside ``PatientRecord`` are GENERATED from ``ma685.contract.spec.TABLES`` so their field
names, nullability, ranges and vocabularies (``Literal`` types) can never drift from the data
contract. ``docs/api_schemas/*.json`` is generated from this module (``python -m ma685 export-schemas``)
and a test fails if it is stale.

Research prototype, not for clinical use.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, NaiveDatetime, create_model, model_validator

from ..contract.spec import TABLES
from ..contract.spec import Field as SpecField
from .service import ALL_TASKS, DX_TASK, MODELS, TASKS

if TYPE_CHECKING:  # pragma: no cover
    import pandas as pd

TaskName = Literal[TASKS]  # type: ignore[valid-type]
#: Tasks /models can list: the binary tasks plus dx_check (round 2). /predict and /explain stay binary-only.
ModelTaskName = Literal[ALL_TASKS]  # type: ignore[valid-type]
ModelName = Literal[MODELS]  # type: ignore[valid-type]
RiskCategory = Literal["low", "moderate", "high"]

#: Prediction delay after the index time, per task. ED: triage + 60 min. Readmission: at discharge.
CUTOFF_OFFSET: dict[str, timedelta] = {
    "ed_admit_triage": timedelta(minutes=60),
    "readmit30_discharge": timedelta(0),
}
#: encounter_type the current (index) encounter must have, per task.
INDEX_ENCOUNTER_TYPE: dict[str, str] = {"ed_admit_triage": "ed", "readmit30_discharge": "inpatient"}
#: Lower edge of the "moderate" band as a fraction of the decision threshold.
MODERATE_FRACTION = 0.5

#: PatientRecord list fields that are filtered by the as-of cutoff (keys of n_rows_ignored_after_cutoff).
CUTOFF_FILTERED_GROUPS = (
    "prior_encounters", "diagnoses", "labs", "vitals", "medications", "allergies", "complications",
)
FeatureGroup = Literal[CUTOFF_FILTERED_GROUPS]  # type: ignore[valid-type]

#: Placeholder ids the server uses when the client omits them (see PatientRecord.to_contract_tables).
NEW_PATIENT_ID = "__new_patient__"
NEW_ENCOUNTER_ID = "__current__"


def cutoff_for(task: str, index_time: datetime) -> datetime:
    """The as-of cutoff: rows with known_time >= cutoff (or no known_time) are ignored."""
    return index_time + CUTOFF_OFFSET[task]


def risk_category(probability: float, threshold: float) -> str:
    """high if p >= threshold; moderate if MODERATE_FRACTION*threshold <= p < threshold; else low."""
    if probability >= threshold:
        return "high"
    if probability >= MODERATE_FRACTION * threshold:
        return "moderate"
    return "low"


# --------------------------------------------------------------------------------------------------
# Errors a PredictionService may raise; the app maps them to HTTP status codes.
# (Suggested home long-term: api/service.py. Kept here because service.py is owned elsewhere.)
# --------------------------------------------------------------------------------------------------
class NotFoundError(LookupError):
    """Unknown patient, encounter, or (task, model). Mapped to HTTP 404."""


class InvalidInputError(ValueError):
    """Request is schema-valid but cannot be scored (e.g. inconsistent data). Mapped to HTTP 422."""


# --------------------------------------------------------------------------------------------------
# Contract-shaped row models, generated from spec.TABLES
# --------------------------------------------------------------------------------------------------
_PY_TYPES: dict[str, Any] = {"str": str, "int": int, "float": float, "bool": bool, "datetime": NaiveDatetime}
_STRICT = ConfigDict(extra="forbid")


def _annotation(f: SpecField) -> Any:
    if f.allowed is not None:
        return Literal[tuple(f.allowed)]  # type: ignore[valid-type]
    return _PY_TYPES[f.dtype]


def _row_model(model_name: str, table: str, doc: str, *, optional: tuple[str, ...] = (),
               exclude: tuple[str, ...] = (), notes: dict[str, str] | None = None) -> type[BaseModel]:
    """Build a pydantic model mirroring one contract table.

    optional: contract-required fields the API lets the client omit (the server fills them).
    exclude: contract fields not accepted from clients (label/censoring-only columns).
    """
    notes = notes or {}
    t = TABLES[table]
    fields: dict[str, Any] = {}
    for f in t.fields:
        if f.name in exclude:
            continue
        desc = f.description
        if f.units:
            desc += f" Units: {f.units}."
        if f.dtype == "datetime":
            desc += " Timezone-naive local time (ISO 8601 without offset)."
        if f.name in notes:
            desc += " " + notes[f.name]
        kwargs: dict[str, Any] = {"description": desc}
        if f.value_range is not None:
            kwargs["ge"], kwargs["le"] = f.value_range
        ann = _annotation(f)
        if f.nullable or f.name in optional:
            fields[f.name] = (Optional[ann], Field(None, **kwargs))
        else:
            fields[f.name] = (ann, Field(..., **kwargs))
    return create_model(model_name, __config__=_STRICT, __doc__=doc, **fields)


_PID_NOTE = "Optional in the API: the server fills it from demographics.patient_id (or a placeholder)."
_EID_CURRENT_NOTE = ("Optional in the API: null means the row belongs to current_encounter.")

Demographics = _row_model(
    "Demographics", "patients",
    "One `patients`-shaped row. death_time is label-only and not accepted. Static: never cut off.",
    optional=("patient_id",), exclude=TABLES["patients"].label_only,
    notes={"patient_id": "Optional in the API; a placeholder is used when omitted."},
)
EncounterRecord = _row_model(
    "EncounterRecord", "encounters",
    "One `encounters`-shaped row. As a PRIOR encounter it is used only if end_time < cutoff. For the "
    "CURRENT encounter, triage fields count as known at triage_time and all other fields at end_time "
    "(so for the ED task, end_time/ed_disposition/admission fields of the current visit are ignored).",
    optional=("patient_id",),
    notes={"patient_id": _PID_NOTE,
           "encounter_id": "Required for prior_encounters (diagnoses link to it). For current_encounter "
                           "it may be omitted; the server then uses '__current__'."},
)
DiagnosisRecord = _row_model(
    "DiagnosisRecord", "diagnoses",
    "One `diagnoses`-shaped row. known_time = recorded_time, else the end_time of its encounter.",
    optional=("patient_id", "encounter_id"), notes={"patient_id": _PID_NOTE, "encounter_id": _EID_CURRENT_NOTE},
)
LabRecord = _row_model(
    "LabRecord", "labs", "One `labs`-shaped row. known_time = result_time (missing => ignored).",
    optional=("patient_id",), notes={"patient_id": _PID_NOTE},
)
VitalRecord = _row_model(
    "VitalRecord", "vitals", "One `vitals`-shaped row. known_time = charttime (missing => ignored).",
    optional=("patient_id", "encounter_id"), notes={"patient_id": _PID_NOTE, "encounter_id": _EID_CURRENT_NOTE},
)
MedicationRecord = _row_model(
    "MedicationRecord", "medications",
    "One `medications`-shaped row. known_time = recorded_time (missing => ignored).",
    optional=("patient_id",), notes={"patient_id": _PID_NOTE},
)
AllergyRecord = _row_model(
    "AllergyRecord", "allergies", "One `allergies`-shaped row. known_time = recorded_time (missing => ignored).",
    optional=("patient_id",), notes={"patient_id": _PID_NOTE},
)
ComplicationRecord = _row_model(
    "ComplicationRecord", "complications",
    "One `complications`-shaped row. known_time = recorded_time (missing => ignored).",
    optional=("patient_id", "encounter_id"), notes={"patient_id": _PID_NOTE, "encounter_id": _EID_CURRENT_NOTE},
)

_CUTOFF_NOTE = ("The server applies the same as-of cutoff as in training: rows whose known_time is "
                ">= the cutoff, or missing, are ignored and counted in n_rows_ignored_after_cutoff.")


class PatientRecord(BaseModel):
    """New (not-yet-loaded) patient data, shaped like the data contract tables."""

    model_config = _STRICT

    demographics: Demographics = Field(..., description="One patients-shaped row. Static (never cut off).")  # type: ignore[valid-type]
    current_encounter: EncounterRecord = Field(  # type: ignore[valid-type]
        ..., description="The index encounter: encounter_type 'ed' for ed_admit_triage, 'inpatient' "
                         "for readmit30_discharge.")
    prior_encounters: list[EncounterRecord] = Field(  # type: ignore[valid-type]
        default_factory=list, description="Earlier encounters (used if end_time < cutoff). " + _CUTOFF_NOTE)
    diagnoses: list[DiagnosisRecord] = Field(default_factory=list, description=_CUTOFF_NOTE)  # type: ignore[valid-type]
    labs: list[LabRecord] = Field(default_factory=list, description=_CUTOFF_NOTE)  # type: ignore[valid-type]
    vitals: list[VitalRecord] = Field(default_factory=list, description=_CUTOFF_NOTE)  # type: ignore[valid-type]
    medications: list[MedicationRecord] = Field(default_factory=list, description=_CUTOFF_NOTE)  # type: ignore[valid-type]
    allergies: list[AllergyRecord] = Field(default_factory=list, description=_CUTOFF_NOTE)  # type: ignore[valid-type]
    complications: list[ComplicationRecord] = Field(default_factory=list, description=_CUTOFF_NOTE)  # type: ignore[valid-type]

    @model_validator(mode="after")
    def _prior_encounters_have_ids(self) -> "PatientRecord":
        ids = [e.encounter_id for e in self.prior_encounters]
        if any(i is None for i in ids):
            raise ValueError("every prior_encounters item needs an encounter_id")
        cur = self.current_encounter.encounter_id or NEW_ENCOUNTER_ID
        if len(set(ids)) != len(ids) or cur in ids:
            raise ValueError("encounter_id values must be unique across current_encounter and prior_encounters")
        return self

    def to_contract_tables(self, patient_id: str | None = None) -> dict[str, "pd.DataFrame"]:
        """Convert to the 8 contract tables (pandas, contract dtypes and column order).

        Fills patient_id everywhere (argument > demographics.patient_id > '__new_patient__'), fills a
        missing current encounter_id with '__current__', and attributes rows whose encounter_id is null
        in diagnoses/vitals/complications to the current encounter. Does NOT apply the cutoff: run the
        normal known_time + as-of pipeline (contract.timing.add_known_time, then the leakage guard).
        """
        import pandas as pd

        from ..contract.schemas import coerce, empty_table

        pid = patient_id or self.demographics.patient_id or NEW_PATIENT_ID
        cur_eid = self.current_encounter.encounter_id or NEW_ENCOUNTER_ID

        def rows(items: list[BaseModel], current_default: bool) -> list[dict]:
            out = []
            for it in items:
                d = it.model_dump()
                d["patient_id"] = pid
                if current_default and d.get("encounter_id") is None:
                    d["encounter_id"] = cur_eid
                out.append(d)
            return out

        cur = self.current_encounter.model_dump() | {"patient_id": pid, "encounter_id": cur_eid}
        raw = {
            "patients": [self.demographics.model_dump() | {"patient_id": pid, "death_time": None}],
            "encounters": [cur] + rows(self.prior_encounters, False),
            "diagnoses": rows(self.diagnoses, True),
            "labs": rows(self.labs, False),
            "vitals": rows(self.vitals, True),
            "medications": rows(self.medications, False),
            "allergies": rows(self.allergies, False),
            "complications": rows(self.complications, True),
        }
        return {name: coerce(name, pd.DataFrame(r)) if r else empty_table(name) for name, r in raw.items()}


# --------------------------------------------------------------------------------------------------
# Requests and responses
# --------------------------------------------------------------------------------------------------
_BINARY_METRICS = ("auroc", "auprc", "brier", "sensitivity", "specificity")
_DX_NOTE = " dx_check only (null for binary tasks)."


class Metrics(BaseModel):
    """Point estimates on the test_random split (held-out random patients).

    Binary tasks always fill auroc..specificity. dx_check (multi-class) leaves those null and fills
    the dx_check fields instead (see docs/run_outputs.md, v2)."""

    model_config = _STRICT
    auroc: Optional[float] = Field(None, ge=0, le=1, description="Binary tasks: always present.")
    auprc: Optional[float] = Field(None, ge=0, le=1, description="Binary tasks: always present.")
    brier: Optional[float] = Field(None, ge=0, le=1, description="Binary tasks: always present.")
    sensitivity: Optional[float] = Field(None, ge=0, le=1, description="At `threshold`. Binary tasks: always present.")
    specificity: Optional[float] = Field(None, ge=0, le=1, description="At `threshold`. Binary tasks: always present.")
    # dx_check (round 2), additive
    top1_acc: Optional[float] = Field(None, ge=0, le=1, description="Argmax = confirmed final group." + _DX_NOTE)
    top3_acc: Optional[float] = Field(None, ge=0, le=1, description="Final group in the top 3." + _DX_NOTE)
    macro_auroc: Optional[float] = Field(None, ge=0, le=1, description="One-vs-rest, macro average." + _DX_NOTE)
    agreement_auroc: Optional[float] = Field(
        None, ge=0, le=1, description="How well support_probability separates correct from incorrect initial "
                                      "diagnoses." + _DX_NOTE)
    alert_rate_when_correct: Optional[float] = Field(
        None, ge=0, le=1, description="Share of correct initial diagnoses shown not_well_supported." + _DX_NOTE)
    flag_rate_when_incorrect: Optional[float] = Field(
        None, ge=0, le=1, description="Share of incorrect initial diagnoses shown not_well_supported." + _DX_NOTE)
    precision_well_supported: Optional[float] = Field(
        None, ge=0, le=1, description="Share of well_supported cases whose initial diagnosis was correct."
                                      + _DX_NOTE)


class AgreementThresholds(BaseModel):
    """dx_check agreement thresholds on the calibrated support probability (derived on OOF data)."""

    model_config = _STRICT
    well_supported: float = Field(..., ge=0, le=1, description="support_probability >= this: well_supported.")
    uncertain: float = Field(..., ge=0, le=1, description="uncertain if >= this (and below well_supported); "
                                                          "below it: not_well_supported.")
    derived_on: str = Field("oof", description="'oof' (out-of-fold training predictions) or 'config' (defaults).")


class ModelInfo(BaseModel):
    """One trained (task, model) pair."""

    model_config = _STRICT
    task: ModelTaskName  # type: ignore[valid-type]
    model: ModelName  # type: ignore[valid-type]
    model_version: str = Field(..., description="Opaque version string, '<run_id>/<task>__<model>'.")
    trained_at: NaiveDatetime = Field(..., description="When the run was created (local time).")
    data_source: str = Field(..., description="Training data source, e.g. 'synthetic'.", examples=["synthetic"])
    metrics: Metrics = Field(..., description="test_random split metrics.")
    threshold: float = Field(..., ge=0, le=1, description="Decision threshold on the calibrated probability. "
                                                          "dx_check: the well_supported threshold.")
    threshold_policy: str = Field(..., description="How the threshold was chosen (on out-of-fold predictions).",
                                  examples=["max_youden_oof"])
    n_features: int = Field(..., ge=0)
    features: list[str] = Field(..., description="Model-input feature names (after one-hot encoding).")
    is_default: bool = Field(..., description="Used by /predict and /explain (/check-diagnosis for dx_check) "
                                              "when `model` is omitted. Exactly one per task.")
    agreement_thresholds: Optional[AgreementThresholds] = Field(
        None, description="dx_check only: the agreement-level thresholds. Null for binary tasks.")
    classes: Optional[list[str]] = Field(None, description="dx_check only: the modeled target groups (plus "
                                                           "'other'). Null for binary tasks.")

    @model_validator(mode="after")
    def _n_features_matches(self) -> "ModelInfo":
        if self.n_features != len(self.features):
            raise ValueError(f"n_features={self.n_features} but {len(self.features)} features listed")
        if self.task != DX_TASK:
            missing = [k for k in _BINARY_METRICS if getattr(self.metrics, k) is None]
            if missing:
                raise ValueError(f"binary task {self.task} needs metrics {missing}")
        return self


class PredictRequest(BaseModel):
    """Score EITHER a known encounter (encounter_id) OR new data (patient + index_time)."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"task": "ed_admit_triage", "encounter_id": "SYN-E000231", "include_explanation": True, "top_k": 5},
    ]})

    task: TaskName  # type: ignore[valid-type]
    model: Optional[ModelName] = Field(None, description="Omit to use the task's default model "  # type: ignore[valid-type]
                                                         "(ModelInfo.is_default).")
    request_id: Optional[str] = Field(None, max_length=128,
                                      description="Optional client correlation id; echoed back. "
                                                  "The server generates one if omitted.")
    encounter_id: Optional[str] = Field(None, description="Score an index encounter already in the loaded "
                                                          "dataset. Mutually exclusive with `patient`.")
    patient: Optional[PatientRecord] = Field(None, description="Score new data. Requires `index_time`. "
                                                               + _CUTOFF_NOTE)
    index_time: Optional[NaiveDatetime] = Field(
        None, description="Required with `patient`, not allowed with `encounter_id`. ed_admit_triage: the "
                          "triage time; the server predicts at triage + 60 min (cutoff = index_time + 60 "
                          "min). readmit30_discharge: the discharge time (cutoff = index_time). Rows with "
                          "known_time >= cutoff are ignored. Timezone-naive local time.")
    include_explanation: bool = Field(False, description="Include per-feature contributions.")
    top_k: int = Field(5, ge=1, le=50, description="Number of features in explanation.top_features.")

    @model_validator(mode="after")
    def _one_source(self) -> "PredictRequest":
        if (self.encounter_id is None) == (self.patient is None):
            raise ValueError("provide exactly one of `encounter_id` or `patient`")
        if self.patient is not None:
            if self.index_time is None:
                raise ValueError("`index_time` is required with `patient`")
            want = INDEX_ENCOUNTER_TYPE[self.task]
            got = self.patient.current_encounter.encounter_type
            if got != want:
                raise ValueError(f"task {self.task} needs current_encounter.encounter_type='{want}', got '{got}'")
        elif self.index_time is not None:
            raise ValueError("`index_time` is not allowed with `encounter_id` (it comes from the dataset)")
        return self


class FeatureContribution(BaseModel):
    model_config = _STRICT
    feature: str = Field(..., description="Model-input feature name (after one-hot), e.g. 'lab_lactate_last'.")
    display_name: str = Field(..., description="Human-readable label for the UI.")
    value: float | str | None = Field(..., description="Feature value used by the model (null = missing; "
                                                        "one-hot features are 0/1).")
    contribution: float = Field(..., description="Contribution on the explanation's `scale`.")
    direction: Literal["increases_risk", "decreases_risk"] = Field(
        ..., description="Sign of `contribution` (> 0 increases risk, < 0 decreases).")

    @model_validator(mode="after")
    def _direction_matches_sign(self) -> "FeatureContribution":
        if (self.contribution > 0 and self.direction != "increases_risk") or \
           (self.contribution < 0 and self.direction != "decreases_risk"):
            raise ValueError("direction does not match the sign of contribution")
        return self


class Explanation(BaseModel):
    """Local explanation of one prediction on the model's UNCALIBRATED scale.

    base_value + sum of ALL feature contributions = the uncalibrated model output on `scale`. The
    calibrated probability is a monotone transform of that, so contributions explain direction and
    relative magnitude but do not sum exactly to the reported probability.
    """

    model_config = _STRICT
    base_value: float = Field(..., description="Expected model output on `scale` (before any feature).")
    scale: Literal["logodds", "probability"] = Field(
        ..., description="Units of base_value/contribution: 'logodds' for logreg, lgbm, ebm; "
                         "'probability' for rf (TreeSHAP on predicted probability).")
    method: Literal["linear", "treeshap", "ebm"] = Field(
        ..., description="linear = coefficient x standardized value (logreg); treeshap = TreeSHAP (rf, "
                         "lgbm); ebm = EBM term scores.")
    top_features: list[FeatureContribution] = Field(..., description="Sorted by |contribution|, descending; "
                                                                     "at most top_k items.")

    @model_validator(mode="after")
    def _consistent(self) -> "Explanation":
        if self.method in ("linear", "ebm") and self.scale != "logodds":
            raise ValueError(f"method '{self.method}' explanations are on the logodds scale")
        mags = [abs(f.contribution) for f in self.top_features]
        if mags != sorted(mags, reverse=True):
            raise ValueError("top_features must be sorted by |contribution| descending")
        return self


class PredictResponse(BaseModel):
    model_config = _STRICT
    request_id: str
    task: TaskName  # type: ignore[valid-type]
    model: ModelName  # type: ignore[valid-type]
    model_version: str
    probability: float = Field(..., ge=0, le=1, description="CALIBRATED probability of the outcome.")
    risk_category: RiskCategory = Field(
        ..., description="high: probability >= threshold. moderate: 0.5 x threshold <= probability < "
                         "threshold. low: probability < 0.5 x threshold.")
    threshold: float = Field(..., ge=0, le=1, description="The model's decision threshold (see /models).")
    cutoff_time: NaiveDatetime = Field(..., description="As-of time used: data known at or after it was ignored.")
    n_rows_ignored_after_cutoff: dict[FeatureGroup, int] = Field(  # type: ignore[valid-type]
        ..., description="Rows dropped by the leakage guard per group (known_time >= cutoff or missing). "
                         "Transparency only; all groups are listed, 0 when nothing was dropped.")
    missing_feature_groups: list[FeatureGroup] = Field(  # type: ignore[valid-type]
        ..., description="Groups with zero usable rows before the cutoff; their features are imputed as "
                         "missing. For allergies/complications, zero rows is often normal.")
    explanation: Optional[Explanation] = Field(None, description="Present if include_explanation was true.")
    disclaimer: str

    @model_validator(mode="after")
    def _category_matches(self) -> "PredictResponse":
        want = risk_category(self.probability, self.threshold)
        if self.risk_category != want:
            raise ValueError(f"risk_category '{self.risk_category}' inconsistent with probability/threshold "
                             f"(expected '{want}')")
        return self


class ExplainResponse(BaseModel):
    model_config = _STRICT
    patient_id: str
    encounter_id: str = Field(..., description="The index encounter explained.")
    task: TaskName  # type: ignore[valid-type]
    model: ModelName  # type: ignore[valid-type]
    model_version: str
    cutoff_time: NaiveDatetime
    probability: float = Field(..., ge=0, le=1, description="CALIBRATED probability.")
    explanation: Explanation
    disclaimer: str


class HealthResponse(BaseModel):
    model_config = _STRICT
    status: Literal["ok", "degraded"]
    version: str = Field(..., description="Back-end package version.")
    mode: Literal["mock", "model"] = Field(..., description="mock = fixtures; model = trained models.")
    run_id: Optional[str] = Field(None, description="Run folder serving predictions; null in mock mode.")
    disclaimer: str
    dx_mode: Optional[Literal["mock", "model"]] = Field(
        None, description="What serves /check-diagnosis: 'model' = a trained dx_check run, 'mock' = fixtures "
                          "(also when the binary models are real but no dx_check run exists).")
    dx_run_id: Optional[str] = Field(None, description="Run folder serving dx_check; null in mock mode.")


class ErrorResponse(BaseModel):
    """Body of every non-2xx response."""

    error: Literal["validation_error", "not_found", "http_error", "internal_error"] = Field(
        ..., description="validation_error = 422; not_found = 404; http_error = other 4xx (e.g. 405); "
                         "internal_error = 500.")
    detail: str | list[dict[str, Any]] | None = Field(
        None, description="Message, or for request validation a list of {loc, msg, type}.")


#: Models exported to docs/api_schemas/<Name>.json.
EXPORTED_MODELS: tuple[type[BaseModel], ...] = (
    ModelInfo, PredictRequest, PatientRecord, PredictResponse, Explanation, ExplainResponse,
    HealthResponse, ErrorResponse,
)
