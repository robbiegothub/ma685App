"""SHARED CONTRACT (round 2): request/response models for the RN diagnosis check.

Endpoints:
  POST /check-diagnosis    CheckDiagnosisRequest -> CheckDiagnosisResponse
  GET  /vocab/search       ?domain=dx|med|lab|allergen&q=...&limit=10 -> list[VocabSearchResult]
  POST /normalize/preview  NormalizePreviewRequest -> NormalizePreviewResponse

The RN entry is deliberately RAW: free text, flexible date strings and mixed units are allowed. The server
runs it through the SAME normalization layer as the training data (src/ma685/normalize), then the
contract -> leakage guard -> features -> model path. Changes to this file must be additive (new optional
fields); the front end and the API are built against it in parallel.

Decision support, not a verdict: responses never say a diagnosis is "wrong".
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

_STRICT = ConfigDict(extra="forbid")

AgreementLevel = Literal["well_supported", "uncertain", "not_well_supported"]
VocabDomain = Literal["dx", "med", "lab", "allergen"]
MatchStatus = Literal["auto", "review", "unmapped", "rejected", "confirmed"]

_DATE = ("Date/time as typed: ISO, MM/DD/YYYY, DD/MM/YYYY, '12 Mar 2023 14:05', with or without time "
         "and time zone. Ambiguous day/month uses `date_format_hint`, else it is flagged.")


# ------------------------------------------------------------------------------------------ RN entry
class RNDemographics(BaseModel):
    model_config = _STRICT
    birth_date: Optional[str] = Field(None, description=_DATE)
    age_years: Optional[float] = Field(None, ge=0, le=120, description="Used if birth_date is missing.")
    sex: Optional[str] = Field(None, description="Free text, e.g. 'F', 'female', 'male'.")
    race: Optional[str] = None
    ethnicity: Optional[str] = None
    language: Optional[str] = None
    insurance: Optional[str] = None


class RNCurrentVisit(BaseModel):
    model_config = _STRICT
    arrival_time: Optional[str] = Field(None, description=_DATE)
    triage_time: Optional[str] = Field(None, description=_DATE)
    chief_complaint: Optional[str] = Field(None, description="Free text, e.g. 'SOB', 'chest pain'.")
    acuity: Optional[str] = Field(None, description="ESI 1-5 (text or number).")


class RNLab(BaseModel):
    model_config = _STRICT
    name: str = Field(..., description="Lab name, abbreviation or LOINC, e.g. 'WBC', 'trop', '6690-2'.")
    value: str = Field(..., description="As typed: '12.3', '<0.5', '>1000', '12.3 H', 'pending'.")
    unit: Optional[str] = Field(None, description="e.g. 'mg/dL', 'mmol/L'. Converted to the contract unit.")
    result_time: Optional[str] = Field(None, description=_DATE + " Missing => assumed known 1 s before "
                                       "check_time (method assumed_time:check_time, with a note), so it is used. A value like 'pending' is "
                                       "never a result.")
    order_time: Optional[str] = Field(None, description=_DATE)


class RNVital(BaseModel):
    model_config = _STRICT
    measure: str = Field(..., description="e.g. 'HR', 'heart rate', 'BP', 'temp', 'SpO2', 'weight'.")
    value: str = Field(..., description="As typed; BP may be '120/80'; temp '101.2 F'.")
    unit: Optional[str] = Field(None, description="e.g. 'F', 'C', 'lb', 'kg', '%'.")
    time: Optional[str] = Field(None, description=_DATE)


class RNMedication(BaseModel):
    model_config = _STRICT
    name: str = Field(..., description="Drug name, brand, abbreviation or RxNorm, e.g. 'metoprolol', 'Lasix'.")
    source: Optional[str] = Field("home", description="home | ordered | administered.")
    recorded_time: Optional[str] = Field(None, description=_DATE)


class RNAllergy(BaseModel):
    model_config = _STRICT
    allergen: str = Field(..., description="e.g. 'PCN', 'penicillin', 'sulfa', 'peanuts'.")
    reaction: Optional[str] = None
    severity: Optional[str] = None
    recorded_time: Optional[str] = Field(None, description=_DATE)


class RNHistoryItem(BaseModel):
    """Prior diagnosis / problem-list entry (history). Allowed as a feature if recorded before check_time."""
    model_config = _STRICT
    diagnosis: str = Field(..., description="Free text or ICD-10 code, e.g. 'CHF', 'cirrhosis', 'E11.9'.")
    recorded_time: Optional[str] = Field(None, description=_DATE)


class RNComplication(BaseModel):
    model_config = _STRICT
    description: str
    time: Optional[str] = Field(None, description=_DATE)
    current_visit: bool = Field(False, description="True if it happened during THIS visit. For dx_check, "
                                                   "current-visit complications are never model inputs; they "
                                                   "are shown back in normalization_notes.")


class RNPriorVisit(BaseModel):
    model_config = _STRICT
    visit_type: str = Field(..., description="ED | inpatient | outpatient (free text accepted).")
    start: str = Field(..., description=_DATE)
    end: Optional[str] = Field(None, description=_DATE)
    diagnosis: Optional[str] = Field(None, description="Final diagnosis of that visit, if known.")


class RNEntry(BaseModel):
    """Everything the RN entered. All 7 variable groups plus the proposed diagnosis."""
    model_config = _STRICT
    demographics: RNDemographics = Field(default_factory=RNDemographics)
    current_visit: RNCurrentVisit = Field(default_factory=RNCurrentVisit)
    proposed_diagnosis: str = Field(..., min_length=1, description="The diagnosis given for this visit: free "
                                                                   "text, abbreviation or ICD-10 code.")
    labs: list[RNLab] = Field(default_factory=list)
    vitals: list[RNVital] = Field(default_factory=list)
    medications: list[RNMedication] = Field(default_factory=list)
    allergies: list[RNAllergy] = Field(default_factory=list)
    history: list[RNHistoryItem] = Field(default_factory=list)
    complications: list[RNComplication] = Field(default_factory=list)
    prior_visits: list[RNPriorVisit] = Field(default_factory=list)


class CheckDiagnosisRequest(BaseModel):
    model_config = _STRICT
    entry: RNEntry
    check_time: Optional[str] = Field(None, description="When the check happens (" + _DATE + "). Default: "
                                      "now. Rows with a known time at/after it are ignored (leakage guard).")
    model: Optional[Literal["logreg", "rf", "lgbm", "ebm"]] = Field(None, description="Default: best OOF model.")
    date_format_hint: Optional[Literal["MDY", "DMY"]] = Field(None, description="Resolves 03/04/2025-style dates.")
    top_k_alternatives: int = Field(3, ge=1, le=10)
    top_k_evidence: int = Field(6, ge=1, le=20)
    request_id: Optional[str] = Field(None, max_length=128)


# ------------------------------------------------------------------------------------------ response
class ProposedDiagnosis(BaseModel):
    model_config = _STRICT
    raw: str
    concept_id: Optional[str] = None
    preferred_term: Optional[str] = None
    icd10: Optional[str] = None
    group: Optional[str] = Field(None, description="Target group id (config/diagnosis_targets.yaml) or null.")
    group_display: Optional[str] = None
    match_method: Optional[str] = None
    match_confidence: Optional[float] = Field(None, ge=0, le=1)


class Alternative(BaseModel):
    model_config = _STRICT
    group: str
    display: str
    probability: float = Field(..., ge=0, le=1)


class EvidenceItem(BaseModel):
    model_config = _STRICT
    feature: str = Field(..., description="Model feature name, e.g. 'lab_wbc_max'.")
    text: str = Field(..., description="Plain language, e.g. 'WBC elevated (15.2 x10^3/uL): supports'.")
    value_text: Optional[str] = Field(None, description="Value with unit as shown to the RN.")
    contribution: float = Field(..., description="Signed contribution toward the PROPOSED group (model scale).")
    direction: Literal["supports", "contradicts"]


class Completeness(BaseModel):
    model_config = _STRICT
    score: float = Field(..., ge=0, le=1, description="Fraction of key fields present.")
    missing_key_fields: list[str]
    warning: Optional[str] = None
    confidence_reduced: bool = Field(..., description="True if the agreement level was moved toward 'uncertain'.")


class NormalizationNote(BaseModel):
    model_config = _STRICT
    field: str = Field(..., description="e.g. 'proposed_diagnosis', 'labs[2].unit', 'history[0].diagnosis'.")
    raw_value: str
    normalized_value: Optional[str] = None
    display: Optional[str] = Field(None, description="Human-readable normalized value.")
    method: str
    confidence: float = Field(..., ge=0, le=1)
    status: MatchStatus
    message: str = Field(..., description="e.g. \"We read 'cirhosis' as cirrhosis. Please confirm.\"")


class CheckDiagnosisResponse(BaseModel):
    model_config = _STRICT
    request_id: str
    model: str
    model_version: str
    in_scope: bool = Field(..., description="False if the proposed diagnosis is not one of the modeled groups.")
    proposed: ProposedDiagnosis
    agreement_level: Optional[AgreementLevel] = Field(None, description="Null when out of scope.")
    agreement_label: Optional[str] = Field(None, description="Text for the badge (never color alone).")
    support_probability: Optional[float] = Field(None, ge=0, le=1,
                                                 description="Calibrated P(final group = proposed | chart).")
    alternatives: list[Alternative] = Field(..., description="Top other groups, highest probability first.")
    evidence: list[EvidenceItem] = Field(..., description="Features that most support/contradict the proposal.")
    evidence_scale: Literal["logodds", "probability"]
    completeness: Completeness
    normalization_notes: list[NormalizationNote]
    needs_confirmation: bool = Field(..., description="True if any entered value needs the RN to confirm it.")
    heavy_normalization: bool = Field(..., description="True if many values needed non-exact matching.")
    rows_ignored_after_cutoff: dict[str, int]
    cutoff_time: str = Field(..., description="ISO local time used as the leakage cutoff.")
    disclaimer: str
    # ---- additive (API agent, round 2)
    out_of_scope_message: Optional[str] = Field(
        None, description="Set when in_scope is false: the text to show instead of an agreement level "
                          "(config/decision_support.yaml out_of_scope_message). Null when in scope.")
    # ---- additive (review fixes)
    level_withheld_reason: Optional[str] = Field(
        None, description="Set when the proposal is in scope but no level is given because its wording needs "
                          "confirming (negation, rule-out, history wording, more than one diagnosis, code/text "
                          "conflict). agreement_level and support_probability are then null.")
    level_confirmation_rate: Optional[float] = Field(
        None, ge=0, le=1, description="Share of out-of-fold training cases with this agreement level whose "
                                      "initial diagnosis was confirmed as the final group. Show this with the "
                                      "level instead of the raw support probability.")
    proposed_rank: Optional[int] = Field(
        None, ge=1, description="Rank of the proposed group among all modeled classes (1 = most likely).")
    n_classes: Optional[int] = Field(None, ge=1, description="Number of modeled classes (for 'ranked 2 of 11').")


# ------------------------------------------------------------------------------------------ helpers
class VocabSearchResult(BaseModel):
    model_config = _STRICT
    domain: VocabDomain
    concept_id: str
    preferred_term: str
    code: Optional[str] = Field(None, description="ICD-10 / RxNorm / LOINC code.")
    code_system: Optional[Literal["ICD10CM", "RXNORM", "LOINC"]] = None
    group: Optional[str] = None
    matched_on: str = Field(..., description="What matched the query: preferred, synonym, abbreviation, code, fuzzy.")
    score: float = Field(..., ge=0, le=1)


class NormalizePreviewRequest(BaseModel):
    model_config = _STRICT
    kind: Literal["date", "dx", "med", "lab_name", "lab_value", "vital", "allergen", "category"]
    value: str
    unit: Optional[str] = None
    context: Optional[str] = Field(None, description="e.g. the vital measure or lab name for unit checks, or "
                                                      "the category field (sex, language, ...).")
    date_format_hint: Optional[Literal["MDY", "DMY"]] = None


class NormalizePreviewResponse(BaseModel):
    model_config = _STRICT
    raw: str
    normalized: Optional[str] = None
    display: Optional[str] = Field(None, description="What to show back, e.g. 'Mar 4, 2025 14:05' or "
                                                      "'Cirrhosis of liver (K74.60)' or '38.4 degC'.")
    method: str
    confidence: float = Field(..., ge=0, le=1)
    status: MatchStatus
    warnings: list[str] = Field(default_factory=list, description="e.g. 'implausible: HR 400', 'ambiguous date'.")
    candidates: list[VocabSearchResult] = Field(default_factory=list)
    # ---- additive (API agent, round 2)
    group: Optional[str] = Field(None, description="kind=dx only: the diagnosis group id of the match "
                                                   "(config/diagnosis_targets.yaml id, or a history group).")
    group_display: Optional[str] = Field(None, description="kind=dx only: readable name of `group`, e.g. "
                                                           "'Heart failure exacerbation'.")
