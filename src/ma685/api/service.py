"""The boundary between the HTTP layer and the modeling code.

The FastAPI app depends only on this protocol. ``MockService`` (api/mock.py) serves fixtures so the
front end can build today. ``ModelService`` (api/model_service.py) serves trained models from a run folder.
"""
from __future__ import annotations

from typing import Protocol

TASKS = ("ed_admit_triage", "readmit30_discharge")   # binary tasks served by /predict and /explain
MODELS = ("logreg", "rf", "lgbm", "ebm")
DX_TASK = "dx_check"                                  # round 2: multi-class diagnosis check (/check-diagnosis)
ALL_TASKS = TASKS + (DX_TASK,)                        # every task /models can list


class PredictionService(Protocol):
    def health(self) -> dict: ...

    def list_models(self) -> list[dict]:
        """One dict per (task, model): see ModelInfo in api/schemas.py (dx_check models included)."""

    def predict(self, request: dict) -> dict:
        """request/response follow PredictRequest/PredictResponse in api/schemas.py."""

    def explain(self, patient_id: str, task: str, model: str | None, encounter_id: str | None,
                top_k: int) -> dict:
        """Response follows ExplainResponse in api/schemas.py."""

    # ---- round 2 (api/dx_schemas.py). The app falls back to MockService if a service lacks these.
    def check_diagnosis(self, request: dict) -> dict:
        """request = CheckDiagnosisRequest.model_dump() with request_id filled; returns a
        CheckDiagnosisResponse dict."""

    def vocab_search(self, q: str, domain: str, limit: int) -> list[dict]:
        """list of VocabSearchResult dicts, best first."""

    def normalize_preview(self, request: dict) -> dict:
        """request = NormalizePreviewRequest dict; returns a NormalizePreviewResponse dict."""
