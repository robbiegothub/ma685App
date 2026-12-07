"""The boundary between the HTTP layer and the modeling code.

The FastAPI app depends only on this protocol. ``MockService`` (api/mock.py) serves fixtures so the
front end can build today. ``ModelService`` (api/model_service.py) serves trained models from a run folder.
"""
from __future__ import annotations

from typing import Protocol

TASKS = ("ed_admit_triage", "readmit30_discharge")
MODELS = ("logreg", "rf", "lgbm", "ebm")


class PredictionService(Protocol):
    def health(self) -> dict: ...

    def list_models(self) -> list[dict]:
        """One dict per (task, model): see ModelInfo in api/schemas.py."""

    def predict(self, request: dict) -> dict:
        """request/response follow PredictRequest/PredictResponse in api/schemas.py."""

    def explain(self, patient_id: str, task: str, model: str | None, encounter_id: str | None,
                top_k: int) -> dict:
        """Response follows ExplainResponse in api/schemas.py."""
