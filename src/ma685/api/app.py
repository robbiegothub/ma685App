"""FastAPI app. Depends only on the PredictionService protocol (api/service.py).

Run:  python -m ma685 serve [--mock]      or      uvicorn ma685.api.app:app
Research prototype, not for clinical use.
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from .. import DISCLAIMER, REPO_ROOT, __version__
from .schemas import (
    EXPORTED_MODELS, ErrorResponse, ExplainResponse, HealthResponse, InvalidInputError, ModelInfo,
    ModelName, NotFoundError, PatientRecord, PredictRequest, PredictResponse, TaskName,
)
from .service import PredictionService

log = logging.getLogger("ma685.api")

DISCLAIMER_HEADER = "X-MA685-Disclaimer"
CORS_ORIGINS = [
    f"http://{host}:{port}" for port in (3000, 5173, 8501) for host in ("localhost", "127.0.0.1")
]
SCHEMA_DIR = REPO_ROOT / "docs" / "api_schemas"
_REQUEST_MODELS = (PredictRequest, PatientRecord)  # exported in validation mode; others in serialization mode

_ERRORS = {
    404: {"model": ErrorResponse, "description": "Unknown patient, encounter, or model."},
    422: {"model": ErrorResponse, "description": "Request failed validation."},
    500: {"model": ErrorResponse, "description": "Server or model error."},
}


def _mock_requested() -> bool:
    return os.environ.get("MA685_MOCK", "").strip().lower() in ("1", "true", "yes")


def _default_service() -> PredictionService:
    from .mock import MockService

    if _mock_requested():
        return MockService()
    try:
        from .model_service import ModelService  # owned by the modeling side; may not exist yet

        return ModelService()
    except Exception as exc:  # noqa: BLE001 - any failure means "serve mocks"
        log.warning("ModelService unavailable (%s: %s); falling back to MockService (mode=mock)",
                    type(exc).__name__, exc)
        return MockService()


def _error(status: int, error: str, detail) -> JSONResponse:
    return JSONResponse(status_code=status, content=ErrorResponse(error=error, detail=detail).model_dump())


def _call(fn: Callable, *args, **kwargs):
    """Call the service; map its errors to (None, JSONResponse)."""
    try:
        return fn(*args, **kwargs), None
    except NotFoundError as exc:
        return None, _error(404, "not_found", str(exc))
    except InvalidInputError as exc:
        return None, _error(422, "validation_error", str(exc))
    except Exception as exc:  # noqa: BLE001
        log.exception("service error")
        return None, _error(500, "internal_error", f"{type(exc).__name__}: {exc}")


def _check(model: type[BaseModel], data):
    """Validate a service result against its response model; (instance, None) or (None, 500)."""
    try:
        return model.model_validate(data), None
    except ValidationError as exc:
        log.error("service returned an invalid %s: %s", model.__name__, exc)
        return None, _error(500, "internal_error", f"service returned an invalid {model.__name__}: "
                                                   f"{exc.error_count()} validation error(s)")


def create_app(service: PredictionService | None = None) -> FastAPI:
    service = service if service is not None else _default_service()
    app = FastAPI(
        title="MA685 risk prediction API",
        version=__version__,
        description=f"{DISCLAIMER} Tasks: ed_admit_triage, readmit30_discharge. See docs/api_contract.md.",
    )
    app.state.service = service
    app.add_middleware(
        CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"], expose_headers=[DISCLAIMER_HEADER],
    )

    @app.middleware("http")
    async def _disclaimer_header(request: Request, call_next):
        response = await call_next(request)
        response.headers[DISCLAIMER_HEADER] = DISCLAIMER
        return response

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        detail = [{"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
                  for e in exc.errors()]
        return _error(422, "validation_error", detail)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException):
        return _error(exc.status_code, "not_found" if exc.status_code == 404 else "http_error", str(exc.detail))

    def _resolve_model(task: str, model: str | None):
        """(model_info, None) for the requested or default model of a task, else (None, 404)."""
        infos, err = _call(service.list_models)
        if err:
            return None, err
        for m in infos:
            if m["task"] == task and (m["model"] == model if model else m.get("is_default")):
                return m, None
        what = f"model '{model}'" if model else "default model"
        return None, _error(404, "not_found", f"no {what} available for task '{task}'")

    @app.get("/health", response_model=HealthResponse, responses={500: _ERRORS[500]}, tags=["meta"])
    def health():
        data, err = _call(service.health)
        if err:
            return err
        out, err = _check(HealthResponse, data)
        return err or out

    @app.get("/models", response_model=list[ModelInfo], responses={422: _ERRORS[422], 500: _ERRORS[500]},
             tags=["meta"])
    def list_models(task: Optional[TaskName] = Query(None, description="Only models for this task.")):  # type: ignore[valid-type]
        data, err = _call(service.list_models)
        if err:
            return err
        out = []
        for d in data:
            m, err = _check(ModelInfo, d)
            if err:
                return err
            if task is None or m.task == task:
                out.append(m)
        return out

    @app.post("/predict", response_model=PredictResponse, responses=_ERRORS, tags=["predict"])
    def predict(req: PredictRequest):
        info, err = _resolve_model(req.task, req.model)
        if err:
            return err
        payload = req.model_dump()  # python mode: datetimes stay datetime objects
        payload["model"] = info["model"]
        payload["request_id"] = req.request_id or uuid.uuid4().hex
        data, err = _call(service.predict, payload)
        if err:
            return err
        out, err = _check(PredictResponse, data)
        return err or out

    @app.get("/explain/{patient_id}", response_model=ExplainResponse, responses=_ERRORS, tags=["predict"])
    def explain(
        patient_id: str,
        task: TaskName = Query(..., description="Task to explain."),  # type: ignore[valid-type]
        model: Optional[ModelName] = Query(None, description="Defaults to the task's default model."),  # type: ignore[valid-type]
        encounter_id: Optional[str] = Query(None, description="Index encounter; defaults to the patient's "
                                                              "most recent index encounter for the task."),
        top_k: int = Query(5, ge=1, le=50),
    ):
        info, err = _resolve_model(task, model)
        if err:
            return err
        data, err = _call(service.explain, patient_id, task, info["model"], encounter_id, top_k)
        if err:
            return err
        out, err = _check(ExplainResponse, data)
        return err or out

    return app


def render_schemas() -> dict[str, str]:
    """File name -> JSON text for docs/api_schemas (one file per exported model, plus openapi.json)."""
    from .mock import MockService

    def dump(obj) -> str:
        return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"

    files = {}
    for m in EXPORTED_MODELS:
        mode = "validation" if m in _REQUEST_MODELS else "serialization"
        files[f"{m.__name__}.json"] = dump(m.model_json_schema(mode=mode))
    files["openapi.json"] = dump(create_app(MockService()).openapi())
    return files


def write_schemas(out_dir: Path = SCHEMA_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, text in render_schemas().items():
        p = out_dir / name
        p.write_text(text, encoding="utf-8", newline="\n")
        paths.append(p)
    return paths


app = create_app()
