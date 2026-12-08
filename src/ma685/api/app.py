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
from .dx_schemas import (
    CheckDiagnosisRequest, CheckDiagnosisResponse, NormalizePreviewRequest, NormalizePreviewResponse,
    VocabDomain, VocabSearchResult,
)
from .schemas import (
    EXPORTED_MODELS, ErrorResponse, ExplainResponse, HealthResponse, InvalidInputError, ModelInfo,
    ModelName, ModelTaskName, NotFoundError, PatientRecord, PredictRequest, PredictResponse, TaskName,
)
from .service import PredictionService

log = logging.getLogger("ma685.api")

DISCLAIMER_HEADER = "X-MA685-Disclaimer"
CORS_ORIGINS = [
    f"http://{host}:{port}" for port in (3000, 5173, 8501) for host in ("localhost", "127.0.0.1")
]
SCHEMA_DIR = REPO_ROOT / "docs" / "api_schemas"
#: Round-2 models exported to docs/api_schemas (in addition to schemas.EXPORTED_MODELS).
DX_EXPORTED_MODELS = (CheckDiagnosisRequest, CheckDiagnosisResponse, VocabSearchResult, NormalizePreviewRequest,
                      NormalizePreviewResponse)
# exported in validation mode; others in serialization mode
_REQUEST_MODELS = (PredictRequest, PatientRecord, CheckDiagnosisRequest, NormalizePreviewRequest)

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
        # field paths and error types only (never input values): enough to locate the bug from the browser
        where = "; ".join(f"{'.'.join(str(x) for x in e['loc'])} ({e['type']})" for e in exc.errors()[:6])
        return None, _error(500, "internal_error", f"service returned an invalid {model.__name__}: "
                                                   f"{exc.error_count()} validation error(s): {where}")


def create_app(service: PredictionService | None = None) -> FastAPI:
    service = service if service is not None else _default_service()
    app = FastAPI(
        title="MA685 risk prediction API",
        version=__version__,
        description=f"{DISCLAIMER} Primary: POST /check-diagnosis (dx_check decision support; never says a "
                    "diagnosis is wrong). Secondary: /predict and /explain for ed_admit_triage and "
                    "readmit30_discharge. See docs/api_contract.md.",
    )
    app.state.service = service
    try:  # pre-load vocabularies/matchers so the first /check-diagnosis is fast (~0.7 s once)
        from ..normalize import warm_up
        warm_up()
    except Exception as e:  # never block startup on this
        log.warning("normalize.warm_up failed: %s", e)
    # Round-2 endpoints: a service written before round 2 may lack them; serve them from mocks then.
    if all(hasattr(service, m) for m in ("check_diagnosis", "vocab_search", "normalize_preview")):
        dx_service = service
    else:
        from .mock import MockService

        log.warning("%s lacks the round-2 methods; /check-diagnosis, /vocab/search and /normalize/preview "
                    "serve mocks", type(service).__name__)
        dx_service = MockService()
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
    def list_models(task: Optional[ModelTaskName] = Query(None, description="Only models for this task "  # type: ignore[valid-type]
                                                                           "(dx_check included).")):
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

    # ------------------------------------------------------------------ round 2: diagnosis check
    @app.post("/check-diagnosis", response_model=CheckDiagnosisResponse, responses=_ERRORS,
              tags=["diagnosis check"])
    def check_diagnosis(req: CheckDiagnosisRequest):
        """Decision support for the diagnosis given at this visit: how well does the entered chart support
        it? Never a verdict. See docs/api_contract.md."""
        payload = req.model_dump()
        payload["request_id"] = req.request_id or uuid.uuid4().hex
        data, err = _call(dx_service.check_diagnosis, payload)
        if err:
            return err
        out, err = _check(CheckDiagnosisResponse, data)
        return err or out

    @app.get("/vocab/search", response_model=list[VocabSearchResult],
             responses={422: _ERRORS[422], 500: _ERRORS[500]}, tags=["diagnosis check"])
    def vocab_search(
        q: str = Query(..., min_length=1, max_length=200, description="Text, abbreviation or code."),
        domain: VocabDomain = Query("dx", description="dx | med | lab | allergen."),  # type: ignore[valid-type]
        limit: int = Query(10, ge=1, le=50),
    ):
        data, err = _call(dx_service.vocab_search, q, domain, limit)
        if err:
            return err
        out = []
        for d in data[:limit]:
            r, err = _check(VocabSearchResult, d)
            if err:
                return err
            out.append(r)
        return out

    @app.post("/normalize/preview", response_model=NormalizePreviewResponse, responses=_ERRORS,
              tags=["diagnosis check"])
    def normalize_preview(req: NormalizePreviewRequest):
        """Show how one typed value will be read (for inline feedback while the RN types)."""
        data, err = _call(dx_service.normalize_preview, req.model_dump())
        if err:
            return err
        out, err = _check(NormalizePreviewResponse, data)
        return err or out

    return app


def render_schemas() -> dict[str, str]:
    """File name -> JSON text for docs/api_schemas (one file per exported model, plus openapi.json)."""
    from .mock import MockService

    def dump(obj) -> str:
        return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"

    files = {}
    for m in (*EXPORTED_MODELS, *DX_EXPORTED_MODELS):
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



def __getattr__(name: str):
    """`app` (uvicorn ma685.api.app:app, `python -m ma685 serve`) is built on first access, not at import, so
    importing create_app (tests, the embedded Streamlit client) does not load a run folder."""
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
