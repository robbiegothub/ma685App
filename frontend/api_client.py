"""Client for the MA685 API (diagnosis-check endpoints), over HTTP or embedded in this process.

Shapes follow src/ma685/api/dx_schemas.py:
  GET  /health
  POST /check-diagnosis    CheckDiagnosisRequest  -> CheckDiagnosisResponse
  GET  /vocab/search       ?domain=dx|med|lab|allergen&q=&limit= -> list[VocabSearchResult]
  POST /normalize/preview  NormalizePreviewRequest -> NormalizePreviewResponse

Two transports, same contract:
- http:      httpx to a separate API server (local dev, scripts/demo.ps1). MA685_API_URL, default :8000.
- embedded:  the SAME FastAPI app (ma685.api.app.create_app) called in-process through
             fastapi.testclient.TestClient. Requests and responses still pass the app's validation, so the
             HTTP contract is unchanged; there is just no second server. Used on Streamlit Community Cloud.

How the mode is chosen (api_mode(); settings come from st.secrets first, then environment variables):
  1. MA685_API_MODE=embedded or MA685_API_MODE=http: that mode, always.
  2. MA685_API_MODE unset/auto and MA685_API_URL set: http (an explicit server was named).
  3. Running on Streamlit Community Cloud (the repo is checked out under /mount/src/): embedded.
  4. Otherwise probe the default local API (GET http://127.0.0.1:8000/health, 0.5 s): http if it answers,
     else embedded. Decided once per process.

Embedded service (select_service()): MA685_MOCK=1 -> MockService. Else, if a model bundle with
models/dx_check__*.joblib exists at MA685_DX_RUN_DIR (default deploy/model, written by
scripts/build_deploy_bundle.py) -> ModelService on that bundle. Else MockService ("demo mode"). The
FastAPI app and its service are built once per process (st.cache_resource).

Every failure is raised as ApiError with a `kind` the UI turns into a friendly message. There is no silent
fallback at request time: if the API cannot answer, the UI says so.

Tests replace the client with `set_client_override(fake)` (or monkeypatch `get_client`).
Nothing here writes to disk or logs request bodies.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import warnings
from pathlib import Path
from typing import Any, Optional

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUNDLE_DIR = ROOT / "deploy" / "model"
MODES = ("auto", "embedded", "http")

log = logging.getLogger("ma685.frontend")
# httpx logs every request URL at INFO (vocab queries carry typed text): keep it quiet.
logging.getLogger("httpx").setLevel(logging.WARNING)


# ------------------------------------------------------------------ settings
def setting(name: str, default: Optional[str] = None) -> Optional[str]:
    """st.secrets[name] (Streamlit Cloud 'Secrets' box or .streamlit/secrets.toml), else os.environ, else default.
    None of the settings are secret; secrets are just where Streamlit Cloud lets you set them."""
    try:
        import streamlit as st

        if name in st.secrets:
            v = st.secrets[name]
            return None if v is None else str(v)
    except Exception:  # noqa: BLE001 - no secrets file, or no Streamlit: fall back to the environment
        pass
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def api_url() -> str:
    return (setting("MA685_API_URL") or DEFAULT_API_URL).rstrip("/")


def on_streamlit_cloud() -> bool:
    """Community Cloud checks the repository out under /mount/src/<repo> and runs from there."""
    return ROOT.as_posix().startswith("/mount/src/") or Path.cwd().as_posix().startswith("/mount/src/")


_probe_cache: dict[str, bool] = {}


def _local_api_answers(url: str) -> bool:
    if url not in _probe_cache:
        try:
            r = httpx.get(f"{url}/health", timeout=0.5)
            _probe_cache[url] = r.status_code == 200
        except httpx.HTTPError:
            _probe_cache[url] = False
    return _probe_cache[url]


def api_mode() -> str:
    """'embedded' or 'http' (rules in the module docstring)."""
    explicit = (setting("MA685_API_MODE") or "auto").strip().lower()
    if explicit not in MODES:
        log.warning("MA685_API_MODE=%r is not one of %s; using auto", explicit, MODES)
        explicit = "auto"
    if explicit != "auto":
        return explicit
    if setting("MA685_API_URL"):
        return "http"
    if on_streamlit_cloud():
        return "embedded"
    return "http" if _local_api_answers(DEFAULT_API_URL) else "embedded"


# ------------------------------------------------------------------ errors
class ApiError(Exception):
    """kind: unavailable | not_implemented | validation | server | bad_response."""

    def __init__(self, kind: str, message: str, status: Optional[int] = None, detail: Any = None):
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status = status
        self.detail = detail

    def friendly(self) -> str:
        if self.kind == "unavailable":
            return ("The decision-support service is unavailable right now. Your entries are kept on this "
                    "page. Check that the API is running, then try again.")
        if self.kind == "not_implemented":
            return "This API version does not offer this feature yet."
        if self.kind == "validation":
            return "The service could not read some of the entries. Please review the details below."
        return "The decision-support service returned an error. Your entries are kept; please try again."


# ------------------------------------------------------------------ clients
class ApiClient:
    mode = "http"

    def __init__(self, base_url: Optional[str] = None, timeout: float = 10.0):
        self.base_url = (base_url or api_url()).rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout)

    def describe(self) -> str:
        return f"at {self.base_url}"

    # ------------------------------------------------------------------ core
    def _send(self, method: str, path: str, timeout: Optional[float], **kw) -> httpx.Response:
        return self._http.request(method, path, timeout=timeout or self._http.timeout, **kw)

    def _request(self, method: str, path: str, *, timeout: Optional[float] = None, **kw) -> Any:
        try:
            r = self._send(method, path, timeout, **kw)
        except httpx.TimeoutException as exc:
            raise ApiError("unavailable", f"timed out calling {path}") from exc
        except httpx.HTTPError as exc:
            raise ApiError("unavailable", f"could not reach {self.base_url}{path}: {type(exc).__name__}") from exc
        try:
            body = r.json()
        except ValueError:
            body = None
        if r.status_code >= 400:
            detail = body.get("detail") if isinstance(body, dict) else r.text[:500]
            if r.status_code in (404, 405) and detail in ("Not Found", "Method Not Allowed"):
                raise ApiError("not_implemented", f"{method} {path} is not available on this API",
                               r.status_code, detail)
            kind = "validation" if r.status_code == 422 else "server"
            raise ApiError(kind, f"{method} {path} failed with HTTP {r.status_code}", r.status_code, detail)
        if body is None:
            raise ApiError("bad_response", f"{method} {path} did not return JSON", r.status_code)
        return body

    # ------------------------------------------------------------------ endpoints
    def health(self) -> dict:
        return self._request("GET", "/health", timeout=3.0)

    def check_diagnosis(self, request: dict) -> dict:
        return self._request("POST", "/check-diagnosis", json=request, timeout=30.0)

    def vocab_search(self, domain: str, q: str, limit: int = 8) -> list[dict]:
        return self._request("GET", "/vocab/search", params={"domain": domain, "q": q, "limit": limit},
                             timeout=5.0)

    def normalize_preview(self, kind: str, value: str, unit: Optional[str] = None,
                          context: Optional[str] = None, date_format_hint: Optional[str] = None) -> dict:
        body = {"kind": kind, "value": value}
        if unit:
            body["unit"] = unit
        if context:
            body["context"] = context
        if date_format_hint:
            body["date_format_hint"] = date_format_hint
        return self._request("POST", "/normalize/preview", json=body, timeout=5.0)


class EmbeddedClient(ApiClient):
    """Same interface, but requests go through the FastAPI app in this process (no network, no server)."""

    mode = "embedded"

    def __init__(self, app: Any, info: Optional[dict] = None):
        with warnings.catch_warnings():  # starlette's notice about httpx vs httpx2: not actionable here
            warnings.simplefilter("ignore")
            from fastapi.testclient import TestClient

        self.base_url = "embedded"
        self.info = dict(info or {})
        # raise_server_exceptions=False: an unexpected service error becomes the app's 500 JSON, as over HTTP
        self._http = TestClient(app, base_url="http://embedded", raise_server_exceptions=False)

    def describe(self) -> str:
        return "in-process, embedded in this app"

    def _send(self, method: str, path: str, timeout: Optional[float], **kw) -> httpx.Response:
        return self._http.request(method, path, **kw)  # in-process: no network timeout applies

    def _request(self, method: str, path: str, **kw) -> Any:
        try:
            return super()._request(method, path, **kw)
        except ApiError:
            raise
        except Exception as exc:  # noqa: BLE001 - never let an in-process failure escape as a non-ApiError
            raise ApiError("server", f"{method} {path} failed in-process: {type(exc).__name__}") from exc


# ------------------------------------------------------------------ embedded service selection
def _ensure_package_importable() -> None:
    """Streamlit Cloud installs frontend/requirements.txt only (not the ma685 package): import it from src/."""
    try:
        import ma685  # noqa: F401
    except ImportError:
        src = str(ROOT / "src")
        if src not in sys.path:
            sys.path.insert(0, src)


def bundle_dir() -> Path:
    d = setting("MA685_DX_RUN_DIR")
    return Path(d) if d else DEFAULT_BUNDLE_DIR


def has_bundle(d: Optional[Path] = None) -> bool:
    d = d or bundle_dir()
    return any((d / "models").glob("dx_check__*.joblib")) if (d / "models").is_dir() else False


def select_service() -> tuple[Any, dict]:
    """(service, info). info = {"source": "bundle"|"mock", "reason": str, "path": str|None}."""
    _ensure_package_importable()
    from ma685.api.mock import MockService

    if (setting("MA685_MOCK") or "").strip().lower() in ("1", "true", "yes"):
        return MockService(), {"source": "mock", "reason": "MA685_MOCK is set", "path": None}
    d = bundle_dir()
    if not has_bundle(d):
        seen = sorted(p.name for p in d.iterdir())[:8] if d.is_dir() else "folder missing"
        return MockService(), {"source": "mock", "path": str(d),
                               "reason": f"no model bundle in {d} (contents: {seen})"}
    try:
        from ma685.api.model_service import ModelService

        svc = ModelService(run_dir=d)
        return svc, {"source": "bundle", "reason": f"model bundle {svc.manifest.get('run_id')}", "path": str(d)}
    except Exception as exc:  # noqa: BLE001 - a broken bundle must not take the app down: serve examples
        log.warning("model bundle at %s failed to load (%s: %s); serving MockService", d, type(exc).__name__, exc)
        detail = str(exc).splitlines()[0][:200] if str(exc) else ""
        return MockService(), {"source": "mock", "path": str(d),
                               "reason": f"model bundle failed to load ({type(exc).__name__}: {detail})"}


def _bundle_key() -> str:
    """Changes when the bundle changes (new push), so the cached service is rebuilt without a reboot."""
    d = bundle_dir()
    files = sorted((d / "models").glob("*.joblib")) + [d / "manifest.json"] if (d / "models").is_dir() else []
    return f"{d}|" + "|".join(f"{p.name}:{p.stat().st_size}:{int(p.stat().st_mtime)}" for p in files if p.exists())


def _build_embedded_app(bundle_key: str = "") -> tuple[Any, dict]:   # bundle_key: cache key only
    service, info = select_service()
    from ma685.api.app import create_app

    return create_app(service), info


try:  # one app + service per process, shared by all sessions (read-only after construction)
    import streamlit as _st

    _embedded_app = _st.cache_resource(show_spinner="Loading the decision-support service...")(_build_embedded_app)
except Exception:  # noqa: BLE001 - no Streamlit: plain memo
    _memo: dict = {}

    def _embedded_app(bundle_key: str = "") -> tuple[Any, dict]:  # type: ignore[no-redef]
        if bundle_key not in _memo:
            _memo[bundle_key] = _build_embedded_app(bundle_key)
        return _memo[bundle_key]


_local = threading.local()  # one TestClient per thread (Streamlit runs each session in its own thread)


def embedded_client() -> EmbeddedClient:
    app, info = _embedded_app(_bundle_key())
    c = getattr(_local, "client", None)
    if c is None or c._http.app is not app:
        c = _local.client = EmbeddedClient(app, info)
    return c


# ------------------------------------------------------------------ entry point used by the UI
_client: Optional[ApiClient] = None
_override: Any = None


def set_client_override(client: Any) -> None:
    """Tests: make get_client() return `client` (None to restore the real one)."""
    global _override
    _override = client


def reset() -> None:
    """Tests: forget the cached HTTP client and the local-API probe (the embedded app stays cached)."""
    global _client
    _client = None
    _probe_cache.clear()


def get_client() -> Any:
    global _client
    if _override is not None:
        return _override
    if api_mode() == "embedded":
        return embedded_client()
    if _client is None or _client.base_url != api_url():
        _client = ApiClient()
    return _client


def describe_client(client: Any) -> str:
    """'at http://...' or 'in-process, embedded in this app' for the status line."""
    d = getattr(client, "describe", None)
    return d() if callable(d) else f"at {api_url()}"
