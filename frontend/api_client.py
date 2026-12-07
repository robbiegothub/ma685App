"""Thin HTTP client for the MA685 API (diagnosis-check endpoints).

The front end talks to the back end over HTTP only. Shapes follow src/ma685/api/dx_schemas.py:
  GET  /health
  POST /check-diagnosis    CheckDiagnosisRequest  -> CheckDiagnosisResponse
  GET  /vocab/search       ?domain=dx|med|lab|allergen&q=&limit= -> list[VocabSearchResult]
  POST /normalize/preview  NormalizePreviewRequest -> NormalizePreviewResponse

Every failure is raised as ApiError with a `kind` the UI turns into a friendly message. There is no
silent client-side fallback: if the API cannot answer, the UI says so.

Tests replace the client with `set_client_override(fake)` (or monkeypatch `get_client`).
"""
from __future__ import annotations

import os
from typing import Any, Optional

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"


def api_url() -> str:
    return os.environ.get("MA685_API_URL", DEFAULT_API_URL).rstrip("/")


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


class ApiClient:
    def __init__(self, base_url: Optional[str] = None, timeout: float = 10.0):
        self.base_url = (base_url or api_url()).rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout)

    # ------------------------------------------------------------------ core
    def _request(self, method: str, path: str, *, timeout: Optional[float] = None, **kw) -> Any:
        try:
            r = self._http.request(method, path, timeout=timeout or self._http.timeout, **kw)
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


_client: Optional[ApiClient] = None
_override: Any = None


def set_client_override(client: Any) -> None:
    """Tests: make get_client() return `client` (None to restore the real one)."""
    global _override
    _override = client


def get_client() -> Any:
    global _client
    if _override is not None:
        return _override
    if _client is None or _client.base_url != api_url():
        _client = ApiClient()
    return _client
