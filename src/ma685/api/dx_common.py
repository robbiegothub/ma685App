"""Shared helpers for the round-2 diagnosis-check endpoints (used by MockService and ModelService).

- Config: config/decision_support.yaml (disclaimer, levels, completeness) and config/diagnosis_targets.yaml.
- /vocab/search and /normalize/preview: the real ``ma685.normalize`` when importable, else the built-in
  fixture normalizer (api/mock_dx.py). Imports of other agents' packages are lazy so the app always starts.
"""
from __future__ import annotations

import dataclasses
import functools
import logging
from typing import Any

import yaml

from .. import REPO_ROOT

log = logging.getLogger("ma685.api")

DECISION_SUPPORT_PATH = REPO_ROOT / "config" / "decision_support.yaml"
TARGETS_PATH = REPO_ROOT / "config" / "diagnosis_targets.yaml"
#: Note statuses that make needs_confirmation true (rejected = an implausible value that was not used).
CONFIRM_STATUSES = ("review", "unmapped", "rejected")


@functools.lru_cache(maxsize=1)
def decision_config() -> dict:
    with open(DECISION_SUPPORT_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


@functools.lru_cache(maxsize=1)
def targets_config() -> dict:
    with open(TARGETS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def dx_disclaimer() -> str:
    return " ".join(str(decision_config()["disclaimer"]).split())


def out_of_scope_message() -> str:
    return " ".join(str(decision_config()["out_of_scope_message"]).split())


def other_class() -> str:
    return targets_config().get("other_class", "other")


def pool_displays() -> dict[str, str]:
    """group id -> display for every group in the pool (plus 'other')."""
    out = {g["id"]: g["display"] for g in targets_config()["pool"]}
    out[other_class()] = "Other diagnosis"
    out.setdefault("chronic_liver_disease", "Chronic liver disease (compensated cirrhosis)")  # history group
    return out


def config_thresholds() -> dict:
    """Agreement thresholds from the config defaults: {'well_supported': p, 'uncertain': p}."""
    levels = {lv["id"]: lv for lv in decision_config()["agreement"]["levels"]}
    return {"well_supported": float(levels["well_supported"]["min_probability"]),
            "uncertain": float(levels["uncertain"]["min_probability"]), "derived_on": "config"}


def level_labels() -> dict[str, str]:
    return {lv["id"]: lv["label"] for lv in decision_config()["agreement"]["levels"]}


def as_dict(obj: Any) -> Any:
    """dataclass / pydantic / plain object -> dict (recursively for lists). dicts pass through."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, (list, tuple)):
        return [as_dict(o) for o in obj]
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return obj


def get(obj: Any, key: str, default: Any = None) -> Any:
    """Attribute or key access (the normalizer may return dataclasses or dicts)."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _real_normalize():
    try:
        from .. import normalize  # Agent A; may not exist yet
    except ImportError:
        return None
    return normalize


def vocab_search(q: str, domain: str, limit: int, *, strict: bool) -> list[dict]:
    """Real ``search_vocab`` if importable, else fixtures. strict=False also falls back on runtime errors."""
    from . import mock_dx

    norm = _real_normalize()
    if norm is not None and hasattr(norm, "search_vocab"):
        try:
            return [as_dict(r) for r in norm.search_vocab(q, domain, limit=limit)]
        except Exception as exc:  # noqa: BLE001
            if strict:
                raise
            log.warning("ma685.normalize.search_vocab failed (%s: %s); using fixture vocabulary",
                        type(exc).__name__, exc)
    return mock_dx.search(q, domain, limit)


def normalize_preview(request: dict, *, strict: bool) -> dict:
    from . import mock_dx

    norm = _real_normalize()
    if norm is not None and hasattr(norm, "preview"):
        try:
            out = dict(as_dict(norm.preview(request)))
            out["candidates"] = [as_dict(c) for c in out.get("candidates") or []]
            if request.get("kind") == "dx" and out.get("normalized") and not out.get("group"):
                hit = next((c for c in out["candidates"] if c.get("concept_id") == out["normalized"]), None)
                out["group"] = hit.get("group") if hit else None
            if out.get("group") and not out.get("group_display"):
                out["group_display"] = pool_displays().get(out["group"])
            return out
        except Exception as exc:  # noqa: BLE001
            if strict:
                raise
            log.warning("ma685.normalize.preview failed (%s: %s); using fixture normalizer",
                        type(exc).__name__, exc)
    return mock_dx.preview(request)
