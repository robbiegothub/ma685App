"""MockService: serves JSON fixtures from api/mocks/ so the front end can build without trained models.

Behavior
- /health, /models: the fixtures (version and disclaimer always come from the package constants).
- /predict: the task's fixture with request fields echoed (request_id, task, model, model_version,
  threshold). The probability is a deterministic hash of the request, so different inputs give
  different (but repeatable) answers. With `patient`, the cutoff, n_rows_ignored_after_cutoff and
  missing_feature_groups are computed from the submitted rows with the contract known_time rules.
- /explain: known patients/encounters are listed in mocks/encounters.json; others give NotFoundError.
- /check-diagnosis: a rule-based, input-dependent stand-in (api/mock_dx.py). /vocab/search and
  /normalize/preview: the real ma685.normalize when importable, else the fixture vocabulary (mocks/vocab.json).

The explanation is the fixture's, adapted to the model's method/scale. It is NOT consistent with the
hashed probability. Mock data is synthetic.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import datetime
from importlib import resources
from typing import Any

from .. import DISCLAIMER, __version__
from .schemas import (
    CUTOFF_FILTERED_GROUPS, NEW_ENCOUNTER_ID, NotFoundError, cutoff_for, risk_category,
)

_PREDICT_FIXTURE = {"ed_admit_triage": "predict_ed.json", "readmit30_discharge": "predict_readmit.json"}
_EXPLAIN_FIXTURE = {"ed_admit_triage": "explain_ed.json", "readmit30_discharge": "explain_readmit.json"}
_METHOD = {"logreg": "linear", "rf": "treeshap", "lgbm": "treeshap", "ebm": "ebm"}


def load_fixture(name: str) -> Any:
    return json.loads(resources.files("ma685.api").joinpath("mocks", name).read_text(encoding="utf-8"))


def _hash_unit(obj: Any) -> float:
    """Deterministic float in [0, 1) from any JSON-serializable object."""
    raw = json.dumps(obj, sort_keys=True, default=str).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") / 2**64


def _mock_probability(obj: Any) -> float:
    # Spread over [0.02, 0.92] so all three risk categories appear.
    return round(0.02 + 0.90 * _hash_unit(obj), 4)


def _adapt_explanation(expl: dict, model: str, top_k: int) -> dict:
    """Set method/scale for the model and truncate to top_k. rf (TreeSHAP on probability) gets
    probability-scale values via a first-order conversion of the log-odds fixture."""
    out = copy.deepcopy(expl)
    out["method"] = _METHOD[model]
    out["scale"] = "probability" if model == "rf" else "logodds"
    if model == "rf" and expl["scale"] == "logodds":
        p0 = 1 / (1 + math.exp(-expl["base_value"]))
        slope = p0 * (1 - p0)
        out["base_value"] = round(p0, 4)
        for f in out["top_features"]:
            f["contribution"] = round(f["contribution"] * slope, 4)
    out["top_features"] = out["top_features"][:top_k]
    return out


def _parse(t: Any) -> datetime | None:
    if t is None or isinstance(t, datetime):
        return t
    return datetime.fromisoformat(t)


def cutoff_summary(patient: dict, cutoff: datetime) -> tuple[dict[str, int], list[str]]:
    """Pure-Python as-of filter on a PatientRecord dict (contract known_time rules, coding lag 0).

    Returns (rows ignored per group, groups with zero usable rows). A row is usable only if its
    known_time exists and is < cutoff.
    """
    cur = patient["current_encounter"]
    enc_end = {e["encounter_id"]: _parse(e.get("end_time")) for e in patient.get("prior_encounters", [])}
    enc_end[cur.get("encounter_id") or NEW_ENCOUNTER_ID] = _parse(cur.get("end_time"))
    cur_id = cur.get("encounter_id") or NEW_ENCOUNTER_ID

    def known(group: str, row: dict) -> datetime | None:
        if group == "prior_encounters":
            return _parse(row.get("end_time"))
        if group == "diagnoses":
            return _parse(row.get("recorded_time")) or enc_end.get(row.get("encounter_id") or cur_id)
        if group == "labs":
            return _parse(row.get("result_time"))
        if group == "vitals":
            return _parse(row.get("charttime"))
        return _parse(row.get("recorded_time"))  # medications, allergies, complications

    ignored: dict[str, int] = {}
    missing: list[str] = []
    for g in CUTOFF_FILTERED_GROUPS:
        rows = patient.get(g) or []
        kept = sum(1 for r in rows if (kt := known(g, r)) is not None and kt < cutoff)
        ignored[g] = len(rows) - kept
        if kept == 0:
            missing.append(g)
    return ignored, missing


class MockService:
    """PredictionService backed by fixtures."""

    def __init__(self) -> None:
        self._health = load_fixture("health.json")
        self._models: list[dict] = load_fixture("models.json")
        self._encounters: list[dict] = load_fixture("encounters.json")
        self._predict = {t: load_fixture(f) for t, f in _PREDICT_FIXTURE.items()}
        self._explain = {t: load_fixture(f) for t, f in _EXPLAIN_FIXTURE.items()}

    # ---------------------------------------------------------------- helpers
    def _model_info(self, task: str, model: str | None) -> dict:
        for m in self._models:
            if m["task"] == task and (m["model"] == model or (model is None and m["is_default"])):
                return m
        raise NotFoundError(f"no model '{model}' for task '{task}'")

    def _encounter(self, task: str, encounter_id: str) -> dict:
        for e in self._encounters:
            if e["encounter_id"] == encounter_id and e["task"] == task:
                return e
        raise NotFoundError(f"encounter '{encounter_id}' is not a {task} index encounter in the loaded data")

    # ---------------------------------------------------------------- protocol
    def health(self) -> dict:
        return {**self._health, "mode": "mock", "version": __version__, "run_id": None, "disclaimer": DISCLAIMER,
                "dx_mode": "mock", "dx_run_id": None}

    # ---- round 2: diagnosis check (api/mock_dx.py). vocab/preview use the real normalizer if importable.
    def check_diagnosis(self, request: dict) -> dict:
        from . import mock_dx

        return mock_dx.check(request)

    def vocab_search(self, q: str, domain: str, limit: int) -> list[dict]:
        from .dx_common import vocab_search

        return vocab_search(q, domain, limit, strict=False)

    def normalize_preview(self, request: dict) -> dict:
        from .dx_common import normalize_preview

        return normalize_preview(request, strict=False)

    def list_models(self) -> list[dict]:
        return copy.deepcopy(self._models)

    def predict(self, request: dict) -> dict:
        task = request["task"]
        info = self._model_info(task, request.get("model"))
        out = copy.deepcopy(self._predict[task])

        if request.get("encounter_id") is not None:
            enc = self._encounter(task, request["encounter_id"])
            out["cutoff_time"] = enc["cutoff_time"]
            out["n_rows_ignored_after_cutoff"] = dict(enc["n_rows_ignored_after_cutoff"])
            out["missing_feature_groups"] = list(enc["missing_feature_groups"])
        else:
            cutoff = cutoff_for(task, _parse(request["index_time"]))
            ignored, missing = cutoff_summary(request["patient"], cutoff)
            out["cutoff_time"] = cutoff.isoformat()
            out["n_rows_ignored_after_cutoff"] = ignored
            out["missing_feature_groups"] = missing

        if request.get("encounter_id") is not None:  # same key as explain(), so both agree
            hashed = {"encounter_id": request["encounter_id"], "task": task, "model": info["model"]}
        else:
            hashed = {"patient": request["patient"], "index_time": request["index_time"],
                      "task": task, "model": info["model"]}
        p = _mock_probability(hashed)
        out.update(
            request_id=request.get("request_id") or "mock-request",
            task=task, model=info["model"], model_version=info["model_version"],
            probability=p, threshold=info["threshold"], risk_category=risk_category(p, info["threshold"]),
            disclaimer=DISCLAIMER,
        )
        out["explanation"] = (_adapt_explanation(out["explanation"], info["model"], request.get("top_k", 5))
                              if request.get("include_explanation") else None)
        return out

    def explain(self, patient_id: str, task: str, model: str | None, encounter_id: str | None,
                top_k: int) -> dict:
        info = self._model_info(task, model)
        mine = [e for e in self._encounters if e["patient_id"] == patient_id]
        if not mine:
            raise NotFoundError(f"unknown patient '{patient_id}'")
        cands = [e for e in mine if e["task"] == task
                 and (encounter_id is None or e["encounter_id"] == encounter_id)]
        if not cands:
            what = f"encounter '{encounter_id}'" if encounter_id else "any index encounter"
            raise NotFoundError(f"patient '{patient_id}' has no {what} for task '{task}'")
        enc = max(cands, key=lambda e: e["index_time"])  # most recent when encounter_id is omitted
        out = copy.deepcopy(self._explain[task])
        p = _mock_probability({"encounter_id": enc["encounter_id"], "task": task, "model": info["model"]})
        out.update(
            patient_id=patient_id, encounter_id=enc["encounter_id"], task=task, model=info["model"],
            model_version=info["model_version"], cutoff_time=enc["cutoff_time"], probability=p,
            explanation=_adapt_explanation(out["explanation"], info["model"], top_k), disclaimer=DISCLAIMER,
        )
        return out
