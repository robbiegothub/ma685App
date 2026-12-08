"""PredictionService backed by a training run folder (runs/<run_id>, see docs/run_outputs.md).

New patient data goes through exactly the training path: contract tables -> AsOfView (cutoff) ->
build_features -> the trained pipeline. So the API cannot use data the model never could.

Round 2 (dx_check, POST /check-diagnosis): RN entry -> ma685.normalize.normalize_record (the same
normalizer as training) -> one index event (index_id '__current__', cutoff = check_time, STRICT
known_time < cutoff, exactly as in training) -> build_features with the dx_check task config ->
RiskModel.predict_proba -> ma685.decision (agreement, completeness, alternatives, evidence).
If no dx_check run exists, or the normalize/decision packages are not importable yet, /check-diagnosis
falls back to the mock engine with a logged warning (GET /health shows dx_mode).
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import DISCLAIMER, REPO_ROOT, __version__
from ..cohort.tasks import get_task
from ..features.build import align_columns, build_features
from ..models.base import RiskModel
from . import dx_common as C
from .schemas import (CUTOFF_FILTERED_GROUPS, NEW_ENCOUNTER_ID, NEW_PATIENT_ID, InvalidInputError, NotFoundError,
                      PatientRecord, cutoff_for, risk_category)
from .service import DX_TASK, TASKS

log = logging.getLogger("ma685.api")

GROUP_TO_TABLE = {"prior_encounters": "encounters", "diagnoses": "diagnoses", "labs": "labs", "vitals": "vitals",
                  "medications": "medications", "allergies": "allergies", "complications": "complications"}
#: Fallback order when metrics.parquet has no OOF dx_check rows.
DX_DEFAULT_PREFERENCE = ("lgbm", "ebm", "logreg", "rf")
DX_NORMALIZE_API = ("normalize_record",)
DX_DECISION_API = ("load_thresholds", "agreement", "completeness", "alternatives", "evidence", "load_displays")
DX_TEST_METRICS = ("top1_acc", "top3_acc", "macro_auroc", "agreement_auroc", "alert_rate_when_correct",
                   "flag_rate_when_incorrect", "precision_well_supported")

_PRETTY = {"lab": "Lab", "vital": "Vital", "dx": "Comorbidity", "elix": "Comorbidity", "med_class": "Medication class",
           "comp_current": "Complication this stay", "n_prior": "Prior visits", "hr": "heart rate",
           "sbp": "systolic BP", "dbp": "diastolic BP", "rr": "respiratory rate", "spo2": "SpO2",
           "temp": "temperature"}


def display_name(feature: str) -> str:
    """Readable label for the UI: 'lab_lactate_last' -> 'Lab: lactate (last)'."""
    if " & " in feature:
        return " x ".join(display_name(f) for f in feature.split(" & "))
    if feature.startswith("missingindicator_"):
        return display_name(feature[len("missingindicator_"):]) + " is missing"
    m = re.match(r"(lab|vital)_(\w+?)_(first|last|min|max|n|abnormal|prior_last)$", feature)
    if m:
        kind, code, stat = m.groups()
        return f"{_PRETTY[kind]}: {_PRETTY.get(code, code)} ({stat.replace('_', ' ')})"
    for prefix in ("comp_current", "med_class", "dx", "elix"):
        if feature.startswith(prefix + "_"):
            return f"{_PRETTY[prefix]}: {feature[len(prefix) + 1:].replace('_', ' ')}"
    return feature.replace("_", " ").capitalize()


METRIC_COLUMNS = ["task", "model", "split", "metric", "value"]


def read_metrics(run_dir: Path) -> pd.DataFrame:
    """metrics.parquet (training run), else metrics.json (records; a deploy bundle, see
    scripts/build_deploy_bundle.py), else an empty frame with the standard columns."""
    p = Path(run_dir) / "metrics.parquet"
    if p.exists():
        return pd.read_parquet(p)
    j = Path(run_dir) / "metrics.json"
    df = pd.DataFrame(json.loads(j.read_text(encoding="utf-8")) if j.exists() else [])
    for c in METRIC_COLUMNS:
        if c not in df:
            df[c] = pd.Series(dtype="float64" if c == "value" else "object")
    return df


def _has_dx_models(run_dir: Path) -> bool:
    return any((run_dir / "models").glob(f"{DX_TASK}__*.joblib"))


def find_dx_run(runs_dir: Path = REPO_ROOT / "runs") -> Path | None:
    """Newest run folder (by name, run ids sort by time) that contains dx_check models."""
    if not runs_dir.exists():
        return None
    for d in sorted((p for p in runs_dir.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True):
        if _has_dx_models(d):
            return d
    return None


def served_variant(metrics: pd.DataFrame | None) -> pd.DataFrame | None:
    """Rows for the SERVED (clean-trained) models evaluated on clean data, when metrics carry the
    train_variant / data_variant columns (docs/run_outputs.md v2). Falls back to all rows."""
    if metrics is None:
        return None
    out = metrics
    for col in ("train_variant", "data_variant"):
        if col in out and (out[col] == "clean").any():
            out = out[out[col] == "clean"]
    return out


def pick_dx_default(metrics: pd.DataFrame | None, available: list[str]) -> str:
    """Default dx_check model: best OUT-OF-FOLD top1_acc, tie-break OOF agreement_auroc, then
    DX_DEFAULT_PREFERENCE. Never chosen on test metrics. Used only when the run does not declare
    its default (manifest / decision_support.json 'default_model')."""
    order = {m: i for i, m in enumerate(DX_DEFAULT_PREFERENCE)}
    metrics = served_variant(metrics)
    if metrics is not None and not metrics.empty and {"task", "split", "metric", "model", "value"} <= set(metrics):
        oof = metrics[(metrics["task"] == DX_TASK) & (metrics["split"] == "oof")
                      & metrics["metric"].isin(["top1_acc", "agreement_auroc"]) & metrics["model"].isin(available)]
        if not oof.empty:
            tab = oof.pivot_table(index="model", columns="metric", values="value", aggfunc="mean")
            for col in ("top1_acc", "agreement_auroc"):
                if col not in tab:
                    tab[col] = np.nan
            ranked = sorted(tab.index, key=lambda m: (-np.nan_to_num(tab.loc[m, "top1_acc"], nan=-1.0),
                                                      -np.nan_to_num(tab.loc[m, "agreement_auroc"], nan=-1.0),
                                                      order.get(m, 99), m))
            return ranked[0]
    log.warning("no OOF dx_check metrics found; default dx model by fixed preference %s", DX_DEFAULT_PREFERENCE)
    return sorted(available, key=lambda m: (order.get(m, 99), m))[0]


def count_ignored_after_cutoff(tables: dict[str, pd.DataFrame], cutoff: pd.Timestamp,
                               coding_lag_days: float = 0.0) -> dict[str, int]:
    """Rows dropped BECAUSE of the cutoff: known_time >= cutoff (the strict training rule; rows with no
    known_time are not counted here). The index encounter and the proposed (initial) diagnosis row are
    not chart data and are excluded."""
    from ..contract.timing import add_known_time

    kt = add_known_time(tables, coding_lag_days=coding_lag_days)
    out = {}
    for group, table in GROUP_TO_TABLE.items():
        df = kt[table]
        mask = df["known_time"].notna() & (df["known_time"] >= cutoff)
        if table == "encounters":
            mask &= df["encounter_id"] != NEW_ENCOUNTER_ID
        if table == "diagnoses" and "dx_role" in df:
            mask &= ~((df["encounter_id"] == NEW_ENCOUNTER_ID) & (df["dx_role"] == "initial"))
        out[group] = int(mask.sum())
    assert set(out) == set(CUTOFF_FILTERED_GROUPS)
    return out


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


class ModelService:
    def __init__(self, run_dir: str | Path | None = None, dx_run_dir: str | Path | None = None):
        auto = run_dir is None and os.environ.get("MA685_RUN_DIR") is None
        if run_dir is None:
            run_dir = os.environ.get("MA685_RUN_DIR")
        if run_dir is None:
            latest = REPO_ROOT / "runs" / "latest.txt"
            dx_only = dx_run_dir or os.environ.get("MA685_DX_RUN_DIR")
            if not latest.exists() and dx_only:
                run_dir = dx_only  # dx_check-only folder (e.g. the deploy bundle deploy/model): no binary run
            elif not latest.exists():
                raise FileNotFoundError("no trained run found: run `python -m ma685 train` first, "
                                        "or set MA685_MOCK=1 for fixtures")
            else:
                run_dir = REPO_ROOT / "runs" / latest.read_text().strip()
        self.run_dir = Path(run_dir)
        self.manifest = json.loads((self.run_dir / "manifest.json").read_text())
        tp = self.run_dir / "thresholds.json"
        self.thresholds = json.loads(tp.read_text()) if tp.exists() else {}
        self.metrics = read_metrics(self.run_dir)
        self.models: dict[tuple[str, str], RiskModel] = {}
        for p in sorted((self.run_dir / "models").glob("*.joblib")):
            task, name = p.stem.split("__")
            if task in TASKS:  # binary tasks; dx_check is loaded by _init_dx
                self.models[(task, name)] = RiskModel.load(p)
        self.features = {t: pd.read_parquet(self.run_dir / "features" / f"{t}.parquet")
                         for t in {t for t, _ in self.models}
                         if (self.run_dir / "features" / f"{t}.parquet").exists()}
        # Default model per task = best OUT-OF-FOLD AUROC (never chosen on a test set).
        oof = self.metrics[(self.metrics["split"] == "oof") & (self.metrics["metric"] == "auroc")
                           & self.metrics["task"].isin(TASKS)]
        self.default = {t: g.sort_values("value", ascending=False)["model"].iloc[0] for t, g in oof.groupby("task")}
        self._init_dx(dx_run_dir, auto)
        if not self.models and not self.dx_models:
            raise FileNotFoundError(f"no models in {self.run_dir}")

    # ------------------------------------------------------------------ dx_check loading
    def _init_dx(self, dx_run_dir, auto: bool) -> None:
        self.dx_models: dict[str, RiskModel] = {}
        self.dx_run_dir: Path | None = None
        self.dx_manifest: dict = {}
        self.dx_thresholds_json: dict = {}
        self.dx_metrics: pd.DataFrame | None = None
        self.dx_default: str | None = None
        self._dx_thr: dict | None = None
        self._mock_svc = None
        d = dx_run_dir or os.environ.get("MA685_DX_RUN_DIR")
        if d is None:
            if _has_dx_models(self.run_dir):
                d = self.run_dir
            elif auto:
                d = find_dx_run()
        if d is None:
            log.warning("no dx_check run found (no runs/*/models/dx_check__*.joblib); /check-diagnosis serves "
                        "MOCK output until one is trained")
            return
        self.dx_run_dir = Path(d)
        mp = self.dx_run_dir / "manifest.json"
        self.dx_manifest = json.loads(mp.read_text()) if mp.exists() else {}
        for p in sorted((self.dx_run_dir / "models").glob(f"{DX_TASK}__*.joblib")):
            self.dx_models[p.stem.split("__")[1]] = RiskModel.load(p)
        m = read_metrics(self.dx_run_dir)
        if not m.empty:
            self.dx_metrics = served_variant(m[m["task"] == DX_TASK])
        tp = self.dx_run_dir / "thresholds.json"
        self.dx_thresholds_json = (json.loads(tp.read_text()).get(DX_TASK, {}) if tp.exists() else {})
        if self.dx_models:
            self.dx_default = self._declared_dx_default() or pick_dx_default(self.dx_metrics, list(self.dx_models))
            log.info("dx_check models %s from %s (default %s)", sorted(self.dx_models), self.dx_run_dir,
                     self.dx_default)

    def _declared_dx_default(self) -> str | None:
        """The run's own choice (made on OOF top1_acc by training): manifest['default_model'] (str, or
        {task: model}), else decision_support.json['default_model']."""
        cands = [self.dx_manifest.get("default_model")]
        ds = self.dx_run_dir / "decision_support.json" if self.dx_run_dir else None
        if ds is not None and ds.exists():
            cands.append(json.loads(ds.read_text()).get("default_model"))
        for c in cands:
            if isinstance(c, dict):
                c = c.get(DX_TASK)
            if isinstance(c, str) and c in self.dx_models:
                return c
        return None

    @staticmethod
    def _dx_modules():
        """(normalize, decision) modules, or None if either is not importable yet."""
        try:
            from .. import decision, normalize  # Agents A and C
        except ImportError as exc:
            return None, exc
        missing = [f"normalize.{f}" for f in DX_NORMALIZE_API if not hasattr(normalize, f)] +                   [f"decision.{f}" for f in DX_DECISION_API if not hasattr(decision, f)]
        if missing:  # a package mid-build: serve mocks rather than 500s
            return None, ImportError("not available yet: " + ", ".join(missing))
        return (normalize, decision), None

    def _dx_real(self) -> bool:
        return bool(self.dx_models) and self._dx_modules()[0] is not None

    def _mock(self):
        if self._mock_svc is None:
            from .mock import MockService

            self._mock_svc = MockService()
        return self._mock_svc

    def _dx_thresholds(self, model: str | None = None) -> dict:
        """Agreement thresholds derived on OOF data (run's decision_support.json, per model if present)."""
        if self._dx_thr is None:
            self._dx_thr = {}
        if model not in self._dx_thr:
            thr = None
            mods, _ = self._dx_modules()
            if mods is not None and self.dx_run_dir is not None:
                try:
                    thr = C.as_dict(mods[1].load_thresholds(self.dx_run_dir, model))
                except TypeError:  # older signature load_thresholds(run_dir)
                    thr = C.as_dict(mods[1].load_thresholds(self.dx_run_dir))
                except Exception as exc:  # noqa: BLE001
                    log.warning("decision.load_thresholds failed (%s); trying decision_support.json", exc)
            tj = getattr(self, "dx_thresholds_json", {}) or {}
            if thr is None and isinstance(tj.get(model), dict) and "well_supported" in tj[model]:
                thr = {"derived_on": tj[model].get("chosen_on", "oof"), **tj[model]}
            if thr is None and self.dx_run_dir is not None and (self.dx_run_dir / "decision_support.json").exists():
                d = json.loads((self.dx_run_dir / "decision_support.json").read_text())
                thr = d.get("per_model", {}).get(model, d)
            if not thr or "well_supported" not in thr or "uncertain" not in thr:
                log.warning("no derived agreement thresholds for dx_check/%s; using config defaults", model)
                thr = C.config_thresholds()
            self._dx_thr[model] = thr
        return self._dx_thr[model]

    # ------------------------------------------------------------------ protocol
    def health(self) -> dict:
        real = self._dx_real()
        return {"status": "ok", "version": __version__, "mode": "model", "run_id": self.manifest["run_id"],
                "disclaimer": DISCLAIMER, "dx_mode": "model" if real else "mock",
                "dx_run_id": (self.dx_manifest.get("run_id") or self.dx_run_dir.name) if real else None}

    def list_models(self) -> list[dict]:
        out = []
        trained_at = datetime.fromisoformat(self.manifest["created_utc"]).astimezone().replace(tzinfo=None)
        for (task, name), m in sorted(self.models.items()):
            mt = self.metrics[(self.metrics["task"] == task) & (self.metrics["model"] == name)
                              & (self.metrics["split"] == "test_random")].set_index("metric")["value"]
            feats = [str(f) for f in m.estimator_.named_steps["pre"].get_feature_names_out()]
            thr = (self.thresholds.get(task) or {}).get(name) or {}
            if "threshold" not in thr:
                log.warning("no threshold for %s/%s in thresholds.json; skipped in /models", task, name)
                continue
            out.append({
                "task": task, "model": name, "model_version": self._version(task, name), "trained_at": trained_at,
                "data_source": self.manifest["data_source"],
                "metrics": {k: float(mt.get(k, float("nan"))) for k in ("auroc", "auprc", "brier", "sensitivity",
                                                                          "specificity")},
                "threshold": thr["threshold"], "threshold_policy": thr.get("policy", "unknown"),
                "n_features": len(feats),
                "features": feats, "is_default": self.default.get(task) == name})
        out.extend(self._dx_model_infos())
        return out

    def _dx_model_infos(self) -> list[dict]:
        if not self.dx_models:
            return []
        created = self.dx_manifest.get("created_utc") or self.manifest["created_utc"]
        trained_at = datetime.fromisoformat(created).astimezone().replace(tzinfo=None)
        out = []
        for name, m in sorted(self.dx_models.items()):
            thr = self._dx_thresholds(name)
            agreement = {"well_supported": float(thr["well_supported"]), "uncertain": float(thr["uncertain"]),
                         "derived_on": str(thr.get("derived_on", "oof"))}
            met: dict[str, float | None] = {k: None for k in DX_TEST_METRICS}
            if self.dx_metrics is not None and not self.dx_metrics.empty:
                t = self.dx_metrics[(self.dx_metrics["model"] == name) & (self.dx_metrics["split"] == "test_random")]
                for k, v in t.groupby("metric")["value"].mean().items():
                    if k in met:
                        met[k] = _num(v)
            try:
                feats = [str(f) for f in m.estimator_.named_steps["pre"].get_feature_names_out()]
            except Exception:  # noqa: BLE001 - other pipeline shapes: fall back to the raw input columns
                feats = [str(f) for f in m.feature_names_in_]
            out.append({
                "task": DX_TASK, "model": name, "model_version": self._dx_version(name), "trained_at": trained_at,
                "data_source": self.dx_manifest.get("data_source") or self.manifest["data_source"],
                "metrics": met, "threshold": agreement["well_supported"],
                "threshold_policy": f"agreement_levels_{agreement['derived_on']}", "n_features": len(feats),
                "features": feats, "is_default": name == self.dx_default, "agreement_thresholds": agreement,
                "classes": [str(c) for c in m.classes_]})
        return out

    def predict(self, request: dict) -> dict:
        task = request["task"]
        name = self._model_name(task, request.get("model"))
        m = self.models[(task, name)]
        if request.get("encounter_id"):
            X, cutoff = self._known_encounter(task, request["encounter_id"])
            ignored = {g: 0 for g in CUTOFF_FILTERED_GROUPS}
            missing: list[str] = []
        else:
            X, cutoff, ignored, missing = self._new_patient(task, request["patient"], request["index_time"])
        X = align_columns(X, m.feature_names_in_)
        p = float(m.predict(X)[0])
        thr = self.thresholds[task][name]["threshold"]
        resp = {"request_id": request.get("request_id") or uuid.uuid4().hex, "task": task, "model": name,
                "model_version": self._version(task, name), "probability": p,
                "risk_category": risk_category(p, thr), "threshold": thr, "cutoff_time": cutoff,
                "n_rows_ignored_after_cutoff": ignored, "missing_feature_groups": missing, "disclaimer": DISCLAIMER}
        if request.get("include_explanation"):
            resp["explanation"] = self._explanation(m, X, request.get("top_k", 5))
        return resp

    def explain(self, patient_id: str, task: str, model: str | None, encounter_id: str | None, top_k: int) -> dict:
        name = self._model_name(task, model)
        if task not in self.features:
            raise NotFoundError(f"no stored features for task {task!r} in this run")
        f = self.features[task]
        rows = f[f["patient_id"] == patient_id]
        if encounter_id is not None:
            rows = rows[rows.index == encounter_id]
        if rows.empty:
            raise NotFoundError(f"no {task} index encounter for patient {patient_id!r}"
                                + (f" / encounter {encounter_id!r}" if encounter_id else ""))
        row = rows.sort_values("cutoff").iloc[[-1]]
        m = self.models[(task, name)]
        X = align_columns(row, m.feature_names_in_)
        return {"patient_id": patient_id, "encounter_id": str(row.index[0]), "task": task, "model": name,
                "model_version": self._version(task, name), "cutoff_time": row["cutoff"].iloc[0].to_pydatetime(),
                "probability": float(m.predict(X)[0]), "explanation": self._explanation(m, X, top_k),
                "disclaimer": DISCLAIMER}

    # ------------------------------------------------------------------ round 2
    def vocab_search(self, q: str, domain: str, limit: int) -> list[dict]:
        return C.vocab_search(q, domain, limit, strict=True)

    def normalize_preview(self, request: dict) -> dict:
        return C.normalize_preview(request, strict=True)

    def check_diagnosis(self, request: dict) -> dict:
        mods, why = self._dx_modules()
        if not self.dx_models or mods is None:
            if not getattr(self, "_warned_dx_mock", False):
                log.warning("/check-diagnosis is serving MOCK output: %s", "no dx_check run" if not self.dx_models
                            else f"normalize/decision not importable ({why})")
                self._warned_dx_mock = True
            return self._mock().check_diagnosis(request)
        normalize, decision = mods
        cfg = C.decision_config()
        name = request.get("model") or self.dx_default
        if name not in self.dx_models:
            raise NotFoundError(f"no trained dx_check model {name!r}; available: {sorted(self.dx_models)}")
        m = self.dx_models[name]

        # 1. normalize (same layer as training)
        try:
            rec = normalize.normalize_record(request["entry"], request.get("check_time"),
                                             request.get("date_format_hint"))
        except ValueError as exc:
            raise InvalidInputError(f"could not read the entry: {exc}") from exc
        tables = C.get(rec, "tables")
        cutoff = pd.Timestamp(C.get(rec, "check_time"))
        if cutoff.tzinfo is not None:
            cutoff = cutoff.tz_convert(None)

        # 2. features through the leakage guard (strict known_time < cutoff, same task config as training)
        X = self.dx_features(tables, cutoff)
        task_cfg = get_task(DX_TASK)
        ignored = count_ignored_after_cutoff(tables, cutoff, task_cfg.defaults.get("coding_lag_days", 0))
        Xa = align_columns(X, m.feature_names_in_)

        # 3. model
        proba = np.asarray(m.predict_proba(Xa), dtype=float)[0]
        classes = [str(c) for c in m.classes_]
        other = C.other_class()

        # 4. proposed diagnosis and scope
        prop = C.as_dict(C.get(rec, "proposed")) or {}
        group = prop.get("group") if prop.get("status") not in ("unmapped", "rejected") else None
        in_scope = group is not None and group in classes and group != other
        displays = {**C.pool_displays(), **(C.as_dict(decision.load_displays()) or {})}

        # 5. decision support
        comp = dict(C.as_dict(decision.completeness(X, cfg)) or {})
        k_alt = int(request.get("top_k_alternatives") or cfg.get("alternatives_top_k", 3))
        k_ev = int(request.get("top_k_evidence") or cfg.get("evidence_top_k", 6))
        # decision.alternatives excludes one class; 'other' is dropped here (uninformative as an alternative)
        alternatives = [C.as_dict(a) for a in decision.alternatives(proba, classes, group if in_scope else None,
                                                                    k_alt + 2, displays)]
        alternatives = [a for a in alternatives if a["group"] not in (group, other)][:k_alt]
        level = label = support = rate = rank = None
        reduced = False
        evidence: list[dict] = []
        withheld = C.get(rec, "proposed_withheld", None) if in_scope else None
        if in_scope and not withheld:
            rank = int(1 + (proba > proba[classes.index(group)]).sum())
            evidence = [C.as_dict(e) for e in decision.evidence(m, Xa, group, k_ev)]
            support = float(proba[classes.index(group)])
            thr = self._dx_thresholds(name)
            level, label, reduced = decision.agreement(support, thr, float(comp["score"]), cfg)
            rate = ((thr.get("achieved_on_oof") or {}).get("confirmation_rate") or {}).get(level)

        # 6. normalization notes
        notes = [C.as_dict(n) for n in (C.get(rec, "notes") or [])]
        if prop.get("status") in C.CONFIRM_STATUSES and not any(n.get("field") == "proposed_diagnosis" for n in notes):
            notes.insert(0, self._proposed_note(prop))
        needs = any(n.get("status") in C.CONFIRM_STATUSES for n in notes)

        code = prop.get("code") if prop.get("code_system") in (None, "ICD10CM") else None
        conf = _num(prop.get("confidence"))
        return {
            "request_id": request.get("request_id") or uuid.uuid4().hex,
            "model": name, "model_version": self._dx_version(name), "in_scope": in_scope,
            "proposed": {"raw": prop.get("raw") or request["entry"]["proposed_diagnosis"],
                         "concept_id": prop.get("concept_id"), "preferred_term": prop.get("preferred_term"),
                         "icd10": code, "group": prop.get("group"),
                         "group_display": displays.get(prop.get("group")) if prop.get("group") else None,
                         "match_method": prop.get("method"),
                         "match_confidence": None if conf is None else min(max(conf, 0.0), 1.0)},
            "agreement_level": level, "agreement_label": label, "support_probability": support,
            "alternatives": alternatives, "evidence": evidence,
            "evidence_scale": getattr(m, "explain_scale", "logodds"),
            "completeness": {"score": float(comp["score"]),
                             "missing_key_fields": list(comp.get("missing_key_fields") or []),
                             "warning": comp.get("warning"), "confidence_reduced": bool(reduced)},
            "normalization_notes": notes, "needs_confirmation": needs,
            "heavy_normalization": bool(C.get(rec, "heavy_normalization", False)),
            "rows_ignored_after_cutoff": ignored,
            "cutoff_time": cutoff.to_pydatetime().replace(microsecond=0).isoformat(),
            "disclaimer": C.dx_disclaimer(),
            "out_of_scope_message": None if in_scope else C.out_of_scope_message(),
            "level_withheld_reason": withheld, "level_confirmation_rate": None if rate is None else float(rate),
            "proposed_rank": rank, "n_classes": len(classes),
        }

    @staticmethod
    def dx_features(tables: dict[str, pd.DataFrame], cutoff: pd.Timestamp) -> pd.DataFrame:
        """One feature row for the RN entry: index '__current__', cutoff = check_time, dx_check task config.
        build_features applies the AsOfView leakage guard exactly as in training."""
        enc = tables["encounters"]
        cur = enc[enc["encounter_id"] == NEW_ENCOUNTER_ID]
        pid = str(cur["patient_id"].iloc[0]) if len(cur) else NEW_PATIENT_ID
        index_events = pd.DataFrame({"index_id": [NEW_ENCOUNTER_ID], "patient_id": [pid],
                                     "cutoff": [pd.Timestamp(cutoff)], "label": [None]})
        try:
            X, _, _ = build_features(tables, get_task(DX_TASK), index_events)
        except (KeyError, ValueError) as e:
            raise InvalidInputError(f"could not build features: {e}") from e
        return X

    @staticmethod
    def _proposed_note(prop: dict) -> dict:
        raw = prop.get("raw") or ""
        if prop.get("status") == "review" and prop.get("preferred_term"):
            msg = f"We read '{raw}' as {prop['preferred_term']}. Please confirm."
        else:
            msg = (f"We could not match '{raw}' to a known diagnosis, so no agreement can be given. Please check "
                   "the spelling or pick a diagnosis from the list.")
        return {"field": "proposed_diagnosis", "raw_value": raw, "normalized_value": prop.get("concept_id"),
                "display": prop.get("preferred_term"), "method": prop.get("method") or "none",
                "confidence": min(max(_num(prop.get("confidence")) or 0.0, 0.0), 1.0),
                "status": prop.get("status"), "message": msg}

    # ------------------------------------------------------------------ helpers
    def _version(self, task, name):
        return f"{self.manifest['run_id']}/{task}__{name}"

    def _dx_version(self, name):
        rid = self.dx_manifest.get("run_id") or (self.dx_run_dir.name if self.dx_run_dir else "none")
        return f"{rid}/{DX_TASK}__{name}"

    def _model_name(self, task, model):
        name = model or self.default.get(task)
        if (task, name) not in self.models:
            raise NotFoundError(f"no trained model {name!r} for task {task!r}")
        return name

    def _known_encounter(self, task, encounter_id):
        f = self.features[task]
        if encounter_id not in f.index:
            raise NotFoundError(f"encounter {encounter_id!r} is not an index event for {task}")
        row = f.loc[[encounter_id]]
        return row, row["cutoff"].iloc[0].to_pydatetime()

    def _new_patient(self, task, patient, index_time):
        record = patient if isinstance(patient, PatientRecord) else PatientRecord.model_validate(patient)
        tables = record.to_contract_tables()
        cfg = get_task(task)
        cur = tables["encounters"].iloc[0]
        cutoff = pd.Timestamp(cutoff_for(task, pd.Timestamp(index_time).to_pydatetime()))
        index_events = pd.DataFrame({"index_id": [cur["encounter_id"]], "patient_id": [cur["patient_id"]],
                                     "cutoff": [cutoff], "label": [0]})
        try:
            X, _, view = build_features(tables, cfg, index_events)
        except (KeyError, ValueError) as e:
            raise InvalidInputError(f"could not build features: {e}") from e
        ignored, missing = {}, []
        for group, table in GROUP_TO_TABLE.items():
            a = view.audit.get(table, {"candidate_rows": 0, "visible": 0})
            cand = a["candidate_rows"] - (1 if table == "encounters" else 0)  # the index encounter itself
            ignored[group] = max(int(cand - a["visible"]), 0)
            if a["visible"] == 0:
                missing.append(group)
        return X, cutoff.to_pydatetime(), ignored, missing

    def _explanation(self, m: RiskModel, X: pd.DataFrame, top_k: int) -> dict:
        e = m.explain(X, top_k=top_k)[0]
        feats = []
        for f in e["top_features"]:
            v = f["value"]
            feats.append({**f, "display_name": display_name(f["feature"]),
                          "value": v if v is None or isinstance(v, (int, float, str)) else str(v)})
        return {"base_value": e["base_value"], "scale": e["scale"], "method": e["method"], "top_features": feats}


__all__ = ["ModelService", "display_name", "pick_dx_default", "find_dx_run", "count_ignored_after_cutoff",
           "read_metrics"]
