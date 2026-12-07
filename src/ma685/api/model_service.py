"""PredictionService backed by a training run folder (runs/<run_id>, see docs/run_outputs.md).

New patient data goes through exactly the training path: contract tables -> AsOfView (cutoff) ->
build_features -> the trained pipeline. So the API cannot use data the model never could.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

from .. import DISCLAIMER, REPO_ROOT, __version__
from ..cohort.tasks import get_task
from ..features.build import align_columns, build_features
from ..models.base import RiskModel
from .schemas import (CUTOFF_FILTERED_GROUPS, InvalidInputError, NotFoundError, PatientRecord, cutoff_for,
                      risk_category)

GROUP_TO_TABLE = {"prior_encounters": "encounters", "diagnoses": "diagnoses", "labs": "labs", "vitals": "vitals",
                  "medications": "medications", "allergies": "allergies", "complications": "complications"}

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


class ModelService:
    def __init__(self, run_dir: str | Path | None = None):
        if run_dir is None:
            run_dir = os.environ.get("MA685_RUN_DIR")
        if run_dir is None:
            latest = REPO_ROOT / "runs" / "latest.txt"
            if not latest.exists():
                raise FileNotFoundError("no trained run found: run `python -m ma685 train` first, "
                                        "or set MA685_MOCK=1 for fixtures")
            run_dir = REPO_ROOT / "runs" / latest.read_text().strip()
        self.run_dir = Path(run_dir)
        self.manifest = json.loads((self.run_dir / "manifest.json").read_text())
        self.thresholds = json.loads((self.run_dir / "thresholds.json").read_text())
        self.metrics = pd.read_parquet(self.run_dir / "metrics.parquet")
        self.models: dict[tuple[str, str], RiskModel] = {}
        for p in sorted((self.run_dir / "models").glob("*.joblib")):
            task, name = p.stem.split("__")
            self.models[(task, name)] = RiskModel.load(p)
        if not self.models:
            raise FileNotFoundError(f"no models in {self.run_dir}")
        self.features = {t: pd.read_parquet(self.run_dir / "features" / f"{t}.parquet")
                         for t in {t for t, _ in self.models}}
        # Default model per task = best OUT-OF-FOLD AUROC (never chosen on a test set).
        oof = self.metrics[(self.metrics["split"] == "oof") & (self.metrics["metric"] == "auroc")]
        self.default = {t: g.sort_values("value", ascending=False)["model"].iloc[0] for t, g in oof.groupby("task")}

    # ------------------------------------------------------------------ protocol
    def health(self) -> dict:
        return {"status": "ok", "version": __version__, "mode": "model", "run_id": self.manifest["run_id"],
                "disclaimer": DISCLAIMER}

    def list_models(self) -> list[dict]:
        out = []
        trained_at = datetime.fromisoformat(self.manifest["created_utc"]).astimezone().replace(tzinfo=None)
        for (task, name), m in sorted(self.models.items()):
            mt = self.metrics[(self.metrics["task"] == task) & (self.metrics["model"] == name)
                              & (self.metrics["split"] == "test_random")].set_index("metric")["value"]
            feats = [str(f) for f in m.estimator_.named_steps["pre"].get_feature_names_out()]
            thr = self.thresholds[task][name]
            out.append({
                "task": task, "model": name, "model_version": self._version(task, name), "trained_at": trained_at,
                "data_source": self.manifest["data_source"],
                "metrics": {k: float(mt.get(k, float("nan"))) for k in ("auroc", "auprc", "brier", "sensitivity",
                                                                          "specificity")},
                "threshold": thr["threshold"], "threshold_policy": thr["policy"], "n_features": len(feats),
                "features": feats, "is_default": self.default.get(task) == name})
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

    # ------------------------------------------------------------------ helpers
    def _version(self, task, name):
        return f"{self.manifest['run_id']}/{task}__{name}"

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
