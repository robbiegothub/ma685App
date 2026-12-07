"""Task definitions: index events, cutoffs, labels and exclusions (config/tasks.yaml)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml

from .. import REPO_ROOT

TASK_CONFIG_PATH = REPO_ROOT / "config" / "tasks.yaml"


@dataclass
class TaskConfig:
    name: str
    description: str
    index_encounter_type: str
    cutoff: dict
    label: dict
    exclude: dict
    current_encounter_fields: list[str]
    current_encounter_denied_tables: list[str]
    denied_fields: list[str]
    split_buffer_days: int = 0
    defaults: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        leaked = set(self.current_encounter_fields) & set(self.denied_fields)
        if leaked:
            raise ValueError(f"task {self.name}: denied fields in allowlist: {sorted(leaked)}")


def load_task_configs(path=TASK_CONFIG_PATH) -> dict[str, TaskConfig]:
    raw = yaml.safe_load(open(path, encoding="utf-8"))
    defaults = raw.get("defaults", {})
    return {name: TaskConfig(name=name, defaults=defaults, **spec) for name, spec in raw["tasks"].items()}


def get_task(name: str) -> TaskConfig:
    tasks = load_task_configs()
    if name not in tasks:
        raise KeyError(f"unknown task {name!r}; known: {sorted(tasks)}")
    return tasks[name]


def data_end(tables: dict[str, pd.DataFrame], cfg: TaskConfig) -> pd.Timestamp:
    configured = cfg.defaults.get("data_end")
    if configured:
        return pd.Timestamp(configured)
    return tables["encounters"]["start_time"].max()


def build_index_events(tables: dict[str, pd.DataFrame], cfg: TaskConfig) -> pd.DataFrame:
    """One row per index event: index_id, patient_id, cutoff, label, plus exclusion bookkeeping.

    Returns columns: index_id (= encounter_id of the index encounter), patient_id, cutoff, label.
    Attribute ``exclusions`` (dict reason -> count) is attached via ``df.attrs``.
    """
    enc = tables["encounters"]
    idx = enc[enc["encounter_type"] == cfg.index_encounter_type].copy()
    excluded: dict[str, int] = {}

    def drop(mask: pd.Series, reason: str) -> None:
        nonlocal idx
        mask = mask.fillna(False).astype(bool)
        if mask.any():
            excluded[reason] = excluded.get(reason, 0) + int(mask.sum())
        idx = idx[~mask]

    # cutoff
    anchor = idx[cfg.cutoff["anchor"]]
    if cfg.cutoff.get("fallback_anchor"):
        anchor = anchor.fillna(idx[cfg.cutoff["fallback_anchor"]])
    idx["cutoff"] = anchor + pd.Timedelta(minutes=cfg.cutoff.get("offset_minutes", 0))
    drop(idx["cutoff"].isna(), "missing_cutoff_anchor")

    # adults only (unknown age kept)
    pats = tables["patients"].set_index("patient_id")
    age = (idx["cutoff"] - idx["patient_id"].map(pats["birth_date"])).dt.days / 365.25
    drop(age < cfg.defaults.get("min_age", 18), "under_min_age")

    for col, values in cfg.exclude.items():
        if col in idx.columns:
            drop(idx[col].isin(values), f"{col}_in_{'/'.join(values)}")

    end = data_end(tables, cfg)
    kind = cfg.label["kind"]
    if kind == "ed_disposition":
        drop(idx["ed_disposition"].isna(), "missing_label")
        idx["label"] = idx["ed_disposition"].isin(cfg.label["positive"]).astype(int)
    elif kind == "readmission":
        window = pd.Timedelta(days=cfg.label["window_days"])
        drop(idx["end_time"].isna(), "missing_discharge_time")
        if cfg.exclude.get("incomplete_followup", True):
            drop(idx["end_time"] + window > end, "incomplete_followup")
        idx["label"] = _readmitted(idx, enc, cfg, window)
        if cfg.exclude.get("died_within_window_without_readmission", True):
            death = idx["patient_id"].map(pats["death_time"])
            died = (death > idx["end_time"]) & (death <= idx["end_time"] + window) & (idx["label"] == 0)
            drop(died, "died_within_window_without_readmission")
    else:
        raise ValueError(f"unknown label kind {kind}")

    out = idx[["encounter_id", "patient_id", "cutoff", "label"]].rename(columns={"encounter_id": "index_id"})
    out = out.sort_values(["cutoff", "index_id"]).reset_index(drop=True)
    out.attrs["exclusions"] = excluded
    out.attrs["task"] = cfg.name
    return out


def _readmitted(idx: pd.DataFrame, enc: pd.DataFrame, cfg: TaskConfig, window: pd.Timedelta) -> pd.Series:
    """1 if the patient has an unplanned inpatient admission starting in (discharge, discharge + window]."""
    planned = cfg.label.get("planned_admission_types", [])
    readm = enc[(enc["encounter_type"] == "inpatient") & ~enc["admission_type"].isin(planned)]
    readm = readm[["patient_id", "encounter_id", "start_time"]].rename(
        columns={"encounter_id": "readm_id", "start_time": "readm_start"})
    pairs = idx[["encounter_id", "patient_id", "end_time"]].merge(readm, on="patient_id")
    hit = pairs[(pairs["readm_id"] != pairs["encounter_id"])
                & (pairs["readm_start"] > pairs["end_time"])
                & (pairs["readm_start"] <= pairs["end_time"] + window)]
    return idx["encounter_id"].isin(set(hit["encounter_id"])).astype(int)


def prevalence(index_events: pd.DataFrame) -> float:
    return float(np.mean(index_events["label"])) if len(index_events) else float("nan")
