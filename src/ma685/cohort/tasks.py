"""Task definitions: index events, cutoffs, labels and exclusions (config/tasks.yaml).

Binary tasks (ed_admit_triage, readmit30_discharge): ``label`` is 0/1.
dx_check (multi-class): ``label`` is a class string (one of the N target groups or ``other``); index events
also carry ``true_group`` / ``proposed_group`` (the raw modeling groups), ``proposed_class`` (target group or
``out_of_scope``) and ``initial_correct`` (proposed_class == label). The N target classes are chosen by
frequency of FINAL diagnoses on the TRAINING split only: ``train.py`` calls ``fit_target_classes`` on the
training events and then ``assign_dx_classes`` to relabel every event with the fitted classes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd
import yaml

from .. import REPO_ROOT

TASK_CONFIG_PATH = REPO_ROOT / "config" / "tasks.yaml"
DX_TARGETS_PATH = REPO_ROOT / "config" / "diagnosis_targets.yaml"
OUT_OF_SCOPE = "out_of_scope"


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
    # optional per-task leak-screen settings: {auroc: float, allowlist: [{feature, reason, class?}]}
    leak_screen: dict = field(default_factory=dict)

    def leak_screen_settings(self) -> tuple[float, list[dict]]:
        """(threshold, allowlist): task-level settings override / extend the defaults."""
        ls = self.leak_screen or {}
        thr = float(ls.get("auroc", self.defaults.get("leak_screen_auroc", 0.85)))
        allow = list(self.defaults.get("leak_screen_allowlist") or []) + list(ls.get("allowlist") or [])
        return thr, allow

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


def build_index_events(tables: dict[str, pd.DataFrame], cfg: TaskConfig,
                       target_classes: list[str] | None = None) -> pd.DataFrame:
    """One row per index event: index_id, patient_id, cutoff, label, plus exclusion bookkeeping.

    Returns columns: index_id (= encounter_id of the index encounter), patient_id, cutoff, label.
    dx_check adds true_group, proposed_group, proposed_class, initial_correct. ``target_classes`` (dx_check
    only) are the fitted target groups; None = fit them on the events passed in (train.py refits them on
    the training split and relabels with ``assign_dx_classes``).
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

    if cfg.label["kind"] == "final_diagnosis_group":
        return _dx_check_events(tables, cfg, idx, target_classes)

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
    """Binary tasks: share of positives. dx_check: share of IN-SCOPE initial diagnoses that were confirmed
    (out-of-scope proposals are not counted as incorrect; see ``out_of_scope_share``)."""
    if not len(index_events):
        return float("nan")
    if "initial_correct" in index_events:
        ins = index_events["proposed_class"] != OUT_OF_SCOPE
        return float(np.mean(index_events.loc[ins, "initial_correct"])) if ins.any() else float("nan")
    return float(np.mean(index_events["label"]))


def out_of_scope_share(index_events: pd.DataFrame) -> float:
    """dx_check: share of index events whose proposed diagnosis is not a modeled class."""
    if not len(index_events) or "proposed_class" not in index_events:
        return float("nan")
    return float(np.mean(index_events["proposed_class"] == OUT_OF_SCOPE))


# =============================================================================== dx_check
@lru_cache(maxsize=4)
def _load_targets_cached(path: str) -> dict:
    return yaml.safe_load(open(path, encoding="utf-8"))


def load_dx_targets(path=DX_TARGETS_PATH) -> dict:
    """config/diagnosis_targets.yaml as a dict (n_targets, other_class, pool)."""
    return _load_targets_cached(str(path))


def _prefix_lookup(targets: dict) -> list[tuple[str, str]]:
    """(prefix, group) pairs, longest prefix first, so the most specific code rule wins."""
    pairs = [(p.upper().replace(".", ""), g["id"]) for g in targets["pool"] for p in g.get("icd10_prefixes", [])]
    return sorted(pairs, key=lambda t: -len(t[0]))


def group_for_code(icd_code) -> str | None:
    """ICD-10 code -> dx_group from the shared vocabulary (ma685.normalize.vocab.group_for_code: curated
    concept, then the target prefixes of config/diagnosis_targets.yaml, then code family / ICD chapter).
    Falls back to the target prefixes alone if the vocabulary is unavailable."""
    try:
        from ..normalize.vocab import group_for_code as _vocab_group
    except ImportError:  # pragma: no cover
        _vocab_group = None
    if _vocab_group is not None:
        return _vocab_group(icd_code)
    code = str(icd_code).upper().replace(".", "").strip()
    return next((grp for pre, grp in _prefix_lookup(load_dx_targets()) if code.startswith(pre)), "other")


def group_ancestors(group: str | None) -> list[str]:
    """Parent groups of a dx_group (data/vocab/groups.csv parent_group), nearest first."""
    if not group:
        return []
    try:
        from ..normalize.vocab import get_vocab
        return list(get_vocab().ancestors(group))
    except Exception:  # pragma: no cover - vocabulary missing
        return []


def map_dx_group(dx: pd.DataFrame, targets: dict | None = None) -> pd.Series:
    """Modeling group of each diagnosis row: the ``dx_group`` column when present (filled by the normalizer
    from the vocabulary), else the ICD-10 code through the vocabulary's ``group_for_code`` (the same mapping
    the normalizer and the generator use, so clean, messy and API rows agree). Rows with neither a group nor
    a usable ICD-10 code get None (unmappable). Groups outside the pool become ``other`` in the labels."""
    out = pd.Series(None, index=dx.index, dtype=object)
    if "dx_group" in dx:
        g = dx["dx_group"].astype(object)
        out = g.map(lambda v: v.strip() if isinstance(v, str) and v.strip() else None).astype(object)
    if "icd_code" in dx:
        codes = dx["icd_code"].astype("string").str.upper().str.replace(".", "", regex=False).str.strip()
        codes = codes.where(codes != "")
        if "icd_version" in dx:   # ICD-9 codes are not mapped (ASSUMPTION: the data are ICD-10)
            codes = codes.where(pd.to_numeric(dx["icd_version"], errors="coerce").fillna(10) != 9)
        need = out.isna() & codes.notna()
        if need.any():
            uniq = {c: group_for_code(c) for c in codes[need].unique()}
            out[need] = codes[need].map(uniq).astype(object)
    out = out.astype(object)
    out[out.isna()] = None
    return out


def fit_target_classes(true_groups, targets: dict | None = None, n_targets: int | None = None) -> list[str]:
    """Top ``n_targets`` pool groups by frequency of the FINAL diagnosis (call on training events only).
    Ties are broken by pool order; groups never seen are not chosen. Returned in pool order."""
    targets = targets or load_dx_targets()
    n = int(n_targets if n_targets is not None else targets.get("n_targets", 10))
    pool = [g["id"] for g in targets["pool"]]
    counts = pd.Series(list(true_groups), dtype=object).value_counts()
    ranked = sorted([g for g in pool if counts.get(g, 0) > 0], key=lambda g: (-counts.get(g, 0), pool.index(g)))
    chosen = set(ranked[:n])
    return [g for g in pool if g in chosen]


def class_list(target_groups: list[str], targets: dict | None = None) -> list[str]:
    """Model classes: the target groups (pool order) + the ``other`` class."""
    targets = targets or load_dx_targets()
    return list(target_groups) + [targets.get("other_class", "other")]


def assign_dx_classes(events: pd.DataFrame, target_groups: list[str], targets: dict | None = None) -> pd.DataFrame:
    """(Re)compute label / proposed_class / initial_correct from true_group / proposed_group."""
    targets = targets or load_dx_targets()
    other = targets.get("other_class", "other")
    keep = set(target_groups)
    out = events.copy()
    out["label"] = out["true_group"].map(lambda g: g if g in keep else other).astype(object)
    out["proposed_class"] = out["proposed_group"].map(lambda g: g if g in keep else OUT_OF_SCOPE).astype(object)
    out["initial_correct"] = (out["proposed_class"] == out["label"]).astype(int)
    out.attrs = dict(events.attrs)
    out.attrs["target_classes"] = list(target_groups)
    return out


def _principal(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per encounter: the lowest seq_num (a missing seq_num counts as 1), earliest recorded first."""
    rows = rows.copy()
    rows["_seq"] = pd.to_numeric(rows["seq_num"], errors="coerce").fillna(1)
    rows = rows.sort_values(["encounter_id", "_seq", "recorded_time"], na_position="last", kind="stable")
    return rows.drop_duplicates("encounter_id").drop(columns="_seq").set_index("encounter_id")


def _dx_check_events(tables, cfg, idx, target_classes):
    excluded: dict[str, int] = {}

    def drop(mask: pd.Series, reason: str) -> None:
        nonlocal idx
        mask = mask.fillna(False).astype(bool)
        if mask.any():
            excluded[reason] = excluded.get(reason, 0) + int(mask.sum())
        idx = idx[~mask]

    targets =load_dx_targets(REPO_ROOT / cfg.label.get("targets_config", "config/diagnosis_targets.yaml"))
    dx = tables["diagnoses"]
    dx = dx[dx["encounter_id"].notna()]
    enc = tables["encounters"]

    # proposed (initial) diagnosis and cutoff
    init = _principal(dx[dx["dx_role"] == "initial"])
    if cfg.exclude.get("missing_initial_dx", True):
        drop(~idx["encounter_id"].isin(init.index), "missing_initial_dx")
    idx["cutoff"] = idx["encounter_id"].map(init["recorded_time"]) + pd.Timedelta(
        minutes=cfg.cutoff.get("offset_minutes", 0))
    drop(idx["cutoff"].isna(), "initial_dx_without_recorded_time")   # no fallback anchor (contract)
    # cutoff sanity: the check happens during the ED visit [arrival, departure]
    outside = (idx["cutoff"] < idx["start_time"]) | (idx["end_time"].notna() & (idx["cutoff"] > idx["end_time"]))
    drop(outside, "initial_dx_time_outside_visit")
    idx["proposed_group"] = idx["encounter_id"].map(map_dx_group(init.reset_index(), targets)
                                                    .set_axis(init.index)).astype(object)

    # adults only (unknown age kept)
    pats = tables["patients"].set_index("patient_id")
    age = (idx["cutoff"] - idx["patient_id"].map(pats["birth_date"])).dt.days / 365.25
    drop(age < cfg.defaults.get("min_age", 18), "under_min_age")
    for col, values in cfg.exclude.items():
        if col in idx.columns and isinstance(values, (list, tuple)):
            drop(idx[col].isin(values), f"{col}_in_{'/'.join(values)}")

    # truth: linked admission's final principal, else the ED visit's own final principal
    fin = _principal(dx[dx["dx_role"] == "final_principal"])
    fin_group = map_dx_group(fin.reset_index(), targets).set_axis(fin.index)
    adm = enc[(enc["encounter_type"] == "inpatient") & enc["linked_ed_encounter_id"].notna()]
    adm = adm.sort_values("start_time").drop_duplicates("linked_ed_encounter_id")
    adm_of_ed = adm.set_index("linked_ed_encounter_id")["encounter_id"]
    adm_id = idx["encounter_id"].map(adm_of_ed)
    from_adm = adm_id.map(fin_group)
    from_ed = idx["encounter_id"].map(fin_group)
    has_adm_final = adm_id.isin(fin.index)
    has_ed_final = idx["encounter_id"].isin(fin.index)
    # an admission final that cannot be mapped falls back to the ED final
    use_adm = has_adm_final & from_adm.notna()
    idx["true_group"] = from_adm.where(use_adm, from_ed).astype(object)
    idx["truth_source"] = np.where(use_adm, "admission", np.where(has_ed_final, "ed", None))
    if cfg.exclude.get("missing_final_dx", True):
        drop(~(has_adm_final | has_ed_final), "missing_final_dx")
    drop(idx["true_group"].isna(), "unmapped_final_dx")   # neither final could be mapped to a group

    out = idx[["encounter_id", "patient_id", "cutoff", "true_group", "proposed_group", "truth_source"]].rename(
        columns={"encounter_id": "index_id"})
    out["proposed_group"] = out["proposed_group"].where(out["proposed_group"].notna(), None)
    out = out.sort_values(["cutoff", "index_id"]).reset_index(drop=True)
    if target_classes is None:
        target_classes = fit_target_classes(out["true_group"], targets)
    out = assign_dx_classes(out, target_classes, targets)
    out = out[["index_id", "patient_id", "cutoff", "label", "true_group", "proposed_group", "proposed_class",
               "initial_correct", "truth_source"]]
    out.attrs["exclusions"] = excluded
    out.attrs["task"] = cfg.name
    out.attrs["target_classes"] = list(target_classes)
    return out
