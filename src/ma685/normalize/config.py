"""Settings for the normalization layer (config/normalization.yaml) and shared constants."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from .. import REPO_ROOT

CONFIG_PATH = REPO_ROOT / "config" / "normalization.yaml"
COLUMN_MAP_PATH = REPO_ROOT / "config" / "column_map.yaml"
VOCAB_DIR = REPO_ROOT / "data" / "vocab"
EXTERNAL_DIR = VOCAB_DIR / "external"
TARGETS_PATH = REPO_ROOT / "config" / "diagnosis_targets.yaml"
DECISION_SUPPORT_PATH = REPO_ROOT / "config" / "decision_support.yaml"

STATUSES = ("auto", "review", "unmapped", "rejected", "confirmed")

_DEFAULTS = {
    "thresholds": {"auto_accept": 0.92, "review": 0.75},
    "columns": {"auto_accept": 0.90, "min_candidate": 0.55, "sample_rows": 2000},
    "dates": {"min_unambiguous_evidence": 5, "local_timezone": "America/New_York", "ambiguous_default": "MDY",
              "two_digit_year_pivot": 30, "min_year": 1900, "max_years_ahead": 1},
    "review_queue_path": "{run_dir}/review_queue.csv",
    "review_decisions_path": "config/review_decisions.csv",
    "confidence": {},
    "fuzzy": {"max_confidence": 0.91, "min_length": 5, "ambiguity_margin": 0.04, "ambiguity_penalty": 0.08,
              "min_score": 0.60},
    "meaning_flip_pairs": [["hypo", "hyper"], ["brady", "tachy"]],
    "provenance": {"level": "changed"},
    "ids": {"prefix_site": "auto"},
    "nkda_terms": ["nkda", "nka", "no known allergies", "no known drug allergies", "none"],
    "not_a_result_terms": ["pending", "see note", "cancelled", "canceled"],
}

_CONF_DEFAULTS = {
    "exact": 1.0, "synonym": 0.98, "abbreviation": 0.97, "abbreviation_expanded": 0.95, "qualifier_stripped": 0.94,
    "icd_code": 0.99, "icd_code_external": 0.85, "icd_text_agree": 0.95, "icd_prefix": 0.85, "icd_unknown": 0.78, "code_text_conflict": 0.80,
    "contained_phrase_base": 0.80, "contained_phrase_span": 0.11, "ambiguous_abbreviation": 0.80,
    "negation_or_uncertainty": 0.80, "history_cue": 0.82, "category_synonym": 0.97, "category_keyword": 0.93,
    "derived_rule": 0.93, "unit_assumed": 0.80, "unit_conversion_high_risk": 0.85,
}


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict:
    p = Path(path) if path else CONFIG_PATH
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
    out = {}
    for k, v in _DEFAULTS.items():
        if isinstance(v, dict):
            out[k] = {**v, **(cfg.get(k) or {})}
        else:
            out[k] = cfg.get(k, v)
    out["confidence"] = {**_CONF_DEFAULTS, **(cfg.get("confidence") or {})}
    for k, v in cfg.items():
        out.setdefault(k, v)
    return out


def conf(name: str) -> float:
    return float(load_config()["confidence"][name])


def status_for(confidence: float) -> str:
    """auto >= auto_accept; review >= review; else unmapped (config/normalization.yaml)."""
    th = load_config()["thresholds"]
    if confidence >= th["auto_accept"]:
        return "auto"
    if confidence >= th["review"]:
        return "review"
    return "unmapped"


def review_conf() -> float:
    return float(load_config()["thresholds"]["review"])


def auto_conf() -> float:
    return float(load_config()["thresholds"]["auto_accept"])


@lru_cache(maxsize=1)
def heavy_normalization_fraction() -> float:
    try:
        cfg = yaml.safe_load(DECISION_SUPPORT_PATH.read_text(encoding="utf-8"))
        return float(cfg["normalization_notes"]["heavy_normalization_fraction"])
    except Exception:
        return 0.30


@lru_cache(maxsize=1)
def target_groups() -> dict:
    """{group_id: {"display": ..., "prefixes": [...]}} from config/diagnosis_targets.yaml."""
    cfg = yaml.safe_load(TARGETS_PATH.read_text(encoding="utf-8"))
    return {g["id"]: {"display": g.get("display", g["id"]),
                      "prefixes": [str(p).replace(".", "").upper() for p in g.get("icd10_prefixes", [])]}
            for g in cfg.get("pool", [])}


def target_group_for_code(code: str | None) -> str | None:
    """Target group whose icd10_prefixes match the (undotted) code; longest prefix wins."""
    if not code:
        return None
    c = code.replace(".", "").upper()
    best, best_len = None, 0
    for gid, g in target_groups().items():
        for p in g["prefixes"]:
            if c.startswith(p) and len(p) > best_len:
                best, best_len = gid, len(p)
    return best
