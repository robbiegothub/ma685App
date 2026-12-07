"""Provenance log (contract table ``provenance``), review queue and human review decisions."""
from __future__ import annotations

import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .. import REPO_ROOT
from ..contract.schemas import PROVENANCE_SCHEMA, coerce, empty_table
from .config import load_config
from .text import clean_str

log = logging.getLogger(__name__)

PROV_COLS = ["table", "row_id", "field", "raw_value", "normalized_value", "method", "confidence", "status", "source"]
DECISION_COLS = ["table", "row_id", "field", "raw_value", "decision", "corrected_value", "reviewer", "decided_at",
                 "note"]


def _s(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    if isinstance(v, pd.Timestamp):
        return None if pd.isna(v) else v.isoformat(sep=" ")
    if v is pd.NaT or v is pd.NA:
        return None
    if isinstance(v, (float, np.floating)):
        return repr(round(float(v), 6))
    return str(v)


class ProvLog:
    """Collects provenance rows column-wise (fast for large extracts) plus per-field status counters."""

    def __init__(self):
        self.parts: list[pd.DataFrame] = []
        self.rows: list[dict] = []
        self.field_counts: dict[str, Counter] = defaultdict(Counter)   # "table.field" -> status counts
        self.candidates: dict[tuple, list] = {}                         # (table, field, raw) -> candidates

    def add(self, table, row_id, field, raw, norm, method, confidence, status, source=None) -> None:
        self.rows.append({"table": table, "row_id": row_id, "field": field, "raw_value": _s(raw),
                          "normalized_value": _s(norm), "method": method, "confidence": float(confidence),
                          "status": status, "source": source})

    def add_frame(self, df: pd.DataFrame) -> None:
        if len(df):
            self.parts.append(df[PROV_COLS])

    def count(self, table: str, field: str, statuses) -> None:
        c = self.field_counts[f"{table}.{field}"]
        for k, v in Counter(statuses).items():
            if k is not None:
                c[k] += int(v)

    def to_frame(self) -> pd.DataFrame:
        parts = list(self.parts)
        if self.rows:
            parts.append(pd.DataFrame(self.rows, columns=PROV_COLS))
        if not parts:
            return empty_table("provenance")
        df = pd.concat(parts, ignore_index=True)
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0).clip(0, 1)
        df = df.drop_duplicates(["table", "row_id", "field"], keep="last").reset_index(drop=True)
        return coerce("provenance", df)


def validate_provenance(df: pd.DataFrame) -> pd.DataFrame:
    return PROVENANCE_SCHEMA.validate(df, lazy=True)


def build_review_queue(prov: pd.DataFrame, candidates: dict | None = None) -> pd.DataFrame:
    """Provenance rows with status review/unmapped plus the top-3 candidates and how often the raw value occurs."""
    q = prov[prov["status"].isin(["review", "unmapped"])].copy()
    if q.empty:
        cols = PROV_COLS + [f"candidate_{i}" for i in (1, 2, 3)] + ["n_same_raw"]
        return pd.DataFrame(columns=cols)
    q["n_same_raw"] = q.groupby(["table", "field", "raw_value"], dropna=False)["row_id"].transform("size")
    candidates = candidates or {}

    def fmt(c):
        if not isinstance(c, dict):
            return None
        if "value" in c and len(c) == 1:
            return str(c["value"])
        label = c.get("preferred_term") or c.get("concept_id")
        code = f" [{c['code']}]" if c.get("code") else ""
        grp = f" -> {c['group']}" if c.get("group") else ""
        sc = f" ({c['score']:.2f})" if isinstance(c.get("score"), (int, float)) else ""
        return f"{label}{code}{grp}{sc}"

    cl = [candidates.get((t, f, r)) or [] for t, f, r in zip(q["table"], q["field"], q["raw_value"])]
    for i in (1, 2, 3):
        q[f"candidate_{i}"] = [fmt(c[i - 1]) if len(c) >= i else None for c in cl]
    return q.sort_values(["table", "field", "n_same_raw"], ascending=[True, True, False]).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ decisions
def decisions_path(path=None) -> Path:
    p = Path(path) if path else Path(load_config()["review_decisions_path"])
    return p if p.is_absolute() else REPO_ROOT / p


def load_review_decisions(path=None) -> pd.DataFrame:
    p = decisions_path(path)
    if not p.exists():
        return pd.DataFrame(columns=DECISION_COLS)
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    for c in DECISION_COLS:
        if c not in df:
            df[c] = ""
    df["decision"] = df["decision"].str.strip().str.lower()
    bad = ~df["decision"].isin(["confirmed", "rejected"])
    if bad.any():
        log.warning("%d review decisions ignored (decision must be confirmed|rejected)", int(bad.sum()))
    return df[~bad].reset_index(drop=True)


def generic_decisions(decisions: pd.DataFrame) -> dict:
    """(table, field, raw_value) -> (decision, corrected_value) for rows with row_id '*' or empty."""
    out = {}
    for r in decisions.itertuples(index=False):
        if str(r.row_id).strip() in ("", "*"):
            out[(r.table, r.field, str(r.raw_value).strip())] = (r.decision, clean_str(r.corrected_value))
    return out


def apply_review_decisions(provenance: pd.DataFrame, path=None) -> pd.DataFrame:
    """Re-apply human decisions from config/review_decisions.csv to a provenance table.

    A decision row matches (table, row_id, field) exactly, or every row with the same (table, field,
    raw_value) when row_id is '*' or empty. confirmed -> status confirmed (and normalized_value replaced by
    corrected_value when given); rejected -> status rejected (normalized_value kept for audit).
    """
    dec = load_review_decisions(path)
    prov = provenance.copy()
    if dec.empty or prov.empty:
        return prov
    prov["status"] = prov["status"].astype(object)
    prov["normalized_value"] = prov["normalized_value"].astype(object)
    prov["method"] = prov["method"].astype(object)
    specific = {(r.table, r.row_id, r.field): (r.decision, clean_str(r.corrected_value))
                for r in dec.itertuples(index=False) if str(r.row_id).strip() not in ("", "*")}
    generic = generic_decisions(dec)
    keys_s = list(zip(prov["table"], prov["row_id"], prov["field"]))
    keys_g = list(zip(prov["table"], prov["field"], prov["raw_value"].astype(object).map(
        lambda x: "" if x is None or x is pd.NA else str(x).strip())))
    for i, (ks, kg) in enumerate(zip(keys_s, keys_g)):
        d = specific.get(ks) or generic.get(kg)
        if not d:
            continue
        decision, corrected = d
        prov.iat[i, prov.columns.get_loc("status")] = decision
        prov.iat[i, prov.columns.get_loc("method")] = f"{prov.iat[i, prov.columns.get_loc('method')]}+review"
        if decision == "confirmed" and corrected:
            prov.iat[i, prov.columns.get_loc("normalized_value")] = corrected
        prov.iat[i, prov.columns.get_loc("confidence")] = 1.0 if decision == "confirmed" else 0.0
    return coerce("provenance", prov)
