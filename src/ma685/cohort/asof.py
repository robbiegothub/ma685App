"""The leakage guard. Feature builders see patient data ONLY through ``AsOfView``.

Rules enforced here, not by convention:
1. A row is visible to an index event only if ``known_time < cutoff`` (strictly before). Rows with
   an unknown (NaT) known_time are never visible.
2. Index-encounter fields are exposed only through the task's allowlist
   (``current_encounter_fields``). Denied fields raise.
3. Tables listed in ``current_encounter_denied_tables`` never expose rows from the index encounter,
   whatever their timestamp says.
4. Label/censoring-only columns (e.g. patients.death_time) are never exposed.

Every row returned carries ``index_id``, ``cutoff``, ``is_current`` (the row belongs to the index
encounter or, for an admission, to the ED visit that led to it) and ``age_at_known`` (cutoff - known_time).
"""
from __future__ import annotations

import pandas as pd

from ..contract.spec import TABLES
from ..contract.timing import add_known_time
from .tasks import TaskConfig

CHILD_TABLES = ("diagnoses", "labs", "vitals", "medications", "allergies", "complications", "encounters")


class LeakageError(RuntimeError):
    pass


class AsOfView:
    def __init__(self, tables: dict[str, pd.DataFrame], index_events: pd.DataFrame, cfg: TaskConfig):
        self.cfg = cfg
        self._tables = add_known_time(tables, coding_lag_days=cfg.defaults.get("coding_lag_days", 0))
        ix = index_events[["index_id", "patient_id", "cutoff"]].copy()
        enc = tables["encounters"].set_index("encounter_id")
        # The "current episode" = index encounter + (for admissions) the ED visit it came from.
        ix["linked_ed_id"] = ix["index_id"].map(enc["linked_ed_encounter_id"])
        self.index = ix.reset_index(drop=True)
        self.audit: dict[str, dict[str, int]] = {}

    # ------------------------------------------------------------------ patient-level
    def patients(self) -> pd.DataFrame:
        """Static demographics joined to index events. Label-only columns removed."""
        pats = self._tables["patients"].drop(columns=list(TABLES["patients"].label_only))
        return self.index[["index_id", "patient_id", "cutoff"]].merge(pats, on="patient_id", how="left")

    def index_encounter(self) -> pd.DataFrame:
        """Allowlisted fields of the index encounter itself."""
        fields = self.cfg.current_encounter_fields
        denied = set(fields) & set(self.cfg.denied_fields)
        if denied:
            raise LeakageError(f"denied index-encounter fields requested: {sorted(denied)}")
        enc = self._tables["encounters"][["encounter_id", *fields]]
        out = self.index[["index_id", "cutoff"]].merge(enc, left_on="index_id", right_on="encounter_id", how="left")
        # An allowlisted timestamp field must itself be known by the cutoff (e.g. triage_time).
        for f in fields:
            if pd.api.types.is_datetime64_any_dtype(out[f]):
                late = out[f] >= out["cutoff"]
                if f == "end_time" and self.cfg.cutoff["anchor"] == "end_time":
                    late = out[f] > out["cutoff"]  # discharge time defines the cutoff itself
                out.loc[late, f] = pd.NaT
        return out.drop(columns=["encounter_id"])

    # ------------------------------------------------------------------ row-level
    def rows(self, table: str) -> pd.DataFrame:
        """All rows of ``table`` visible at each index event's cutoff (long format)."""
        if table not in CHILD_TABLES:
            raise KeyError(table)
        df = self._tables[table]
        merged = self.index.merge(df, on="patient_id", how="inner", suffixes=("", "_row"))
        n0 = len(merged)
        has_time = merged["known_time"].notna()
        visible = has_time & (merged["known_time"] < merged["cutoff"])
        if "encounter_id" in merged:
            is_current = (merged["encounter_id"] == merged["index_id"]) | (
                merged["encounter_id"] == merged["linked_ed_id"])
            merged["is_current"] = is_current.fillna(False).astype(bool)
            if table == "encounters":
                visible &= merged["encounter_id"] != merged["index_id"]
            if table in self.cfg.current_encounter_denied_tables:
                visible &= ~(merged["encounter_id"] == merged["index_id"]).fillna(False)
        else:
            merged["is_current"] = False
        out = merged[visible].copy()
        out["age_at_known"] = out["cutoff"] - out["known_time"]
        self.audit[table] = {"candidate_rows": n0, "missing_known_time": int((~has_time).sum()),
                             "after_cutoff_or_denied": int((has_time & ~visible).sum()), "visible": len(out)}
        assert (out["known_time"] < out["cutoff"]).all()  # invariant, cheap
        return out.drop(columns=["linked_ed_id"])
