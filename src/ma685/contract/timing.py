"""known_time rules: when each row became available. This is the basis of every leakage control.

``add_known_time`` adds a ``known_time`` column to every feature-bearing table. Rows whose
known_time cannot be determined get NaT, and the as-of guard treats NaT as NEVER available
(conservative: we do not guess).
"""
from __future__ import annotations

import pandas as pd

KNOWN_TIME_COLUMN = {
    "labs": "result_time",
    "vitals": "charttime",
    "medications": "recorded_time",
    "allergies": "recorded_time",
    "complications": "recorded_time",
}


def add_known_time(tables: dict[str, pd.DataFrame], coding_lag_days: float = 0.0) -> dict[str, pd.DataFrame]:
    out = dict(tables)
    for name, col in KNOWN_TIME_COLUMN.items():
        df = tables[name].copy()
        df["known_time"] = df[col]
        out[name] = df

    # Diagnoses: recorded_time if present, else encounter end_time, plus the coding lag.
    enc_end = tables["encounters"].set_index("encounter_id")["end_time"]
    dx = tables["diagnoses"].copy()
    fallback = dx["encounter_id"].map(enc_end)
    dx["known_time"] = dx["recorded_time"].fillna(fallback) + pd.Timedelta(days=coding_lag_days)
    out["diagnoses"] = dx

    # Encounters as PRIOR visits are known once finished.
    enc = tables["encounters"].copy()
    enc["known_time"] = enc["end_time"]
    out["encounters"] = enc
    return out
