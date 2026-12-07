"""QualityReport: what the cleaner did, table by table. Nothing is changed or dropped silently."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .rules import ISSUES


@dataclass
class QualityReport:
    strict: bool
    rows_in: dict[str, int] = field(default_factory=dict)
    rows_out: dict[str, int] = field(default_factory=dict)
    counts: dict[str, dict[str, int]] = field(default_factory=dict)   # {table: {issue: n}}
    rows_quarantined: dict[str, int] = field(default_factory=dict)
    quarantined: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)  # rows + "_reason"
    possible_duplicate_patients: list[dict] = field(default_factory=list)
    _q_parts: dict[str, list[pd.DataFrame]] = field(default_factory=dict, repr=False)

    # ---- recording ----------------------------------------------------------------------
    def add(self, table: str, issue: str, n: int = 1) -> None:
        n = int(n)
        if n <= 0:
            return
        if issue not in ISSUES:
            raise KeyError(f"undocumented quality issue {issue!r}; add it to rules.ISSUES")
        t = self.counts.setdefault(table, {})
        t[issue] = t.get(issue, 0) + n

    def quarantine(self, table: str, rows: pd.DataFrame, reason: str) -> None:
        if len(rows) == 0:
            return
        self.add(table, reason, len(rows))
        q = rows.copy()
        q["_reason"] = reason
        self._q_parts.setdefault(table, []).append(q)
        self.rows_quarantined[table] = self.rows_quarantined.get(table, 0) + len(rows)

    def finalize(self) -> None:
        for name, parts in self._q_parts.items():
            parts = [p.astype(object) for p in parts]
            self.quarantined[name] = pd.concat(parts, ignore_index=True)

    # ---- queries / output ----------------------------------------------------------------
    def count(self, table: str, issue: str) -> int:
        return self.counts.get(table, {}).get(issue, 0)

    def to_dict(self) -> dict:
        used = sorted({i for t in self.counts.values() for i in t})
        return {
            "strict": self.strict,
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "rows_quarantined": self.rows_quarantined,
            "counts": self.counts,
            "possible_duplicate_patients": self.possible_duplicate_patients,
            "issue_definitions": {i: ISSUES[i] for i in used},
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def write(self, out_dir: str | Path) -> Path:
        """Write quality_report.json and quarantine_<table>.parquet (rows with a ``_reason`` column)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "quality_report.json").write_text(self.to_json(), encoding="utf-8")
        for name, df in self.quarantined.items():
            # mixed raw types are possible in quarantined rows; store as text for review
            df.astype("string").to_parquet(out / f"quarantine_{name}.parquet", index=False)
        return out / "quality_report.json"

    def summary(self) -> str:
        lines = [f"QualityReport(strict={self.strict})"]
        for name in self.rows_in:
            lines.append(f"  {name:<14} in={self.rows_in.get(name, 0):>8} out={self.rows_out.get(name, 0):>8} "
                         f"quarantined={self.rows_quarantined.get(name, 0):>6}")
            for issue, n in sorted(self.counts.get(name, {}).items()):
                lines.append(f"      {issue:<34}{n:>8}")
        if self.possible_duplicate_patients:
            lines.append(f"  possible duplicate patient groups: {len(self.possible_duplicate_patients)}")
        return "\n".join(lines)
