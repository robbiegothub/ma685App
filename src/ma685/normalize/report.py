"""NormalizationReport: what the normalizer did, per field and per column. JSON + Markdown."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class NormalizationReport:
    source: str = ""
    field_counts: dict = field(default_factory=dict)            # "table.field" -> Counter(status)
    unmapped_terms: Counter = field(default_factory=Counter)    # ("table.field", term) -> n
    review_terms: Counter = field(default_factory=Counter)
    date_formats: dict = field(default_factory=dict)            # "site.file.column" -> infer_column_format info
    unit_conversions: Counter = field(default_factory=Counter)  # "table:code:from->to" -> n
    impossible_values: Counter = field(default_factory=Counter) # "table:code" -> n
    impossible_examples: list = field(default_factory=list)
    duplicates: dict = field(default_factory=dict)
    quarantine_counts: dict = field(default_factory=lambda: defaultdict(Counter))  # table -> reason -> n
    quarantined: dict = field(default_factory=dict, repr=False)  # table -> DataFrame (+ _reason)
    rows_in: dict = field(default_factory=dict)
    rows_out: dict = field(default_factory=dict)
    column_map: dict = field(default_factory=dict)
    auto_confirmed_columns: bool = False
    derived: Counter = field(default_factory=Counter)           # "table.field:rule" -> n
    warnings: list = field(default_factory=list)
    accuracy: dict | None = None                                # filled by score_against_truth
    field_precision: dict = field(default_factory=dict)         # "table.field" -> auto precision (scoring)
    _q_parts: dict = field(default_factory=lambda: defaultdict(list), repr=False)

    # ---- recording -----------------------------------------------------------------------------
    def quarantine(self, table: str, rows: pd.DataFrame, reason: str) -> None:
        if rows is None or len(rows) == 0:
            return
        q = rows.copy()
        q["_reason"] = reason
        self._q_parts[table].append(q.astype(object))
        self.quarantine_counts[table][reason] += len(rows)

    def finalize(self) -> None:
        for t, parts in self._q_parts.items():
            self.quarantined[t] = pd.concat(parts, ignore_index=True)

    # ---- output ----------------------------------------------------------------------------------
    def fields(self) -> dict:
        out = {}
        for k, c in sorted(self.field_counts.items()):
            n = int(sum(c.values()))
            if n == 0:
                continue
            out[k] = {"n": n, "auto": int(c.get("auto", 0) + c.get("confirmed", 0)), "review": int(c.get("review", 0)),
                      "unmapped": int(c.get("unmapped", 0) + c.get("rejected", 0)),
                      "pct_auto": round(100 * (c.get("auto", 0) + c.get("confirmed", 0)) / n, 2),
                      "pct_review": round(100 * c.get("review", 0) / n, 2),
                      "pct_unmapped": round(100 * (c.get("unmapped", 0) + c.get("rejected", 0)) / n, 2),
                      "auto_precision": self.field_precision.get(k)}
        return out

    def to_dict(self) -> dict:
        d = {
            "source": self.source,
            "fields": self.fields(),
            "unmapped_terms": [{"field": f, "term": t, "count": int(n)}
                               for (f, t), n in self.unmapped_terms.most_common(200)],
            "review_terms": [{"field": f, "term": t, "count": int(n)}
                             for (f, t), n in self.review_terms.most_common(200)],
            "date_ambiguity": {k: {"format": v.get("format"), "ambiguous_count": int(v.get("ambiguous_count", 0)),
                                   "decided_by": v.get("decided_by"), "order": v.get("order"),
                                   "fallback_order": v.get("fallback_order"), "flagged": bool(v.get("flagged")),
                                   "evidence": v.get("evidence", {})}
                               for k, v in sorted(self.date_formats.items())},
            "unit_conversions": dict(self.unit_conversions.most_common()),
            "impossible_values": dict(self.impossible_values.most_common()),
            "impossible_examples": self.impossible_examples[:50],
            "duplicates": self.duplicates,
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "rows_quarantined": {t: dict(c) for t, c in self.quarantine_counts.items() if c},
            "derived_values": dict(self.derived.most_common()),
            "column_map": self.column_map,
            "auto_confirmed_columns": self.auto_confirmed_columns,
            "warnings": self.warnings,
        }
        if self.accuracy is not None:
            d["accuracy"] = self.accuracy
        return d

    to_r_dict = to_dict

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def to_markdown(self) -> str:
        d = self.to_dict()
        L = [f"# Normalization report{(' - ' + self.source) if self.source else ''}", ""]
        if self.auto_confirmed_columns:
            L += ["> **Column map auto-confirmed (synthetic/demo only).** Real data needs a human-confirmed "
                  "`config/column_map.yaml`.", ""]
        if self.accuracy:
            L += ["## Accuracy against the truth key", "", "| metric | value |", "|---|---|"]
            L += [f"| {k} | {v} |" for k, v in self.accuracy.items() if not isinstance(v, dict)]
            L.append("")
        L += ["## Mapping status per field", "", "| field | n | % auto | % review | % unmapped | auto precision |",
              "|---|---:|---:|---:|---:|---:|"]
        for k, v in d["fields"].items():
            ap = "" if v["auto_precision"] is None else f"{v['auto_precision']:.3f}"
            L.append(f"| {k} | {v['n']} | {v['pct_auto']} | {v['pct_review']} | {v['pct_unmapped']} | {ap} |")
        L += ["", "## Unmapped terms (most frequent)", "", "| field | term | count |", "|---|---|---:|"]
        L += [f"| {r['field']} | {str(r['term']).replace('|', '/')} | {r['count']} |" for r in d["unmapped_terms"][:50]]
        L += ["", "## Date formats per column", "", "| column | format | decided by | ambiguous values | flagged |",
              "|---|---|---|---:|---|"]
        for k, v in d["date_ambiguity"].items():
            L.append(f"| {k} | {v['format'] or ''} | {v['decided_by']} | {v['ambiguous_count']} | "
                     f"{'YES' if v['flagged'] else ''} |")
        L += ["", "## Unit conversions", "", "| conversion | rows |", "|---|---:|"]
        L += [f"| {k} | {n} |" for k, n in d["unit_conversions"].items()]
        L += ["", "## Impossible values (set to NA, not clipped)", "", "| measure | rows |", "|---|---:|"]
        L += [f"| {k} | {n} |" for k, n in d["impossible_values"].items()]
        L += ["", "## Duplicates and conflicts (flagged, never merged)", ""]
        for k, v in d["duplicates"].items():
            L.append(f"- **{k}**: {len(v) if isinstance(v, list) else v}")
            if isinstance(v, list):
                for item in v[:10]:
                    L.append(f"  - {item}")
        L += ["", "## Rows quarantined by the normalizer", "", "| table | reason | rows |", "|---|---|---:|"]
        for t, c in d["rows_quarantined"].items():
            L += [f"| {t} | {r} | {n} |" for r, n in c.items()]
        if d["derived_values"]:
            L += ["", "## Derived values (documented rules)", "", "| rule | rows |", "|---|---:|"]
            L += [f"| {k} | {n} |" for k, n in d["derived_values"].items()]
        if self.warnings:
            L += ["", "## Warnings", ""] + [f"- {w}" for w in self.warnings]
        return "\n".join(L) + "\n"

    def write(self, out_dir) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "normalization_report.json").write_text(self.to_json(), encoding="utf-8")
        (out / "normalization_report.md").write_text(self.to_markdown(), encoding="utf-8")
        for t, df in self.quarantined.items():
            df.astype("string").to_parquet(out / f"normalization_quarantine_{t}.parquet", index=False)
        return out / "normalization_report.json"
