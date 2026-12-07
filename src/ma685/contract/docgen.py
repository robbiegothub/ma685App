"""Generate docs/data_contract.md from spec.py so the doc can never drift from the code."""
from __future__ import annotations

from pathlib import Path

from .. import REPO_ROOT
from .spec import LABEL_DEFINITIONS, PROVENANCE, TABLES

HEADER = """# Data contract

> GENERATED from `src/ma685/contract/spec.py` by `python -m ma685 export-contract`. Do not edit by hand.

All model code reads ONLY these tables. `load_raw()` in `src/ma685/io/adapter.py` maps any source
(synthetic, a public stand-in, the real extract) onto them. When real data arrives, only the adapter changes.

**Conventions**
- Tidy/long tables keyed by `patient_id`, and by `encounter_id` where relevant.
- Timestamps are timezone-naive in ONE local time zone. The adapter converts.
- Categorical fields use the listed vocabularies. Unmapped source values become `unknown`/`other`
  in lenient mode and are counted in the data-quality report.
- **known_time**: every feature-bearing row has a time at which it became available. The leakage
  guard keeps a row for an index event only if `known_time < cutoff` (strictly before). Rows whose
  known_time is missing are treated as never available.
- Columns marked LABEL/CENSORING ONLY never become features.

**Assumptions to confirm with the real data** are marked ASSUMPTION.
"""


def render() -> str:
    parts = [HEADER, "\n## Label definitions\n", LABEL_DEFINITIONS.strip(), "\n## Tables"]
    for t in [*TABLES.values(), PROVENANCE]:
        parts.append(f"\n## `{t.name}`  ({t.group})\n\n{t.description}\n")
        parts.append(f"- **known_time rule:** {t.known_time_rule}")
        if t.primary_key:
            parts.append(f"- **key:** {', '.join(f'`{k}`' for k in t.primary_key)}")
        if t.label_only:
            parts.append(f"- **label/censoring only (never features):** {', '.join(t.label_only)}")
        parts.append("\n| field | type | units | allowed values / range | nullable | description |")
        parts.append("|---|---|---|---|---|---|")
        for f in t.fields:
            allowed = ", ".join(map(str, f.allowed)) if f.allowed else (
                f"{f.value_range[0]}-{f.value_range[1]}" if f.value_range else "")
            parts.append(
                f"| `{f.name}` | {f.dtype} | {f.units or ''} | {allowed} | {'yes' if f.nullable else 'no'} "
                f"| {f.description.replace('|', '/')} |"
            )
    return "\n".join(parts) + "\n"


def write(path: Path | None = None) -> Path:
    path = path or REPO_ROOT / "docs" / "data_contract.md"
    path.write_text(render(), encoding="utf-8")
    return path
