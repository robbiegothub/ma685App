"""Pandera schemas generated from ``spec.py``. Used by adapters, the generator and tests."""
from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from .spec import PROVENANCE, TABLES, Field, Table

_DTYPES = {
    "str": pd.StringDtype(),
    "int": pd.Int64Dtype(),
    "float": "float64",
    "bool": pd.BooleanDtype(),
    "datetime": "datetime64[ns]",
}


def _column(f: Field) -> pa.Column:
    checks = []
    if f.allowed is not None:
        checks.append(pa.Check.isin(list(f.allowed)))
    if f.value_range is not None:
        checks.append(pa.Check.in_range(*f.value_range))
    return pa.Column(_DTYPES[f.dtype], checks=checks, nullable=f.nullable, unique=f.unique, coerce=True)


def build_schema(table: Table) -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {f.name: _column(f) for f in table.fields},
        strict=True,  # no undeclared columns: adapters must map onto the contract explicitly
        ordered=False,
        name=table.name,
    )


SCHEMAS: dict[str, pa.DataFrameSchema] = {name: build_schema(t) for name, t in TABLES.items()}
PROVENANCE_SCHEMA = build_schema(PROVENANCE)


def _table(name: str) -> Table:
    return PROVENANCE if name == "provenance" else TABLES[name]


def empty_table(name: str) -> pd.DataFrame:
    """A zero-row DataFrame with the contract dtypes (useful for adapters missing a table)."""
    t = _table(name)
    return pd.DataFrame({f.name: pd.Series(dtype=_DTYPES[f.dtype]) for f in t.fields})


def coerce(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Coerce dtypes to the contract without validating values (lenient path)."""
    out = df.copy()
    for f in _table(name).fields:
        if f.name not in out:
            out[f.name] = pd.Series(pd.NA, index=out.index)
        if f.dtype == "datetime":
            out[f.name] = pd.to_datetime(out[f.name], errors="coerce").astype("datetime64[ns]")
        elif f.dtype in ("int",):
            out[f.name] = pd.to_numeric(out[f.name], errors="coerce").round().astype(pd.Int64Dtype())
        elif f.dtype == "float":
            out[f.name] = pd.to_numeric(out[f.name], errors="coerce").astype("float64")
        else:
            out[f.name] = out[f.name].astype(_DTYPES[f.dtype])
    return out[_table(name).field_names()]


def validate_tables(tables: dict[str, pd.DataFrame], lazy: bool = True) -> dict[str, pd.DataFrame]:
    """Strict validation. Raises pandera SchemaErrors listing every failure."""
    missing = set(TABLES) - set(tables)
    if missing:
        raise ValueError(f"missing contract tables: {sorted(missing)}")
    out = {name: SCHEMAS[name].validate(tables[name], lazy=lazy) for name in TABLES}
    _check_referential_integrity(out)
    return out


def _check_referential_integrity(t: dict[str, pd.DataFrame]) -> None:
    pids = set(t["patients"]["patient_id"])
    eids = set(t["encounters"]["encounter_id"])
    problems = []
    for name, df in t.items():
        if name != "patients" and "patient_id" in df:
            bad = ~df["patient_id"].isin(pids)
            if bad.any():
                problems.append(f"{name}: {int(bad.sum())} rows with unknown patient_id")
        if name != "encounters" and "encounter_id" in df:
            e = df["encounter_id"].dropna()
            bad = ~e.isin(eids)
            if bad.any():
                problems.append(f"{name}: {int(bad.sum())} rows with unknown encounter_id")
    if problems:
        raise ValueError("referential integrity failed: " + "; ".join(problems))
