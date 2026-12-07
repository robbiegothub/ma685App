"""Data-quality layer between a source adapter and the contract.

``clean(tables, strict=True)``  validate only; raise on any contract failure.
``clean(tables, strict=False)`` never crash: apply the logged rules in ``rules.py``, quarantine bad
rows, and return contract-valid tables plus a ``QualityReport``.

Timestamp rules are CONSERVATIVE (they push rows toward "not available" rather than guess):
missing known-time stays NaT (never available), date-only timestamps move to the END of the day,
inverted lab times and inverted encounters are quarantined.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.errors as pe

from ..contract.schemas import SCHEMAS, coerce, empty_table, validate_tables
from ..contract.spec import TABLES
from . import rules as R
from .report import QualityReport


def clean(tables: dict[str, pd.DataFrame], strict: bool = True) -> tuple[dict[str, pd.DataFrame], QualityReport]:
    rep = QualityReport(strict=strict)
    rep.rows_in = {name: int(len(tables[name])) if name in tables else 0 for name in TABLES}
    if strict:
        out = validate_tables(tables)
        rep.rows_out = {k: int(len(v)) for k, v in out.items()}
        return out, rep
    out = _Cleaner(tables, rep).run()
    rep.rows_out = {k: int(len(v)) for k, v in out.items()}
    rep.finalize()
    return out, rep


def _str(s: pd.Series) -> pd.Series:
    return s.astype("string")


class _Cleaner:
    def __init__(self, tables: dict[str, pd.DataFrame], rep: QualityReport):
        self.rep = rep
        self.raw = tables
        self.t: dict[str, pd.DataFrame] = {}
        self.bad_eids: set[str] = set()

    # ---- helpers -----------------------------------------------------------------------------
    def q(self, name: str, mask, reason: str) -> None:
        """Quarantine rows of table ``name`` where mask is True."""
        if not (isinstance(mask, np.ndarray) and mask.dtype == bool):  # tolerate NA in nullable masks
            mask = pd.Series(np.asarray(mask, dtype=object)).fillna(False).astype(bool).to_numpy()
        if not mask.any():
            return
        df = self.t[name]
        self.rep.quarantine(name, df[mask], reason)
        self.t[name] = df[~mask].reset_index(drop=True)

    def run(self) -> dict[str, pd.DataFrame]:
        self.structure()
        self.types()
        self.required_ids()
        self.vocab()
        self.text_fields()
        self.exact_duplicates()
        self.encounter_rules()
        self.timestamps()
        self.units_and_ranges()
        self.near_duplicates()
        self.keys()
        self.required_fields()
        self.orphans()
        self.duplicate_patients()
        return self.finalize()

    # ---- 1. structure and types --------------------------------------------------------------
    def structure(self):
        for name, spec in TABLES.items():
            if name not in self.raw or self.raw[name] is None:
                self.rep.add(name, "missing_table")
                self.t[name] = empty_table(name)
                continue
            df = self.raw[name].copy().reset_index(drop=True)
            extra = [c for c in df.columns if c not in spec.field_names()]
            if extra:
                self.rep.add(name, "undeclared_column", len(extra))
                df = df.drop(columns=extra)
            for f in spec.fields:
                if f.name not in df.columns:
                    self.rep.add(name, "missing_column")
                    df[f.name] = pd.NA
            self.t[name] = df[spec.field_names()]

    def types(self):
        for name, spec in TABLES.items():
            df = self.t[name]
            for f in spec.fields:
                s = df[f.name]
                was = s.notna()
                if f.dtype == "datetime":
                    if not pd.api.types.is_datetime64_any_dtype(s):
                        s = pd.to_datetime(s.astype(object), errors="coerce", format="mixed")
                    if getattr(s.dt, "tz", None) is not None:  # contract: tz-naive local time
                        s = s.dt.tz_localize(None)
                    s = s.astype("datetime64[ns]")
                elif f.dtype in ("int", "float"):
                    s = pd.to_numeric(s, errors="coerce").astype("float64")
                else:
                    s = _str(s)
                    if f.allowed is None:  # ids / free text: strip; categoricals are handled by vocab()
                        st = s.str.strip()
                        self.rep.add(name, "whitespace_stripped", int((st != s).fillna(False).sum()))
                        s = st
                    empty = (s.str.strip() == "").fillna(False)
                    self.rep.add(name, "empty_string_to_null", int(empty.sum()))
                    s = s.mask(empty)
                self.rep.add(name, "unparseable_value", int((was & s.isna()).sum()))
                df[f.name] = s
            self.t[name] = df

    def required_ids(self):
        for name, spec in TABLES.items():
            df = self.t[name]
            for col in ("patient_id", "encounter_id"):
                f = next((x for x in spec.fields if x.name == col), None)
                if f is not None and not f.nullable:
                    self.q(name, df[col].isna().to_numpy(), "missing_required")
                    df = self.t[name]

    # ---- 2. vocabularies, codes, text ------------------------------------------------------------
    def vocab(self):
        for name, spec in TABLES.items():
            for f in spec.fields:
                if f.allowed is None or f.dtype != "str":
                    continue
                df = self.t[name]
                s = df[f.name]
                allowed = set(f.allowed)
                syn = R.SYNONYMS.get(f.name, {})
                fallback = "unknown" if "unknown" in allowed else ("other" if "other" in allowed else None)
                mapping, status = {}, {}
                for v in s.dropna().unique():
                    if v in allowed:
                        mapping[v], status[v] = v, "ok"
                        continue
                    k = R.norm_key(v)
                    tgt = k if k in allowed else syn.get(k)
                    if tgt in allowed:
                        mapping[v], status[v] = tgt, "vocab_mapped"
                    elif fallback is not None:
                        mapping[v], status[v] = fallback, "vocab_unmapped"
                    elif f.nullable:
                        mapping[v], status[v] = None, "vocab_unmapped_set_null"
                    else:
                        mapping[v], status[v] = None, "vocab_unmapped_quarantined"
                st = s.map(status)
                for issue in ("vocab_mapped", "vocab_unmapped", "vocab_unmapped_set_null"):
                    self.rep.add(name, issue, int((st == issue).sum()))
                df[f.name] = _str(s.map(mapping))
                self.t[name] = df
                self.q(name, (st == "vocab_unmapped_quarantined").to_numpy(), "vocab_unmapped_quarantined")

    def text_fields(self):
        dx = self.t["diagnoses"]
        code = dx["icd_code"]
        norm = code.str.replace(".", "", regex=False).str.replace(" ", "", regex=False).str.upper()
        self.rep.add("diagnoses", "icd_normalized", int((norm != code).fillna(False).sum()))
        dx["icd_code"] = norm
        ver = dx["icd_version"]
        infer = ver.isna() & norm.notna()
        dx.loc[infer, "icd_version"] = np.where(norm[infer].str[0].str.isalpha(), 10.0, 9.0)
        self.rep.add("diagnoses", "icd_version_inferred", int(infer.sum()))
        seq = dx["seq_num"]
        bad = seq.notna() & ~seq.between(1, 99)
        dx.loc[bad, "seq_num"] = np.nan
        self.rep.add("diagnoses", "out_of_range", int(bad.sum()))
        self.t["diagnoses"] = dx
        self.q("diagnoses", (dx["icd_version"].notna() & ~dx["icd_version"].isin([9, 10])).to_numpy(),
               "icd_version_invalid")
        # Unmapped free text is KEPT (contract: icd_code nullable; it is in the review queue and simply
        # carries no group). Only rows with no text, no concept and no code at all are quarantined.
        d = self.t["diagnoses"]
        empty = d["icd_code"].isna() & d["concept_id"].isna() & d["dx_text"].isna()
        self.q("diagnoses", empty.to_numpy(), "missing_required")
        for name, col in (("medications", "drug_name"), ("allergies", "allergen")):
            df = self.t[name]
            low = df[col].str.lower()
            self.rep.add(name, "text_lowercased", int((low != df[col]).fillna(False).sum()))
            df[col] = low

    def exact_duplicates(self):
        for name in TABLES:
            df = self.t[name]
            if len(df) == 0:
                continue
            self.q(name, df.duplicated(keep="first").to_numpy(), "exact_duplicate")

    # ---- 3. encounters and timestamps ------------------------------------------------------------
    def encounter_rules(self):
        enc = self.t["encounters"]
        inv = (enc["end_time"] < enc["start_time"]).fillna(False).to_numpy()
        self.bad_eids |= set(enc.loc[inv, "encounter_id"].dropna())
        self.q("encounters", inv, "end_before_start")
        enc = self.t["encounters"]
        self.q("encounters", enc["start_time"].isna().to_numpy(), "missing_required")
        enc = self.t["encounters"]
        tri = enc["triage_time"]
        bad = tri.notna() & ((tri < enc["start_time"]) | (enc["end_time"].notna() & (tri > enc["end_time"])))
        enc.loc[bad, "triage_time"] = pd.NaT
        self.rep.add("encounters", "triage_time_out_of_range", int(bad.sum()))
        ac = enc["acuity"]
        bad = ac.notna() & ~ac.isin([1, 2, 3, 4, 5])
        enc.loc[bad, "acuity"] = np.nan
        self.rep.add("encounters", "out_of_range", int(bad.sum()))
        self.t["encounters"] = enc

    def timestamps(self):
        for name, cols in R.KNOWN_TIME_COLUMNS.items():
            df = self.t[name]
            for c in cols:
                s = df[c]
                if name not in R.KNOWN_TIME_HAS_FALLBACK:
                    self.rep.add(name, "missing_known_time", int(s.isna().sum()))
                midnight = s.notna() & (s == s.dt.normalize())
                if name == "diagnoses":
                    # an INITIAL diagnosis time is the dx_check cutoff anchor: a date without a clock time is not
                    # usable as a cutoff (end of day would be wrong), so it becomes NaT and the visit is excluded
                    anchor = (midnight & (df["dx_role"] == "initial")).fillna(False)
                    df.loc[anchor, c] = pd.NaT
                    self.rep.add(name, "date_only_anchor", int(anchor.sum()))
                    midnight = midnight & ~anchor
                df.loc[midnight, c] = s[midnight] + pd.Timedelta(hours=23, minutes=59, seconds=59)
                self.rep.add(name, "date_only_time", int(midnight.sum()))
            self.t[name] = df
        labs = self.t["labs"]
        self.q("labs", (labs["collect_time"] < labs["order_time"]).fillna(False).to_numpy(), "collect_before_order")
        labs = self.t["labs"]
        self.q("labs", (labs["result_time"] < labs["collect_time"]).fillna(False).to_numpy(), "result_before_collect")
        meds = self.t["medications"]
        bad = (meds["end_time"] < meds["start_time"]).fillna(False)
        meds.loc[bad, "end_time"] = pd.NaT
        self.rep.add("medications", "med_end_before_start", int(bad.sum()))

    # ---- 4. units and ranges -----------------------------------------------------------------
    def units_and_ranges(self):
        for name, key, conv, contract in (("labs", "lab_code", R.LAB_UNIT_CONVERSIONS, R.CONTRACT_LAB_UNITS),
                                          ("vitals", "measure", R.VITAL_UNIT_CONVERSIONS, R.CONTRACT_VITAL_UNITS)):
            df = self.t[name]
            if len(df) == 0:
                continue
            code = df[key].astype(object).to_numpy()
            unit = df["unit"].astype(object).to_numpy()
            val = df["value"].to_numpy(dtype=float, na_value=np.nan)
            n = len(df)
            mult, add = np.ones(n), np.zeros(n)
            status = np.full(n, "ok", dtype=object)
            target = np.array([contract.get(c) for c in code], dtype=object)
            groups = pd.DataFrame({"c": code, "u": unit}).groupby(["c", "u"], dropna=False).indices
            for (c, u), idx in groups.items():
                if pd.isna(u):
                    status[idx] = np.where(np.isnan(val[idx]), "unit_filled", "unknown_unit")
                    continue
                if u == contract.get(c):
                    continue
                cv = conv.get((c, R.norm_unit(u)))
                if cv is None:
                    status[idx] = "unknown_unit"
                elif cv == (1.0, 0.0):
                    status[idx] = "unit_relabelled"
                else:
                    status[idx] = "unit_converted"
                    mult[idx], add[idx] = cv
            new_val = (val + add) * mult
            if name == "labs":
                for col in ("ref_low", "ref_high"):
                    rv = df[col].to_numpy(dtype=float, na_value=np.nan)
                    df[col] = np.where(status == "unit_converted", (rv + add) * mult, rv)
            conv_mask = status == "unit_converted"
            df["value"] = np.where(conv_mask, np.round(new_val, 3), val)
            fix = np.isin(status, ["unit_converted", "unit_relabelled", "unit_filled"])
            df["unit"] = _str(pd.Series(np.where(fix, target, unit), index=df.index))
            for issue in ("unit_converted", "unit_relabelled", "unit_filled"):
                self.rep.add(name, issue, int((status == issue).sum()))
            self.t[name] = df
            self.q(name, status == "unknown_unit", "unknown_unit")
            # physiologic ranges (value -> NaN, never clipped)
            df = self.t[name]
            rng = R.PHYSIO_RANGES[name]
            lo = df[key].map({k: v[0] for k, v in rng.items()}).astype(float)
            hi = df[key].map({k: v[1] for k, v in rng.items()}).astype(float)
            v = df["value"]
            bad = (v.notna() & lo.notna() & ((v < lo) | (v > hi))).to_numpy()
            df.loc[bad, "value"] = np.nan
            self.rep.add(name, "implausible_value", int(bad.sum()))
            self.t[name] = df

    def near_duplicates(self):
        df = self.t["vitals"]
        if len(df) < 2:
            return
        keys = ["patient_id", "encounter_id", "measure", "source"]
        d = df.sort_values(keys + ["charttime"], kind="stable")
        same = np.ones(len(d), bool)
        for k in keys:
            col = d[k].fillna("<NA>").astype(object).to_numpy()
            same[1:] &= col[1:] == col[:-1]
        same[0] = False
        t = d["charttime"].to_numpy()
        dt = np.full(len(d), np.inf)
        dt[1:] = (t[1:] - t[:-1]) / np.timedelta64(1, "s")
        v = d["value"].to_numpy(dtype=float, na_value=np.nan)
        dv = np.full(len(d), np.inf)
        dv[1:] = np.abs(v[1:] - v[:-1])
        both_nan = np.zeros(len(d), bool)
        both_nan[1:] = np.isnan(v[1:]) & np.isnan(v[:-1])
        tol = np.maximum(R.NEAR_DUP_ABS_TOL, R.NEAR_DUP_REL_TOL * np.abs(np.nan_to_num(v)))
        near = same & (dt <= R.NEAR_DUP_SECONDS) & ((dv <= tol) | both_nan)
        mask = pd.Series(near, index=d.index).reindex(df.index).to_numpy()
        self.q("vitals", mask, "near_duplicate")

    def keys(self):
        for name, spec in TABLES.items():
            pk = list(spec.primary_key)
            if not pk:
                continue
            df = self.t[name]
            if pk == ["row_id"]:
                if df["row_id"].notna().all():
                    pass
                elif name == "diagnoses":  # row_id not assigned yet: fall back to the natural key
                    pk = ["patient_id", "encounter_id", "dx_role", "icd_code"]
                else:
                    continue
            if name == "diagnoses":
                df = df.sort_values("seq_num", kind="stable", na_position="last")
                dup = df.duplicated(pk, keep="first")
                mask = dup.reindex(self.t[name].index).to_numpy()
            else:
                mask = df.duplicated(pk, keep="first").to_numpy()
            self.q(name, mask, "duplicate_key")

    def required_fields(self):
        for name, spec in TABLES.items():
            for f in spec.fields:
                if f.nullable:
                    continue
                df = self.t[name]
                miss = df[f.name].isna()
                if not miss.any():
                    continue
                if f.allowed is not None and f.dtype == "str" and ({"unknown", "other"} & set(f.allowed)):
                    fill = "unknown" if "unknown" in f.allowed else "other"
                    df.loc[miss, f.name] = fill
                    self.rep.add(name, "missing_filled_unknown", int(miss.sum()))
                    self.t[name] = df
                else:
                    if name == "encounters":
                        self.bad_eids |= set(df.loc[miss, "encounter_id"].dropna())
                    self.q(name, miss.to_numpy(), "missing_required")

    # ---- 5. referential integrity ----------------------------------------------------------------
    def orphans(self):
        pids = set(self.t["patients"]["patient_id"].dropna())
        enc = self.t["encounters"]
        self.q("encounters", (~enc["patient_id"].isin(pids)).to_numpy(), "orphan_patient")
        enc = self.t["encounters"]
        eids = set(enc["encounter_id"])
        lk = enc["linked_ed_encounter_id"]
        bad = lk.notna() & ~lk.isin(eids)
        enc.loc[bad, "linked_ed_encounter_id"] = pd.NA
        self.rep.add("encounters", "linked_encounter_missing_set_null", int(bad.sum()))
        enc_pid = enc.set_index("encounter_id")["patient_id"]
        for name in TABLES:
            if name in ("patients", "encounters"):
                continue
            df = self.t[name]
            self.q(name, (~df["patient_id"].isin(pids)).to_numpy(), "orphan_patient")
            df = self.t[name]
            if "encounter_id" not in df:
                continue
            e = df["encounter_id"]
            unknown = e.notna() & ~e.isin(eids)
            parent_bad = unknown & e.isin(self.bad_eids)
            self.q(name, parent_bad.to_numpy(), "parent_encounter_quarantined")
            df = self.t[name]
            e = df["encounter_id"]
            self.q(name, (e.notna() & ~e.isin(eids)).to_numpy(), "orphan_encounter")
            df = self.t[name]
            owner = df["encounter_id"].map(enc_pid)
            self.q(name, (owner.notna() & (owner != df["patient_id"])).fillna(False).to_numpy(),
                   "patient_encounter_mismatch")

    def duplicate_patients(self):
        p = self.t["patients"]
        cand = p[p["birth_date"].notna() & ~p["sex"].isin(["unknown"])]
        keys = R.DUP_PATIENT_KEYS
        grp = cand.groupby(keys, dropna=False)["patient_id"].agg(list)
        groups = [ids for ids in grp if len(ids) > 1]
        for (key, ids) in ((k, v) for k, v in grp.items() if len(v) > 1):
            self.rep.possible_duplicate_patients.append(
                {"patient_ids": sorted(ids), **{k: str(v) for k, v in zip(keys, key)}})
        self.rep.add("patients", "possible_duplicate_patient", sum(len(g) for g in groups))

    # ---- 6. final contract validation (quarantine whatever still fails) ---------------------------
    def finalize(self) -> dict[str, pd.DataFrame]:
        out = {}
        for name in TABLES:
            df = coerce(name, self.t[name]).reset_index(drop=True)
            for _ in range(3):
                try:
                    df = SCHEMAS[name].validate(df, lazy=True)
                    break
                except pe.SchemaErrors as err:
                    fc = err.failure_cases
                    idx = pd.to_numeric(fc["index"], errors="coerce").dropna().astype(int).unique()
                    if len(idx) == 0:
                        raise
                    mask = df.index.isin(idx)
                    self.t[name] = df
                    self.q(name, mask, "schema_failure")
                    df = self.t[name]
            out[name] = df
        self.t = out
        try:
            return validate_tables(out)
        except ValueError:  # referential integrity broke because of schema_failure quarantines
            self.orphans()
            return validate_tables({k: coerce(k, v) for k, v in self.t.items()})
