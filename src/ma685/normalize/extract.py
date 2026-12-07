"""normalize_extract: raw multi-site extract (docs/raw_sources.md) -> contract tables + provenance + report.

Every raw line ends as a contract row, a row in ``report.quarantined`` (with a reason) or a report line; every
value whose meaning changed has a provenance row. The output tables are contract-typed; the adapter then runs
``quality.clean(strict=False)`` (contract-level rules) and strict validation passes.
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..contract.schemas import coerce, empty_table
from ..contract.spec import TABLES
from .categories import match_category, parse_acuity
from .columns import TABLE_FILES, WIDE_VITAL_FIELDS, ColumnMap, _read, load_column_map
from .config import conf, load_config, status_for
from .dates import parse_column, to_iso
from .provenance import (ProvLog, _s, apply_review_decisions, build_review_queue, generic_decisions,
                         load_review_decisions)
from .report import NormalizationReport
from .terms import match_term
from .text import clean_str
from .values import convert, parse_ref_range, parse_value, split_bp, to_float
from .vocab import get_vocab, icd_key

log = logging.getLogger(__name__)

SILENT = {"exact", "identity", "iso", "numeric", "timestamp", "unit_implicit", "unit_filled", "missing"}


@dataclass
class NormalizedLoad:
    tables: dict
    provenance: pd.DataFrame
    review_queue: pd.DataFrame
    report: NormalizationReport
    column_map: ColumnMap | None = None
    candidates: dict = field(default_factory=dict, repr=False)

    def write(self, out_dir) -> dict:
        """Write provenance.parquet, review_queue.csv (config review_queue_path, '{run_dir}' = out_dir) and the
        normalization report (JSON + Markdown + quarantined rows)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {"provenance": out / "provenance.parquet"}
        self.provenance.astype({c: "string" for c in self.provenance.columns if c != "confidence"}).to_parquet(
            paths["provenance"], index=False)
        rq = str(load_config().get("review_queue_path", "{run_dir}/review_queue.csv")).replace("{run_dir}", str(out))
        paths["review_queue"] = Path(rq)
        paths["review_queue"].parent.mkdir(parents=True, exist_ok=True)
        self.review_queue.to_csv(paths["review_queue"], index=False)
        paths["report"] = self.report.write(out)
        return paths


def _cs(s) -> pd.Series:
    """Object Series of cleaned strings with None for missing (pandas 3 safe)."""
    return pd.Series([clean_str(x) for x in s], index=s.index, dtype=object)


def _none_series(n, index=None) -> pd.Series:
    return pd.Series([None] * n, index=index, dtype=object)


class _Extract:
    def __init__(self, raw_dir: Path, cm: ColumnMap, hint: str | None, decisions_path=None):
        self.raw_dir = raw_dir
        self.cm = cm
        self.hint = hint
        self.cfg = load_config()
        self.prov = ProvLog()
        self.rep = NormalizationReport(source=str(raw_dir))
        self.rep.auto_confirmed_columns = cm.auto_confirmed
        self.rep.column_map = cm.to_dict()
        dec = load_review_decisions(decisions_path)
        self.decisions = generic_decisions(dec)
        self.decisions_path = decisions_path
        self.parts: dict[str, list[pd.DataFrame]] = {t: [] for t in TABLES}
        self.aux: dict[str, list[pd.DataFrame]] = {"age": []}
        self.prefix = False
        self.level_all = self.cfg["provenance"].get("level") == "all"

    # ---------------------------------------------------------------------------------- utilities
    def _log(self, table, row_ids, fld, raw, norm, meth, confs, stats, source, mask=None, only=None):
        """Vectorized provenance + status counting for one field. ``only`` restricts both to some rows."""
        raw = pd.Series(raw, index=row_ids.index) if not isinstance(raw, pd.Series) else raw
        present = raw.notna() if only is None else (raw.notna() & only.fillna(False).astype(bool))
        self.prov.count(table, fld, stats[present])
        for st, store in (("unmapped", self.rep.unmapped_terms), ("review", self.rep.review_terms)):
            sel = present & (stats == st)
            if sel.any():
                for term, n in raw[sel].astype(str).value_counts().items():
                    store[(f"{table}.{fld}", term)] += int(n)
        if mask is None:
            normstr = norm.map(_s)
            rawstr = raw.map(lambda x: None if x is None else str(x).strip())
            mask = present & (self.level_all | (~meth.isin(SILENT)) | (stats != "auto") | (normstr != rawstr))
            mask = mask & ~(meth.isin(SILENT) & (stats == "auto") & ~self.level_all &
                            (normstr.isna() | _numeric_equal(rawstr, normstr)))
        mask = mask.fillna(False).astype(bool)
        if only is not None:
            mask = mask & only.fillna(False).astype(bool)
        if not mask.any():
            return
        self.prov.add_frame(pd.DataFrame({
            "table": table, "row_id": row_ids[mask].values, "field": fld,
            "raw_value": raw[mask].map(_s).values, "normalized_value": norm[mask].map(_s).values,
            "method": meth[mask].astype(str).values, "confidence": confs[mask].astype(float).values,
            "status": stats[mask].astype(str).values, "source": source}))

    def _decide(self, table, fld, raw):
        return self.decisions.get((table, fld, str(raw).strip())) if raw is not None else None

    def _ids(self, site, s: pd.Series) -> pd.Series:
        out = _cs(s)
        if self.prefix:
            out = out.map(lambda v: None if v is None else f"{site}:{v}")
        return out

    def _dates(self, site, table, rawcol, s, row_ids, fld):
        fmt = self.cm.date_format(site, table, rawcol)
        raw = _cs(s)
        parsed, info, det = parse_column(raw, fmt=fmt, hint=self.hint)
        self.rep.date_formats[f"{site}.{table}.{rawcol}"] = info
        meth = raw.map(lambda v: det[v][1] if v in det else "missing")
        confs = raw.map(lambda v: det[v][2] if v in det else 0.0).astype(float)
        stats = confs.map(status_for)
        self._log(table, row_ids, fld, raw, parsed.map(to_iso), meth, confs, stats, f"{site}/{table}.csv:{rawcol}")
        return parsed

    def _category(self, site, table, fld, s, row_ids, rawcol, key=None):
        raw = _cs(s)
        res = {}
        for v in raw.dropna().unique():
            m = match_category(key or fld, v)
            val, meth, c, st = m.concept_id, m.method, m.confidence, m.status
            d = self._decide(table, fld, v)
            if d:
                if d[0] == "confirmed":
                    val, st, c, meth = (d[1] or val), "confirmed", 1.0, meth + "+review"
                else:
                    st, c, meth = "rejected", 0.0, meth + "+review"
                    from .categories import _fallback
                    val = _fallback(key or fld)
            res[v] = (val, meth, c, st)
            if m.candidates:
                self.prov.candidates[(table, fld, v)] = m.candidates
        val = raw.map(lambda v: res[v][0] if v in res else None)
        meth = raw.map(lambda v: res[v][1] if v in res else "missing")
        confs = raw.map(lambda v: res[v][2] if v in res else 0.0).astype(float)
        stats = raw.map(lambda v: res[v][3] if v in res else "unmapped")
        self._log(table, row_ids, fld, raw, val, meth, confs, stats, f"{site}/{table}.csv:{rawcol}")
        return val

    def _numeric(self, site, table, fld, s, row_ids, rawcol):
        raw = _cs(s)
        val = raw.map(to_float)
        bad = raw.notna() & val.isna()
        meth = pd.Series(np.where(bad, "unparseable", "numeric"), index=raw.index)
        confs = pd.Series(np.where(bad, 0.0, 1.0), index=raw.index)
        stats = pd.Series(np.where(bad, "unmapped", "auto"), index=raw.index)
        self._log(table, row_ids, fld, raw, val, meth, confs, stats, f"{site}/{table}.csv:{rawcol}")
        return val

    def _quarantine(self, table, df: pd.DataFrame, mask, reason):
        mask = pd.Series(mask, index=df.index).fillna(False).astype(bool)
        if mask.any():
            self.rep.quarantine(table, df[mask], reason)
        return df[~mask]

    # ---------------------------------------------------------------------------------- run
    def run(self) -> NormalizedLoad:
        sites = sorted(p.name for p in self.raw_dir.iterdir() if p.is_dir() and p.name != "truth"
                       and not p.name.startswith("."))
        sites = [s for s in sites if s in self.cm.sources] or sites
        missing = [s for s in sites if s not in self.cm.sources]
        if missing:
            self.rep.warnings.append(f"sites without a column map (skipped): {missing}")
        sites = [s for s in sites if s in self.cm.sources]
        self._decide_id_prefix(sites)
        handlers = {"patients": self._patients, "encounters": self._encounters, "diagnoses": self._diagnoses,
                    "labs": self._labs, "vitals": self._vitals, "medications": self._medications,
                    "allergies": self._allergies, "complications": self._complications}
        for site in sites:
            for table, fname in TABLE_FILES.items():
                path = self.raw_dir / site / fname
                if not path.exists() or self.cm.entry(site, table) is None:
                    continue
                df = _read(path)
                self.rep.rows_in[f"{site}/{fname}"] = int(len(df))
                if len(df) == 0:
                    continue
                row_ids = pd.Series([f"{site}:{table}:{i + 1}" for i in range(len(df))], index=df.index)
                out = handlers[table](site, df, row_ids)
                if out is not None and len(out):
                    self.parts[table].append(out)
        tables = {t: (pd.concat(p, ignore_index=True) if p else pd.DataFrame()) for t, p in self.parts.items()}
        tables = self._post(tables)
        out = {}
        for t in TABLES:
            df = tables.get(t)
            out[t] = coerce(t, df) if df is not None and len(df) else empty_table(t)
            self.rep.rows_out[t] = int(len(out[t]))
        self.rep.field_counts = dict(self.prov.field_counts)
        self.rep.finalize()
        prov = self.prov.to_frame()
        prov = apply_review_decisions(prov, self.decisions_path)
        queue = build_review_queue(prov, self.prov.candidates)
        return NormalizedLoad(tables=out, provenance=prov, review_queue=queue, report=self.rep, column_map=self.cm,
                              candidates=self.prov.candidates)

    def _decide_id_prefix(self, sites):
        mode = str(self.cfg["ids"].get("prefix_site", "auto"))
        if mode in ("never", "false", "False"):
            return
        if mode in ("always", "true", "True"):
            self.prefix = True
            return
        seen: dict[str, str] = {}
        for site in sites:
            for table in ("patients", "encounters"):
                f = self.cm.fields(site, table)
                path = self.raw_dir / site / TABLE_FILES[table]
                if not path.exists():
                    continue
                raw = _read(path)
                for key in ("patient_id", "encounter_id"):
                    if key not in f or (table == "patients" and key == "encounter_id"):
                        continue
                    for i in set(raw[f[key]].map(clean_str).dropna()):
                        tag = (key, i)
                        if seen.get(tag, site) != site:
                            self.prefix = True
                            self.rep.warnings.append(f"{key} values collide across sites: all ids are prefixed "
                                                     "with '<site>:'")
                            return
                        seen[tag] = site

    # ---------------------------------------------------------------------------------- tables
    def _base(self, site, table, df, row_ids, out_fields):
        """Shared handling of ids, dates, categories and constants for the simple fields of a table."""
        F = self.cm.fields(site, table)
        consts = self.cm.constants(site, table)
        n = len(df)
        out = pd.DataFrame({"row_id": row_ids.values}, index=df.index)
        spec = {f.name: f for f in TABLES[table].fields}
        for fld in out_fields:
            col = F.get(fld)
            if col is None:
                out[fld] = consts.get(fld) if fld in consts else None
                continue
            s = df[col]
            f = spec.get(fld)
            if fld in ("patient_id", "encounter_id", "linked_ed_encounter_id"):
                out[fld] = self._ids(site, s)
            elif f is not None and f.dtype == "datetime":
                out[fld] = self._dates(site, table, col, s, row_ids, fld)
            elif f is not None and f.allowed is not None and f.dtype == "str":
                key = f"{table}.{fld}"
                out[fld] = self._category(site, table, fld, s, row_ids, col, key=key)
            elif f is not None and f.dtype in ("int", "float"):
                out[fld] = self._numeric(site, table, fld, s, row_ids, col)
            else:
                out[fld] = _cs(s)
        return out, F

    def _patients(self, site, df, row_ids):
        fields = ["patient_id", "birth_date", "sex", "race", "ethnicity", "language", "insurance", "marital_status",
                  "death_time"]
        out, F = self._base(site, "patients", df, row_ids, fields)
        if "age_years" in F:
            out["_age"] = df[F["age_years"]].map(to_float)
            out["_age_source"] = f"{site}/patients.csv:{F['age_years']}"
        return out

    def _encounters(self, site, df, row_ids):
        fields = ["encounter_id", "patient_id", "encounter_type", "start_time", "end_time", "triage_time",
                  "chief_complaint", "ed_disposition", "admission_type", "discharge_disposition",
                  "linked_ed_encounter_id"]
        out, F = self._base(site, "encounters", df, row_ids, fields)
        if "acuity" in F:
            raw = _cs(df[F["acuity"]])
            parsed = {v: parse_acuity(v) for v in raw.dropna().unique()}
            out["acuity"] = raw.map(lambda v: parsed[v][0] if v in parsed else None)
            meth = raw.map(lambda v: parsed[v][1] if v in parsed else "missing")
            confs = raw.map(lambda v: parsed[v][2] if v in parsed else 0.0).astype(float)
            self._log("encounters", row_ids, "acuity", raw, out["acuity"], meth, confs, confs.map(status_for),
                      f"{site}/encounters.csv:{F['acuity']}")
        else:
            out["acuity"] = None
        if "age_years" in F:
            out["_age"] = df[F["age_years"]].map(to_float)
            out["_age_source"] = f"{site}/encounters.csv:{F['age_years']}"
        return out

    def _diagnoses(self, site, df, row_ids):
        out, F = self._base(site, "diagnoses", df, row_ids,
                            ["patient_id", "encounter_id", "dx_role", "recorded_time"])
        text = _cs(df[F["dx_text"]]) if "dx_text" in F else _none_series(len(df), df.index)
        code = _cs(df[F["icd_code"]]) if "icd_code" in F else _none_series(len(df), df.index)
        ver = df[F["icd_version"]].map(to_float) if "icd_version" in F else _none_series(len(df), df.index)
        roles = out["dx_role"]
        V = get_vocab()
        res = {}
        keys = list(zip(text, code, ver, roles))
        for k in dict.fromkeys(keys):
            t, c, v, role = k
            if t is None and c is None:
                res[k] = None
                continue
            q = t if c is None else (c if t is None else f"{t} ({c})")
            if c is not None and v == 9:
                m = match_term(c, "dx")
                m.code, m.code_system, m.group, m.concept_id = c.upper(), "ICD9CM", None, None
                m.method, m.confidence, m.status = "icd9_code", 0.6, status_for(0.6)
            else:
                m = match_term(q, "dx", role="problem_list" if role == "problem_list" else None)
            raw_key = q
            d = self._decide("diagnoses", "concept_id", raw_key)
            if d:
                if d[0] == "confirmed":
                    cc = V.concept("dx", d[1]) if d[1] else None
                    if cc is not None:
                        m.concept_id, m.preferred_term, m.group, m.code = cc.concept_id, cc.preferred_term, \
                            cc.group, cc.code
                        m.code_system = "ICD10CM" if cc.code else m.code_system
                    m.status, m.confidence, m.method = "confirmed", 1.0, m.method + "+review"
                else:
                    m.concept_id = m.group = None
                    m.code = c if c else None
                    m.status, m.confidence, m.method = "rejected", 0.0, m.method + "+review"
            res[k] = (raw_key, m)
            if m.candidates:
                self.prov.candidates[("diagnoses", "concept_id", raw_key)] = m.candidates
                self.prov.candidates[("diagnoses", "dx_group", raw_key)] = m.candidates
        ms = [res[k] for k in keys]
        rawq = pd.Series([r[0] if r else None for r in ms], index=df.index, dtype=object)
        mm = [r[1] if r else None for r in ms]
        out["dx_text"] = text
        usable = [m is not None and m.status not in ("unmapped", "rejected") for m in mm]
        out["concept_id"] = [m.concept_id if (m and u) else None for m, u in zip(mm, usable)]
        out["dx_group"] = [m.group if (m and u) else None for m, u in zip(mm, usable)]
        icd = []
        for m, c in zip(mm, code):
            k = icd_key(m.code) if (m is not None and m.code and m.status != "unmapped") else None
            if k is None and m is not None and m.code_system == "ICD9CM":
                k = icd_key(m.code)
            icd.append(k)
        out["icd_code"] = icd
        out["icd_version"] = [(9 if (m is not None and m.code_system == "ICD9CM") else (10 if k else (v if v in (9, 10)
                               else None))) for m, k, v in zip(mm, icd, ver)]
        meth = pd.Series([m.method if m else "missing" for m in mm], index=df.index)
        confs = pd.Series([m.confidence if m else 0.0 for m in mm], index=df.index, dtype=float)
        stats = pd.Series([m.status if m else "unmapped" for m in mm], index=df.index)
        src = f"{site}/diagnoses.csv:{F.get('dx_text', '')}{'+' if 'dx_text' in F and 'icd_code' in F else ''}" \
              f"{F.get('icd_code', '')}"
        allm = pd.Series(True, index=df.index) & rawq.notna()
        self._log("diagnoses", row_ids, "concept_id", rawq, out["concept_id"], meth, confs, stats, src, mask=allm)
        self._log("diagnoses", row_ids, "dx_group", rawq, out["dx_group"], meth, confs, stats, src, mask=allm)
        icd_s = pd.Series(icd, index=df.index, dtype=object)
        raw_code = code.where(code.notna(), rawq)
        self._log("diagnoses", row_ids, "icd_code", raw_code, icd_s, meth, confs, stats, src)
        if "seq_num" in F:
            out["seq_num"] = self._numeric(site, "diagnoses", "seq_num", df[F["seq_num"]], row_ids, F["seq_num"])
        else:
            grp = pd.Series([f"{a}|{b}|{c}" for a, b, c in zip(out["patient_id"], out["encounter_id"],
                                                                out["dx_role"])], index=out.index)
            out["seq_num"] = grp.groupby(grp).cumcount() + 1
            sel = out["dx_role"].isin(["initial", "final_principal", "final_secondary"])
            out.loc[~sel, "seq_num"] = None
            if sel.any():
                c = conf("derived_rule")
                self._log("diagnoses", row_ids[sel], "seq_num", pd.Series("(none)", index=row_ids[sel].index),
                          out.loc[sel, "seq_num"], pd.Series("derived_rule:order_in_file", index=row_ids[sel].index),
                          pd.Series(c, index=row_ids[sel].index), pd.Series(status_for(c), index=row_ids[sel].index),
                          f"{site}/diagnoses.csv", mask=pd.Series(True, index=row_ids[sel].index))
                self.rep.derived["diagnoses.seq_num:order_in_file"] += int(sel.sum())
        return out

    def _labs(self, site, df, row_ids):
        out, F = self._base(site, "labs", df, row_ids, ["patient_id", "encounter_id", "lab_context",
                                                        "order_time", "collect_time", "result_time"])
        n = len(df)
        name = _cs(df[F["lab_code"]])
        loinc_raw = _cs(df[F["loinc"]]) if "loinc" in F else _none_series(n, df.index)
        lm = {}
        for k in dict.fromkeys(zip(name, loinc_raw)):
            nm, lc = k
            m = match_term(nm, "lab") if nm else None
            if (m is None or m.status == "unmapped") and lc:
                m2 = match_term(lc, "lab")
                if m2.status != "unmapped":
                    m2.method = "loinc_code"
                    m = m2
            if m is None:
                m = match_term("", "lab")
            d = self._decide("labs", "lab_code", nm)
            if d:
                m.status, m.confidence = ("confirmed", 1.0) if d[0] == "confirmed" else ("rejected", 0.0)
                if d[0] == "confirmed" and d[1]:
                    m.concept_id = d[1]
            lm[k] = m
            if m.candidates:
                self.prov.candidates[("labs", "lab_code", nm)] = m.candidates
        mm = [lm[k] for k in zip(name, loinc_raw)]
        code = pd.Series([m.concept_id if m.status not in ("unmapped", "rejected") else None for m in mm],
                         index=df.index, dtype=object)
        out["lab_code"] = code
        self._log("labs", row_ids, "lab_code", name, code, pd.Series([m.method for m in mm], index=df.index),
                  pd.Series([m.confidence for m in mm], index=df.index, dtype=float),
                  pd.Series([m.status for m in mm], index=df.index), f"{site}/labs.csv:{F['lab_code']}")
        V = get_vocab()
        # LOINC only from the source (a LOINC column or a LOINC typed as the lab name); the vocabulary's default
        # LOINC is not filled in because the assay is unknown
        out["loinc"] = [lc if lc else (m.code if m.method == "loinc_code" else None) for lc, m in zip(loinc_raw, mm)]
        # values, units, refs
        vraw = _cs(df[F["value"]])
        uraw = _cs(df[F["unit"]]) if "unit" in F else _none_series(n, df.index)
        lo = df[F["ref_low"]].map(to_float) if "ref_low" in F else _none_series(n, df.index)
        hi = df[F["ref_high"]].map(to_float) if "ref_high" in F else _none_series(n, df.index)
        if "ref_range" in F:
            rr = df[F["ref_range"]].map(parse_ref_range)
            lo = lo.where(lo.notna(), rr.map(lambda x: x[0]))
            hi = hi.where(hi.notna(), rr.map(lambda x: x[1]))
        flags_raw = df[F["abnormal_flag"]] if "abnormal_flag" in F else None
        flag = self._category(site, "labs", "abnormal_flag", flags_raw, row_ids, F["abnormal_flag"]) \
            if flags_raw is not None else _none_series(n, df.index)
        vals, units, vmeth, vconf, umeth, uconf, refl, refh, flag_out, not_res = ([] for _ in range(10))
        pcache: dict = {}
        for c, v, u, l_, h_, fl in zip(code, vraw, uraw, lo, hi, flag):
            pv = pcache.get(v)
            if pv is None:
                pv = pcache[v] = parse_value(v)
            unit_in = u if u is not None else pv["unit_text"]
            if c is None:
                vals.append(pv["value"]); units.append(unit_in); vmeth.append(pv["method"]); vconf.append(0.0)
                umeth.append("lab_unmapped"); uconf.append(0.0); refl.append(l_); refh.append(h_)
                flag_out.append(fl); not_res.append(pv["not_result"])
                continue
            if pv["not_result"] or pv["value"] is None:
                cv = convert("labs", c, None, unit_in)
                vals.append(None); units.append(cv["unit"])
                vmeth.append(pv["method"]); vconf.append(1.0 if pv["not_result"] or v is None else 0.0)
                umeth.append(cv["method"] if u is not None else "unit_filled"); uconf.append(1.0)
                refl.append(l_); refh.append(h_); flag_out.append(fl); not_res.append(pv["not_result"])
                continue
            cv = convert("labs", c, pv["value"], unit_in, (l_, h_))
            vals.append(cv["value"]); units.append(cv["unit"]); refl.append(cv["ref_low"]); refh.append(cv["ref_high"])
            vm = pv["method"] if cv["method"] in ("identity", "unit_relabelled", "unit_filled") else (
                cv["method"] if pv["method"] in ("numeric", "flag_stripped") else f"{pv['method']}+{cv['method']}")
            vmeth.append(vm)
            vconf.append(min(cv["confidence"], 0.97 if pv["method"] == "censored" else 1.0)
                         if not cv["implausible"] else 0.0)
            umeth.append(cv.get("unit_method", cv["method"]))
            uconf.append(0.0 if cv["unit_status"] == "unknown" else (cv["confidence"] if not cv["implausible"] else 1.0))
            flag_out.append(fl if fl is not None else pv["flag"]); not_res.append(False)
            if cv["converted_from"]:
                self.rep.unit_conversions[f"labs:{c}:{cv['converted_from']}->{cv['unit']}"] += 1
            if cv["implausible"]:
                self.rep.impossible_values[f"labs:{c}"] += 1
                if len(self.rep.impossible_examples) < 200:
                    self.rep.impossible_examples.append({"table": "labs", "code": c, "raw": v, "unit": unit_in})
        idx = df.index
        out["value"] = pd.Series(vals, index=idx, dtype=object)
        out["unit"] = units
        out["ref_low"], out["ref_high"] = refl, refh
        flag_s = pd.Series(flag_out, index=idx, dtype=object)
        out["abnormal_flag"] = flag_s
        vmeth_s = pd.Series(vmeth, index=idx)
        vconf_s = pd.Series(vconf, index=idx, dtype=float)
        vstat = vconf_s.map(status_for)
        vstat[vmeth_s == "not_resulted"] = "auto"
        self._log("labs", row_ids, "value", vraw, out["value"], vmeth_s, vconf_s, vstat,
                  f"{site}/labs.csv:{F['value']}", only=code.notna())
        uconf_s = pd.Series(uconf, index=idx, dtype=float)
        umeth_s = pd.Series(umeth, index=idx)
        self._log("labs", row_ids, "unit", uraw.where(uraw.notna(), None), pd.Series(units, index=idx, dtype=object),
                  umeth_s, uconf_s, uconf_s.map(status_for), f"{site}/labs.csv:{F.get('unit', '')}",
                  mask=(code.notna() & ~umeth_s.isin(["identity", "unit_filled", "unit_implicit"])))
        if flags_raw is None:
            sel = flag_s.notna()
            if sel.any():
                self._log("labs", row_ids, "abnormal_flag", vraw, flag_s, pd.Series("flag_from_value", index=idx),
                          pd.Series(1.0, index=idx), pd.Series("auto", index=idx), f"{site}/labs.csv:{F['value']}",
                          mask=sel)
        # pending / see note: NOT a result -> no value AND no result time (contract known_time rule)
        nr = pd.Series(not_res, index=idx)
        if nr.any() and out["result_time"].notna().any():
            had = nr & out["result_time"].notna()
            self._log("labs", row_ids, "result_time", out["result_time"].map(to_iso), pd.Series(None, index=idx,
                      dtype=object), pd.Series("not_resulted", index=idx), pd.Series(1.0, index=idx),
                      pd.Series("auto", index=idx), f"{site}/labs.csv:{F.get('result_time', '')}", mask=had)
            out.loc[had, "result_time"] = pd.NaT
        out = self._quarantine("labs", out.assign(_raw_lab=name), code.isna() & name.notna(), "lab_name_unmapped")
        out = self._quarantine("labs", out, out["lab_code"].isna(), "lab_name_missing")
        return out.drop(columns=["_raw_lab"])

    def _vitals(self, site, df, row_ids):
        layout = self.cm.layout(site, "vitals") or "long"
        F = self.cm.fields(site, "vitals")
        base, _ = self._base(site, "vitals", df, row_ids, ["patient_id", "encounter_id", "charttime"])
        src = self._category(site, "vitals", "source", df[F["source"]], row_ids, F["source"], key="vitals.source") \
            if "source" in F else _none_series(len(df), df.index)
        base["source"] = src
        rows = []   # (orig index, row_id, measure, raw value, raw unit, rawcol)
        if layout == "long":
            mraw = _cs(df[F["measure"]])
            mres = {v: match_category("measure", v) for v in mraw.dropna().unique()}
            meas = pd.Series([mres[v].concept_id if v in mres and mres[v].method != "fallback" else None
                              for v in mraw], index=mraw.index, dtype=object)
            mconf = mraw.map(lambda v: mres[v].confidence if v in mres else 0.0).astype(float)
            mmeth = mraw.map(lambda v: mres[v].method if v in mres else "missing")
            vr = _cs(df[F["value"]])
            ur = _cs(df[F["unit"]]) if "unit" in F else _none_series(len(df), df.index)
            for i, rid, m, v, u in zip(df.index, row_ids, meas, vr, ur):
                if m == "bp" or (m in (None,) and v is not None and split_bp(v)[0] is not None and
                                 mraw[i] is not None and "bp" in str(mraw[i]).lower()):
                    rows.append((i, f"{rid}:sbp", "sbp", v, u, F["value"], "bp_split"))
                    rows.append((i, f"{rid}:dbp", "dbp", v, u, F["value"], "bp_split"))
                elif m is None:
                    rows.append((i, rid, None, v, u, F["value"], "unmapped"))
                elif m in ("sbp", "dbp") and v is not None and "/" in v:
                    rows.append((i, rid, m, v, u, F["value"], "bp_split"))
                else:
                    rows.append((i, rid, m, v, u, F["value"], None))
            mstat = mconf.map(status_for)
            mstat[mmeth == "fallback"] = "unmapped"
            self._log("vitals", row_ids, "measure", mraw, meas, mmeth, mconf, mstat,
                      f"{site}/vitals.csv:{F['measure']}")
        else:
            tunit = _cs(df[F["unit:temp"]]) if "unit:temp" in F else None
            wunit = _cs(df[F["unit:weight"]]) if "unit:weight" in F else None
            for fld in WIDE_VITAL_FIELDS:
                if fld.startswith("unit:") or fld not in F:
                    continue
                col = F[fld]
                vr = _cs(df[col])
                for i, rid, v in zip(df.index, row_ids, vr):
                    if v is None:
                        continue
                    if fld == "split:sbp/dbp":
                        rows.append((i, f"{rid}:sbp", "sbp", v, None, col, "bp_split"))
                        rows.append((i, f"{rid}:dbp", "dbp", v, None, col, "bp_split"))
                    else:
                        u = tunit[i] if (fld == "temp" and tunit is not None) else (
                            wunit[i] if (fld == "weight" and wunit is not None) else None)
                        rows.append((i, f"{rid}:{fld}", fld, v, u, col, None))
        # share of unit-less temperatures above 50 per raw column (column-level unit evidence)
        temp_f_share = {}
        tvals: dict = {}
        for i, rid, m, v, u, col, how in rows:
            if m == "temp" and u is None:
                x = parse_value(v)
                if x["value"] is not None and x["unit_text"] is None:
                    tvals.setdefault(col, []).append(x["value"])
        for col, xs in tvals.items():
            if len(xs) >= 20:
                temp_f_share[col] = sum(x > 50 for x in xs) / len(xs)
                if temp_f_share[col] >= 0.95:
                    self.rep.warnings.append(f"{site}/vitals.csv:{col}: unit-less temperatures read as degF for the "
                                             f"whole column ({temp_f_share[col]:.1%} of values > 50)")
        recs = []
        pos = {lab: k for k, lab in enumerate(base.index)}
        b_pid, b_eid = base["patient_id"].tolist(), base["encounter_id"].tolist()
        b_ct, b_src = base["charttime"].tolist(), base["source"].tolist()
        cache: dict = {}
        for i, rid, m, v, u, col, how in rows:
            k = pos[i]
            rec = {"row_id": rid, "patient_id": b_pid[k], "encounter_id": b_eid[k], "charttime": b_ct[k],
                   "source": b_src[k], "measure": m, "_raw": v, "_unit_raw": u, "_col": col}
            if m is None:
                rec.update(value=None, unit=None, _meth="measure_unmapped", _conf=0.0)
                recs.append(rec)
                continue
            hit = cache.get((m, v, u, how))
            if hit is not None:
                rec.update(hit)
                recs.append(rec)
                continue
            if how == "bp_split":
                s_, d_, ut = split_bp(v)
                val = s_ if m == "sbp" else d_
                cv = convert("vitals", m, val, u or ut)
                meth = "bp_split" if cv["method"] in ("identity", "unit_implicit", "unit_relabelled") else \
                    f"bp_split+{cv['method']}"
                if val is None and s_ is None and d_ is None:
                    meth, cv["confidence"] = "unparseable_bp", 0.0
                elif val is None:
                    meth, cv["confidence"] = "bp_side_missing", 1.0   # "/77": no systolic recorded
            else:
                pv = parse_value(v)
                cv = convert("vitals", m, pv["value"], u or pv["unit_text"])
                if cv["method"] == "unit_inferred:degF" and temp_f_share.get(col, 0) >= 0.95:
                    # COLUMN-level decision: (almost) every unit-less temperature in this column is > 50 -> degF
                    cv["method"], cv["confidence"] = "unit_inferred_column:degF", 0.95
                meth = cv["method"] if pv["method"] == "numeric" else f"{pv['method']}+{cv['method']}"
                if pv["value"] is None:
                    meth, cv["confidence"] = ("not_resulted" if pv["not_result"] else "unparseable"), \
                        (1.0 if pv["not_result"] else 0.0)
            upd = {"value": cv["value"], "unit": cv["unit"], "_meth": meth, "_conf": cv["confidence"],
                   "_conv": (f"vitals:{m}:{cv['converted_from']}->{cv['unit']}" if cv["converted_from"] else None),
                   "_imp": bool(cv["implausible"])}
            cache[(m, v, u, how)] = upd
            rec.update(upd)
            recs.append(rec)
        if not recs:
            return None
        out = pd.DataFrame(recs)
        for k, n in out["_conv"].dropna().value_counts().items():
            self.rep.unit_conversions[k] += int(n)
        imp = out[out["_imp"].fillna(False).astype(bool)]
        for m, n in imp["measure"].value_counts().items():
            self.rep.impossible_values[f"vitals:{m}"] += int(n)
        for r in imp.head(max(0, 200 - len(self.rep.impossible_examples))).to_dict("records"):
            self.rep.impossible_examples.append({"table": "vitals", "code": r["measure"], "raw": r["_raw"],
                                                 "unit": r["_unit_raw"]})
        out = out.drop(columns=["_conv", "_imp"])
        rid = out["row_id"]
        meth, confs = out["_meth"], out["_conf"].astype(float)
        stats = confs.map(status_for)
        self._log("vitals", rid, "value", out["_raw"], out["value"], meth, confs, stats, f"{site}/vitals.csv",
                  only=out["measure"].notna())
        out = self._quarantine("vitals", out, out["measure"].isna(), "vital_measure_unmapped")
        return out.drop(columns=["_raw", "_unit_raw", "_col", "_meth", "_conf"])

    def _medications(self, site, df, row_ids):
        out, F = self._base(site, "medications", df, row_ids,
                            ["patient_id", "encounter_id", "source", "start_time", "end_time", "recorded_time"])
        name = _cs(df[F["drug_name"]])
        res = {}
        for v in name.dropna().unique():
            m = match_term(v, "med")
            d = self._decide("medications", "drug_name", v)
            if d:
                if d[0] == "confirmed":
                    m.status, m.confidence = "confirmed", 1.0
                    if d[1]:
                        m.concept_id = d[1].lower()
                        c = get_vocab().concept("med", m.concept_id)
                        m.group = c.group if c else m.group
                else:
                    m.status, m.confidence, m.concept_id, m.group = "rejected", 0.0, None, None
            res[v] = m
            if m.candidates:
                self.prov.candidates[("medications", "drug_name", v)] = m.candidates
        ok = name.map(lambda v: v in res and res[v].status not in ("unmapped", "rejected"))
        out["drug_name"] = [res[v].concept_id if o else (v.lower() if v else None) for v, o in zip(name, ok)]
        cls = pd.Series([res[v].group if o else None for v, o in zip(name, ok)], index=df.index, dtype=object)
        if "drug_class" in F:
            raw_cls = self._category(site, "medications", "drug_class", df[F["drug_class"]], row_ids,
                                     F["drug_class"], key="medications.drug_class")
            cls = cls.where(cls.notna(), raw_cls)
        out["drug_class"] = cls.where(cls.notna(), "other")
        meth = name.map(lambda v: res[v].method if v in res else "missing")
        confs = name.map(lambda v: res[v].confidence if v in res else 0.0).astype(float)
        stats = name.map(lambda v: res[v].status if v in res else "unmapped")
        self._log("medications", row_ids, "drug_name", name, out["drug_name"], meth, confs, stats,
                  f"{site}/medications.csv:{F['drug_name']}")
        self._log("medications", row_ids, "drug_class", name, out["drug_class"], meth, confs, stats,
                  f"{site}/medications.csv:{F['drug_name']}", mask=name.notna() & (stats != "auto"))
        return out

    def _allergies(self, site, df, row_ids):
        out, F = self._base(site, "allergies", df, row_ids, ["patient_id", "severity", "recorded_time"])
        name = _cs(df[F["allergen"]])
        raw_all = df[F["allergen"]].map(lambda x: str(x).strip().lower())
        nk = {t.lower() for t in self.cfg.get("nkda_terms", [])}
        is_nkda = raw_all.isin(nk) | raw_all.isin(["", "none"])
        res = {v: match_term(v, "allergen") for v in name[~is_nkda].dropna().unique()}
        for v, m in res.items():
            d = self._decide("allergies", "allergen", v)
            if d:
                m.status, m.confidence = ("confirmed", 1.0) if d[0] == "confirmed" else ("rejected", 0.0)
            if m.candidates:
                self.prov.candidates[("allergies", "allergen", v)] = m.candidates
        ok = name.map(lambda v: v in res and res[v].status not in ("unmapped", "rejected"))
        out["allergen"] = [res[v].preferred_term.lower() if o else (v.lower() if v else None) for v, o in zip(name, ok)]
        typ = pd.Series([res[v].group if o else None for v, o in zip(name, ok)], index=df.index, dtype=object)
        if "allergen_type" in F:
            rt = self._category(site, "allergies", "allergen_type", df[F["allergen_type"]], row_ids,
                                F["allergen_type"], key="allergies.allergen_type")
            typ = typ.where(typ.notna(), rt)
        out["allergen_type"] = typ.where(typ.notna(), "other")
        out["reaction"] = _cs(df[F["reaction"]]) if "reaction" in F else None
        if out["severity"].isna().all() and "severity" not in F:
            out["severity"] = "unknown"
        meth = name.map(lambda v: res[v].method if v in res else "missing")
        confs = name.map(lambda v: res[v].confidence if v in res else 0.0).astype(float)
        stats = name.map(lambda v: res[v].status if v in res else "unmapped")
        sel = ~is_nkda
        self._log("allergies", row_ids[sel], "allergen", name[sel], out.loc[sel, "allergen"], meth[sel], confs[sel],
                  stats[sel], f"{site}/allergies.csv:{F['allergen']}")
        if is_nkda.any():
            self._log("allergies", row_ids[is_nkda], "allergen", raw_all[is_nkda], pd.Series(None, index=row_ids[
                is_nkda].index, dtype=object), pd.Series("no_known_allergies", index=row_ids[is_nkda].index),
                pd.Series(1.0, index=row_ids[is_nkda].index), pd.Series("auto", index=row_ids[is_nkda].index),
                f"{site}/allergies.csv:{F['allergen']}", mask=pd.Series(True, index=row_ids[is_nkda].index))
        return self._quarantine("allergies", out, is_nkda, "no_known_allergies")

    def _complications(self, site, df, row_ids):
        out, F = self._base(site, "complications", df, row_ids, ["patient_id", "encounter_id", "complication",
                                                                 "recorded_time"])
        return out

    # ---------------------------------------------------------------------------------- post
    def _post(self, t: dict) -> dict:
        p = t.get("patients")
        e = t.get("encounters")
        if p is not None and len(p):
            p = self._dedupe("patients", p, "patient_id",
                             ["birth_date", "sex", "race", "ethnicity", "language", "insurance", "marital_status"])
        if e is not None and len(e):
            e = self._dedupe("encounters", e, "encounter_id", ["patient_id", "encounter_type", "start_time",
                                                                "end_time"])
        # birth_date from age (approximate; review)
        if p is not None and len(p):
            p = self._birth_from_age(p, e)
            self._possible_duplicates(p)
            p = p.drop(columns=[c for c in p.columns if c.startswith("_")])
        if e is not None and len(e):
            e = e.drop(columns=[c for c in e.columns if c.startswith("_")])
        etype = e.set_index("encounter_id")["encounter_type"].to_dict() if e is not None and len(e) else {}
        # lab_context: documented derivation when the source has no column
        labs = t.get("labs")
        if labs is not None and len(labs):
            miss = labs["lab_context"].isna()
            if miss.any():
                ty = labs.loc[miss, "encounter_id"].map(etype)
                derived = np.where(ty.isna() | (ty == "outpatient"), "outpatient", "ordered")
                labs.loc[miss, "lab_context"] = derived
                self._derived_log("labs", labs.loc[miss, "row_id"], "lab_context", derived,
                                  "derived_rule:encounter_type(ed/inpatient->ordered, none/outpatient->outpatient)")
        vit = t.get("vitals")
        if vit is not None and len(vit):
            miss = vit["source"].isna()
            if miss.any():
                first = vit.groupby("encounter_id")["charttime"].transform("min")
                derived = np.where(vit["charttime"].notna() & (vit["charttime"] == first), "triage", "repeat")
                vit.loc[miss, "source"] = derived[miss.to_numpy()]
                self._derived_log("vitals", vit.loc[miss, "row_id"], "source", derived[miss.to_numpy()],
                                  "derived_rule:first_charttime_in_encounter=triage")
        meds = t.get("medications")
        if meds is not None and len(meds):
            miss = meds["source"].isna()
            if miss.any():
                derived = np.where(meds.loc[miss, "encounter_id"].isna(), "home", "ordered")
                meds.loc[miss, "source"] = derived
                self._derived_log("medications", meds.loc[miss, "row_id"], "source", derived,
                                  "derived_rule:no_encounter=home,else=ordered")
        t.update(patients=p, encounters=e)
        return t

    def _derived_log(self, table, row_ids, fld, values, rule):
        c = conf("derived_rule")
        idx = row_ids.index
        vals = pd.Series(values, index=idx, dtype=object)
        self._log(table, row_ids, fld, pd.Series(None, index=idx, dtype=object).fillna("(none)"), vals,
                  pd.Series(rule, index=idx), pd.Series(c, index=idx), pd.Series(status_for(c), index=idx),
                  "derived", mask=pd.Series(True, index=idx))
        for v, n in Counter(vals).items():
            self.rep.derived[f"{table}.{fld}:{rule}->{v}"] += int(n)

    def _dedupe(self, table, df, key, compare):
        """Same id on several rows: identical -> keep first; conflicting -> keep first, quarantine the others,
        list the conflicting fields. Never merged."""
        df = df.reset_index(drop=True)
        dup = df[key].notna() & df.duplicated(key, keep=False)
        conflicts, exact = [], 0
        if dup.any():
            for k, g in df[dup].groupby(key):
                fields = [c for c in compare if c in g and g[c].astype(str).nunique(dropna=False) > 1]
                if fields:
                    conflicts.append({key: k, "row_ids": list(g["row_id"]), "conflicting_fields": fields,
                                      "values": {f: sorted(set(g[f].map(lambda x: _s(x) or "")))
                                                 for f in fields}})
                else:
                    exact += len(g) - 1
            extra = df.duplicated(key, keep="first") & df[key].notna()
            conf_ids = {c[key] for c in conflicts}
            df_q_conf = extra & df[key].isin(conf_ids)
            df = self._quarantine(table, df, df_q_conf, f"duplicate_{key}_conflicting")
            extra = df.duplicated(key, keep="first") & df[key].notna()
            df = self._quarantine(table, df, extra, f"duplicate_{key}_identical")
        name = "duplicate_patient_ids" if table == "patients" else "duplicate_encounter_ids"
        self.rep.duplicates[name] = conflicts
        self.rep.duplicates[f"{name}_identical_rows"] = exact
        if table == "patients":
            self.rep.duplicates["conflicting_birthdates"] = [c for c in conflicts
                                                            if "birth_date" in c["conflicting_fields"]]
        else:
            # possible duplicate visits: different ids, same patient + type + start_time
            k = df.dropna(subset=["patient_id", "start_time"])
            g = k.groupby(["patient_id", "encounter_type", "start_time"])["encounter_id"].agg(list)
            self.rep.duplicates["possible_duplicate_visits"] = [
                {"patient_id": pid, "encounter_type": et, "start_time": str(st), "encounter_ids": ids}
                for (pid, et, st), ids in g.items() if len(ids) > 1]
        return df

    def _birth_from_age(self, p, e):
        if "_age" not in p:
            p["_age"] = None
        age = p["_age"]
        ref = None
        if e is not None and len(e) and "_age" in e:
            # age recorded on the encounter: birth ~ start_time - age (first encounter with an age)
            ee = e.dropna(subset=["_age", "start_time"]).sort_values("start_time")
            ref = ee.groupby("patient_id").first()
        need = p["birth_date"].isna()
        rows = []
        for i in p.index[need]:
            pid = p.at[i, "patient_id"]
            a, when, how = None, None, None
            if ref is not None and pid in ref.index:
                a, when, how = ref.at[pid, "_age"], ref.at[pid, "start_time"], "encounter_age"
            elif age.get(i) is not None and not pd.isna(age.get(i)) and e is not None and len(e):
                st = e.loc[e["patient_id"] == pid, "start_time"].dropna()
                if len(st):
                    a, when, how = age[i], st.min(), "patient_age_at_first_encounter"
            if a is None or pd.isna(a) or when is None or not (0 <= float(a) <= 120):
                continue
            bd = (pd.Timestamp(when) - pd.Timedelta(days=365.25 * float(a) + 182)).normalize()
            p.at[i, "birth_date"] = bd
            rows.append((p.at[i, "row_id"], a, bd, how))
        if rows:
            rid = pd.Series([r[0] for r in rows])
            c = conf("unit_assumed")
            self._log("patients", rid, "birth_date", pd.Series([f"age {r[1]:g}" for r in rows]),
                      pd.Series([to_iso(r[2]) for r in rows]),
                      pd.Series([f"derived_from_age:{r[3]}" for r in rows]), pd.Series([c] * len(rows)),
                      pd.Series([status_for(c)] * len(rows)), "derived", mask=pd.Series([True] * len(rows)))
            self.rep.derived["patients.birth_date:derived_from_age (approximate, mid-year)"] += len(rows)
        return p

    def _possible_duplicates(self, p):
        """Different ids, same birth_date + sex (+ race when both known): flagged, never merged."""
        k = p[p["birth_date"].notna() & p["sex"].notna() & (p["sex"] != "unknown")]
        groups = []
        for (bd, sx), g in k.groupby(["birth_date", "sex"]):
            ids = list(dict.fromkeys(g["patient_id"].dropna()))
            if len(ids) < 2:
                continue
            races = set(g["race"].dropna()) - {"unknown"}
            if len(races) > 1:
                continue
            groups.append({"patient_ids": ids, "birth_date": to_iso(bd), "sex": sx,
                           "sites": sorted({str(r).split(":")[0] for r in g["row_id"]})})
        self.rep.duplicates["possible_duplicate_patients"] = groups


def _numeric_equal(a: pd.Series, b: pd.Series) -> pd.Series:
    def eq(x, y):
        if x is None or y is None:
            return False
        try:
            return float(str(x).replace(",", "")) == float(y)
        except ValueError:
            return False
    return pd.Series([eq(x, y) for x, y in zip(a, b)], index=a.index)


def normalize_extract(raw_dir, column_map=None, date_format_hint: str | None = None, auto_confirm: bool = False,
                      decisions_path=None) -> NormalizedLoad:
    """Normalize a raw extract directory (one folder per site; docs/raw_sources.md).

    column_map: path to a column map YAML, a dict, a ColumnMap, or None (= config/column_map.yaml).
    auto_confirm: synthetic tests / demo ONLY - when column_map is None, proposals are generated from the raw
        files and treated as confirmed (logged and flagged in the report).
    date_format_hint: 'MDY' | 'DMY' resolves columns without enough unambiguous evidence.
    """
    from .columns import suggest_column_map
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(raw_dir)
    if column_map is None and auto_confirm:
        cm = load_column_map(suggest_column_map(raw_dir, auto_confirm=True), auto_confirm=True)
    elif column_map is None:
        cm = load_column_map()
    else:
        cm = column_map if isinstance(column_map, ColumnMap) else load_column_map(column_map, auto_confirm=auto_confirm)
    return _Extract(raw_dir, cm, date_format_hint, decisions_path).run()
