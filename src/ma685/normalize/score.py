"""Score a NormalizedLoad against the hidden truth key of a messy synthetic extract (docs/raw_sources.md).

truth/columns.yaml      site -> file -> raw column -> contract field (or "split:sbp/dbp" etc.)
truth/values.parquet    site, file, line, field, true_value (contract value; diagnoses use dx_group, icd_code)
truth/duplicates.csv    groups of raw patient ids that are the same person

Only the evaluation reads truth/; the normalizer never does.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from pathlib import Path

import pandas as pd
import yaml

from ..contract.spec import TABLES
from .config import target_groups
from .vocab import icd_key

_DT_FIELDS = {f.name for t in TABLES.values() for f in t.fields if f.dtype == "datetime"}
_NUM_FIELDS = {f.name for t in TABLES.values() for f in t.fields if f.dtype in ("int", "float")}
_MEASURES = {"hr", "sbp", "dbp", "rr", "spo2", "temp", "pain", "weight"}
_AUX = {"age_years"}                         # helper fields of the normalizer, not contract fields
# ids are pseudonymized per site in raw extracts and duplicates are never merged, so the truth's clean ids
# are not comparable; they are reported separately and left out of the totals
_ID_FIELDS = {"patient_id", "encounter_id", "linked_ed_encounter_id"}


def _canon_field(f) -> str | None:
    if f is None or (isinstance(f, float) and math.isnan(f)):
        return None
    s = str(f).strip()
    if not s or s.lower() in ("none", "null", "ignore", "ignored", "-"):
        return None
    if s.startswith(("split:", "unit:")):
        return s
    if s.startswith("combined:ref_low") or s == "ref_range":
        return "ref_range"
    if s in _AUX:
        return None
    if ":" in s:
        s = s.split(":")[-1]
    if "." in s:
        s = s.split(".")[-1]
    return {"bp": "split:sbp/dbp", "value_hr": "hr"}.get(s, s)




def _vec_equal(field: str, ours: pd.Series, truth: pd.Series, site: pd.Series) -> pd.Series:
    """Vectorized _equal: NA==NA; datetimes within 60 s; numbers within max(0.1, 1%); codes without dots;
    strings case-insensitive (site prefixes on ids ignored)."""
    tnull = truth.isna() | (truth.astype(str).str.strip() == "")
    onull = ours.isna()
    if field in _DT_FIELDS:
        a = pd.to_datetime(ours, errors="coerce")
        b = pd.to_datetime(truth.where(~tnull), errors="coerce", format="mixed")
        eq = (a - b).abs().dt.total_seconds().lt(60).fillna(False)
    elif field in _NUM_FIELDS:
        a = pd.to_numeric(ours, errors="coerce")
        b = pd.to_numeric(truth.where(~tnull), errors="coerce")
        eq = ((a - b).abs() <= np.maximum(0.1, 0.01 * b.abs())).fillna(False)
    elif field == "icd_code":
        norm = lambda x: x.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)  # noqa: E731
        eq = norm(ours.fillna("")) == norm(truth.fillna(""))
    else:
        a = ours.astype(object).where(~onull, "").astype(str).str.strip().str.lower()
        b = truth.astype(object).where(~tnull, "").astype(str).str.strip().str.lower()
        pre = site.astype(str).str.lower() + ":"
        a = pd.Series([x[len(p):] if x.startswith(p) else x for x, p in zip(a, pre)], index=a.index)
        eq = a == b
    out = (eq.astype(bool) & ~onull & ~tnull) | (onull & tnull)
    return out.astype(bool)




def _add(p: dict, st, g) -> None:
    a = np.isin(st, ["auto", "confirmed"])
    p["n"] += len(st)
    p["correct"] += int(g.sum())
    p["auto"] += int(a.sum())
    p["auto_correct"] += int((a & g).sum())
    p["review"] += int((st == "review").sum())
    p["unmapped"] += int((~a & (st != "review")).sum())


def score_against_truth(load, truth_dir) -> dict:
    """auto_precision, review_rate, unmapped_rate, column_map_accuracy, date_accuracy, per-field breakdown and
    duplicate-group recall. Also stores the summary in ``load.report.accuracy`` (normalization_report.json)."""
    truth_dir = Path(truth_dir)
    res: dict = {}
    # ---- columns
    cols_path = truth_dir / "columns.yaml"
    col_detail = []
    if cols_path.exists():
        truth_cols = yaml.safe_load(cols_path.read_text(encoding="utf-8")) or {}
        truth_cols = truth_cols.get("sources", truth_cols)
        sources = load.column_map.sources if load.column_map is not None else {}
        n = ok = 0
        for site, files in (truth_cols or {}).items():
            for fname, cols in (files or {}).items():
                table = Path(str(fname)).stem
                if isinstance(cols, dict) and isinstance(cols.get("columns"), dict):
                    cols = cols["columns"]          # site -> table -> {file, columns, date_formats, layout}
                entry = (sources.get(site) or {}).get(table) or {}
                ours = {c: v.get("field") for c, v in (entry.get("columns") or {}).items() if isinstance(v, dict)}
                for raw, tf in (cols or {}).items():
                    n += 1
                    good = _canon_field(ours.get(raw)) == _canon_field(tf)
                    ok += good
                    if not good:
                        col_detail.append({"site": site, "file": table, "column": raw, "truth": tf,
                                           "ours": ours.get(raw)})
        res["column_map_accuracy"] = round(ok / n, 4) if n else None
        res["column_map_errors"] = col_detail
    # ---- values (vectorized: one merge per table and field)
    vals_path = truth_dir / "values.parquet"
    per = defaultdict(lambda: {"n": 0, "correct": 0, "auto": 0, "auto_correct": 0, "review": 0, "unmapped": 0})
    if vals_path.exists():
        tv = pd.read_parquet(vals_path)
        tv = tv[~tv["field"].astype(str).str.startswith("row_id")]
        tv = tv.assign(table=tv["file"].astype(str).map(lambda f: Path(f).stem),
                       base=tv["site"].astype(str) + ":" + tv["file"].astype(str).map(lambda f: Path(f).stem)
                       + ":" + tv["line"].astype(int).astype(str))
        prov = load.provenance[["table", "row_id", "field", "status"]]
        for table, tt in tv.groupby("table"):
            df = load.tables.get(table)
            if df is None:
                continue
            ours = df.assign(base=df["row_id"].astype(str).str.split(":").str[:3].str.join(":"))
            nrows = ours.groupby("base").size()
            q = load.report.quarantined.get(table)
            qbases = set() if q is None else set(q["row_id"].astype(str).str.split(":").str[:3].str.join(":"))
            meas = tt[tt["field"] == "measure"].set_index("base")["true_value"] if table == "vitals" else None
            for fld, tf in tt.groupby("field"):
                fld = str(fld)
                if table == "vitals" and fld in _MEASURES:
                    o = ours[ours["measure"] == fld][["base", "row_id", "value"]].rename(columns={"value": "_ours"})
                    col = "value"
                else:
                    col = fld
                    if col not in ours:
                        continue
                    o = ours[["base", "row_id", col]].rename(columns={col: "_ours"})
                    if table == "vitals" and meas is not None and len(meas):
                        # long rows split into sbp/dbp: keep the row of the true measure
                        o = o.merge(ours[["row_id", "measure"]], on="row_id")
                        tm = o["base"].map(meas)
                        o = o[(nrows.reindex(o["base"]).to_numpy() == 1) | (o["measure"] == tm)]
                        o = o.drop(columns="measure")
                    o = o[~o["base"].duplicated(keep=False)]
                m = tf.merge(o, on="base", how="left")
                ps = prov[(prov["table"] == table) & (prov["field"] == col)][["row_id", "status"]]
                m = m.merge(ps, on="row_id", how="left")
                ambiguous = m["row_id"].isna() & m["base"].map(nrows).fillna(0).gt(1)
                m = m[~ambiguous]
                status = m["status"].astype(object)
                status = status.where(status.notna(), np.where(m["row_id"].notna(), "auto", "unmapped"))
                status = status.where(~m["base"].isin(qbases), "unmapped")
                good = _vec_equal(col, m["_ours"], m["true_value"], m["site"])
                if table == "diagnoses" and fld == "dx_group":
                    # what the labels use: target id or "other" (independent of non-target group naming)
                    tg = set(target_groups())
                    to_cls = lambda x: x.astype(object).map(lambda g: g if g in tg else ("other" if isinstance(g, str)
                                                                                     and g else None))  # noqa: E731
                    a_, b_ = to_cls(m["_ours"]), to_cls(m["true_value"])
                    g2 = ((a_ == b_) & a_.notna()) | (a_.isna() & b_.isna())
                    _add(per["diagnoses.dx_target_class"], status.to_numpy(), g2.to_numpy())
                key = f"{table}.{fld}"
                _add(per[key], status.to_numpy(), good.to_numpy())
    scored = {k: p for k, p in per.items() if k.split(".")[1] not in _ID_FIELDS and k != "diagnoses.dx_target_class"}
    tot = {k: sum(p[k] for p in scored.values()) for k in ("n", "correct", "auto", "auto_correct", "review",
                                                            "unmapped")}
    dt = [p for k, p in scored.items() if k.split(".")[1] in _DT_FIELDS]
    res.update({
        "n_values": tot["n"],
        "accuracy": round(tot["correct"] / tot["n"], 4) if tot["n"] else None,
        "auto_precision": round(tot["auto_correct"] / tot["auto"], 4) if tot["auto"] else None,
        "review_rate": round(tot["review"] / tot["n"], 4) if tot["n"] else None,
        "unmapped_rate": round(tot["unmapped"] / tot["n"], 4) if tot["n"] else None,
        "date_accuracy": round(sum(p["correct"] for p in dt) / sum(p["n"] for p in dt), 4)
        if dt and sum(p["n"] for p in dt) else None,
        "per_field": {k: {"n": p["n"], "accuracy": round(p["correct"] / p["n"], 4) if p["n"] else None,
                          "auto_precision": round(p["auto_correct"] / p["auto"], 4) if p["auto"] else None,
                          "review_rate": round(p["review"] / p["n"], 4) if p["n"] else None,
                          "unmapped_rate": round(p["unmapped"] / p["n"], 4) if p["n"] else None}
                      for k, p in sorted(per.items())},
    })
    # ---- duplicates
    dup_path = truth_dir / "duplicates.csv"
    if dup_path.exists():
        res.update(_score_duplicates(load, pd.read_csv(dup_path, dtype=str, keep_default_na=False)))
    # ---- store on the report (layout read by the R report)
    rep = load.report
    tc = res["per_field"].get("diagnoses.dx_target_class")
    if tc:
        res["dx_target_class_accuracy"] = tc["accuracy"]
        res["dx_target_class_auto_precision"] = tc["auto_precision"]
    rep.accuracy = {k: res.get(k) for k in ("auto_precision", "review_rate", "unmapped_rate", "column_map_accuracy",
                                            "date_accuracy", "accuracy", "duplicate_recall", "duplicate_precision",
                                            "dx_target_class_accuracy", "dx_target_class_auto_precision")
                    if k in res}
    rep.field_precision = {k: v["auto_precision"] for k, v in res["per_field"].items()}
    return res


def _score_duplicates(load, d: pd.DataFrame) -> dict:
    cols = {c.lower(): c for c in d.columns}
    gcol = next((cols[c] for c in cols if "group" in c), None)
    icol = next((cols[c] for c in cols if "patient" in c and "group" not in c),
                next((cols[c] for c in cols if c.endswith("id") and "group" not in c), None))
    scol = next((cols[c] for c in cols if c in ("site", "source")), None)
    if icol is None:
        return {"duplicate_recall": None, "duplicate_note": f"unrecognised duplicates.csv columns {list(d.columns)}"}
    truth_groups = []
    if gcol is not None:
        for _, g in d.groupby(gcol):
            ids = set()
            for _, r in g.iterrows():
                for i in str(r[icol]).replace(",", ";").split(";"):
                    if i.strip():
                        ids.add((str(r[scol]).strip() if scol else None, i.strip()))
            truth_groups.append(ids)
    else:
        for _, r in d.iterrows():
            truth_groups.append({(str(r[scol]).strip() if scol else None, i.strip())
                                 for i in str(r[icol]).replace(",", ";").split(";") if i.strip()})
    truth_groups = [g for g in truth_groups if len(g) > 1]
    flagged = [set(g["patient_ids"]) for g in load.report.duplicates.get("possible_duplicate_patients", [])]
    flagged += [{c["patient_id"]} for c in load.report.duplicates.get("duplicate_patient_ids", [])]

    def ours(site, pid):
        return {f"{site}:{pid}", pid} if site else {pid}

    hit = 0
    for g in truth_groups:
        names = [ours(s, p) for s, p in g]
        if any(all(n & f for n in names) for f in flagged):
            hit += 1
    all_truth = set().union(*[set().union(*[ours(s, p) for s, p in g]) for g in truth_groups]) if truth_groups else set()
    prec = [bool(f & all_truth) for f in flagged if len(f) > 1]
    return {"duplicate_groups_truth": len(truth_groups), "duplicate_groups_flagged": len(flagged),
            "duplicate_recall": round(hit / len(truth_groups), 4) if truth_groups else None,
            "duplicate_precision": round(sum(prec) / len(prec), 4) if prec else None}
