"""Export the synthetic patients as ONE messy flat CSV (one row per ED visit), the shape a "mock data" file is
likely to have: labs and vitals as columns, diagnoses / medications / history / allergies as lists in a cell,
site-style column names, US dates, temperature in F, BP as "120/80". Used to test ma685.normalize.flat.

    python data/synthetic/flat_export.py [--out data/synthetic/output_flat/mock_flat.csv] [--seed 685]

Synthetic data only. Reads data/synthetic/output/*.parquet (python data/synthetic/generate.py writes them).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "synthetic" / "output"
OUT = ROOT / "data" / "synthetic" / "output_flat" / "mock_flat.csv"

LAB_HEADERS = {"wbc": "WBC (K/uL)", "hgb": "Hgb", "plt": "Plt", "sodium": "Na", "potassium": "K",
               "creatinine": "Creat mg/dL", "bun": "BUN", "glucose": "Glucose", "lactate": "Lactate",
               "troponin": "Trop (ng/L)", "bnp": "BNP", "d_dimer": "D-dimer", "lipase": "Lipase",
               "bilirubin": "T Bili", "albumin": "Albumin", "inr": "INR", "bicarbonate": "HCO3"}


def _us(ts, time=True) -> str:
    if ts is None or pd.isna(ts):
        return ""
    return pd.Timestamp(ts).strftime("%m/%d/%Y %H:%M" if time else "%m/%d/%Y")


def _txt(v) -> str:
    return "" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v)


def _join(vals, sep="; ") -> str:
    return sep.join(dict.fromkeys(str(v) for v in vals if v is not None and str(v) != "" and not pd.isna(v)))


def export(src: Path = SRC, out: Path = OUT, seed: int = 685) -> Path:
    rng = np.random.default_rng(seed)
    t = {n: pd.read_parquet(src / f"{n}.parquet") for n in
         ("patients", "encounters", "diagnoses", "labs", "vitals", "medications", "allergies")}
    enc = t["encounters"]
    ed = enc[enc["encounter_type"] == "ed"].copy()
    adm = enc[(enc["encounter_type"] == "inpatient") & enc["linked_ed_encounter_id"].notna()]
    adm = adm.set_index("linked_ed_encounter_id")
    pat = t["patients"].set_index("patient_id")
    dx = t["diagnoses"]
    dx_by_enc = {k: g for k, g in dx[dx["encounter_id"].notna()].groupby("encounter_id")}
    pl = dx[dx["dx_role"] == "problem_list"]
    pl_by_pat = {k: g for k, g in pl.groupby("patient_id")}
    labs = t["labs"][t["labs"]["encounter_id"].isin(ed["encounter_id"])].sort_values("result_time")
    labs_by_enc = {k: g for k, g in labs.groupby("encounter_id")}
    vit = t["vitals"][(t["vitals"]["source"] == "triage") & t["vitals"]["encounter_id"].isin(ed["encounter_id"])]
    vit_by_enc = {k: g for k, g in vit.groupby("encounter_id")}
    meds = t["medications"]
    home = meds[meds["source"] == "home"]
    home_by_pat = {k: g for k, g in home.groupby("patient_id")}
    alg_by_pat = {k: g for k, g in t["allergies"].groupby("patient_id")}

    rows = []
    for e in ed.itertuples(index=False):
        p = pat.loc[e.patient_id]
        d = dx_by_enc.get(e.encounter_id, pd.DataFrame(columns=dx.columns))
        init = d[d["dx_role"] == "initial"].sort_values("seq_num")
        a = adm.loc[e.encounter_id] if e.encounter_id in adm.index else None
        if isinstance(a, pd.DataFrame):
            a = a.iloc[0]
        da = dx_by_enc.get(a["encounter_id"], pd.DataFrame(columns=dx.columns)) if a is not None else d.iloc[0:0]
        fin_src = da if len(da[da["dx_role"] == "final_principal"]) else d
        principal = fin_src[fin_src["dx_role"] == "final_principal"]
        secondary = fin_src[fin_src["dx_role"] == "final_secondary"]

        def dx_cell(r):   # mostly text, sometimes the ICD code (messy)
            code = r["icd_code"]
            code = _txt(code)
            if code and rng.random() < 0.2:
                return f"{code[:3]}.{code[3:]}" if len(code) > 3 else code
            return r["dx_text"]

        row = {
            "Pt ID": e.patient_id, "Visit #": e.encounter_id,
            "DOB": _us(p["birth_date"], time=False), "Gender": {"female": "F", "male": "M"}.get(p["sex"], p["sex"]),
            "Race": p["race"], "Ethnicity": p["ethnicity"], "Lang": p["language"], "Payer": p["insurance"],
            "Arrival Date/Time": _us(e.start_time), "Triage Time": _us(e.triage_time),
            "Depart Time": _us(e.end_time), "ESI": "" if pd.isna(e.acuity) else f"ESI {int(e.acuity)}",
            "Chief Complaint": _txt(e.chief_complaint).replace("_", " "),
            "ED Disposition": _txt(e.ed_disposition),
            "Working Dx": dx_cell(init.iloc[0]) if len(init) else "",
            "Working Dx Time": _us(init.iloc[0]["recorded_time"]) if len(init) else "",
            "Final Dx": _join([dx_cell(r) for _, r in pd.concat([principal, secondary]).iterrows()]),
            "PMH": _join(pl_by_pat.get(e.patient_id, pl.iloc[0:0]).loc[lambda g: g["recorded_time"] < e.start_time,
                                                                         "dx_text"]),
            "Home Meds": _join(home_by_pat.get(e.patient_id, home.iloc[0:0])
                               .loc[lambda g: g["recorded_time"] <= e.start_time, "drug_name"].tail(8)),
            "Allergies": _join(alg_by_pat.get(e.patient_id, pd.DataFrame(columns=["allergen"]))["allergen"]) or "NKDA",
        }
        lg = labs_by_enc.get(e.encounter_id)
        last_time = None
        for code, header in LAB_HEADERS.items():
            row[header] = ""
            if lg is not None:
                first = lg[lg["lab_code"] == code]
                if len(first) and not pd.isna(first.iloc[0]["value"]):
                    row[header] = f"{first.iloc[0]['value']:g}"
                    rt = first.iloc[0]["result_time"]
                    last_time = rt if last_time is None or (not pd.isna(rt) and rt > last_time) else last_time
        row["Lab Result Time"] = _us(last_time)        # latest of the shown results: conservative
        vg = vit_by_enc.get(e.encounter_id)
        vv = {} if vg is None else vg.groupby("measure")["value"].first().to_dict()
        row["HR"] = "" if "hr" not in vv else f"{vv['hr']:.0f}"
        row["BP"] = f"{vv['sbp']:.0f}/{vv['dbp']:.0f}" if "sbp" in vv and "dbp" in vv else ""
        row["RR"] = "" if "rr" not in vv else f"{vv['rr']:.0f}"
        row["SpO2"] = "" if "spo2" not in vv else f"{vv['spo2']:.0f}%"
        row["Temp (F)"] = "" if "temp" not in vv else f"{vv['temp'] * 9 / 5 + 32:.1f}"
        row["Wt lbs"] = "" if "weight" not in vv else f"{vv['weight'] / 0.45359237:.0f}"
        row["Admit Date"] = _us(a["start_time"]) if a is not None else ""
        row["Discharge Date"] = _us(a["end_time"]) if a is not None else ""
        row["Discharge Dispo"] = _txt(a["discharge_disposition"]) if a is not None else ""
        rows.append(row)
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seed", type=int, default=685)
    a = ap.parse_args(argv)
    p = export(out=Path(a.out), seed=a.seed)
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
