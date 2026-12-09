"""MA685 RN diagnosis check: Streamlit front end.

Run:  .venv\\Scripts\\python.exe -m streamlit run frontend/app.py
      API: MA685_API_URL (http) or embedded in-process (MA685_API_MODE=embedded; the default on Streamlit
      Community Cloud). See frontend/api_client.py and docs/deployment.md.

An RN enters the chart (7 variable groups) and the diagnosis given for this visit. The API returns decision
support on how well the chart supports that diagnosis. It never says a diagnosis is wrong.
Session only: nothing is stored beyond st.session_state. Synthetic demo data only.
"""
from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from frontend import api_client  # noqa: E402
from frontend import components as ui  # noqa: E402
from frontend import entry as E  # noqa: E402
from frontend import upload as U  # noqa: E402
from frontend.api_client import ApiError  # noqa: E402

# ------------------------------------------------------------------ options (free text always allowed)
SEX_OPTS = ["female", "male", "other", "unknown"]
RACE_OPTS = ["white", "black", "asian", "other", "unknown"]
ETHNICITY_OPTS = ["hispanic", "not_hispanic", "unknown"]
LANGUAGE_OPTS = ["english", "spanish", "other", "unknown"]
INSURANCE_OPTS = ["medicare", "medicaid", "private", "self_pay", "other", "unknown"]
COMPLAINT_OPTS = ["chest pain", "dyspnea", "abdominal pain", "fever", "fall/injury", "altered mental status",
                  "weakness", "syncope", "urinary symptoms", "skin infection", "GI bleeding", "nausea/vomiting",
                  "hyperglycemia", "other"]
ACUITY_OPTS = ["1", "2", "3", "4", "5"]
MED_SOURCES = ["home", "ordered", "administered", "discharge"]
COMMON_ALLERGENS = ["penicillin", "sulfonamide (sulfa)", "cephalosporin", "aspirin", "NSAIDs", "codeine",
                    "morphine", "iodinated contrast", "latex", "peanut", "shellfish", "egg"]
MODELS = ["Default (best model)", "logreg", "rf", "lgbm", "ebm"]

FORM_DEFAULTS: dict = {
    "demo_birth_date": "", "demo_age_years": None, "demo_sex": None, "demo_race": None,
    "demo_ethnicity": None, "demo_language": None, "demo_insurance": None,
    "cv_arrival_time": "", "cv_triage_time": "", "cv_chief_complaint": None, "cv_acuity": None,
    "proposed_diagnosis": "", "check_time": "",
    "vit_time": "", "vit_hr": None, "vit_bp": "", "vit_rr": None, "vit_spo2": None, "vit_temp": None,
    "vit_temp_unit": "degC", "vit_weight": None, "vit_weight_unit": "kg", "vit_pain": None,
    "allergies_selected": [], "date_hint": "MDY", "model_choice": MODELS[0],
}
TEXT_KEYS = {k for k, v in FORM_DEFAULTS.items() if v == ""}


def _empty_df(name: str, rows: list[dict] | None = None) -> pd.DataFrame:
    cols = E.TABLES[name]
    df = pd.DataFrame(rows or [], columns=cols)
    return df.astype("object").where(df.notna(), None) if len(df) else pd.DataFrame(
        {c: pd.Series(dtype="object") for c in cols})


def _reset_state(keep_hint: bool = False) -> None:
    hint = st.session_state.get("date_hint", "MDY")
    for k, v in FORM_DEFAULTS.items():
        st.session_state[k] = list(v) if isinstance(v, list) else v
    if keep_hint:
        st.session_state["date_hint"] = hint
    st.session_state["check_time"] = datetime.now().strftime("%Y-%m-%d %H:%M")  # default: now (editable)
    for name in E.TABLES:
        st.session_state[f"tbl_{name}"] = _empty_df(name)
        st.session_state[f"ver_{name}"] = st.session_state.get(f"ver_{name}", 0) + 1
        st.session_state.pop(f"cur_{name}", None)
    for k in ("result", "result_error", "result_at", "submit_msg", "loaded_example", "dx_confirmed",
              "evidence_df"):
        st.session_state.pop(k, None)


def init_state() -> None:
    if "_initialised" not in st.session_state:
        _reset_state()
        st.session_state["_initialised"] = True


def _load_entry(entry: dict, settings: dict, label: str) -> None:
    """Fill the form from an RNEntry dict (example patient or uploaded file). Never submits."""
    form = E.entry_to_form(entry)
    tables = form.pop("tables")
    _reset_state()
    for k, v in form.items():
        st.session_state[k] = ("" if v is None else str(v)) if k in TEXT_KEYS else v
    for name, rows in tables.items():
        st.session_state[f"tbl_{name}"] = _empty_df(name, rows)
    st.session_state["check_time"] = settings.get("check_time") or ""
    st.session_state["date_hint"] = settings.get("date_format_hint") or "MDY"
    st.session_state["loaded_example"] = label


def load_example_cb(example_id: str) -> None:
    entry, settings = E.load_example(example_id)
    _load_entry(entry, settings, next(x["label"] for x in E.list_examples() if x["id"] == example_id))
    st.session_state.pop("upload_msgs", None)
    st.session_state.pop("upload_error", None)


def upload_cb() -> None:
    """Read the uploaded file in memory, validate it, fill the form. Problems are shown, nothing is stored."""
    f = st.session_state.get("upload_file")
    st.session_state.pop("upload_msgs", None)
    st.session_state.pop("upload_error", None)
    if f is None:
        return
    try:
        entry, settings, msgs = U.parse_upload(f.name, f.getvalue())
    except U.UploadError as exc:
        st.session_state["upload_error"] = str(exc)
        return
    _load_entry(entry, settings, f"file '{f.name}'")
    st.session_state["upload_msgs"] = msgs


def clear_cb() -> None:
    _reset_state(keep_hint=True)


def add_row_cb(name: str, row: dict) -> None:
    cur = st.session_state.get(f"cur_{name}")
    base = cur if cur is not None else st.session_state[f"tbl_{name}"]
    new = pd.concat([base, _empty_df(name, [row])], ignore_index=True)
    st.session_state[f"tbl_{name}"] = new.astype("object").where(new.notna(), None)
    st.session_state[f"ver_{name}"] = st.session_state.get(f"ver_{name}", 0) + 1


def add_allergen_cb(term: str) -> None:
    sel = list(st.session_state.get("allergies_selected") or [])
    if term not in sel:
        sel.append(term)
    st.session_state["allergies_selected"] = sel


def set_proposed_cb(term: str, confirmed: bool) -> None:
    st.session_state["proposed_diagnosis"] = term
    if confirmed:
        st.session_state["dx_confirmed"] = term


NO_TIME = "time not given: treated as current (known at the check time)."


# ------------------------------------------------------------------ small widgets
def choice(label: str, key: str, options: list[str], help: str | None = None) -> None:
    """Selectbox that also accepts free text; shows how the server reads a free-text value."""
    cur = st.session_state.get(key)
    opts = options + ([cur] if cur and cur not in options else [])
    st.selectbox(label, opts, key=key, index=None, accept_new_options=True, help=help,
                 placeholder="Choose or type")
    cur = st.session_state.get(key)
    if cur and cur not in options:
        pv = ui.preview("category", cur, context=key.split("_", 1)[1])
        if pv and pv.get("display") and pv.get("status") not in ("unmapped", "rejected"):
            lvl = "confirm" if pv.get("status") == "review" else "ok"
            ui.feedback(lvl, f"Read as: {pv['display']}" + (": please confirm" if lvl == "confirm" else ""))


def number(label: str, key: str, measure: str, unit: str | None = None, fmt: str = "%.0f",
           step: float = 1.0, server_context: str | None = None, help: str | None = None) -> None:
    st.number_input(label, key=key, value=None, step=step, format=fmt, help=help, placeholder="Not entered")
    v = st.session_state.get(key)
    if v is None:
        return
    warns = E.check_vital(measure, v, unit)
    pv = ui.preview("vital", E.fmt_num(v), unit=unit, context=server_context or measure) if server_context \
        else None
    if pv:
        if not warns:
            warns = list(pv.get("warnings") or [])
        disp = pv.get("display")
        if disp and unit in ("degF", "lb"):  # only worth showing when a unit conversion happened
            ui.feedback("info", f"Read as: {disp}")
    for w in warns:
        ui.feedback("warn", w)


def table_editor(name: str, column_config: dict, height: int | None = None) -> list[dict]:
    ver = st.session_state.get(f"ver_{name}", 0)
    df = st.data_editor(st.session_state[f"tbl_{name}"], key=f"ed_{name}_{ver}", num_rows="dynamic",
                        hide_index=True, column_config=column_config, width="stretch",
                        height=height or "auto")
    st.session_state[f"cur_{name}"] = df
    return df.to_dict("records")


def render_checks(checks: list[tuple[int, str, str]], skipped: list[str]) -> None:
    attention = [c for c in checks if c[1] in ("warn", "confirm", "info")]
    ok = [c for c in checks if c[1] == "ok"]
    for row, lvl, txt in attention:
        ui.feedback(lvl, f"Row {row}: {txt}")
    for s in skipped:
        ui.feedback("warn", s + " (Saving and checking still work.)")
    if ok:
        with st.expander(f"Values read OK ({len(ok)})"):
            for row, _, txt in ok:
                ui.feedback("ok", f"Row {row}: {txt}")


def api_status_ok() -> bool:
    return ui.api_ok()


def time_checks(row: int, label: str, raw, hint, check_dt, out: list, after_msg: str | None = None,
                missing_msg: str | None = None) -> None:
    raw = E.clean(raw)
    if not raw:
        if missing_msg:
            out.append((row, "info", missing_msg))
        return
    pv = ui.preview("date", raw, hint=hint)
    for lvl, txt in ui.date_feedback(pv, raw):
        if lvl == "info" and not api_status_ok():
            continue  # one global "API unavailable" banner is enough
        out.append((row, lvl, f"{label}: {txt}"))
    dt = E.parse_iso(pv.get("normalized")) if pv else None
    if dt and check_dt and dt >= check_dt and after_msg:
        out.append((row, "warn", after_msg.format(when=E.pretty_dt(dt))))


def term_check(row: int, kind: str, raw, out: list, what: str) -> None:
    raw = E.clean(raw)
    if not raw:
        return
    pv = ui.preview(kind, raw)
    lvl, txt = ui.describe_term(pv, raw, what=f"{what} ")
    if txt:
        out.append((row, lvl, f"{what} '{raw}': {txt}"))


# ------------------------------------------------------------------ page
st.set_page_config(page_title="MA685 diagnosis check (demo)", page_icon=":material/stethoscope:",
                   layout="centered", initial_sidebar_state="collapsed")
ui.inject_css()
init_state()

st.markdown('<div class="demo-banner" role="banner">Demo: synthetic data only. Do not enter real patient '
            'information. Research prototype, not for clinical use. Nothing you enter is stored after you close '
            'this page.</div>', unsafe_allow_html=True)
ui.sticky_disclaimer()

# API status (before the title so the demo-mode notice sits in the header)
ok, info, err = ui.api_status()
where = ui.api_where()
if ok and ui.is_demo_mode(info):
    st.markdown('<div class="demo-mode" role="status"><b>Demo mode: example responses.</b> No trained model is '
                'loaded, so results come from a rule-based stand-in and only illustrate the layout.</div>',
                unsafe_allow_html=True)
    why = (getattr(api_client.get_client(), "info", None) or {}).get("reason")
    if why:   # e.g. "model bundle failed to load (ImportError: ...)": tells the team what to fix
        st.caption(f"Why: {why}")
st.title("Does the chart support the diagnosis?")
st.caption("Enter the chart data and the diagnosis given for this visit. The tool estimates how well the chart "
           "supports it. " + ui.ALWAYS_DISCLAIMER)

if ok:
    st.caption(f"✓ API connected {where}" + ui.mode_suffix(info))
else:
    c1, c2 = st.columns([4, 1], vertical_alignment="center")
    with c1:
        st.warning(f"⚠ API unavailable {where}. You can keep filling in the form; values "
                   "are not checked and the diagnosis check will not run until the API is back.")
    with c2:
        if st.button("Retry", key="retry_api", width="stretch"):
            ui.api_status(force=True)
            st.rerun()

# Examples and settings
st.markdown("**Load example patient** (synthetic)")
ex_cols = st.columns(4)
for col, ex in zip(ex_cols, E.list_examples()):
    with col:
        st.button(ex["label"].replace(" example", ""), key=f"load_{ex['id']}", on_click=load_example_cb,
                  args=(ex["id"],), help=ex["description"], width="stretch")
with st.expander("Upload a patient file (CSV or JSON)", expanded=bool(st.session_state.get("upload_error"))):
    st.caption("The file fills the form; nothing is checked until you review it and press Check diagnosis. "
               "The file is read in this session's memory only and is not saved. Use the CSV template "
               "(one row per lab, vital, medication, ...) or a JSON entry saved from this app.")
    d1, d2, d3 = st.columns(3)
    _tmpl_entry, _tmpl_settings = E.load_example("clean")
    _messy_entry, _messy_settings = E.load_example("messy")
    with d1:
        st.download_button("CSV template", data=U.entry_to_csv(_tmpl_entry, _tmpl_settings),
                           file_name="patient_template.csv", mime="text/csv", width="stretch",
                           help="A tidy synthetic patient in the CSV format: edit it or use it as a pattern.")
    with d2:
        st.download_button("Messy CSV example", data=U.entry_to_csv(_messy_entry, _messy_settings),
                           file_name="patient_messy_example.csv", mime="text/csv", width="stretch",
                           help="Typos, abbreviations, mixed units and dates: shows the 'please confirm' notes.")
    with d3:
        st.download_button("JSON example", data=json.dumps({"entry": _tmpl_entry, **_tmpl_settings}, indent=2),
                           file_name="patient_example.json", mime="application/json", width="stretch")
    ok = st.checkbox("I confirm this file contains synthetic (invented) data only, with no real patient "
                     "information.", key="upload_ok")
    if ok:
        st.file_uploader("Patient file (.csv or .json, up to 1 MB)", type=["csv", "json"], key="upload_file",
                         on_change=upload_cb)
    else:
        st.caption("Tick the box to upload a file.")
    if st.session_state.get("upload_error"):
        st.error(f"⚠ The file was not loaded: {st.session_state['upload_error']}")
    for m in st.session_state.get("upload_msgs") or []:
        st.warning(f"⚠ {m}")

c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
with c1:
    st.radio("Ambiguous dates such as 03/04/2025 mean", ["MDY", "DMY"], key="date_hint", horizontal=True,
             format_func=lambda v: "Month/Day/Year (MDY)" if v == "MDY" else "Day/Month/Year (DMY)")
with c2:
    st.button("Clear form", key="clear_form", on_click=clear_cb, width="stretch")
if st.session_state.get("loaded_example"):
    _from_file = st.session_state["loaded_example"].startswith("file ")
    st.caption(f"Loaded: {st.session_state['loaded_example']}. " + (
        "Review every tab before you check the diagnosis." if _from_file else "All values are invented."))
hint = st.session_state.get("date_hint")

tabs = st.tabs(["Demographics", "Current visit + Proposed diagnosis", "Labs", "Vitals", "Medications",
                "Allergies & complications", "History & prior visits"])

# ---- 1. Demographics
with tabs[0]:
    c1, c2 = st.columns(2)
    with c1:
        pv_birth = ui.date_field("Birth date", "demo_birth_date", hint, placeholder="e.g. 1961-07-22 or 07/22/1961")
    with c2:
        number("Age (years)", "demo_age_years", "age", help="Used only if the birth date is missing.")
    c1, c2 = st.columns(2)
    with c1:
        choice("Sex", "demo_sex", SEX_OPTS)
    with c2:
        choice("Race", "demo_race", RACE_OPTS)
    c1, c2 = st.columns(2)
    with c1:
        choice("Ethnicity", "demo_ethnicity", ETHNICITY_OPTS)
    with c2:
        choice("Preferred language", "demo_language", LANGUAGE_OPTS)
    choice("Insurance", "demo_insurance", INSURANCE_OPTS)

# ---- 2. Current visit + proposed diagnosis
with tabs[1]:
    c1, c2 = st.columns(2)
    with c1:
        ui.date_field("Arrival time", "cv_arrival_time", hint)
    with c2:
        ui.date_field("Triage time", "cv_triage_time", hint)
    c1, c2 = st.columns(2)
    with c1:
        choice("Chief complaint", "cv_chief_complaint", COMPLAINT_OPTS,
               help="Pick or type, e.g. 'SOB', 'chest pain'.")
    with c2:
        choice("Acuity (ESI level 1-5, 1 = most urgent)", "cv_acuity", ACUITY_OPTS)

    st.subheader("Proposed diagnosis")
    st.text_input("Diagnosis given for this visit (name, abbreviation or ICD-10 code)", key="proposed_diagnosis",
                  live="500ms", placeholder="e.g. heart failure exacerbation, CHF, I50.9")
    proposed = E.clean(st.session_state.get("proposed_diagnosis"))
    if proposed:
        pv_dx = ui.preview("dx", proposed)
        if st.session_state.get("dx_confirmed") == proposed and pv_dx:
            ui.feedback("ok", f"Confirmed: {pv_dx.get('display') or proposed}")
        else:
            lvl, txt = ui.describe_term(pv_dx, proposed)
            if txt:
                ui.feedback(lvl, txt)
            if pv_dx and lvl == "confirm":
                cands = pv_dx.get("candidates") or []
                term = cands[0]["preferred_term"] if cands else (pv_dx.get("display") or proposed)
                st.button(f"Confirm: use '{term}'", key="confirm_dx", on_click=set_proposed_cb,
                          args=(term, True))
        results = ui.search("dx", proposed)
        others = [r for r in (results or []) if r.get("preferred_term") != proposed]
        if others:
            c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
            with c1:
                st.selectbox("Or choose a different match", list(range(len(others))), key="dx_pick",
                             format_func=lambda i: ui.vocab_label(others[i]))
            with c2:
                st.button("Use this", key="dx_use", width="stretch", on_click=lambda: set_proposed_cb(
                    others[st.session_state.get("dx_pick") or 0]["preferred_term"], True))
        elif results is None and ok and st.session_state.get("_search_unavailable"):
            ui.feedback("info", "Diagnosis suggestions are not available on this API version.")
    else:
        ui.feedback("info", "Required for the check: the diagnosis given for this visit.")

    pv_check = ui.date_field("Check time (default: now; you can change it)", "check_time", hint,
                             help="Rows recorded at or after this time are ignored by the model (leakage guard). "
                                  "Rows without a time are treated as current. Blank = now.")
check_dt = (E.parse_iso(pv_check.get("normalized")) if pv_check else None) \
    if E.clean(st.session_state.get("check_time")) else datetime.now()

# ---- 3. Labs
with tabs[2]:
    st.caption("One row per result. Values are kept as typed: '12.3', '<0.5', '12.3 H' and 'pending' are fine. "
               "Contract units: WBC/plt 10^3/uL, Hgb/albumin g/dL, Na/K/bicarbonate/lactate mmol/L, BUN/creatinine/"
               "glucose/bilirubin mg/dL, troponin ng/L, BNP pg/mL, D-dimer ng/mL FEU, lipase U/L, INR ratio. "
               "Other units are converted.")
    ui.vocab_picker("lab", "lab_pick", "Find a lab test (name, abbreviation or LOINC)",
                    lambda r: add_row_cb("labs", {"name": r["preferred_term"]}), placeholder="e.g. trop, BNP, 2160-0",
                    button_label="Add row")
    lab_rows = table_editor("labs", {
        "name": st.column_config.TextColumn("Lab", help="Name, abbreviation or LOINC", width="medium"),
        "value": st.column_config.TextColumn("Value", help="As typed: 12.3, <0.5, 12.3 H, pending"),
        "unit": st.column_config.TextColumn("Unit", help="e.g. mg/dL, mmol/L, K/uL"),
        "result_time": st.column_config.TextColumn("Result time", help="Blank = not yet resulted"),
        "order_time": st.column_config.TextColumn("Order time"),
    })
    checks: list = []
    for i, r in enumerate(lab_rows, 1):
        name, value, unit = E.clean(r.get("name")), E.clean(r.get("value")), E.clean(r.get("unit"))
        if not (name or value):
            continue
        term_check(i, "lab_name", name, checks, "Lab")
        if value:
            pv = ui.preview("lab_value", value, unit=unit, context=name, hint=hint)
            if pv:
                disp = pv.get("display")
                status = pv.get("status")
                typed = " ".join(x for x in (value, unit or "") if x)
                if disp and status not in ("unmapped", "rejected"):
                    lvl = "confirm" if status == "review" else "ok"
                    checks.append((i, lvl, f"{name} {typed} read as {disp}" + (": please confirm" if lvl ==
                                                                               "confirm" else "")))
                elif status in ("unmapped", "rejected"):
                    checks.append((i, "warn", f"{name} value '{typed}' could not be read; it will be sent as typed."))
                for w in pv.get("warnings") or []:
                    checks.append((i, "warn", f"{name}: {w}"))
        time_checks(i, "Result time", r.get("result_time"), hint, check_dt, checks,
                    after_msg="Resulted after the check time ({when}): the model will ignore it (leakage guard).",
                    missing_msg=NO_TIME)
        time_checks(i, "Order time", r.get("order_time"), hint, check_dt, checks)
    lab_rows_kept, lab_skipped = E.rows_from_table("labs", lab_rows)
    render_checks(checks, lab_skipped)

# ---- 4. Vitals
with tabs[3]:
    st.subheader("Triage vitals")
    ui.date_field("Vitals taken at", "vit_time", hint)
    c1, c2 = st.columns(2)
    with c1:
        number("Heart rate (beats/min)", "vit_hr", "hr", server_context="hr")
    with c2:
        st.text_input("Blood pressure (mmHg, systolic/diastolic)", key="vit_bp", placeholder="e.g. 120/80")
        bp = E.clean(st.session_state.get("vit_bp"))
        if bp:
            warns = E.check_vital("bp", bp)
            pv = ui.preview("vital", bp, unit="mmHg", context="bp")
            if pv and not warns:
                warns = list(pv.get("warnings") or [])
            for w in warns:
                ui.feedback("warn", w)
    c1, c2 = st.columns(2)
    with c1:
        number("Respiratory rate (breaths/min)", "vit_rr", "rr", server_context="rr")
    with c2:
        number("SpO2 (%)", "vit_spo2", "spo2", unit="%", server_context="spo2")
    c1, c2 = st.columns([2, 1], vertical_alignment="top")
    with c2:
        st.radio("Temp unit", E.TEMP_UNITS, key="vit_temp_unit", horizontal=True)
    with c1:
        number("Temperature (degC or degF: select)", "vit_temp", "temp",
               unit=st.session_state.get("vit_temp_unit"), fmt="%.1f", step=0.1, server_context="temp")
    c1, c2 = st.columns([2, 1], vertical_alignment="top")
    with c2:
        st.radio("Weight unit", E.WEIGHT_UNITS, key="vit_weight_unit", horizontal=True)
    with c1:
        number("Weight (kg or lb: select)", "vit_weight", "weight", unit=st.session_state.get("vit_weight_unit"),
               fmt="%.1f", step=0.1, server_context="weight")
    number("Pain score (0-10)", "vit_pain", "pain", server_context="pain")

    st.subheader("Repeat or additional vitals")
    st.caption("One row per measurement, with its time. Measure as typed (HR, BP, temp, SpO2, RR, weight, pain); "
               "BP as 120/80; temp with its unit (C or F).")
    vit_rows = table_editor("vitals_extra", {
        "measure": st.column_config.TextColumn("Measure", help="HR, BP, RR, SpO2, temp, weight, pain"),
        "value": st.column_config.TextColumn("Value", help="As typed: 104, 150/95, 100.9 F"),
        "unit": st.column_config.TextColumn("Unit", help="/min, mmHg, %, C or F, kg or lb"),
        "time": st.column_config.TextColumn("Time"),
    })
    checks = []
    for i, r in enumerate(vit_rows, 1):
        measure, value, unit = E.clean(r.get("measure")), E.clean(r.get("value")), E.clean(r.get("unit"))
        if not (measure or value):
            continue
        key = E.canonical_measure(measure)
        warns = E.check_vital(key, value, unit) if key else []
        pv = ui.preview("vital", value, unit=unit, context=measure)
        if pv:
            if not warns:
                warns = list(pv.get("warnings") or [])
            if pv.get("display") and pv.get("status") not in ("unmapped", "rejected"):
                checks.append((i, "confirm" if pv.get("status") == "review" else "ok",
                               f"{measure} {value}{' ' + unit if unit else ''} read as {pv['display']}"))
        for w in warns:
            checks.append((i, "warn", f"{measure}: {w}"))
        time_checks(i, "Time", r.get("time"), hint, check_dt, checks,
                    after_msg="Taken after the check time ({when}): the model will ignore it.",
                    missing_msg=NO_TIME)
    render_checks(checks, E.rows_from_table("vitals_extra", vit_rows)[1])

# ---- 5. Medications
with tabs[4]:
    ui.vocab_picker("med", "med_pick", "Find a medication (generic, brand, abbreviation or RxNorm)",
                    lambda r: add_row_cb("medications", {"name": r["preferred_term"], "source": "home"}),
                    placeholder="e.g. Lasix, metoprolol, ASA", button_label="Add row")
    med_rows = table_editor("medications", {
        "name": st.column_config.TextColumn("Medication", help="Name, brand or abbreviation", width="medium"),
        "source": st.column_config.SelectboxColumn("Source", options=MED_SOURCES, default="home"),
        "recorded_time": st.column_config.TextColumn("Recorded time"),
    })
    checks = []
    for i, r in enumerate(med_rows, 1):
        if not E.clean(r.get("name")):
            continue
        term_check(i, "med", r.get("name"), checks, "Medication")
        time_checks(i, "Recorded", r.get("recorded_time"), hint, check_dt, checks,
                    after_msg="Recorded after the check time ({when}): the model will ignore it.",
                    missing_msg=NO_TIME)
    render_checks(checks, E.rows_from_table("medications", med_rows)[1])

# ---- 6. Allergies & complications
with tabs[5]:
    st.subheader("Allergies")
    ui.vocab_picker("allergen", "allergen_pick", "Search allergens", lambda r: add_allergen_cb(r["preferred_term"]),
                    placeholder="e.g. PCN, sulfa, peanuts")
    selected = list(st.session_state.get("allergies_selected") or [])
    st.multiselect("Allergies (pick from the list or type your own)",
                   COMMON_ALLERGENS + [a for a in selected if a not in COMMON_ALLERGENS],
                   key="allergies_selected", accept_new_options=True, placeholder="Choose or type")
    checks = []
    for i, a in enumerate(st.session_state.get("allergies_selected") or [], 1):
        term_check(i, "allergen", a, checks, "Allergen")
    for _, lvl, txt in [c for c in checks if c[1] != "ok"]:
        ui.feedback(lvl, txt)
    for _, lvl, txt in [c for c in checks if c[1] == "ok"]:
        ui.feedback(lvl, txt)
    st.caption("Reaction details (optional). Allergens listed here are sent even if not selected above.")
    alg_rows = table_editor("allergy_details", {
        "allergen": st.column_config.TextColumn("Allergen"),
        "reaction": st.column_config.TextColumn("Reaction", help="e.g. hives, anaphylaxis"),
        "severity": st.column_config.TextColumn("Severity", help="mild, moderate, severe, unknown"),
        "recorded_time": st.column_config.TextColumn("Recorded time"),
    })
    checks = []
    for i, r in enumerate(alg_rows, 1):
        if E.clean(r.get("allergen")):
            time_checks(i, "Recorded", r.get("recorded_time"), hint, check_dt, checks, missing_msg=NO_TIME)
    render_checks(checks, E.rows_from_table("allergy_details", alg_rows)[1])

    st.subheader("Prior complications")
    comp_rows = table_editor("complications", {
        "description": st.column_config.TextColumn("Complication", help="e.g. AKI, sepsis, fall, VTE", width="large"),
        "current_visit": st.column_config.CheckboxColumn("During this visit", default=False,
                                                         help="Tick if it happened during the current visit."),
        "time": st.column_config.TextColumn("Time"),
    })
    checks = []
    for i, r in enumerate(comp_rows, 1):
        if not E.clean(r.get("description")):
            continue
        time_checks(i, "Time", r.get("time"), hint, check_dt, checks, missing_msg=NO_TIME,
                    after_msg="After the check time ({when}): the model will ignore it.")
    render_checks(checks, E.rows_from_table("complications", comp_rows)[1])

# ---- 7. History & prior visits
with tabs[6]:
    st.subheader("Diagnosis history (problem list)")
    ui.vocab_picker("dx", "hist_pick", "Find a diagnosis (name, synonym, abbreviation or ICD-10 code)",
                    lambda r: add_row_cb("history", {"diagnosis": r["preferred_term"]}),
                    placeholder="e.g. CHF, T2DM, K74.60", button_label="Add row")
    hist_rows = table_editor("history", {
        "diagnosis": st.column_config.TextColumn("Diagnosis", help="Free text or ICD-10 code", width="large"),
        "recorded_time": st.column_config.TextColumn("Recorded time"),
    })
    checks = []
    for i, r in enumerate(hist_rows, 1):
        if not E.clean(r.get("diagnosis")):
            continue
        term_check(i, "dx", r.get("diagnosis"), checks, "Diagnosis")
        time_checks(i, "Recorded", r.get("recorded_time"), hint, check_dt, checks, missing_msg=NO_TIME,
                    after_msg="Recorded after the check time ({when}): the model will ignore it.")
    render_checks(checks, E.rows_from_table("history", hist_rows)[1])

    st.subheader("Prior visits")
    pv_rows = table_editor("prior_visits", {
        "visit_type": st.column_config.TextColumn("Visit type", help="ED, inpatient or outpatient"),
        "start": st.column_config.TextColumn("Start"),
        "end": st.column_config.TextColumn("End"),
        "diagnosis": st.column_config.TextColumn("Final diagnosis", width="medium"),
    })
    checks = []
    for i, r in enumerate(pv_rows, 1):
        if E.clean(r.get("diagnosis")):
            term_check(i, "dx", r.get("diagnosis"), checks, "Diagnosis")
        time_checks(i, "Start", r.get("start"), hint, check_dt, checks)
        time_checks(i, "End", r.get("end"), hint, check_dt, checks,
                    after_msg="Ends after the check time ({when}): the model will ignore it.")
    render_checks(checks, E.rows_from_table("prior_visits", pv_rows)[1])

# ------------------------------------------------------------------ assemble, save, submit
form_values = {k: st.session_state.get(k) for k in FORM_DEFAULTS}
tables = {"labs": lab_rows, "vitals_extra": vit_rows, "medications": med_rows, "allergy_details": alg_rows,
          "complications": comp_rows, "history": hist_rows, "prior_visits": pv_rows}
entry, skipped_notes = E.build_entry(form_values, tables)

st.divider()
model_choice = st.session_state.get("model_choice")
with st.expander("Advanced"):
    st.selectbox("Model", MODELS, key="model_choice")
c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
with c1:
    submitted = st.button("Check diagnosis", key="submit", type="primary", width="stretch",
                          icon=":material/fact_check:")
with c2:
    st.download_button("Save entry (JSON)", data=json.dumps(entry, indent=2), file_name="rn_entry.json",
                       mime="application/json", key="save_entry", width="stretch",
                       help="Downloads what you entered to this device. Nothing is stored on the server.")

if submitted:
    st.session_state.pop("submit_msg", None)
    if not entry["proposed_diagnosis"]:
        st.session_state["submit_msg"] = ("Enter the diagnosis given for this visit (tab 'Current visit + "
                                          "Proposed diagnosis') to run the check.")
    else:
        req = E.build_request(entry, st.session_state.get("check_time"), hint,
                              None if model_choice == MODELS[0] else model_choice, f"fe-{uuid.uuid4().hex[:12]}")
        try:
            with st.spinner("Checking the chart..."):
                st.session_state["result"] = api_client.get_client().check_diagnosis(req)
            st.session_state["result_error"] = None
            st.session_state["result_at"] = datetime.now().strftime("%H:%M:%S")
        except ApiError as exc:
            st.session_state["result"], st.session_state["result_error"] = None, exc
        except Exception as exc:  # noqa: BLE001 - never crash the page
            st.session_state["result"] = None
            st.session_state["result_error"] = ApiError("server", f"{type(exc).__name__}: {exc}")

if st.session_state.get("submit_msg"):
    ui.feedback("warn", st.session_state["submit_msg"])

st.markdown('<div id="results"></div>', unsafe_allow_html=True)
if st.session_state.get("result_error") is not None:
    st.subheader("Result")
    ui.render_api_error(st.session_state["result_error"])
elif st.session_state.get("result"):
    st.subheader("Result")
    st.caption(f"For the entries as submitted at {st.session_state.get('result_at')}. "
               "If you change entries, run the check again.")
    try:
        ui.render_result(st.session_state["result"])
    except Exception as exc:  # noqa: BLE001 - a malformed response must not crash the page
        ui.render_api_error(ApiError("bad_response", f"Could not display the response: {type(exc).__name__}: {exc}"))
else:
    st.markdown(f'<div class="disclaimer" role="note">ℹ {ui.esc(ui.ALWAYS_DISCLAIMER)}</div>',
                unsafe_allow_html=True)
