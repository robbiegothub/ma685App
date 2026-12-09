"""MA685 Assessment 5: 30-day readmission risk at admission (Streamlit).

Run:  .venv\\Scripts\\python.exe -m streamlit run frontend/app.py
Upload HospitalAdmissions_2026.csv in the sidebar; everything else is built from that upload.
The previous RN diagnosis-check app is kept in frontend/rn_app_legacy.py.
Research prototype. Not for clinical use.
"""
from __future__ import annotations

import io
import json
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from frontend import readmit_core as R  # noqa: E402

st.set_page_config(page_title="MA685 Readmission Risk", layout="wide")


@st.cache_data(show_spinner=False)
def load_csv(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data))


@st.cache_data(show_spinner=False)
def summarize(data: bytes) -> dict:
    return R.data_summary(load_csv(data))


@st.cache_resource(show_spinner=False)
def train(data: bytes) -> R.TrainResult:
    return R.train_all(load_csv(data))


# ------------------------------------------------------------------ sidebar: upload
st.sidebar.title("Setup")
up = st.sidebar.file_uploader("Upload the admissions CSV (HospitalAdmissions_2026.csv)", type=["csv"])
if up is not None:
    st.session_state["data"] = up.getvalue()
    st.session_state["data_name"] = up.name
st.sidebar.caption("Research prototype for MA685. Not for clinical use. Data stays in this session.")

st.title("30-day readmission risk at admission")
if "data" not in st.session_state:
    st.info("Upload the admissions CSV in the sidebar to start.")
    st.stop()

data: bytes = st.session_state["data"]
raw = load_csv(data)
missing_required = [c for c in [R.TARGET, "patient_id"] if c not in raw.columns]
if missing_required:
    st.error(f"The file is missing required column(s): {', '.join(missing_required)}.")
    st.stop()
summary = summarize(data)
with st.spinner("Training four models on patients in the training set (about a minute the first time)..."):
    res = train(data)

tabs = st.tabs(["1. Data summary", "2. Dropped columns", "3. Models", "4. New patient", "5. Batch of patients",
                "6. AI summary"])

# ------------------------------------------------------------------ 1. data summary
with tabs[0]:
    st.subheader(f"Data summary: {st.session_state.get('data_name', 'uploaded file')}")
    c = st.columns(6)
    c[0].metric("Rows (stays)", f"{summary['rows']:,}")
    c[1].metric("Columns", summary["columns"])
    c[2].metric("Patients", f"{summary['patients']:,}")
    c[3].metric("Missing cells", f"{summary['missing_cells']:,}")
    c[4].metric("Impossible values", f"{summary['impossible_cells']:,}")
    c[5].metric("Stays → readmission", f"{summary['readmissions']:,} ({100*summary['readmit_rate']:.1f}%)")
    rep: R.CleanReport = summary["report"]
    st.markdown(f"**Duplicate rows removed:** {rep.duplicates_removed}  \n"
                f"**Unit fixes:** " + ", ".join(f"{k}: {v}" for k, v in rep.unit_fixes.items()) + "  \n"
                f"**Label fixes** (e.g. 'M', 'male' → 'Male'): "
                + ", ".join(f"{k}: {v}" for k, v in rep.label_fixes.items() if v))
    st.caption("Impossible = outside physical limits (e.g. age 999, SpO2 110%, sodium −999). These are set to "
               "missing before modeling, never guessed. Temperatures in °F and glucose in mmol/L are converted.")
    pc = summary["per_column"].copy()
    pc["plausible range"] = [f"{R.PLAUSIBLE[c][0]}–{R.PLAUSIBLE[c][1]}" if c in R.PLAUSIBLE else ""
                             for c in pc.index]
    st.dataframe(pc, width="stretch", height=420)

# ------------------------------------------------------------------ 2. dropped columns
with tabs[1]:
    st.subheader("Columns not known at admission (dropped)")
    st.write("Only columns on the admission-time allow-list are used. Everything else is dropped:")
    st.dataframe(R.dropped_columns(list(raw.columns)), width="stretch", hide_index=True)
    st.markdown("**Kept (known at admission):** " + ", ".join(R.FEATURES))
    st.caption("Admission vitals and labs (heart_rate … lactate) are the values at admission; the discharge "
               "versions (creatinine_discharge, hemoglobin_discharge) are dropped.")

# ------------------------------------------------------------------ 3. models
with tabs[2]:
    st.subheader("Model comparison on patients the models never saw")
    st.write(f"Split by patient: {res.n_train:,} training stays ({res.train_patients:,} patients) and "
             f"{res.n_test:,} test stays ({res.test_patients:,} patients). No patient is in both sets. "
             f"Readmission rate: train {100*res.train_rate:.1f}%, test {100*res.test_rate:.1f}%.")
    show = res.table.copy()
    for col in ["Sensitivity", "Specificity", "PPV", "Accuracy", "Threshold"]:
        show[col] = (100 * show[col]).round(1).astype(str) + "%"
    for col in ["AUROC", "AUPRC", "Brier"]:
        show[col] = show[col].round(3)
    st.dataframe(show, width="stretch", hide_index=True)
    st.success(f"Best model: **{res.best}** (highest test AUROC; ties broken by lower Brier score).")
    st.caption("All four share one interface: RiskModel.fit(X, y) / predict(X) / predict_proba(X). Threshold = "
               "training readmission rate (a patient above average risk is flagged).")
    st.markdown("**Variable importance (best model):** drop in test AUROC when the variable is shuffled.")
    imp = res.importance.head(15)
    st.bar_chart(imp.set_index("label")["importance"], horizontal=True)
    st.dataframe(imp[["label", "importance", "sd"]].round(4), width="stretch", hide_index=True)


# ------------------------------------------------------------------ patient helpers
def show_analysis(a: dict, title: str) -> None:
    st.markdown(f"### {title}")
    c = st.columns(3)
    c[0].metric("30-day readmission risk", f"{100*a['risk']:.1f}%")
    c[1].metric("Risk level", a["band"])
    c[2].metric("Average patient", f"{100*a['base_rate']:.1f}%")
    st.caption(f"Model: {a['model']}. Flagged high risk: {'YES' if a['flag'] else 'no'} "
               f"(threshold {100*a['threshold']:.1f}%).")
    for w in a["warnings"]:
        st.warning(w)
    st.markdown("**Top reasons for this risk** (how many percentage points the risk drops if this value were "
                "typical)")
    if a["top_reasons"].empty:
        st.write("No entered value raises the risk above a typical patient.")
    else:
        st.dataframe(a["top_reasons"].drop(columns=["feature"]), width="stretch", hide_index=True)
    st.markdown("**Values against normal ranges**")
    rg = a["ranges"]
    st.dataframe(rg[rg["status"] != "not entered"] if (rg["status"] != "not entered").any() else rg,
                 width="stretch", hide_index=True)
    st.markdown("**What changed since the previous stay**")
    if a["previous"]:
        st.write(" · ".join(f"**{k}**: {v}" for k, v in a["previous"].items()))
        if not a["changes"].empty:
            st.dataframe(a["changes"], width="stretch", hide_index=True)
    else:
        st.write("No previous stay found (enter a known patient ID to compare).")
    st.markdown("**Recommendations**")
    st.dataframe(a["recommendations"], width="stretch", hide_index=True)
    if a["comments"]:
        st.markdown(f"**Comments:** {a['comments']}")
    if a["blanks"]:
        st.caption("Left blank (filled with typical values by the model): " + ", ".join(a["blanks"]))
    html = R.report_html(a, title)
    st.download_button("Download printable report (HTML)", html, file_name=f"{title.replace(' ', '_')}.html",
                       mime="text/html", key=f"dl_{title}_{a['risk']}")


BLANK = "(blank)"

# ------------------------------------------------------------------ 4. new patient form
with tabs[3]:
    st.subheader("New patient: enter what is known at admission (any field may be left blank)")
    model_choice = st.selectbox("Model", list(res.table["Model"]), index=0, key="model_one",
                                help="Defaults to the best model.")
    with st.form("patient"):
        st.markdown("**Identification** (optional; used only to find previous stays)")
        i1, i2, i3 = st.columns(3)
        pid = i1.text_input("Patient ID", placeholder="e.g. P102607")
        adate = i2.date_input("Admission date", value=None)
        name = i3.text_input("Label for printout", placeholder="e.g. New patient 1")

        st.markdown("**Demographics**")
        d = st.columns(4)
        vals: dict = {}
        vals["age"] = d[0].number_input("Age", value=None, step=1.0)
        for j, cname in enumerate(["sex", "insurance", "language", "marital_status"]):
            vals[cname] = (d[(j + 1) % 4] if j < 3 else d[0]).selectbox(
                R.LABELS[cname], [BLANK] + res.categories.get(cname, []), key=f"f_{cname}")
        vals["lives_alone"] = d[1].selectbox("Lives alone", [BLANK, "No", "Yes"], key="f_lives_alone")

        st.markdown("**Admission type, source and chief complaint**")
        a1, a2, a3 = st.columns(3)
        for col, cname in zip([a1, a2, a3], ["admission_type", "admission_source", "chief_complaint"]):
            vals[cname] = col.selectbox(R.LABELS[cname], [BLANK] + res.categories.get(cname, []), key=f"f_{cname}")

        st.markdown("**Medical history**")
        h = st.columns(4)
        for j, cname in enumerate(["hx_diabetes", "hx_hypertension", "hx_heart_failure", "hx_copd", "hx_ckd",
                                   "hx_cancer", "hx_dementia"]):
            vals[cname] = h[j % 4].selectbox(R.LABELS[cname].replace("History: ", ""), [BLANK, "No", "Yes"],
                                             key=f"f_{cname}")
        vals["smoking_status"] = h[3].selectbox("Smoking status", [BLANK] + res.categories.get("smoking_status", []),
                                                key="f_smoking_status")
        vals["bmi"] = h[0].number_input("BMI", value=None)

        st.markdown("**Prior visits**")
        p = st.columns(3)
        vals["prior_admissions_12m"] = p[0].number_input("Admissions in past 12 months", value=None, step=1.0)
        vals["prior_ed_visits_6m"] = p[1].number_input("ED visits in past 6 months", value=None, step=1.0)
        vals["days_since_last_discharge"] = p[2].number_input("Days since last discharge", value=None, step=1.0)

        st.markdown("**Medications**")
        m = st.columns(4)
        vals["home_med_count"] = m[0].number_input("Number of home medications", value=None, step=1.0)
        for col, cname in zip(m[1:], ["on_anticoagulant", "on_insulin", "on_opioid"]):
            vals[cname] = col.selectbox(R.LABELS[cname], [BLANK, "No", "Yes"], key=f"f_{cname}")

        st.markdown("**Vital signs**")
        v = st.columns(4)
        vals["heart_rate"] = v[0].number_input("Heart rate (bpm)", value=None)
        vals["systolic_bp"] = v[1].number_input("Systolic BP (mmHg)", value=None)
        vals["diastolic_bp"] = v[2].number_input("Diastolic BP (mmHg)", value=None)
        vals["resp_rate"] = v[3].number_input("Respiratory rate (/min)", value=None)
        vals["temperature"] = v[0].number_input("Temperature (°C or °F, auto-detected)", value=None)
        vals["spo2"] = v[1].number_input("SpO2 (%)", value=None)

        st.markdown("**Lab results (admission)**")
        lab = st.columns(4)
        for j, (cname, lbl) in enumerate([("sodium", "Sodium (mmol/L)"), ("potassium", "Potassium (mmol/L)"),
                                          ("creatinine", "Creatinine (mg/dL)"), ("bun", "BUN (mg/dL)"),
                                          ("glucose", "Glucose (mg/dL; mmol/L auto-detected)"),
                                          ("hemoglobin", "Hemoglobin (g/dL)"), ("wbc", "WBC (10^9/L)"),
                                          ("albumin", "Albumin (g/dL)"), ("bnp", "BNP (pg/mL)"),
                                          ("lactate", "Lactate (mmol/L)")]):
            vals[cname] = lab[j % 4].number_input(lbl, value=None)

        comments = st.text_area("Comments (optional)")
        submitted = st.form_submit_button("Get readmission risk", type="primary")

    if submitted:
        patient = {}
        for k, val in vals.items():
            if val is None or val == BLANK:
                patient[k] = np.nan
            elif val in ("Yes", "No") and k in R.BINARY:
                patient[k] = 1 if val == "Yes" else 0
            else:
                patient[k] = val
        a = R.analyze_patient(res, patient, model_choice, patient_id=pid or None,
                              admit_date=str(adate) if adate else None, comments=comments)
        st.session_state["last_one"] = (a, name or (f"Patient {pid}" if pid else "New patient"))
    if "last_one" in st.session_state:
        show_analysis(*st.session_state["last_one"])

# ------------------------------------------------------------------ 5. batch
with tabs[4]:
    st.subheader("Batch: upload a CSV of new patients (same column names as the training file)")
    st.caption("Only admission-time columns are read; any outcome or discharge columns in the file are ignored. "
               "Optional columns: patient_id, admit_date, comments.")
    tmpl = pd.DataFrame(columns=["patient_id", "admit_date"] + R.FEATURES + ["comments"])
    st.download_button("Download blank template", tmpl.to_csv(index=False), "new_patients_template.csv")
    bfile = st.file_uploader("New patients CSV", type=["csv"], key="batch")
    bmodel = st.selectbox("Model", list(res.table["Model"]), index=0, key="model_batch")
    if bfile is not None:
        bdf = pd.read_csv(bfile)
        reports, rows = [], []
        for i, r in bdf.iterrows():
            rec = r.to_dict()
            pid = str(rec.get("patient_id")) if pd.notna(rec.get("patient_id")) else None
            ad = str(rec.get("admit_date")) if pd.notna(rec.get("admit_date")) else None
            com = str(rec.get("comments")) if pd.notna(rec.get("comments")) else ""
            a = R.analyze_patient(res, rec, bmodel, patient_id=pid, admit_date=ad, comments=com)
            title = f"Patient {i+1}" + (f" ({pid})" if pid else "")
            rows.append({"#": i + 1, "patient_id": pid, "risk %": round(100 * a["risk"], 1), "level": a["band"],
                         "top reason": a["top_reasons"]["factor"].iloc[0] if len(a["top_reasons"]) else "—"})
            reports.append((a, title))
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        allhtml = "<div style='page-break-after:always'></div>".join(R.report_html(a, t) for a, t in reports)
        st.download_button("Download all printable reports (HTML)", allhtml, "all_patient_reports.html",
                           "text/html")
        for a, t in reports:
            with st.expander(f"{t}: {100*a['risk']:.1f}% ({a['band']})"):
                show_analysis(a, t)

# ------------------------------------------------------------------ 6. AI summary
with tabs[5]:
    st.subheader("AI summary (aggregate results only)")
    payload = R.ai_payload(summary, res)
    st.write("This exact JSON is all that is sent: model metrics, variable importance and summary statistics. "
             "No patient row or identifier is ever sent.")
    st.json(payload, expanded=False)

    def _api_key() -> str | None:
        try:
            if "ANTHROPIC_API_KEY" in st.secrets:
                return st.secrets["ANTHROPIC_API_KEY"]
        except Exception:
            pass
        return os.environ.get("ANTHROPIC_API_KEY")

    if st.button("Write AI summary", type="primary"):
        key = _api_key()
        try:
            import anthropic
        except ImportError:
            anthropic = None
        if anthropic is None or not key:
            st.error("AI summary needs the `anthropic` package and an ANTHROPIC_API_KEY (Streamlit secret or "
                     "environment variable).")
        else:
            client = anthropic.Anthropic(api_key=key)
            prompt = ("Write a short plain-language summary (about 150-200 words, for hospital managers with no "
                      "statistics background) of these results from a model that predicts 30-day hospital "
                      "readmission using only information known at admission. Say which model did best and how "
                      "well (explain AUROC simply), what the main risk drivers are, what was done about data "
                      "quality and leakage, and one honest limitation. Do not invent numbers.\n\n"
                      + json.dumps(payload, indent=1, default=str))
            try:
                with st.spinner("Asking Claude..."):
                    resp = client.beta.messages.create(
                        model="claude-opus-5-5", max_tokens=4000, output_config={"effort": "low"},
                        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                        messages=[{"role": "user", "content": prompt}])
                if resp.stop_reason == "refusal":
                    st.error("The model declined to write a summary.")
                else:
                    st.session_state["ai_text"] = "".join(b.text for b in resp.content if b.type == "text")
            except anthropic.AuthenticationError:
                st.error("Invalid ANTHROPIC_API_KEY.")
            except anthropic.RateLimitError:
                st.error("Rate limited; try again in a minute.")
            except anthropic.APIStatusError as e:
                st.error(f"API error {e.status_code}: {e.message}")
            except anthropic.APIConnectionError:
                st.error("Could not reach the API (network).")
    if "ai_text" in st.session_state:
        st.markdown(st.session_state["ai_text"])
        st.caption("Written by Claude (claude-opus-5-5) from the aggregate JSON above.")
