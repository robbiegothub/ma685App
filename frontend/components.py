"""Streamlit building blocks: API status, cached previews, field feedback, results panel.

All caches live in st.session_state (session only; nothing is written to disk or shared across sessions).
"""
from __future__ import annotations

import html
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

import altair as alt
import pandas as pd
import streamlit as st

from frontend import api_client
from frontend import entry as E
from frontend.api_client import ApiError

ALWAYS_DISCLAIMER = "Decision support only; clinical judgment decides."
_HEALTH_TTL_S = 15.0

AGREEMENT = {
    "well_supported": ("✓", "Well supported by the chart"),
    "uncertain": ("?", "Uncertain: the chart partly supports it"),
    "not_well_supported": ("!", "Not well supported by the chart"),
    "out_of_scope": ("i", "Out of scope: no agreement score"),
}
EVIDENCE_COLORS = {"supports": "#1d4ed8", "contradicts": "#c2410c"}  # blue / orange (colour-blind safe pair)


def esc(s: Any) -> str:
    """Escape for element text (quotes kept readable; never used inside attribute values with user text)."""
    return html.escape("" if s is None else str(s), quote=False)


def inject_css() -> None:
    css = (Path(__file__).parent / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def feedback(level: str, text: str) -> None:
    """Inline field feedback. level: ok | info | warn | confirm. Text is escaped; icons carry meaning too."""
    icon = {"ok": "✓", "info": "ℹ", "warn": "⚠", "confirm": "⚠"}.get(level, "")
    st.markdown(f'<div class="fb fb-{level}">{icon} {esc(text)}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ API status
def api_status(force: bool = False) -> tuple[bool, Optional[dict], Optional[ApiError]]:
    cached = st.session_state.get("_health")
    now = time.monotonic()
    if cached and not force and now - cached[0] < _HEALTH_TTL_S:
        return cached[1], cached[2], cached[3]
    try:
        info = api_client.get_client().health()
        res = (True, info, None)
    except ApiError as exc:
        res = (False, None, exc)
    except Exception as exc:  # noqa: BLE001 - any client failure means "unavailable"
        res = (False, None, ApiError("unavailable", f"{type(exc).__name__}: {exc}"))
    st.session_state["_health"] = (now, *res)
    return res


def api_ok() -> bool:
    return bool(st.session_state.get("_health") and st.session_state["_health"][1])


def api_where() -> str:
    """'at http://127.0.0.1:8000' or 'in-process, embedded in this app'."""
    try:
        return api_client.describe_client(api_client.get_client())
    except Exception:  # noqa: BLE001 - the embedded service failed to build; api_status reports the error
        return "in-process, embedded in this app"


def is_demo_mode(info: Optional[dict]) -> bool:
    """True when /check-diagnosis is served by the mock engine (no trained model loaded)."""
    info = info or {}
    return (info.get("dx_mode") or info.get("mode")) == "mock"


def mode_suffix(info: Optional[dict]) -> str:
    info = info or {}
    if info.get("dx_mode") == "model":
        return f" (trained model, run {info.get('dx_run_id')})" if info.get("dx_run_id") else " (trained model)"
    mode = info.get("dx_mode") or info.get("mode")
    return f" (mode: {mode})" if mode else ""


_STICKY_CSS = """<style>
.demo-mode { background:#fef3c7; border:1px solid #b45309; color:#451a03; padding:0.5rem 0.9rem;
  border-radius:8px; margin-bottom:0.6rem; }
.sticky-disclaimer { position:fixed; left:0; right:0; bottom:0; z-index:999; background:#1e3a5f; color:#ffffff;
  text-align:center; font-size:0.9rem; font-weight:600; padding:0.35rem 0.8rem; }
[data-testid="stMainBlockContainer"], .block-container { padding-bottom:4rem; }
</style>"""


def sticky_disclaimer() -> None:
    """Disclaimer pinned to the bottom of the window, so it stays visible while scrolling."""
    st.markdown(_STICKY_CSS + '<div class="sticky-disclaimer" role="note">' + esc(ALWAYS_DISCLAIMER) +
                " Synthetic data only: do not enter real patient information.</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ cached helper calls
NOT_AVAILABLE = {"__not_available__": True}


def _cache() -> dict:
    return st.session_state.setdefault("_pv_cache", {})


def preview(kind: str, value: Optional[str], unit: Optional[str] = None, context: Optional[str] = None,
            hint: Optional[str] = None) -> Optional[dict]:
    """POST /normalize/preview, cached per session. None = could not check (API down / no value)."""
    value = E.clean(value)
    if not value or not api_ok():
        return None
    key = ("pv", kind, value, E.clean(unit), E.clean(context), hint if kind in ("date", "lab_value") else None)
    cache = _cache()
    if key in cache:
        return None if cache[key] is NOT_AVAILABLE else cache[key]
    try:
        res = api_client.get_client().normalize_preview(kind, value, unit=E.clean(unit),
                                                        context=E.clean(context), date_format_hint=hint)
    except ApiError as exc:
        if exc.kind in ("not_implemented", "validation"):
            cache[key] = NOT_AVAILABLE
            st.session_state["_preview_unavailable"] = exc.kind
        else:  # transient: do not cache; mark the API down for the rest of this run
            st.session_state["_health"] = (time.monotonic(), False, None, exc)
        return None
    cache[key] = res
    return res


def search(domain: str, q: Optional[str], limit: int = 8) -> Optional[list[dict]]:
    """GET /vocab/search, cached per session. None = unavailable."""
    q = E.clean(q)
    if not q or not api_ok():
        return None
    key = ("vs", domain, q.lower(), limit)
    cache = _cache()
    if key in cache:
        return None if cache[key] is NOT_AVAILABLE else cache[key]
    try:
        res = api_client.get_client().vocab_search(domain, q, limit=limit)
    except ApiError as exc:
        if exc.kind in ("not_implemented", "validation"):
            cache[key] = NOT_AVAILABLE
            st.session_state["_search_unavailable"] = exc.kind
        else:
            st.session_state["_health"] = (time.monotonic(), False, None, exc)
        return None
    cache[key] = res
    return res


def vocab_label(r: dict) -> str:
    code = f" · {r['code']}" if r.get("code") else ""
    how = r.get("matched_on")
    return f"{r.get('preferred_term')}{code}" + (f"  (matched on {how})" if how else "")


# ------------------------------------------------------------------ describing previews
def describe_term(pv: Optional[dict], raw: str, what: str = "") -> tuple[str, str]:
    """(level, text) for a dx / med / lab name / allergen preview."""
    if pv is None:
        return "info", ""
    disp = pv.get("display") or pv.get("normalized")
    conf = pv.get("confidence")
    conf_txt = f", confidence {conf:.2f}" if isinstance(conf, (int, float)) else ""
    status = pv.get("status")
    if status in ("unmapped", "rejected") or not disp:
        return "warn", (f"{what}'{raw}' was not recognised. It will be sent as typed; "
                        f"pick a suggestion if one fits.")
    if status == "review":
        return "confirm", f"Read as: {disp}{conf_txt}: please confirm"
    if status == "confirmed":
        return "ok", f"Confirmed: {disp}"
    return "ok", f"Read as: {disp}{conf_txt}"


def pretty_date_from_preview(pv: Optional[dict]) -> Optional[str]:
    if not pv:
        return None
    dt = E.parse_iso(pv.get("normalized"))
    return E.pretty_dt(dt) if dt else (pv.get("display") or None)


def date_feedback(pv: Optional[dict], raw: Optional[str]) -> list[tuple[str, str]]:
    """Feedback lines for a date value."""
    if not E.clean(raw):
        return []
    if pv is None:
        return [("info", "Parsed: not checked (API unavailable)")] if not api_ok() else []
    out = []
    shown = pretty_date_from_preview(pv)
    if shown and pv.get("status") not in ("unmapped", "rejected"):
        lvl = "confirm" if pv.get("status") == "review" else "ok"
        out.append((lvl, f"Parsed: {shown}" + (": please confirm" if lvl == "confirm" else "")))
    else:
        out.append(("warn", f"Could not read '{raw}' as a date. Try e.g. 2025-03-04 14:05 or 4 Mar 2025."))
    for w in pv.get("warnings") or []:
        extra = " Use the MDY/DMY switch at the top if needed." if "ambig" in w.lower() else ""
        out.append(("warn", w + extra))
    return out


def date_field(label: str, key: str, hint: Optional[str], help: Optional[str] = None,
               placeholder: str = "e.g. 2025-03-04 14:05, 03/04/2025, 4 Mar 2025") -> Optional[dict]:
    raw = st.text_input(label, key=key, help=help, placeholder=placeholder)
    pv = preview("date", raw, hint=hint)
    for lvl, txt in date_feedback(pv, raw):
        feedback(lvl, txt)
    return pv


def vocab_picker(domain: str, key: str, label: str, on_pick: Callable[[dict], None], placeholder: str,
                 button_label: str = "Add") -> None:
    """Search box (live) -> matches -> button. `on_pick(result)` runs as a widget callback."""
    q = st.text_input(label, key=f"{key}_q", placeholder=placeholder, live="400ms")
    if not E.clean(q):
        return
    results = search(domain, q)
    if results is None:
        why = ("search is not available on this API version" if st.session_state.get("_search_unavailable")
               else "API unavailable")
        feedback("info", f"Suggestions unavailable ({why}). Free text is still accepted.")
        return
    if not results:
        feedback("info", "No matches. Free text is still accepted.")
        return

    def _cb():
        idx = st.session_state.get(f"{key}_pick") or 0
        on_pick(results[idx])
        st.session_state[f"{key}_q"] = ""

    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    with c1:
        st.selectbox("Matches", list(range(len(results))), format_func=lambda i: vocab_label(results[i]),
                     key=f"{key}_pick")
    with c2:
        st.button(button_label, key=f"{key}_btn", on_click=_cb, width="stretch")


# ------------------------------------------------------------------ results panel
def render_api_error(err: ApiError) -> None:
    st.error(f"⚠ {err.friendly()}")
    if err.kind == "validation" and isinstance(err.detail, list):
        for d in err.detail:
            loc = " · ".join(f"row {x + 1}" if isinstance(x, int) else str(x)
                             for x in d.get("loc", []) if x not in ("body", "entry"))
            st.markdown(f"- **{esc(loc)}**: {esc(d.get('msg'))}")
    with st.expander("Technical details"):
        st.code(f"{err.message}\nstatus: {err.status}\ndetail: {err.detail}", language=None)


def badge_html(level: str, label: Optional[str] = None) -> str:
    icon, default = AGREEMENT.get(level, ("i", level))
    return (f'<div class="badge badge-{esc(level)}" role="status">'
            f'<span class="icon" aria-hidden="true"><span>{icon}</span></span>{esc(label or default)}</div>')


def evidence_frame(resp: dict) -> pd.DataFrame:
    rows = [{"text": e["text"], "contribution": float(e["contribution"]), "direction": e["direction"],
             "value": e.get("value_text") or "", "feature": e["feature"]} for e in resp.get("evidence") or []]
    df = pd.DataFrame(rows, columns=["text", "contribution", "direction", "value", "feature"])
    # chart label: the plain-language text without the trailing ": supports <group>" (the colour + side and
    # the legend already say that); the full text stays in the tooltip and the table
    df["label"] = [re.split(r":\s*(supports|contradicts)\b", t, maxsplit=1)[0].strip() or t for t in df["text"]]
    if df["label"].duplicated().any():  # never merge two evidence rows into one bar
        df["label"] = df["text"]
    if not df.empty:
        df = df.reindex(df["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return df


def evidence_chart(df: pd.DataFrame, scale: str) -> alt.Chart:
    axis_title = ("Contribution toward the proposed diagnosis (log-odds)" if scale == "logodds"
                  else "Contribution toward the proposed diagnosis (probability scale)")
    base = alt.Chart(df).encode(
        y=alt.Y("label:N", sort=list(df["label"]), title=None,
                axis=alt.Axis(labelLimit=340, labelFontSize=14, labelOverlap=False, labelColor="#111827")),
    )
    bars = base.mark_bar().encode(
        x=alt.X("contribution:Q", title=axis_title),
        color=alt.Color("direction:N", title="Effect",
                        scale=alt.Scale(domain=list(EVIDENCE_COLORS), range=list(EVIDENCE_COLORS.values())),
                        legend=alt.Legend(orient="bottom")),
        tooltip=[alt.Tooltip("text:N", title="Evidence"), alt.Tooltip("value:N", title="Value"),
                 alt.Tooltip("direction:N", title="Effect"), alt.Tooltip("contribution:Q", format=".2f")],
    )
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#374151").encode(x="x:Q")
    return (bars + rule).properties(height=max(160, 46 * len(df)))


def render_result(resp: dict) -> None:
    server_text = (resp.get("disclaimer") or "").strip()
    text = server_text if "clinical judgment decides" in server_text.lower() else \
        f"{ALWAYS_DISCLAIMER} {server_text}".strip()
    st.markdown(f'<div class="disclaimer" role="note">ℹ {esc(text)}</div>', unsafe_allow_html=True)
    proposed = resp.get("proposed") or {}
    shown_dx = proposed.get("preferred_term") or proposed.get("raw")
    code = f" ({proposed['icd10']})" if proposed.get("icd10") else ""
    group = f" · group: {proposed['group_display']}" if proposed.get("group_display") else ""
    st.markdown(f"**Proposed diagnosis:** {esc(shown_dx)}{esc(code)}{esc(group)}")

    if not resp.get("in_scope"):
        st.markdown(badge_html("out_of_scope"), unsafe_allow_html=True)
        st.info("This diagnosis is outside the conditions the tool was built to assess. No agreement score "
                "is given. This says nothing about whether the diagnosis fits the patient.")
    elif resp.get("level_withheld_reason") or not resp.get("agreement_level"):
        st.markdown(badge_html("out_of_scope", "No level yet: please confirm the diagnosis"),
                    unsafe_allow_html=True)
        st.info(resp.get("level_withheld_reason") or "No agreement level was given for this entry.")
    else:
        level = resp["agreement_level"]
        st.markdown(badge_html(level, resp.get("agreement_label")), unsafe_allow_html=True)
        rate = resp.get("level_confirmation_rate")
        if rate is not None:
            # what the level means: how often past proposals at this level were confirmed (OOF training cases)
            st.markdown(f'<div style="margin-top:0.7rem">In past cases rated this way, the final diagnosis matched '
                        f'the proposal <b>{round(100 * float(rate))}%</b> of the time.</div>', unsafe_allow_html=True)
        p, rank, n = resp.get("support_probability"), resp.get("proposed_rank"), resp.get("n_classes")
        if p is not None:
            where = f", ranked {rank} of {n} diagnosis groups" if rank and n else ""
            st.caption(f"Model probability for this diagnosis group: {round(100 * float(p))}%{where}. The "
                       "probability is spread over all groups, so a proposal can be well supported even when "
                       "another group scores higher.")
    comp = resp.get("completeness") or {}
    if comp.get("warning") or comp.get("confidence_reduced"):
        missing = ", ".join(comp.get("missing_key_fields") or [])
        msg = comp.get("warning") or "Some key chart data are missing."
        st.warning(f"⚠ Data completeness {round(100 * comp.get('score', 0))}%. {msg}"
                   + (f" Missing: {missing}." if missing and "missing" not in msg.lower() else "")
                   + (" Confidence was reduced for this reason." if comp.get("confidence_reduced") else ""))
    elif comp:
        st.caption(f"Data completeness: {round(100 * comp.get('score', 0))}% of key fields present.")

    alts = resp.get("alternatives") or []
    if alts:
        st.markdown("#### Other diagnoses the chart resembles" if resp.get("in_scope")
                    else "#### For reference: diagnosis groups the chart resembles")
        lines = [f"{i}. **{esc(a['display'])}**: {round(100 * float(a['probability']))}%"
                 for i, a in enumerate(alts[:3], 1)]
        st.markdown('<div class="alt-list">\n\n' + "\n".join(lines) + "\n\n</div>", unsafe_allow_html=True)

    ev = evidence_frame(resp)
    st.session_state["evidence_df"] = ev
    if not ev.empty:
        st.markdown("#### What in the chart supports or contradicts it")
        st.caption("Bars to the right support the proposed diagnosis; bars to the left contradict it. "
                   "Sizes show relative influence in the model, not percentage points.")
        st.altair_chart(evidence_chart(ev, resp.get("evidence_scale", "logodds")), width="stretch",
                        height=max(160, 46 * len(ev)) + 70,
                        alt="Evidence bar chart: " + "; ".join(f"{t} ({d})" for t, d in
                                                                zip(ev["text"], ev["direction"])))
        with st.expander("Evidence as a table"):
            st.dataframe(ev[["text", "value", "direction", "contribution"]].rename(columns={
                "text": "Evidence", "value": "Value", "direction": "Effect", "contribution": "Contribution"}),
                hide_index=True, width="stretch")

    notes = resp.get("normalization_notes") or []
    confirm = [n for n in notes if n.get("status") in ("review", "unmapped")]
    other = [n for n in notes if n not in confirm]
    if confirm or resp.get("needs_confirmation"):
        st.markdown("#### ⚠ Please confirm how we read these entries")
        for n in confirm:
            st.markdown(f'<div class="note note-confirm"><b>⚠ Please confirm</b> · <code>{esc(n["field"])}</code>: '
                        f'{esc(n["message"])}</div>', unsafe_allow_html=True)
        st.caption("To correct an entry, edit it above and run the check again.")
    if resp.get("heavy_normalization"):
        st.warning("⚠ Many entered values needed interpretation (typos, abbreviations or unit conversions). "
                   "Please review the notes.")
    if other:
        with st.expander(f"Other values we interpreted ({len(other)})"):
            for n in other:
                st.markdown(f'<div class="note note-auto">✓ <code>{esc(n["field"])}</code>: '
                            f'{esc(n["message"])}</div>', unsafe_allow_html=True)

    ignored = {k: v for k, v in (resp.get("rows_ignored_after_cutoff") or {}).items() if v}
    cutoff = E.parse_iso(resp.get("cutoff_time"))
    cut_txt = E.pretty_dt(cutoff) if cutoff else resp.get("cutoff_time")
    if ignored:
        st.info("ℹ Not used because recorded at or after the check time "
                f"({cut_txt}) or without a time: " + ", ".join(f"{k} {v}" for k, v in ignored.items()))
    st.caption(f"Check time used: {cut_txt} · model {resp.get('model')} ({resp.get('model_version')}) · "
               f"request {resp.get('request_id')}")
