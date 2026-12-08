"""Date/time parsing with explicit format decisions.

* Per COLUMN, MDY vs DMY is decided from unambiguous values (day > 12) and needs at least
  ``dates.min_unambiguous_evidence`` of them. Ambiguous values are never guessed row by row: an undecided or
  conflicting column is flagged, and its ambiguous values are read with the column fallback order and status
  ``review`` (config ``dates.ambiguous_default``; "none" leaves them NaT).
* Written months ("12 Mar 2023 14:05", "March 12, 2023 2:05 PM"), ISO with or without time / offset,
  compact YYYYMMDD, two-digit years (warned) and spreadsheet serials (review).
* Time-zone-aware values are converted to ``dates.local_timezone`` and made naive.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timedelta, timezone

import pandas as pd
from dateutil import parser as du_parser

from .config import load_config
from .text import clean_str

_TZ_RE = r"(?:\s*(Z|UTC|GMT|[+-]\d{2}:?\d{2}|EST|EDT|CST|CDT|MST|MDT|PST|PDT))?"
_TIME_RE = r"(?:[T\s,]+(\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?\s*([AaPp]\.?[Mm]\.?)?)?"
ISO_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})" + _TIME_RE + _TZ_RE + r"$")
YMD_SLASH_RE = re.compile(r"^(\d{4})[/.](\d{1,2})[/.](\d{1,2})" + _TIME_RE + _TZ_RE + r"$")
NUM_RE = re.compile(r"^(\d{1,2})([/.-])(\d{1,2})\2(\d{4}|\d{2})" + _TIME_RE + _TZ_RE + r"$")
COMPACT_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})(?:[T\s]?(\d{2})(\d{2})(\d{2})?)?$")
SERIAL_RE = re.compile(r"^(\d{5})(?:\.(\d+))?$")
MONTH_RE = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\b", re.I)
_TZ_ABBR = {"EST": -5, "EDT": -4, "CST": -6, "CDT": -5, "MST": -7, "MDT": -6, "PST": -8, "PDT": -7,
            "UTC": 0, "GMT": 0, "Z": 0}
_TZINFOS = {k: v * 3600 for k, v in _TZ_ABBR.items()}


def _cfg() -> dict:
    return load_config()["dates"]


def _offset_minutes(tz: str | None) -> int | None:
    if not tz:
        return None
    tz = tz.strip().upper()
    if tz in _TZ_ABBR:
        return _TZ_ABBR[tz] * 60
    m = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", tz)
    if not m:
        return None
    sign = 1 if m.group(1) == "+" else -1
    return sign * (int(m.group(2)) * 60 + int(m.group(3)))


def _to_local(ts: pd.Timestamp, offset_min: int | None) -> pd.Timestamp:
    if offset_min is None:
        return ts
    aware = ts.tz_localize(timezone(timedelta(minutes=offset_min)))
    return aware.tz_convert(_cfg()["local_timezone"]).tz_localize(None)


def _year(y: str, warnings: list) -> int:
    if len(y) == 4:
        return int(y)
    yy = int(y)
    pivot = int(_cfg().get("two_digit_year_pivot", 30))
    warnings.append("two-digit year")
    return 2000 + yy if yy <= pivot else 1900 + yy


def _build(y, mo, d, hh, mi, ss, frac, ampm, tz, warnings) -> tuple[pd.Timestamp | None, bool]:
    hour = int(hh) if hh else 0
    if ampm:
        ap = ampm.lower().replace(".", "")
        if hour == 12:
            hour = 0
        if ap.startswith("p"):
            hour += 12
    try:
        ts = pd.Timestamp(year=y, month=int(mo), day=int(d), hour=hour, minute=int(mi) if mi else 0,
                          second=int(ss) if ss else 0,
                          microsecond=int((frac or "0")[:6].ljust(6, "0")) if frac else 0)
    except (ValueError, OverflowError):
        return None, False
    off = _offset_minutes(tz)
    if off is not None:
        ts = _to_local(ts, off)
    return ts, off is not None


def _time_fmt(hh, ss, ampm) -> str:
    if not hh:
        return ""
    if ampm:
        return " %I:%M:%S %p" if ss else " %I:%M %p"
    return " %H:%M:%S" if ss else " %H:%M"


def _check_year(ts: pd.Timestamp | None, warnings: list) -> pd.Timestamp | None:
    if ts is None:
        return None
    c = _cfg()
    if ts.year < int(c.get("min_year", 1900)) or ts.year > datetime.now().year + int(c.get("max_years_ahead", 1)):
        warnings.append(f"implausible year {ts.year}")
        return None
    return ts


def classify(value) -> dict:
    """Light classification used for column inference: family, order evidence, numeric pattern."""
    s = clean_str(value)
    if s is None:
        return {"family": "missing"}
    m = NUM_RE.match(s)
    if m:
        a, b = int(m.group(1)), int(m.group(3))
        if a > 12 and b > 12:
            ev = "invalid"
        elif a > 12:
            ev = "DMY"
        elif b > 12:
            ev = "MDY"
        elif a == b:
            ev = "same"
        else:
            ev = "ambiguous"
        return {"family": "numeric", "evidence": ev, "sep": m.group(2), "ylen": len(m.group(4)),
                "time": _time_fmt(m.group(5), m.group(7), m.group(9)), "tz": bool(m.group(10))}
    if ISO_RE.match(s) or YMD_SLASH_RE.match(s):
        return {"family": "iso"}
    if COMPACT_RE.match(s):
        return {"family": "compact"}
    if MONTH_RE.search(s):
        return {"family": "written"}
    if SERIAL_RE.match(s):
        return {"family": "serial"}
    return {"family": "other"}


def _order_fmt(order: str, sep: str, ylen: int, time: str) -> str:
    y = "%Y" if ylen == 4 else "%y"
    parts = ("%m", "%d") if order == "MDY" else ("%d", "%m")
    return f"{parts[0]}{sep}{parts[1]}{sep}{y}{time}"


_PARTIAL_CONFIDENCE = 0.75   # review band: a person confirms what a partial date means


def _du_parse(s: str, dayfirst: bool):
    """dateutil parse that never fills missing parts from today's date.

    dateutil copies absent fields from its default (today), so '2016' became <today's month/day> 2016 and the
    result depended on the clock. Missing parts are detected by parsing against two different defaults, then
    filled with the first of the period ('2016' -> 2016-01-01, 'Mar 2016' -> 2016-03-01). A missing year falls
    makes the value unreadable (ValueError). Returns (datetime, [missing parts]).
    """
    kw = dict(tzinfos=_TZINFOS, dayfirst=dayfirst)
    a = du_parser.parse(s, default=datetime(2000, 1, 1), **kw)
    b = du_parser.parse(s, default=datetime(2004, 2, 2), **kw)
    missing = [part for part in ("year", "month", "day") if getattr(a, part) != getattr(b, part)]
    if not missing:
        return a, missing
    if "year" in missing:   # 'March 3': no year to anchor it; guessing the current year would depend on the clock
        raise ValueError(f"no year in {s!r}")
    return du_parser.parse(s, default=datetime(a.year, 1, 1), **kw), missing


def _partial(missing: list[str], confidence: float, warnings: list[str]) -> float:
    if not missing:
        return confidence
    warnings.append(f"partial date: {' and '.join(missing)} not given; read as the first of the period")
    return min(confidence, _PARTIAL_CONFIDENCE)


def parse_date(value, fmt: str | None = None, hint: str | None = None):
    """Parse one date/time value.

    fmt: an explicit strftime format (e.g. from config/column_map.yaml date_formats).
    hint: "MDY" | "DMY" (RN date_format_hint or a column decision) for ambiguous numeric dates.
    Returns (Timestamp | NaT, method, confidence, warnings). Time-zone-aware input -> local naive.
    """
    warnings: list[str] = []
    s = clean_str(value)
    if isinstance(value, (pd.Timestamp, datetime)) and not pd.isna(value):
        ts = pd.Timestamp(value)
        if ts.tzinfo is not None:
            ts = ts.tz_convert(_cfg()["local_timezone"]).tz_localize(None)
            return ts, "timestamp+tz", 1.0, warnings
        return ts, "timestamp", 1.0, warnings
    if s is None:
        return pd.NaT, "missing", 0.0, warnings
    if fmt and "%" in fmt:
        try:
            ts = pd.Timestamp(datetime.strptime(s, fmt))
            if ts.tzinfo is not None:
                ts = ts.tz_convert(_cfg()["local_timezone"]).tz_localize(None)
            ts = _check_year(ts, warnings)
            if ts is not None:
                return ts, f"date_format:{fmt}", 1.0, warnings
            return pd.NaT, "implausible_date", 0.0, warnings
        except ValueError:
            warnings.append(f"value does not match the column format {fmt}")
    hint = hint.upper() if isinstance(hint, str) and hint.upper() in ("MDY", "DMY") else None

    m = ISO_RE.match(s) or YMD_SLASH_RE.match(s)
    if m:
        y, mo, d, hh, mi, ss, frac, ampm, tz = m.groups()
        ts, had_tz = _build(int(y), mo, d, hh, mi, ss, frac, ampm, tz, warnings)
        ts = _check_year(ts, warnings)
        if ts is None:
            return pd.NaT, "unparseable", 0.0, warnings + [f"not a valid date: {s!r}"]
        return ts, "iso" + ("+tz" if had_tz else ""), 1.0, warnings

    m = NUM_RE.match(s)
    if m:
        a, sep, b, y, hh, mi, ss, frac, ampm, tz = m.groups()
        ia, ib = int(a), int(b)
        year = _year(y, warnings)
        time = _time_fmt(hh, ss, ampm)
        if ia > 12 and ib > 12:
            return pd.NaT, "unparseable", 0.0, warnings + [f"not a valid date: {s!r}"]
        if ia > 12 or ib > 12 or ia == ib:
            order = "DMY" if ia > 12 else ("MDY" if ib > 12 else (hint or "MDY"))
            confidence = 1.0
            method = f"date_format:{_order_fmt(order, sep, len(y), time)}"
            if hint and ia != ib and order != hint:
                warnings.append(f"value contradicts the {hint} column format")
                confidence = 0.85
        elif hint:
            order, confidence = hint, 0.97
            method = f"date_hint:{hint}:{_order_fmt(order, sep, len(y), time)}"
        else:
            default = str(_cfg().get("ambiguous_default", "MDY")).upper()
            warnings.append("ambiguous date (day and month both <= 12)")
            if default not in ("MDY", "DMY"):
                return pd.NaT, "ambiguous_date", 0.0, warnings
            order, confidence = default, 0.80
            method = f"date_ambiguous:{default}"
        mo, d = (a, b) if order == "MDY" else (b, a)
        ts, had_tz = _build(year, mo, d, hh, mi, ss, frac, ampm, tz, warnings)
        ts = _check_year(ts, warnings)
        if ts is None:
            return pd.NaT, "unparseable", 0.0, warnings + [f"not a valid date: {s!r}"]
        return ts, method + ("+tz" if had_tz else ""), confidence, warnings

    m = COMPACT_RE.match(s)
    if m:
        y, mo, d, hh, mi, ss = m.groups()
        ts, _ = _build(int(y), mo, d, hh, mi, ss, None, None, None, warnings)
        ts = _check_year(ts, warnings)
        if ts is not None:
            return ts, "compact_ymd", 0.97, warnings

    if MONTH_RE.search(s):
        try:
            dt, missing = _du_parse(s, dayfirst=False)
            ts = pd.Timestamp(dt)
            had_tz = ts.tzinfo is not None
            if had_tz:
                ts = ts.tz_convert(_cfg()["local_timezone"]).tz_localize(None)
            ts = _check_year(ts, warnings)
            if ts is not None:
                conf = _partial(missing, 0.98, warnings)
                return ts, "written_month" + ("+tz" if had_tz else ""), conf, warnings
        except (ValueError, OverflowError, du_parser.ParserError):
            pass

    m = SERIAL_RE.match(s)
    if m and 20000 <= int(m.group(1)) <= 80000:
        ts = pd.Timestamp("1899-12-30") + pd.to_timedelta(float(s), unit="D")
        warnings.append("spreadsheet serial date")
        return ts.round("s"), "spreadsheet_serial", 0.80, warnings

    try:
        dt, missing = _du_parse(s, dayfirst=(hint == "DMY"))
        ts = pd.Timestamp(dt)
        if ts.tzinfo is not None:
            ts = ts.tz_convert(_cfg()["local_timezone"]).tz_localize(None)
        ts = _check_year(ts, warnings)
        if ts is not None:
            conf = _partial(missing, 0.80, warnings)
            return ts, "dateutil", conf, warnings + ["unusual date format"]
    except (ValueError, OverflowError, du_parser.ParserError):
        pass
    return pd.NaT, "unparseable", 0.0, warnings + [f"could not read {s!r} as a date"]


def infer_column_format(values, hint: str | None = None) -> dict:
    """Decide MDY vs DMY for a whole column from its unambiguous values.

    Returns dict(format, order, ambiguous_count, evidence, decided_by, fallback_order, flagged).
    decided_by: evidence | weak_evidence | conflicting_evidence | hint | undecided | not_needed
    """
    vals = pd.Series(values, dtype=object) if not isinstance(values, pd.Series) else values.astype(object)
    vc = vals.dropna().map(lambda x: str(x).strip()).value_counts()
    fam = Counter()
    ev = Counter()
    shapes = Counter()
    for v, n in vc.items():
        c = classify(v)
        fam[c["family"]] += int(n)
        if c["family"] == "numeric":
            ev[c["evidence"]] += int(n)
            shapes[(c["sep"], c["ylen"], c["time"])] += int(n)
    need = int(_cfg().get("min_unambiguous_evidence", 5))
    mdy, dmy, amb = ev.get("MDY", 0), ev.get("DMY", 0), ev.get("ambiguous", 0)
    hint = hint.upper() if isinstance(hint, str) and hint.upper() in ("MDY", "DMY") else None
    order, fallback, flagged = None, None, False
    if fam.get("numeric", 0) == 0:
        decided_by = "not_needed"
    elif mdy and dmy:
        decided_by, flagged = "conflicting_evidence", True
        fallback = hint or str(_cfg().get("ambiguous_default", "MDY")).upper()
    elif mdy >= need or dmy >= need:
        order, decided_by = ("MDY" if mdy else "DMY"), "evidence"
    elif mdy or dmy:
        decided_by, flagged = ("hint", False) if hint else ("weak_evidence", amb > 0)
        order = hint if hint else None
        fallback = hint or ("MDY" if mdy else "DMY")
    elif amb == 0:
        decided_by = "not_needed"
    elif hint:
        order, decided_by = hint, "hint"
    else:
        decided_by, flagged = "undecided", True
        fallback = str(_cfg().get("ambiguous_default", "MDY")).upper()
    fmt = None
    if fam.get("numeric", 0) and (order or decided_by == "not_needed") and shapes:
        sep, ylen, time = shapes.most_common(1)[0][0]
        fmt = _order_fmt(order or "MDY", sep, ylen, time) if order else None
    elif fam:
        top = fam.most_common(1)[0][0]
        fmt = {"iso": "ISO8601", "written": "written month", "compact": "%Y%m%d"}.get(top)
    return {"format": fmt, "order": order, "ambiguous_count": int(amb), "decided_by": decided_by,
            "fallback_order": fallback, "flagged": bool(flagged),
            "evidence": {"MDY_only": int(mdy), "DMY_only": int(dmy), "ambiguous": int(amb),
                         "same_day_month": int(ev.get("same", 0)), "invalid": int(ev.get("invalid", 0)),
                         **{f"family_{k}": int(v) for k, v in fam.items()}}}


def parse_column(values, fmt: str | None = None, hint: str | None = None) -> tuple[pd.Series, dict, dict]:
    """Parse a column of raw date strings with ONE column-level decision.

    Returns (datetime64 Series aligned with values, info from infer_column_format, per-unique details
    {raw: (Timestamp, method, confidence, warnings)}). Ambiguous values in an undecided column get confidence
    0.80 (review) and method date_ambiguous:<order>; a decided column gives them method date_format:<fmt>.
    """
    s = pd.Series(values, dtype=object) if not isinstance(values, pd.Series) else values.astype(object)
    info = infer_column_format(s, hint=hint)
    if fmt and "%" in fmt:
        info["inferred_decision"] = info["decided_by"]
        info["decided_by"], info["format"], info["flagged"] = "column_map", fmt, False
        if "%m" in fmt and "%d" in fmt:
            info["order"] = "MDY" if fmt.index("%m") < fmt.index("%d") else "DMY"
    order = info["order"]
    details: dict = {}
    for v in pd.unique(s.dropna()):
        if fmt and "%" in fmt:
            ts, method, confidence, w = parse_date(v, fmt=fmt)
            if pd.isna(ts):
                # same day/month order, other time detail (seconds, no time): still the column decision
                ts, method, confidence, w = parse_date(v, hint=order)
                if method.startswith("date_hint:"):
                    method, confidence = "date_format:" + method.split(":", 2)[2], 0.99
                elif not method.startswith(("date_format", "iso", "written_month", "compact")):
                    confidence = min(confidence, 0.80)
        elif order:
            ts, method, confidence, w = parse_date(v, hint=order)
            if method.startswith("date_hint:"):
                # ambiguous value resolved by the COLUMN decision (evidence or explicit hint)
                method = "date_format:" + method.split(":", 2)[2]
                confidence = 0.99 if info["decided_by"] == "evidence" else 0.97
        else:
            ts, method, confidence, w = parse_date(v)
            if method.startswith("date_ambiguous") and info.get("fallback_order"):
                fb = info["fallback_order"]
                if fb in ("MDY", "DMY"):
                    ts, _, _, w = parse_date(v, hint=fb)
                    method, confidence = f"date_ambiguous:{fb}", 0.80
                    w = list(w) + [f"ambiguous date; column undecided ({info['decided_by']}), read as {fb}"]
        details[v] = (ts, method, confidence, w)
    out = s.map(lambda v: details[v][0] if v in details else pd.NaT)
    out = pd.to_datetime(out, errors="coerce").astype("datetime64[ns]")
    return out, info, details


def to_iso(ts) -> str | None:
    if ts is None or pd.isna(ts):
        return None
    ts = pd.Timestamp(ts)
    return ts.strftime("%Y-%m-%d %H:%M:%S") if (ts.hour or ts.minute or ts.second) else ts.strftime("%Y-%m-%d")


def display_date(ts) -> str | None:
    if ts is None or pd.isna(ts):
        return None
    ts = pd.Timestamp(ts)
    base = f"{ts.strftime('%b')} {ts.day}, {ts.year}"
    return base + (ts.strftime(" %H:%M") if (ts.hour or ts.minute) else "")


__all__ = ["parse_date", "infer_column_format", "parse_column", "to_iso", "display_date", "classify"]
