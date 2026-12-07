"""Text keys used for matching. Pure functions, no state."""
from __future__ import annotations

import math
import re
import unicodedata

_PUNCT = re.compile(r"[_,;:()\[\]{}\"*#!|~`<>=]+")
_DOT_NOT_NUM = re.compile(r"(?<!\d)\.|\.(?!\d)")
_DASH = re.compile(r"(?<=[a-z0-9])-(?=[a-z0-9])|\s-\s|^-|-$")
_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9]")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

NA_TOKENS = frozenset({"", "na", "n/a", "n.a.", "null", "nan", "none", "-", "--", "---", "nil", "missing", "<na>",
                       "nat", "not available", "#n/a", "?"})


def is_missing(v) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    try:
        import pandas as pd
        if v is pd.NA or v is pd.NaT:
            return True
    except Exception:  # pragma: no cover
        pass
    return str(v).strip().lower() in NA_TOKENS


def clean_str(v) -> str | None:
    """Stripped string or None for missing tokens (NA, null, empty...)."""
    if is_missing(v):
        return None
    return _WS.sub(" ", str(v)).strip()


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def norm_text(s) -> str:
    """Lower case, accents removed, punctuation to spaces, single spaces. Keeps '/' and '+'."""
    if s is None:
        return ""
    s = strip_accents(str(s)).lower()
    s = s.replace("&", " and ").replace("’", "").replace("'", "").replace("µ", "u").replace("μ", "u")
    s = _PUNCT.sub(" ", s)
    s = _DOT_NOT_NUM.sub(" ", s)
    s = _DASH.sub(" ", s)
    s = s.replace("?", " ? ")
    return _WS.sub(" ", s).strip()


def compact(s) -> str:
    """Only letters and digits: 'A-fib' == 'afib' == 'a fib'."""
    return _NON_ALNUM.sub("", norm_text(s))


def tokens(s) -> list[str]:
    return norm_text(s).split()


def split_camel(name: str) -> str:
    """'HeartRate' -> 'Heart Rate'; 'ResultDT' -> 'Result DT'."""
    return _CAMEL.sub(" ", str(name))


def column_key(name: str) -> str:
    """Normalized raw column name: camelCase split, lower, non-alnum -> '_'."""
    s = split_camel(str(name)).lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", norm_text(s)).strip("_")
