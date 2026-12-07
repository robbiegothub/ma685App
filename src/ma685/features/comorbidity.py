"""Comorbidity groupings from ICD-10 codes (Charlson per Quan et al. 2005, plus selected Elixhauser).

We group raw ICD codes into ~25 clinically meaningful flags instead of using thousands of sparse
codes. ICD-9 codes are not mapped yet (ASSUMPTION: the real data is ICD-10; if not, add the
Quan ICD-9-CM table here). Codes are matched by prefix after normalization (no dot, upper case).
"""
from __future__ import annotations

import re

import pandas as pd

# category -> list of code prefixes or prefix ranges ("I425-I429" expands to I425..I429)
CHARLSON_ICD10 = {
    "mi": ["I21", "I22", "I252"],
    "chf": ["I099", "I110", "I130", "I132", "I255", "I420", "I425-I429", "I43", "I50", "P290"],
    "pvd": ["I70", "I71", "I731", "I738", "I739", "I771", "I790", "I792", "K551", "K558", "K559", "Z958", "Z959"],
    "cerebrovascular": ["G45", "G46", "H340", "I60-I69"],
    "dementia": ["F00-F03", "F051", "G30", "G311"],
    "chronic_pulmonary": ["I278", "I279", "J40-J47", "J60-J67", "J684", "J701", "J703"],
    "rheumatic": ["M05", "M06", "M315", "M32-M34", "M351", "M353", "M360"],
    "peptic_ulcer": ["K25-K28"],
    "mild_liver": ["B18", "K700-K703", "K709", "K713-K715", "K717", "K73", "K74", "K760", "K762-K764",
                   "K768", "K769", "Z944"],
    "diabetes": ["E100", "E101", "E106", "E108", "E109", "E110", "E111", "E116", "E118", "E119",
                 "E120", "E121", "E126", "E128", "E129", "E130", "E131", "E136", "E138", "E139",
                 "E140", "E141", "E146", "E148", "E149"],
    "diabetes_complicated": ["E102-E105", "E107", "E112-E115", "E117", "E122-E125", "E127",
                             "E132-E135", "E137", "E142-E145", "E147"],
    "hemiplegia": ["G041", "G114", "G801", "G802", "G81", "G82", "G830-G834", "G839"],
    "renal": ["I120", "I131", "N032-N037", "N052-N057", "N18", "N19", "N250", "Z490-Z492", "Z940", "Z992"],
    "cancer": ["C00-C26", "C30-C34", "C37-C41", "C43", "C45-C58", "C60-C76", "C81-C85", "C88", "C90-C97"],
    "severe_liver": ["I850", "I859", "I864", "I982", "K704", "K711", "K721", "K729", "K765", "K766", "K767"],
    "metastatic": ["C77-C80"],
    "hiv": ["B20-B22", "B24"],
}
CHARLSON_WEIGHTS = {
    "mi": 1, "chf": 1, "pvd": 1, "cerebrovascular": 1, "dementia": 1, "chronic_pulmonary": 1,
    "rheumatic": 1, "peptic_ulcer": 1, "mild_liver": 1, "diabetes": 1, "diabetes_complicated": 2,
    "hemiplegia": 2, "renal": 2, "cancer": 2, "severe_liver": 3, "metastatic": 6, "hiv": 6,
}
# Hierarchies: the more severe form supersedes the milder one in the score.
CHARLSON_HIERARCHY = [("severe_liver", "mild_liver"), ("diabetes_complicated", "diabetes"), ("metastatic", "cancer")]

# Selected Elixhauser categories not covered by Charlson (Quan 2005 ICD-10 prefixes).
ELIXHAUSER_EXTRA_ICD10 = {
    "hypertension": ["I10", "I11-I13", "I15"],
    "fluid_electrolyte": ["E222", "E86", "E87"],
    "deficiency_anemia": ["D500", "D508", "D509", "D51-D53"],
    "coagulopathy": ["D65-D68", "D691", "D693-D696"],
    "obesity": ["E66"],
    "weight_loss": ["E40-E46", "R634", "R64"],
    "alcohol_abuse": ["F10", "E52", "G621", "I426", "K292", "K700", "K703", "K709", "T51", "Z502", "Z714", "Z721"],
    "drug_abuse": ["F11-F16", "F18", "F19", "Z715", "Z722"],
    "psychoses": ["F20", "F22-F25", "F28", "F29", "F302", "F312", "F315"],
    "depression": ["F204", "F313-F315", "F32", "F33", "F341", "F412", "F432"],
}


def _expand(token: str) -> list[str]:
    if "-" not in token:
        return [token]
    lo, hi = token.split("-")
    m_lo, m_hi = re.match(r"([A-Z]+)(\d+)", lo), re.match(r"([A-Z]+)(\d+)", hi)
    if not (m_lo and m_hi and m_lo.group(1) == m_hi.group(1) and len(m_lo.group(2)) == len(m_hi.group(2))):
        raise ValueError(f"bad range {token}")
    width = len(m_lo.group(2))
    return [f"{m_lo.group(1)}{i:0{width}d}" for i in range(int(m_lo.group(2)), int(m_hi.group(2)) + 1)]


def _prefix_table(mapping: dict[str, list[str]]) -> dict[str, tuple[str, ...]]:
    return {cat: tuple(p for tok in toks for p in _expand(tok)) for cat, toks in mapping.items()}


CHARLSON_PREFIXES = _prefix_table(CHARLSON_ICD10)
ELIX_PREFIXES = _prefix_table(ELIXHAUSER_EXTRA_ICD10)


def normalize_icd(codes: pd.Series) -> pd.Series:
    return codes.astype("string").str.upper().str.replace(".", "", regex=False).str.strip()


def flag_codes(codes: pd.Series) -> pd.DataFrame:
    """One boolean column per category for each code (row-aligned with ``codes``)."""
    codes = normalize_icd(codes).fillna("")
    out = {}
    for cat, prefixes in {**CHARLSON_PREFIXES, **{f"elix_{k}": v for k, v in ELIX_PREFIXES.items()}}.items():
        out[cat] = codes.str.startswith(prefixes)
    return pd.DataFrame(out, index=codes.index)


def charlson_score(flags: pd.DataFrame) -> pd.Series:
    f = flags[list(CHARLSON_WEIGHTS)].astype(int).copy()
    for severe, mild in CHARLSON_HIERARCHY:
        f.loc[f[severe] == 1, mild] = 0
    return sum(f[c] * w for c, w in CHARLSON_WEIGHTS.items())
