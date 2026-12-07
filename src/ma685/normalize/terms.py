"""Term matching: free text / codes -> vocabulary concepts, with a confidence per decision.

Pipeline (each step has its own confidence, see config/normalization.yaml `confidence`):
    exact (preferred term, synonym, brand, concept abbreviation)
 -> abbreviation dictionary (data/vocab/abbreviations.csv; ambiguous abbreviations -> review)
 -> negation / uncertainty / history cues ("r/o PE", "?PE", "no evidence of", "hx of") -> review
 -> token-wise abbreviation expansion ("CHF exac" -> "congestive heart failure exacerbation")
 -> qualifier stripping ("acute", laterality, "unspecified", doses for meds)
 -> code pattern (ICD-10-CM "I50.9", "i509", "CHF (I50.9)"; LOINC "2160-0"; RxNorm digits);
    code wins over text when consistent, conflict -> review
 -> known phrase contained in longer text (review)
 -> fuzzy (rapidfuzz OSA edit distance; never auto; meaning flips such as hypo/hyper rejected)
Input is never dropped: an unmatched term comes back as status "unmapped" with candidates.
"""
from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Literal

from rapidfuzz import fuzz, process
from rapidfuzz.distance import OSA

from .config import conf, load_config, review_conf, status_for
from .text import compact, norm_text
from .vocab import Concept, get_vocab, icd_dotted, icd_key

Domain = Literal["dx", "med", "lab", "allergen"]


@dataclass
class Match:
    raw: str
    concept_id: str | None = None
    preferred_term: str | None = None
    code: str | None = None             # ICD-10-CM with dot / RxNorm / LOINC
    code_system: str | None = None      # ICD10CM | ICD9CM | RXNORM | LOINC
    group: str | None = None            # dx group, drug_class, allergen_type (labs: None)
    method: str = "unmapped"
    confidence: float = 0.0
    status: str = "unmapped"            # auto | review | unmapped (| confirmed | rejected after review)
    candidates: list = field(default_factory=list)   # VocabSearchResult-shaped dicts
    extra: dict = field(default_factory=dict)        # drug_class, contract_unit, allergen_type, icd_version, ...
    warnings: list = field(default_factory=list)

    @property
    def display(self) -> str | None:
        if not self.preferred_term:
            return None
        return f"{self.preferred_term} ({self.code})" if self.code else self.preferred_term

    @property
    def icd_code(self) -> str | None:
        """Contract form of the code: no dot, upper case (dx only)."""
        return icd_key(self.code) if self.code_system in ("ICD10CM", "ICD9CM") else None

    @property
    def icd_version(self) -> int | None:
        return {"ICD10CM": 10, "ICD9CM": 9}.get(self.code_system or "")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["display"] = self.display
        return d


# ------------------------------------------------------------------------------------------------ cues
_UNCERTAIN = ["rule out", "ruled in", "r/o", "ro", "?", "possible", "possibly", "probable", "probably", "likely",
              "suspected", "suspect", "suspicious for", "suspicion of", "presumed", "presumptive", "questionable",
              "query", "concern for", "c/f", "vs", "versus", "cannot exclude", "cant exclude", "eval for",
              "evaluate for", "evaluation for", "w/u", "workup for", "work up for", "differential", "ddx",
              "consider", "maybe"]
_NEGATION = ["no evidence of", "negative for", "neg for", "ruled out", "no", "not", "denies", "denied",
             "absent", "absence of", "free of"]
_NEGATION_LEADING = ["without", "w/o"]
_HISTORY = ["past medical history of", "past medical history", "history of", "hx of", "h/o", "hx", "pmh",
            "history", "prior", "previous", "remote"]
_CONNECTORS = {"of", "for", "to", "and", "a", "the", "with", "w/", "pt", "patient", "-", ":"}
_QUALIFIERS = {"acute", "new", "recurrent", "worsening", "worsened", "mild", "moderate", "severe", "known",
               "left", "right", "bilateral", "bilat", "unspecified", "nos", "primary", "dx", "diagnosis",
               "episode", "onset", "early", "active", "current", "ongoing", "the", "a", "an", "of", "with", "w/",
               "pt", "patient", "has", "in", "on"}
_MED_NOISE = {"po", "iv", "ivpb", "ivp", "im", "sc", "sq", "subq", "subcut", "sl", "pr", "inh", "oral", "tablet",
              "tablets", "tab", "tabs", "capsule", "capsules", "cap", "caps", "er", "xl", "xr", "sr", "dr", "ec",
              "ir", "hcl", "solution", "soln", "injection", "inj", "bid", "tid", "qid", "qd", "daily", "qhs", "hs",
              "prn", "q4h", "q6h", "q8h", "q12h", "q24h", "qam", "qpm", "once", "stat", "x1", "now", "weekly",
              "nightly", "every", "hours", "hrs", "puff", "puffs", "dose", "mg", "mcg", "ml", "units", "unit",
              "g", "gm", "meq", "take", "by", "mouth", "times", "day", "odt", "gtt", "gtts", "hfa", "neb", "nebs",
              "nebulizer", "inhaler", "inh", "sliding", "scale", "bolus", "succ", "patch", "drops", "l", "1l",
              "infusion", "drip", "push", "x"}
_LAB_NOISE = {"poc", "serum", "plasma", "whole", "blood", "level", "lvl", "venous", "arterial", "random", "test",
              "result", "stat", "panel", "quant", "quantitative", "ser", "bld", "s", "p"}
_DOSE_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:mg|mcg|ug|g|gm|grams?|ml|l|units?|u|iu|meq|mmol|%|puffs?|tabs?|caps?)"
                      r"(?:\s*/\s*(?:ml|hr|h|kg|day|dose|min))?\b|\b\d+(?:[.,]\d+)?(?:\s*-\s*\d+(?:[.,]\d+)?)?\b",
                      re.I)

_ICD10_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z])(\d{2})(?:(\.)?([0-9A-Za-z]{1,4}))?(?![A-Za-z0-9])")
_ICD9_RE = re.compile(r"^\s*(?:\d{3}(?:\.\d{1,2})?|V\d{2}(?:\.\d{1,2})?|E\d{3}(?:\.\d)?)\s*$", re.I)
_LOINC_RE = re.compile(r"(?<![\d-])(\d{1,7}-\d)(?![\d-])")


def _find_phrase(toks: list[str], phrase: str) -> tuple[int, int] | None:
    p = phrase.split()
    for i in range(len(toks) - len(p) + 1):
        if toks[i:i + len(p)] == p:
            return i, i + len(p)
    return None


def detect_cues(text: str) -> tuple[str | None, str]:
    """Return (cue kind, remaining text). kind: negation | uncertainty | history | None."""
    toks = norm_text(text).split()
    if not toks:
        return None, ""
    found = None
    for kind, phrases in (("negation", _NEGATION), ("uncertainty", _UNCERTAIN), ("history", _HISTORY)):
        for ph in sorted(phrases, key=lambda x: -len(x.split())):
            span = _find_phrase(toks, ph)
            if span:
                found = found or kind
                toks = toks[:span[0]] + toks[span[1]:]
        if kind == "negation" and toks and toks[0] in _NEGATION_LEADING:
            found = found or "negation"
            toks = toks[1:]
    rest = [t for t in toks if t not in ("?",)]
    while rest and rest[0] in _CONNECTORS:
        rest = rest[1:]
    while rest and rest[-1] in _CONNECTORS:
        rest = rest[:-1]
    return found, " ".join(rest)


# ------------------------------------------------------------------------------------------------ helpers
def _cand(domain: str, c: Concept, matched_on: str, score: float) -> dict:
    return {"domain": domain, "concept_id": c.concept_id, "preferred_term": c.preferred_term, "code": c.code,
            "code_system": c.code_system, "group": c.group, "matched_on": matched_on,
            "score": round(float(max(0.0, min(1.0, score))), 3)}


def _make(raw: str, domain: str, c: Concept | None, method: str, confidence: float, candidates=None,
          warnings=None, **over) -> Match:
    confidence = round(float(max(0.0, min(1.0, confidence))), 3)
    if c is not None and domain == "dx" and not c.code:
        confidence = min(confidence, 0.85)   # a concept without a code (e.g. urosepsis) is never auto
    m = Match(raw=raw, method=method, confidence=confidence, status=status_for(confidence),
              candidates=list(candidates or []), warnings=list(warnings or []))
    if c is not None:
        m.concept_id, m.preferred_term, m.code, m.code_system, m.group = (
            c.concept_id, c.preferred_term, c.code, c.code_system, c.group)
        m.extra = dict(c.extra)
        if domain == "dx" and c.code:
            m.extra["icd_version"] = 10
    for k, v in over.items():
        setattr(m, k, v)
    if not m.candidates and c is not None:
        m.candidates = [_cand(domain, c, method, confidence)]
    return m


def _unmapped(raw: str, domain: str, candidates=None, method="unmapped", confidence=0.0, warnings=None) -> Match:
    return Match(raw=raw, method=method, confidence=round(confidence, 3), status=status_for(confidence),
                 candidates=list(candidates or [])[:5], warnings=list(warnings or []))


_KIND_METHOD = {"preferred": ("exact", "exact"), "synonym": ("synonym", "synonym"), "brand": ("synonym", "synonym"),
                "abbreviation": ("abbreviation", "abbreviation"), "code": ("icd_code", "icd_code")}


def _from_hits(raw: str, domain: str, hits: list[tuple[str, str]], method_override: str | None = None,
               conf_cap: float | None = None) -> Match | None:
    V = get_vocab()
    if not hits:
        return None
    concepts = []
    for cid, kind in hits:
        if cid not in [c[0] for c in concepts]:
            concepts.append((cid, kind))
    best_cid, best_kind = concepts[0]
    c = V.concept(domain, best_cid)
    method, conf_key = _KIND_METHOD.get(best_kind, ("synonym", "synonym"))
    confidence = conf(conf_key)
    cands = [_cand(domain, V.concept(domain, cid), k, conf(_KIND_METHOD.get(k, ("synonym", "synonym"))[1]))
             for cid, k in concepts]
    groups = {V.concept(domain, cid).group for cid, _ in concepts}
    if len(groups) > 1:   # the same string names concepts in different groups
        method, confidence = "ambiguous_" + method, min(confidence, conf("ambiguous_abbreviation"))
    if method_override:
        method = method_override
    if conf_cap is not None:
        confidence = min(confidence, conf_cap)
    return _make(raw, domain, c, method, confidence, cands)


# ------------------------------------------------------------------------------------------------ text
def _abbr_whole(raw: str, q: str, domain: str) -> Match | None:
    V = get_vocab()
    exps = V.abbreviation_expansions(q, domain)
    if not exps:
        return None
    idx = V.domains[domain]
    if any("NOT EQUIVALENT" in e["note"] for e in exps):
        return _unmapped(raw, domain, method="not_equivalent", warnings=[exps[0]["note"]])
    hits, ambiguous = [], any("AMBIGUOUS" in e["note"] for e in exps) or len(exps) > 1
    for e in exps:
        for cid, _ in idx.lookup(e["expansion"])[:1]:
            if cid not in [h[0] for h in hits]:
                hits.append((cid, "abbreviation"))
    notes = [e["note"] for e in exps if e["note"]]
    if not hits:
        return _unmapped(raw, domain, method="abbreviation_unresolved",
                         warnings=notes or [f"'{raw}' is an abbreviation of {exps[0]['expansion']!r}, "
                                            "which is not a curated concept"])
    m = _from_hits(raw, domain, hits, method_override="abbreviation",
                   conf_cap=conf("ambiguous_abbreviation") if ambiguous else conf("abbreviation"))
    if ambiguous:
        m.method = "ambiguous_abbreviation"
        m.warnings += notes
    return m


def _expand_tokens(q: str, domain: str) -> str:
    V = get_vocab()
    out = []
    for t in q.split():
        exps = V.abbreviation_expansions(t, domain)
        if (len(exps) == 1 and not any(w in exps[0]["note"] for w in ("AMBIGUOUS", "Only as a whole",
                                                                      "NOT EQUIVALENT", "cue"))):
            out.append(norm_text(exps[0]["expansion"]))
        else:
            out.append(t)
    return " ".join(out)


def _strip_qualifiers(q: str, domain: str) -> str:
    toks = q.split()
    if domain == "med":
        q2 = _DOSE_RE.sub(" ", q)
        toks = [t for t in q2.split() if t not in _MED_NOISE]
    elif domain == "lab":
        toks = [t for t in toks if t not in _LAB_NOISE and t not in _QUALIFIERS]
    else:
        toks = [t for t in toks if t not in _QUALIFIERS]
    return " ".join(toks)


def _flip(q: str, s: str) -> bool:
    """True when q and s differ by a meaning-flipping root (hypo/hyper, brady/tachy)."""
    qt, st = q.split(), s.split()
    for a, b in load_config().get("meaning_flip_pairs", []):
        for x, y in ((a, b), (b, a)):
            if any(t.startswith(x) for t in qt) and any(t.startswith(y) for t in st) \
                    and not any(t.startswith(x) for t in st):
                return True
    return False


def _fuzzy(raw: str, q: str, domain: str, limit: int = 8) -> list[tuple[str, float, str]]:
    """[(concept_id, similarity, matched string)] best first, one per concept, meaning flips removed."""
    V = get_vocab()
    idx = V.domains[domain]
    fz = load_config()["fuzzy"]
    if len(compact(q)) < int(fz["min_length"]) or not idx.choice_strings:
        return []
    res = process.extract(q, idx.choice_strings, scorer=OSA.normalized_similarity, limit=limit * 3,
                          score_cutoff=float(fz["min_score"]))
    # token-order-insensitive second opinion (penalized so word salad does not win)
    res2 = process.extract(q, idx.choice_strings, scorer=fuzz.token_sort_ratio, limit=limit,
                           score_cutoff=float(fz["min_score"]) * 100)
    scored: dict[str, tuple[float, str]] = {}
    for s, score, i in res:
        cid = idx.choice_owner[i][0]
        if _flip(q, s):
            continue
        if score > scored.get(cid, (0, ""))[0]:
            scored[cid] = (float(score), s)
    for s, score, i in res2:
        cid = idx.choice_owner[i][0]
        if _flip(q, s):
            continue
        sc = 0.9 * float(score) / 100.0
        if sc > scored.get(cid, (0, ""))[0]:
            scored[cid] = (sc, s)
    out = sorted(((cid, sc, s) for cid, (sc, s) in scored.items()), key=lambda x: -x[1])
    return out[:limit]


def _fuzzy_match(raw: str, queries: list[str], domain: str) -> tuple[Match | None, list]:
    V = get_vocab()
    fz = load_config()["fuzzy"]
    best: list[tuple[str, float, str]] = []
    for q in dict.fromkeys(x for x in queries if x):
        for cid, sc, s in _fuzzy(raw, q, domain):
            best.append((cid, sc, s))
    merged: dict[str, tuple[float, str]] = {}
    for cid, sc, s in best:
        if sc > merged.get(cid, (0, ""))[0]:
            merged[cid] = (sc, s)
    ranked = sorted(merged.items(), key=lambda kv: -kv[1][0])
    cands = [_cand(domain, V.concept(domain, cid), "fuzzy", sc) for cid, (sc, _) in ranked[:5]]
    if not ranked:
        return None, cands
    cid, (sc, s) = ranked[0]
    c = V.concept(domain, cid)
    confidence = min(sc, float(fz["max_confidence"]))
    if len(ranked) > 1:
        cid2, (sc2, _) = ranked[1]
        if V.concept(domain, cid2).group != c.group and sc2 >= sc - float(fz["ambiguity_margin"]):
            confidence -= float(fz["ambiguity_penalty"])
    if confidence < review_conf():
        return None, cands
    return _make(raw, domain, c, "fuzzy", confidence, cands), cands


def _contained(raw: str, q: str, domain: str) -> Match | None:
    """Longest known phrase inside a longer text. Always below auto."""
    V = get_vocab()
    idx = V.domains[domain]
    toks = q.split()
    if len(toks) < 2:
        return None
    total = max(1, len(compact(q)))
    found = []
    for n in range(len(toks) - 1, 0, -1):
        for i in range(len(toks) - n + 1):
            span = " ".join(toks[i:i + n])
            hits = idx.by_key.get(span)
            if not hits:
                continue
            hits = [h for h in hits if h[1] != "abbreviation" or len(compact(span)) >= 3]
            if hits:
                found.append((n, i, span, hits))
        if found:
            break
    if not found:
        return None
    n, i, span, hits = found[0]
    coverage = len(compact(span)) / total
    confidence = min(conf("contained_phrase_base") + conf("contained_phrase_span") * coverage,
                     float(load_config()["fuzzy"]["max_confidence"]))
    m = _from_hits(raw, domain, hits, method_override="contained_phrase", conf_cap=confidence)
    others = {V.concept(domain, f[3][0][0]).group for f in found}
    if len(others) > 1:   # e.g. "pneumonia and sepsis": two diagnoses in one string
        m.confidence = round(min(m.confidence, conf("ambiguous_abbreviation")), 3)
        m.status = status_for(m.confidence)
        m.warnings.append("more than one diagnosis in the text")
        m.candidates = [_cand(domain, V.concept(domain, f[3][0][0]), "contained_phrase", m.confidence)
                        for f in found]
    return m


def _match_text(raw: str, text: str, domain: str, role: str | None, depth: int = 0) -> Match:
    V = get_vocab()
    idx = V.domains[domain]
    q = norm_text(text)
    if not compact(q):
        return _unmapped(raw, domain, method="empty")
    # 1. exact on the normalized text (keeps curated history concepts such as "history of PE")
    m = _from_hits(raw, domain, sorted(idx.by_key.get(q, []), key=lambda h: (h[1] != "preferred",)))
    if m:
        return m
    # 2. negation / uncertainty / history cues (contract decision 7), before any looser lookup
    if depth == 0 and domain == "dx":
        kind, rest = detect_cues(q)
        if kind == "history" and compact(rest):
            # "hx of stroke" -> the curated history concept ("history of stroke") when there is one
            m = _from_hits(raw, domain, idx.by_key.get("history of " + rest, []),
                           method_override="synonym", conf_cap=conf("qualifier_stripped"))
            if m:
                return m
        if kind:
            inner = _match_text(raw, rest, domain, role, depth + 1) if compact(rest) else None
            if kind == "history" and role == "problem_list":
                if inner is not None:
                    return inner
            elif inner is not None and inner.concept_id:
                cap = conf("history_cue") if kind == "history" else conf("negation_or_uncertainty")
                inner.method = "history_cue" if kind == "history" else "negation_or_uncertainty"
                inner.confidence = round(min(inner.confidence, cap), 3)
                inner.status = status_for(inner.confidence)
                inner.warnings.append(f"{kind} cue in {raw!r}: not accepted automatically")
                return inner
            elif inner is not None:
                inner.method = "negation_or_uncertainty" if kind != "history" else "history_cue"
                return inner
    # 3. exact on the compact key ("a-fib" == "afib"), then the abbreviation dictionary
    m = _from_hits(raw, domain, idx.lookup(q))
    if m:
        return m
    m = _abbr_whole(raw, q, domain)
    if m:
        return m
    # 3b. exact official ICD-10-CM description (optional CMS file): code certain, group by prefix -> review
    if domain == "dx" and V.external_desc.get(q):
        key = V.external_desc[q]
        from .vocab import group_for_code
        c = conf("icd_code_external")
        return Match(raw=raw, preferred_term=V.external_icd[key], code=icd_dotted(key), code_system="ICD10CM",
                     group=group_for_code(key), method="icd_description_external", confidence=c,
                     status=status_for(c), extra={"icd_version": 10})
    # 4. token-wise abbreviation expansion
    expanded = _expand_tokens(q, domain)
    if expanded != q:
        m = _from_hits(raw, domain, idx.lookup(expanded), method_override="abbreviation_expanded",
                       conf_cap=conf("abbreviation_expanded"))
        if m:
            return m
    # 5. qualifier / dose stripping
    for base in dict.fromkeys([q, expanded]):
        stripped = _strip_qualifiers(base, domain)
        if stripped and stripped != base:
            m = _from_hits(raw, domain, idx.lookup(stripped), method_override="qualifier_stripped",
                           conf_cap=conf("qualifier_stripped"))
            if m:
                return m
            m = _abbr_whole(raw, stripped, domain)      # "CTX 1 g" -> "ctx"
            if m:
                return m
            ex2 = _expand_tokens(stripped, domain)
            if ex2 != stripped:
                m = _from_hits(raw, domain, idx.lookup(ex2), method_override="qualifier_stripped",
                               conf_cap=conf("qualifier_stripped"))
                if m:
                    return m
    stripped = _strip_qualifiers(expanded, domain)
    # 5b. same words in another order ("Troponin I HS" == "hs troponin i")
    for base in dict.fromkeys([q, expanded, stripped]):
        hits = idx.by_sorted.get(" ".join(sorted(base.split()))) if base else None
        if hits:
            m = _from_hits(raw, domain, hits, method_override="word_order", conf_cap=conf("qualifier_stripped"))
            if m:
                return m
    # 6. fuzzy on the whole (expanded / stripped) string
    fm, cands = _fuzzy_match(raw, [q, expanded, stripped], domain)
    # 7. known phrase inside longer text
    cm = _contained(raw, expanded, domain) or (_contained(raw, q, domain) if expanded != q else None)
    if cm and (fm is None or cm.confidence >= fm.confidence):
        return cm
    if fm:
        return fm
    # 8. fuzzy on spans of a longer text ("acute pnuemonia RLL")
    toks = stripped.split() or expanded.split()
    if len(toks) > 1:
        total = max(1, len(compact(expanded)))
        best = None
        for n in (3, 2, 1):
            for i in range(len(toks) - n + 1):
                span = " ".join(toks[i:i + n])
                for cid, sc, _ in _fuzzy(raw, span, domain, limit=1):
                    cov = len(compact(span)) / total
                    c = sc * min(1.0, conf("contained_phrase_base") + conf("contained_phrase_span") * cov + 0.1)
                    c = min(c, float(load_config()["fuzzy"]["max_confidence"]))
                    if best is None or c > best[1]:
                        best = (cid, c)
        if best and best[1] >= review_conf():
            return _make(raw, domain, V.concept(domain, best[0]), "fuzzy_contained", best[1], cands)
    top = cands[0]["score"] if cands else 0.0
    return _unmapped(raw, domain, cands, confidence=min(top, review_conf() - 0.01) if top else 0.0)


# ------------------------------------------------------------------------------------------------ codes
def extract_icd_codes(text: str) -> list[tuple[str, tuple[int, int]]]:
    """ICD-10-CM-looking tokens: [(code key, span)]. A bare 3-char token counts only if it has a dot, is
    the whole text, is in brackets, or is a known code."""
    V = get_vocab()
    out = []
    s = str(text)
    whole = s.strip()
    for m in _ICD10_RE.finditer(s):
        letter, d2, dot, rest = m.group(1), m.group(2), m.group(3), m.group(4) or ""
        key = (letter + d2 + rest).upper()
        if rest and not dot and not re.fullmatch(r"[0-9A-Z]{1,4}", rest.upper()):
            continue
        known = key in V.domains["dx"].codes or key in V.external_icd
        bracketed = (m.start() > 0 and s[m.start() - 1] in "([{") or s[m.end():m.end() + 1] in (")", "]", "}")
        if dot or known or m.group(0).strip() == whole or bracketed or len(key) >= 4:
            if len(key) > 7:
                continue
            out.append((key, m.span()))
    return out


def _code_match(raw: str, key: str) -> Match:
    V = get_vocab()
    dx = V.domains["dx"]
    if key in dx.codes:
        c = dx.concepts[dx.codes[key]]
        m = _make(raw, "dx", c, "icd_code", conf("icd_code"))
        if icd_key(c.code) != key:  # pragma: no cover
            m.code = icd_dotted(key)
        return m
    dotted = icd_dotted(key)
    group, how = V.group_for_code(key)
    # a category / header code (not billable, e.g. "K85.9", "I50", "J18") is a real code when some curated or
    # CMS code starts with it: map it to the curated concept for that prefix, with review
    curated = [k for k in dx.codes if k.startswith(key) and k != key]
    if curated or key in V.external_prefixes:
        m = Match(raw=raw, code=dotted, code_system="ICD10CM", method="icd_category",
                  extra={"icd_version": 10, "group_from": how})
        if curated:
            # the "unspecified" child: x.9 for 4-character codes, x.x0 for longer ones (K85.9 -> K85.90)
            best = sorted(curated, key=lambda k: (len(k), 0 if (len(k) == 4 and k.endswith("9")) or
                                                  (len(k) >= 5 and k.endswith("0")) else 1, k))[0]
            c = dx.concepts[dx.codes[best]]
            m.concept_id, m.preferred_term = c.concept_id, c.preferred_term
            m.group = group or c.group
            m.candidates = [_cand("dx", dx.concepts[dx.codes[k]], "code", conf("icd_prefix"))
                            for k in sorted(curated, key=lambda k: (len(k), k))[:5]]
            if group and group != c.group:   # target prefix wins for the group; concept only as a hint
                m.concept_id, m.preferred_term = None, V.external_icd.get(key)
        else:
            m.group, m.preferred_term = group or "other", V.external_icd.get(key)
        m.confidence = conf("icd_prefix")
        m.status = status_for(m.confidence)
        m.warnings.append(f"{dotted} is a category (header) code, not a billable code")
        return m
    if V.external_icd:
        if key in V.external_icd:
            m = Match(raw=raw, preferred_term=V.external_icd[key], code=dotted, code_system="ICD10CM",
                      group=group or "other", method="icd_code_external", extra={"icd_version": 10,
                                                                                 "group_from": how})
            m.confidence = min(conf("icd_code_external"), conf("icd_prefix"))
            m.status = status_for(m.confidence)
            return m
        return Match(raw=raw, code=None, method="icd_invalid", confidence=0.5, status=status_for(0.5),
                     warnings=[f"{dotted} is not an ICD-10-CM code (CMS file)"])
    m = Match(raw=raw, code=dotted, code_system="ICD10CM", group=group or "other", extra={"icd_version": 10,
                                                                                           "group_from": how})
    if group:
        m.method, m.confidence = "icd_prefix", conf("icd_prefix")
    else:
        m.method, m.confidence = "icd_unknown", conf("icd_unknown")
        m.warnings.append(f"{dotted} is not a curated code; group set to 'other' (unverified)")
    m.status = status_for(m.confidence)
    return m


def _match_dx(raw: str, role: str | None) -> Match:
    V = get_vocab()
    if _ICD9_RE.match(raw):
        key = icd_key(raw)
        return Match(raw=raw, code=raw.strip().upper(), code_system="ICD9CM", method="icd9_code",
                     confidence=0.6, status=status_for(0.6), extra={"icd_version": 9},
                     warnings=["ICD-9 code: no curated ICD-9 -> group mapping"]) if key else _unmapped(raw, "dx")
    codes = extract_icd_codes(raw)
    text = raw
    for _, (a, b) in sorted((c for c in codes), key=lambda x: -x[1][0]):
        text = text[:a] + " " + text[b:]
    text = re.sub(r"\b(icd\s*-?\s*10(\s*-?\s*cm)?|icd|code|dx code)\b", " ", text, flags=re.I)
    text = re.sub(r"[\(\)\[\]\{\}:#=,;]", " ", text)
    tm = _match_text(raw, text, "dx", role) if compact(text) else None
    if not codes:
        return tm if tm is not None else _unmapped(raw, "dx")
    cm = _code_match(raw, codes[0][0])
    if len(codes) > 1:
        cm.warnings.append(f"{len(codes)} codes in the text; the first ({cm.code}) is used")
    if tm is None or tm.concept_id is None:
        if tm is not None and tm.method == "unmapped" and compact(text):
            cm.method = cm.method if cm.method != "icd_code" else "icd_pattern"
        elif cm.method == "icd_code":
            cm.method = "icd_pattern" if compact(text) else "icd_code"
        return cm
    cue = tm.method in ("negation_or_uncertainty", "history_cue")
    if cm.group and V.related_groups(cm.group, tm.group):
        # code wins; the text concept is kept only when it is a more specific child concept
        # (e.g. "decompensated cirrhosis (K74.60)") or when the code itself is not curated
        text_more_specific = tm.group != cm.group and cm.group in V.ancestors(tm.group)
        if cm.concept_id and not text_more_specific:
            out = copy.copy(cm)
        else:
            out = copy.copy(tm)
            out.code, out.code_system = cm.code, "ICD10CM"
            out.extra = {**tm.extra, "icd_version": 10}
        out.method = "icd_pattern+text"
        out.confidence = conf("icd_code") if cm.concept_id else conf("icd_text_agree")
        out.candidates = [x for x in cm.candidates + tm.candidates][:5]
        if cue:
            out.method = tm.method + "+icd_pattern"
            out.confidence = min(out.confidence, tm.confidence)
        out.confidence = round(out.confidence, 3)
        out.status = status_for(out.confidence)
        out.warnings = cm.warnings + tm.warnings
        return out
    if cm.method == "icd_invalid":
        tm.warnings += cm.warnings
        tm.confidence = round(min(tm.confidence, conf("code_text_conflict")), 3)
        tm.status = status_for(tm.confidence)
        tm.method = "icd_invalid+text"
        return tm
    # conflict: the code wins but a human must look
    out = copy.copy(cm)
    out.method = "code_text_conflict"
    out.confidence = round(min(cm.confidence, conf("code_text_conflict")), 3)
    out.status = status_for(out.confidence)
    out.candidates = (cm.candidates or []) + tm.candidates[:2]
    if not cm.candidates and cm.code:
        out.candidates = [{"domain": "dx", "concept_id": None, "preferred_term": cm.preferred_term or cm.code,
                           "code": cm.code, "code_system": "ICD10CM", "group": cm.group, "matched_on": "code",
                           "score": cm.confidence}] + tm.candidates[:2]
    out.warnings = cm.warnings + tm.warnings + [
        f"code {cm.code} (group {cm.group}) disagrees with the text {tm.preferred_term!r} (group {tm.group})"]
    return out


def _match_code_domain(raw: str, domain: str) -> Match | None:
    V = get_vocab()
    idx = V.domains[domain]
    s = raw.strip()
    if domain == "lab":
        m = _LOINC_RE.search(s)
        if m and m.group(1) in idx.codes:
            c = idx.concepts[idx.codes[m.group(1)]]
            if m.group(0).strip() == s:
                return _make(raw, domain, c, "loinc_code", conf("icd_code"))
            return None
    if domain in ("med", "allergen") and re.fullmatch(r"\d{2,8}", s):
        if s in idx.codes:
            return _make(raw, domain, idx.concepts[idx.codes[s]], "rxnorm_code", conf("icd_code"))
        return _unmapped(raw, domain, method="unknown_code")
    return None


# ------------------------------------------------------------------------------------------------ public
@lru_cache(maxsize=100_000)
def _cached(text: str, domain: str, role: str | None) -> Match:
    if domain == "dx":
        return _match_dx(text, role)
    m = _match_code_domain(text, domain)
    if m is not None:
        return m
    return _match_text(text, text, domain, role)


def clear_caches() -> None:
    _cached.cache_clear()
    _search_cached.cache_clear()


def match_term(text: str, domain: Domain, role: str | None = None) -> Match:
    """Map free text / code to a vocabulary concept. Never raises on odd input; never drops it.

    domain: dx | med | lab | allergen. role (optional, dx): 'problem_list' lets history cues ("h/o CHF")
    pass without the review penalty because the entry is already a history item.
    """
    if domain not in ("dx", "med", "lab", "allergen"):
        raise ValueError(f"unknown domain {domain!r}")
    raw = "" if text is None else str(text)
    if not raw.strip():
        return _unmapped(raw, domain, method="empty")
    return copy.deepcopy(_cached(raw.strip(), domain, role))


# ------------------------------------------------------------------------------------------------ search
def search_vocab(q: str, domain: Domain, limit: int = 10) -> list[dict]:
    """Autocomplete: prefix, synonym, abbreviation, code and fuzzy hits, best first. Shaped like
    api.dx_schemas.VocabSearchResult. Curated concepts rank above the optional CMS code list."""
    if domain not in ("dx", "med", "lab", "allergen"):
        raise ValueError(f"unknown domain {domain!r}")
    return [dict(r) for r in _search_cached(str(q or "").strip(), domain, int(limit))]


@lru_cache(maxsize=4096)
def _search_cached(q: str, domain: str, limit: int) -> tuple:
    V = get_vocab()
    idx = V.domains[domain]
    qn, qc = norm_text(q), compact(q)
    if not qc:
        return ()
    best: dict[str, tuple[float, str]] = {}

    def put(cid, score, on):
        if score > best.get(cid, (0.0, ""))[0]:
            best[cid] = (min(1.0, score), on)

    kind_name = {"preferred": "preferred", "synonym": "synonym", "brand": "synonym", "abbreviation": "abbreviation"}
    for s, cid, kind in idx.strings:
        on = kind_name.get(kind, "synonym")
        if s == qn or compact(s) == qc:
            put(cid, 1.0 if kind == "preferred" else 0.98, on)
        elif s.startswith(qn):
            put(cid, 0.85 + 0.12 * len(qn) / max(len(s), 1), on)
        elif len(qn) >= 2 and any(w.startswith(qn) for w in s.split()):
            put(cid, 0.72 + 0.1 * len(qn) / max(len(s), 1), on)
    # codes (prefix): ICD "I50", "i50.2"; LOINC; RxNorm
    code_q = qc.upper()
    if len(code_q) >= 2:
        for ck, cid in idx.codes.items():
            k = ck.replace("-", "").upper() if domain == "lab" else ck.upper()
            if k.startswith(code_q):
                put(cid, 0.95 - 0.01 * (len(k) - len(code_q)), "code")
        if domain == "dx":
            for c in idx.concepts.values():
                if c.code and icd_key(c.code).startswith(code_q):
                    put(c.concept_id, 0.95 - 0.01 * (len(icd_key(c.code)) - len(code_q)), "code")
    # fuzzy
    if len(qc) >= 4:
        for cid, sc, _ in _fuzzy(q, qn, domain, limit=limit):
            put(cid, 0.9 * sc, "fuzzy")
        res = process.extract(qn, idx.choice_strings, scorer=fuzz.partial_ratio, limit=limit,
                              score_cutoff=85)
        for s, sc, i in res:
            if len(qn) >= 4 and not _flip(qn, s):
                put(idx.choice_owner[i][0], 0.6 * sc / 100.0, "fuzzy")
    out = []
    for cid, (score, on) in best.items():
        c = idx.concepts[cid]
        out.append(_cand(domain, c, on, score))
    out.sort(key=lambda r: (-r["score"], r["preferred_term"]))
    out = out[:limit]
    # optional external ICD-10-CM codes for dx (never above curated hits)
    if domain == "dx" and V.external_icd and len(out) < limit:
        seen = {icd_key(r["code"]) for r in out if r["code"]}
        ext = []
        if re.fullmatch(r"[A-Z][0-9][0-9A-Z]*", code_q):
            ext = [(k, 0.7) for k in V.external_codes if k.startswith(code_q)][: limit]
        elif len(qn) >= 4:
            ext = [(V.external_codes[i], 0.6 * sc / 100.0) for _, sc, i in
                   process.extract(qn, V.external_strings, scorer=fuzz.partial_ratio, limit=limit, score_cutoff=85)]
        for k, sc in ext:
            if k in seen or len(out) >= limit:
                continue
            grp, _ = V.group_for_code(k)
            out.append({"domain": "dx", "concept_id": f"icd10cm:{k}", "preferred_term": V.external_icd[k],
                        "code": icd_dotted(k), "code_system": "ICD10CM", "group": grp, "matched_on": "code"
                        if re.fullmatch(r"[A-Z][0-9][0-9A-Z]*", code_q) else "fuzzy", "score": round(sc, 3)})
    return tuple(out)
