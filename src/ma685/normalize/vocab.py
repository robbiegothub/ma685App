"""Curated vocabularies (data/vocab/*.csv) and their lookup indexes. Loaded once per process.

Optional: the public CMS ICD-10-CM code file in data/vocab/external/ (scripts/fetch_icd10cm.py) widens code
lookup and fuzzy search. Curated concepts always take precedence over it.
"""
from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .config import EXTERNAL_DIR, VOCAB_DIR, target_group_for_code, target_groups
from .text import compact, norm_text

log = logging.getLogger(__name__)

DOMAINS = ("dx", "med", "lab", "allergen")
CODE_SYSTEMS = {"dx": "ICD10CM", "med": "RXNORM", "lab": "LOINC", "allergen": "RXNORM"}
ABBR_DOMAINS = {"dx": {"dx", "general"}, "med": {"med", "general"}, "lab": {"lab"}, "allergen": {"allergy"},
                "vital": {"vital"}}

# kinds of strings that point at a concept, best first
KIND_RANK = {"preferred": 0, "code": 1, "synonym": 2, "brand": 2, "abbreviation": 3}


@dataclass
class Concept:
    domain: str
    concept_id: str
    preferred_term: str
    code: str | None            # as written in the vocabulary (ICD with dot, LOINC, RxNorm)
    group: str | None           # dx group / drug_class / allergen_type / None for labs
    specificity: str = "specific"
    note: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def code_system(self) -> str | None:
        return CODE_SYSTEMS[self.domain] if self.code else None

    @property
    def display(self) -> str:
        return f"{self.preferred_term} ({self.code})" if self.code else self.preferred_term


def icd_key(code: str | None) -> str | None:
    """'I50.9' / 'i509' / ' I50.9 ' -> 'I509'."""
    if not code:
        return None
    return re.sub(r"[^A-Z0-9]", "", str(code).upper()) or None


def icd_dotted(code: str | None) -> str | None:
    k = icd_key(code)
    if not k:
        return None
    return k if len(k) <= 3 else f"{k[:3]}.{k[3:]}"


def _split(s: str | None) -> list[str]:
    return [x.strip() for x in (s or "").split(";") if x.strip()]


class DomainIndex:
    def __init__(self, domain: str):
        self.domain = domain
        self.concepts: dict[str, Concept] = {}
        self.by_key: dict[str, list[tuple[str, str]]] = {}      # norm_text key -> [(concept_id, kind)]
        self.by_compact: dict[str, list[tuple[str, str]]] = {}  # compact key -> [(concept_id, kind)]
        self.by_sorted: dict[str, list[tuple[str, str]]] = {}   # words sorted -> [(concept_id, kind)]
        self.codes: dict[str, str] = {}                         # code key -> canonical concept_id
        self.strings: list[tuple[str, str, str]] = []           # (norm string, concept_id, kind) for search
        self.choice_strings: list[str] = []                     # fuzzy choices (no abbreviations)
        self.choice_owner: list[tuple[str, str]] = []

    def add(self, c: Concept, synonyms: list[str], abbreviations: list[str], brands: list[str] = ()) -> None:
        self.concepts[c.concept_id] = c
        for s, kind in ([(c.preferred_term, "preferred")] + [(x, "synonym") for x in synonyms]
                        + [(x, "brand") for x in brands] + [(x, "abbreviation") for x in abbreviations]):
            k, ck = norm_text(s), compact(s)
            if not k:
                continue
            for d, key in ((self.by_key, k), (self.by_compact, ck), (self.by_sorted, " ".join(sorted(k.split())))):
                lst = d.setdefault(key, [])
                if (c.concept_id, kind) not in lst:
                    lst.append((c.concept_id, kind))
            self.strings.append((k, c.concept_id, kind))
            if kind != "abbreviation" and len(ck) >= 4:
                self.choice_strings.append(k)
                self.choice_owner.append((c.concept_id, kind))

    def add_code(self, code_key: str | None, cid: str, canonical: bool) -> None:
        if not code_key:
            return
        if canonical or code_key not in self.codes:
            self.codes[code_key] = cid

    def lookup(self, text: str) -> list[tuple[str, str]]:
        """Exact lookup (norm text, then compact). Returns [(concept_id, kind)] best kind first."""
        hits = self.by_key.get(norm_text(text)) or self.by_compact.get(compact(text)) or []
        return sorted(hits, key=lambda h: KIND_RANK.get(h[1], 9))


class Vocab:
    def __init__(self, vocab_dir: Path = VOCAB_DIR, external_dir: Path = EXTERNAL_DIR):
        self.dir = Path(vocab_dir)
        self.domains: dict[str, DomainIndex] = {d: DomainIndex(d) for d in DOMAINS}
        self.groups: dict[str, dict] = {}
        self.abbreviations: dict[str, list[dict]] = {}   # norm abbreviation -> [{expansion, domain, note}]
        self.external_icd: dict[str, str] = {}           # code key -> description (CMS file, optional)
        self.external_strings: list[str] = []
        self.external_codes: list[str] = []
        self.external_desc: dict[str, str] = {}                 # normalized CMS description -> code
        self.external_prefixes: set[str] = set()                # every proper prefix (>= 3 chars) of a CMS code
        self._load()
        self._load_external(Path(external_dir))

    # ---------------------------------------------------------------------------------------------
    def _rows(self, name: str) -> list[dict]:
        p = self.dir / name
        if not p.exists():
            log.warning("vocabulary file missing: %s", p)
            return []
        with open(p, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def _load(self) -> None:
        for r in self._rows("groups.csv"):
            self.groups[r["group"]] = {"display": r["display"], "parent_group": r.get("parent_group") or None,
                                       "note": r.get("note", "")}
        dx = self.domains["dx"]
        rows = self._rows("diagnoses.csv")
        for r in rows:
            c = Concept("dx", r["concept_id"], r["preferred_term"], (r.get("icd10") or "").strip() or None,
                        r["group"], r.get("specificity") or "specific", r.get("grouping_note", ""))
            dx.add(c, _split(r.get("synonyms")), _split(r.get("abbreviations")))
        # canonical concept per code: the first 'specific' row with that code, else the first row
        is_specific: dict[str, bool] = {}
        for r in rows:
            k = icd_key(r.get("icd10"))
            if not k:
                continue
            spec = (r.get("specificity") or "specific") == "specific"
            if k not in dx.codes or (spec and not is_specific[k]):
                dx.codes[k], is_specific[k] = r["concept_id"], spec

        med = self.domains["med"]
        for r in self._rows("meds.csv"):
            ing = r["ingredient"].strip().lower()
            c = Concept("med", ing, ing, (r.get("rxnorm") or "").strip() or None, r["drug_class"],
                        extra={"drug_class": r["drug_class"]})
            med.add(c, _split(r.get("synonyms")), [], _split(r.get("brands")))
            med.add_code(c.code, c.concept_id, canonical=True)

        lab = self.domains["lab"]
        for r in self._rows("labs.csv"):
            syn = _split(r.get("synonyms"))
            loincs = [s for s in syn if re.fullmatch(r"\d{1,7}-\d", s)]
            c = Concept("lab", r["lab_code"], r["preferred_name"], r.get("loinc") or None, None,
                        extra={"contract_unit": r["contract_unit"], "accepted_units": _split(r.get("accepted_units")),
                               "loincs": [r.get("loinc")] + loincs})
            lab.add(c, [s for s in syn if s not in loincs] + [r["lab_code"]], [])
            lab.add_code(r.get("loinc"), c.concept_id, canonical=True)
            for lc in loincs:
                lab.add_code(lc, c.concept_id, canonical=False)

        al = self.domains["allergen"]
        for r in self._rows("allergens.csv"):
            c = Concept("allergen", r["allergen_id"], r["preferred_term"], (r.get("rxnorm") or "").strip() or None,
                        r["allergen_type"], extra={"allergen_type": r["allergen_type"]})
            al.add(c, _split(r.get("synonyms")), [])
            al.add_code(c.code, c.concept_id, canonical=False)

        for r in self._rows("abbreviations.csv"):
            k = norm_text(r["abbreviation"])
            self.abbreviations.setdefault(k, []).append(
                {"abbreviation": r["abbreviation"], "expansion": r["expansion"], "domain": r["domain"],
                 "note": r.get("note", "")})

    def _load_external(self, ext: Path) -> None:
        """CMS ICD-10-CM codes file: lines 'A000    Cholera due to ...' (icd10cm_codes_*.txt) or a TSV."""
        if not ext.exists():
            return
        files = sorted(ext.glob("icd10cm_codes*.tsv")) or sorted(ext.glob("icd10cm_codes_*.txt"))
        if not files:
            return
        path = files[-1]
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.rstrip("\n")
                    parts = line.split("\t", 1) if "\t" in line else line.split(None, 1)
                    if len(parts) != 2:
                        continue
                    code, desc = parts[0].strip().upper(), parts[1].strip()
                    if re.fullmatch(r"[A-Z][0-9][0-9A-Z]{1,5}", code):
                        self.external_icd[code] = desc
            self.external_codes = list(self.external_icd)
            self.external_prefixes = {c[:n] for c in self.external_codes for n in range(3, len(c))}
            self.external_strings = [norm_text(self.external_icd[c]) for c in self.external_codes]
            for c, s in zip(self.external_codes, self.external_strings):
                self.external_desc.setdefault(s, c)
            log.info("loaded %d ICD-10-CM codes from %s", len(self.external_icd), path)
        except OSError as e:  # pragma: no cover
            log.warning("could not read %s: %s", path, e)

    # ---------------------------------------------------------------------------------------------
    def concept(self, domain: str, cid: str | None) -> Concept | None:
        return self.domains[domain].concepts.get(cid) if cid else None

    def ancestors(self, group: str | None) -> list[str]:
        out, g, seen = [], group, set()
        while g and g in self.groups and g not in seen:
            seen.add(g)
            g = self.groups[g]["parent_group"]
            if g:
                out.append(g)
        return out

    def related_groups(self, a: str | None, b: str | None) -> bool:
        """Same group, or one is an ancestor of the other (e.g. liver_decompensation / chronic_liver_disease)."""
        if not a or not b:
            return False
        return a == b or a in self.ancestors(b) or b in self.ancestors(a)

    def group_display(self, group: str | None) -> str | None:
        return self.groups.get(group, {}).get("display") if group else None

    def group_for_code(self, code_key: str) -> tuple[str | None, str]:
        """Group for an ICD code that is not curated: target prefix, else nearest curated code family, else the
        coarse ICD-chapter group. Never uses the optional CMS file. Returns (group | None, how)."""
        t = target_group_for_code(code_key)
        if t:
            return t, "target_prefix"
        dx = self.domains["dx"]
        targets = set(target_groups())
        for n in range(len(code_key) - 1, 2, -1):  # longest curated code prefix (>= 3 chars)
            # targets are defined by their prefixes only, so a family match never yields a target group,
            # and a family whose curated codes disagree is not used (E11.51: not dka, but diabetes)
            fam = {dx.concepts[cid].group for k, cid in dx.codes.items() if k.startswith(code_key[:n])}
            fam -= targets
            if len(fam) == 1:
                return fam.pop(), f"code_family:{code_key[:n]}"
            if len(fam) > 1:
                break
        ch = chapter_group(code_key)
        if ch:
            return ch, "icd_chapter"
        return None, "none"

    def abbreviation_expansions(self, text: str, domain: str) -> list[dict]:
        doms = ABBR_DOMAINS.get(domain, {domain})
        return [a for a in self.abbreviations.get(norm_text(text), []) if a["domain"] in doms]


# Coarse non-target group per ICD-10-CM chapter (all ids exist in groups.csv; never a dx_check target).
_CHAPTERS = [
    ("A00", "B99", "infection_other"), ("C00", "D49", "cancer"), ("D50", "D89", "anemia"),
    ("E00", "E89", "metabolic_other"), ("F01", "F03", "dementia"), ("F10", "F19", "substance_use"),
    ("F04", "F99", "psych"), ("G30", "G31", "dementia"), ("G00", "G99", "neuro_other"),
    ("I00", "I99", "cardiovascular_other"), ("J00", "J99", "respiratory_other"), ("K00", "K95", "digestive_other"),
    ("R00", "R99", "symptom_other"),
]


def chapter_group(code_key: str | None) -> str | None:
    k = (code_key or "")[:3].upper()
    if len(k) < 3:
        return None
    for lo, hi, g in _CHAPTERS:   # first match wins (narrow ranges are listed before wide ones)
        if lo <= k <= hi:
            return g
    return None


@lru_cache(maxsize=200_000)
def group_for_code(icd_code: str | None) -> str:
    """STABLE API (generator, labels, features): ICD-10-CM code -> dx_group, from the curated vocabulary only.

    Order: curated concept with exactly this code -> target prefix (config/diagnosis_targets.yaml) -> curated
    code family (same leading characters) -> coarse ICD-chapter group -> "other". Pure and cached; it never
    reads the optional CMS file, so results are the same with or without the download. Accepts 'I50.9',
    'i509', ' I509 '.
    """
    key = icd_key(icd_code)
    if not key:
        return "other"
    V = get_vocab()
    dx = V.domains["dx"]
    if key in dx.codes:
        return dx.concepts[dx.codes[key]].group
    g, _ = V.group_for_code(key)
    return g or "other"


@lru_cache(maxsize=1)
def get_vocab() -> Vocab:
    return Vocab()


def reload_vocab() -> Vocab:
    get_vocab.cache_clear()
    group_for_code.cache_clear()
    from . import terms
    terms.clear_caches()
    return get_vocab()
