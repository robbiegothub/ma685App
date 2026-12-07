"""Normalization layer: raw extracts and RN input -> contract tables + provenance (docs/raw_sources.md).

Public API (other modules code against these names):
    Match, match_term(text, domain), search_vocab(q, domain, limit=10)
    match_category(field, value), parse_acuity(value)
    parse_date(value, fmt=None, hint=None), infer_column_format(values), parse_column(values)
    parse_value(raw), convert(kind, code, value, unit), split_bp(raw)
    suggest_column_map(raw_dir), write_column_map_proposals(raw_dir, path), load_column_map(path), ColumnMapError
    normalize_extract(raw_dir, column_map, date_format_hint=None) -> NormalizedLoad
    apply_review_decisions(provenance, path)
    normalize_record(entry, check_time, date_format_hint=None) -> NormalizedRecord
    preview(req) -> dict (NormalizePreviewResponse shape)
    score_against_truth(load, truth_dir) -> dict
"""
from .categories import match_category, parse_acuity
from .columns import (ColumnMap, ColumnMapError, load_column_map, suggest_column_map,
                      write_column_map_proposals)
from .dates import infer_column_format, parse_column, parse_date
from .extract import NormalizedLoad, normalize_extract
from .provenance import apply_review_decisions, build_review_queue
from .record import NormalizedRecord, normalize_record, preview
from .report import NormalizationReport
from .score import score_against_truth
from .terms import Match, match_term, search_vocab
from .values import convert, parse_value, split_bp
from .vocab import get_vocab, reload_vocab


def warm_up() -> None:
    """Load the vocabularies (and the optional CMS ICD-10-CM file) and prime the matchers. Call once at API
    start-up so the first normalize_record() is as fast as the rest (~30 ms instead of ~1 s)."""
    get_vocab()
    match_term("chf", "dx")
    match_term("lasix", "med")
    match_term("wbc", "lab")
    match_term("pcn", "allergen")
    search_vocab("chf", "dx")
    match_category("encounters.chief_complaint", "chest pain")


__all__ = [
    "Match", "match_term", "search_vocab", "match_category", "parse_acuity",
    "parse_date", "infer_column_format", "parse_column", "parse_value", "convert", "split_bp",
    "suggest_column_map", "write_column_map_proposals", "load_column_map", "ColumnMap", "ColumnMapError",
    "normalize_extract", "NormalizedLoad", "NormalizationReport", "apply_review_decisions", "build_review_queue",
    "normalize_record", "NormalizedRecord", "preview", "score_against_truth", "get_vocab", "reload_vocab", "warm_up",
]
