"""Data-quality layer: ``clean(tables, strict) -> (tables, QualityReport)``."""
from .clean import clean
from .report import QualityReport
from .rules import ISSUES, PHYSIO_RANGES

__all__ = ["clean", "QualityReport", "ISSUES", "PHYSIO_RANGES"]
