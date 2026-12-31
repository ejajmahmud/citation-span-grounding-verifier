"""Verify inline [cite:N] LLM claims against retrieved source spans lexically and numerically."""
from .core import (
    ClaimGroundingResult,
    GroundingError,
    GroundingReport,
    SourceSpan,
    extract_citations,
    extract_numbers,
    verify_citation_grounding,
)

__version__ = "0.1.0"
__all__ = [
    "ClaimGroundingResult",
    "GroundingError",
    "GroundingReport",
    "SourceSpan",
    "extract_citations",
    "extract_numbers",
    "verify_citation_grounding",
]
