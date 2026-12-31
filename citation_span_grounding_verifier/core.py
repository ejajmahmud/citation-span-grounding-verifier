"""Core lexical, numeric, and swapped-index verification for inline [cite:N] RAG claims."""
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

CITE_TAG_RE = re.compile(r"\[cite:(\d+)\]", re.IGNORECASE)
NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])(\$?\d+(?:,\d{3})*(?:\.\d+)?(?:%|ms|s|kb|mb|gb|k|m|b)?)(?![A-Za-z0-9_%])",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"[A-Za-z0-9_]+")
STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "in",
        "on", "at", "for", "with", "by", "and", "or", "that", "this", "it", "as", "from",
    }
)


class GroundingError(ValueError):
    """Raised when source spans or grounding verification parameters are invalid."""


@dataclass(frozen=True)
class SourceSpan:
    """Retrieved source span indexed by integer citation ID."""

    cite_id: int
    text: str
    doc_id: str = "source"

    def __post_init__(self) -> None:
        if isinstance(self.cite_id, bool) or not isinstance(self.cite_id, int) or self.cite_id < 1:
            raise GroundingError("SourceSpan cite_id must be an integer >= 1")
        if not isinstance(self.text, str) or not self.text.strip():
            raise GroundingError(f"SourceSpan {self.cite_id} text must be non-empty")

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "SourceSpan":
        if not isinstance(payload, dict):
            raise GroundingError("Each source must be a JSON object")
        return cls(
            cite_id=int(payload["cite_id"]),
            text=str(payload.get("text", "")),
            doc_id=str(payload.get("doc_id", "source")),
        )


@dataclass(frozen=True)
class ClaimGroundingResult:
    """Verification result for one claim sentence in the generated answer."""

    claim_text: str
    cited_ids: Tuple[int, ...]
    status: str  # grounded | numeric_mismatch | swapped_citation | weak_support | invalid_index | ungrounded
    lexical_overlap: float
    best_source_id: Optional[int]
    best_source_overlap: float
    numeric_matches: Tuple[str, ...]
    numeric_mismatches: Tuple[str, ...]
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "claim_text": self.claim_text,
            "cited_ids": list(self.cited_ids),
            "status": self.status,
            "lexical_overlap": round(self.lexical_overlap, 4),
            "best_source_id": self.best_source_id,
            "best_source_overlap": round(self.best_source_overlap, 4),
            "numeric_matches": list(self.numeric_matches),
            "numeric_mismatches": list(self.numeric_mismatches),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GroundingReport:
    """Aggregated citation grounding audit across an entire LLM response."""

    total_claims: int
    grounded_count: int
    flagged_count: int
    grounding_score: float
    results: Tuple[ClaimGroundingResult, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_claims": self.total_claims,
            "grounded_count": self.grounded_count,
            "flagged_count": self.flagged_count,
            "grounding_score": round(self.grounding_score, 4),
            "results": [r.to_dict() for r in self.results],
        }


def extract_citations(text: str) -> List[int]:
    """Extract ordered unique integer citation indices from [cite:N] tags."""
    return list(dict.fromkeys(int(m.group(1)) for m in CITE_TAG_RE.finditer(text)))


def extract_numbers(text: str) -> List[str]:
    """Extract normalized numeric/unit literals for strict factual checking."""
    cleaned = CITE_TAG_RE.sub("", text)
    nums: List[str] = []
    for m in NUMBER_RE.finditer(cleaned):
        val = m.group(1).replace(",", "").lower()
        nums.append(val)
    return list(dict.fromkeys(nums))


def _content_tokens(text: str) -> Set[str]:
    stripped = CITE_TAG_RE.sub("", text)
    tokens: Set[str] = set()
    for raw in WORD_RE.findall(stripped.lower()):
        if raw in STOPWORDS or len(raw) <= 1:
            continue
        # Light suffix normalization for plural/tense matching.
        stem = raw[:-1] if (len(raw) > 4 and raw.endswith("s")) else raw
        tokens.add(stem)
    return tokens


def _overlap_ratio(claim_tokens: Set[str], source_tokens: Set[str]) -> float:
    if not claim_tokens:
        return 0.0
    return len(claim_tokens & source_tokens) / float(len(claim_tokens))


def _split_claims(answer_text: str) -> List[str]:
    # Split on sentence boundary punctuation followed by whitespace, keeping [cite:N] attached.
    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", answer_text.strip())
    return [p.strip() for p in raw_parts if p and p.strip()]


def verify_citation_grounding(
    answer_text: str,
    sources: Sequence[SourceSpan],
    min_lexical_overlap: float = 0.3,
    require_citations: bool = True,
    swap_margin: float = 0.2,
) -> GroundingReport:
    """Verify inline [cite:N] claims against source spans for lexical, numeric, and index accuracy."""
    if not isinstance(answer_text, str) or not answer_text.strip():
        raise GroundingError("answer_text must be a non-empty string")
    if not (0.0 <= min_lexical_overlap <= 1.0):
        raise GroundingError("min_lexical_overlap must be in [0.0, 1.0]")
    if not (0.0 <= swap_margin <= 1.0):
        raise GroundingError("swap_margin must be in [0.0, 1.0]")

    source_map: Dict[int, SourceSpan] = {}
    for s in sources:
        if s.cite_id in source_map:
            raise GroundingError(f"Duplicate SourceSpan cite_id {s.cite_id}")
        source_map[s.cite_id] = s

    if not source_map:
        raise GroundingError("At least one SourceSpan is required")

    source_tokens_map = {cid: _content_tokens(sp.text) for cid, sp in source_map.items()}
    source_nums_map = {cid: set(extract_numbers(sp.text)) for cid, sp in source_map.items()}

    claims = _split_claims(answer_text)
    results: List[ClaimGroundingResult] = []
    grounded_count = 0

    for claim in claims:
        cited = extract_citations(claim)
        claim_toks = _content_tokens(claim)
        claim_nums = extract_numbers(claim)

        # Find best matching source across the whole retrieved set for swap diagnostics.
        best_id: Optional[int] = None
        best_ov = -1.0
        for cid, s_toks in source_tokens_map.items():
            ov = _overlap_ratio(claim_toks, s_toks)
            if ov > best_ov:
                best_ov = ov
                best_id = cid

        if not cited:
            if not require_citations:
                grounded_count += 1
                results.append(
                    ClaimGroundingResult(
                        claim_text=claim,
                        cited_ids=(),
                        status="grounded",
                        lexical_overlap=max(0.0, best_ov),
                        best_source_id=best_id,
                        best_source_overlap=max(0.0, best_ov),
                        numeric_matches=(),
                        numeric_mismatches=(),
                        reason="Citations not required for claim.",
                    )
                )
            else:
                results.append(
                    ClaimGroundingResult(
                        claim_text=claim,
                        cited_ids=(),
                        status="ungrounded",
                        lexical_overlap=0.0,
                        best_source_id=best_id,
                        best_source_overlap=max(0.0, best_ov),
                        numeric_matches=(),
                        numeric_mismatches=tuple(claim_nums),
                        reason="Claim lacks any [cite:N] citation tag.",
                    )
                )
            continue

        invalid_ids = [cid for cid in cited if cid not in source_map]
        if invalid_ids:
            results.append(
                ClaimGroundingResult(
                    claim_text=claim,
                    cited_ids=tuple(cited),
                    status="invalid_index",
                    lexical_overlap=0.0,
                    best_source_id=best_id,
                    best_source_overlap=max(0.0, best_ov),
                    numeric_matches=(),
                    numeric_mismatches=tuple(claim_nums),
                    reason=f"Citation index {invalid_ids} not present in source spans.",
                )
            )
            continue

        combined_src_toks: Set[str] = set()
        combined_src_nums: Set[str] = set()
        for cid in cited:
            combined_src_toks |= source_tokens_map[cid]
            combined_src_nums |= source_nums_map[cid]

        cited_ov = _overlap_ratio(claim_toks, combined_src_toks)
        num_matches = tuple(n for n in claim_nums if n in combined_src_nums)
        num_mismatches = tuple(n for n in claim_nums if n not in combined_src_nums)

        if num_mismatches:
            results.append(
                ClaimGroundingResult(
                    claim_text=claim,
                    cited_ids=tuple(cited),
                    status="numeric_mismatch",
                    lexical_overlap=cited_ov,
                    best_source_id=best_id,
                    best_source_overlap=max(0.0, best_ov),
                    numeric_matches=num_matches,
                    numeric_mismatches=num_mismatches,
                    reason=f"Claim numbers {list(num_mismatches)} absent from cited span(s) {cited}.",
                )
            )
        elif best_id is not None and best_id not in cited and (best_ov - cited_ov) >= swap_margin:
            results.append(
                ClaimGroundingResult(
                    claim_text=claim,
                    cited_ids=tuple(cited),
                    status="swapped_citation",
                    lexical_overlap=cited_ov,
                    best_source_id=best_id,
                    best_source_overlap=best_ov,
                    numeric_matches=num_matches,
                    numeric_mismatches=(),
                    reason=f"Claim matches [cite:{best_id}] ({best_ov:.2f}) better than cited {cited} ({cited_ov:.2f}).",
                )
            )
        elif cited_ov < min_lexical_overlap:
            results.append(
                ClaimGroundingResult(
                    claim_text=claim,
                    cited_ids=tuple(cited),
                    status="weak_support",
                    lexical_overlap=cited_ov,
                    best_source_id=best_id,
                    best_source_overlap=max(0.0, best_ov),
                    numeric_matches=num_matches,
                    numeric_mismatches=(),
                    reason=f"Lexical overlap {cited_ov:.2f} below min_lexical_overlap {min_lexical_overlap:.2f}.",
                )
            )
        else:
            grounded_count += 1
            results.append(
                ClaimGroundingResult(
                    claim_text=claim,
                    cited_ids=tuple(cited),
                    status="grounded",
                    lexical_overlap=cited_ov,
                    best_source_id=best_id,
                    best_source_overlap=max(0.0, best_ov),
                    numeric_matches=num_matches,
                    numeric_mismatches=(),
                    reason="Claim lexically and numerically supported by cited span(s).",
                )
            )

    total = len(results)
    flagged = total - grounded_count
    score = (grounded_count / float(total)) if total > 0 else 1.0

    return GroundingReport(
        total_claims=total,
        grounded_count=grounded_count,
        flagged_count=flagged,
        grounding_score=score,
        results=tuple(results),
    )
