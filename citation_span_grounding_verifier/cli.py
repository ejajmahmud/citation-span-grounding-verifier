"""CLI entrypoint for citation-span-grounding-verifier."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import GroundingError, SourceSpan, verify_citation_grounding


def _demo_payload() -> Dict[str, Any]:
    return {
        "min_lexical_overlap": 0.3,
        "sources": [
            {"cite_id": 1, "doc_id": "perf-doc", "text": "Prompt KV caching cut median latency by 42% and input cost by 60%."},
            {"cite_id": 2, "doc_id": "search-doc", "text": "Hybrid RRF fusion uses k=60 across BM25+ and dense vector rankings."},
        ],
        "answer_text": (
            "Prompt KV caching reduced median latency by 42% [cite:1]. "
            "Hybrid RRF fusion uses k=99 across BM25+ and dense rankings [cite:2]."
        ),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="citation-span-grounding-verifier",
        description="Verify inline [cite:N] claims against source spans for lexical and numeric grounding.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in citation grounding demo")
    parser.add_argument("--input", type=str, help="Path to JSON answer + sources payload")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    try:
        if args.demo:
            payload = _demo_payload()
        elif args.input:
            payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        else:
            parser.error("Provide --input <path> or --demo")
            return 2

        if not isinstance(payload, dict) or not isinstance(payload.get("sources"), list):
            raise GroundingError("Payload must be a JSON object with a 'sources' list")

        sources = [SourceSpan.from_dict(s) for s in payload["sources"]]
        report = verify_citation_grounding(
            answer_text=str(payload.get("answer_text", "")),
            sources=sources,
            min_lexical_overlap=float(payload.get("min_lexical_overlap", 0.3)),
            require_citations=bool(payload.get("require_citations", True)),
        )
    except (OSError, json.JSONDecodeError, GroundingError, ValueError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"grounded={report.grounded_count}/{report.total_claims} flagged={report.flagged_count} "
            f"score={report.grounding_score:.2f}"
        )
        for res in report.results:
            print(f"  [{res.status}] {res.claim_text} -> {res.reason}")
    return 0 if (args.demo or report.flagged_count == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
