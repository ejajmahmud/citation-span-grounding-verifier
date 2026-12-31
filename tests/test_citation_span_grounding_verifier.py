import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from citation_span_grounding_verifier import (
    GroundingError,
    SourceSpan,
    extract_citations,
    extract_numbers,
    verify_citation_grounding,
)
from citation_span_grounding_verifier.cli import main


class TestCitationSpanGroundingVerifier(unittest.TestCase):
    def test_grounded_claims_pass(self):
        sources = [
            SourceSpan(1, "KV cache prefixes achieved 88.5% hit rate across 1200 requests."),
            SourceSpan(2, "Chunker preserves fenced code blocks and tables."),
        ]
        answer = "KV cache prefixes achieved 88.5% hit rate across 1200 requests [cite:1]. The chunker preserves tables [cite:2]."
        report = verify_citation_grounding(answer, sources)
        self.assertEqual(report.grounded_count, 2)
        self.assertEqual(report.flagged_count, 0)
        self.assertEqual(report.grounding_score, 1.0)

    def test_detects_numeric_mismatch(self):
        sources = [SourceSpan(1, "System throughput reached 1400 req/s with 15ms latency.")]
        answer = "System throughput reached 4100 req/s with 15ms latency [cite:1]."
        report = verify_citation_grounding(answer, sources)
        self.assertEqual(report.results[0].status, "numeric_mismatch")
        self.assertIn("4100", report.results[0].numeric_mismatches)

    def test_detects_swapped_citation_index(self):
        sources = [
            SourceSpan(1, "PostgreSQL vacuum reclaims dead tuples in heap pages."),
            SourceSpan(2, "Redis cluster uses 16384 hash slots for sharding keys."),
        ]
        answer = "Redis cluster uses 16384 hash slots for sharding keys [cite:1]."
        # Note: numeric check triggers first if 16384 missing from span 1; test pure lexical swap.
        answer_lex = "PostgreSQL vacuum reclaims dead tuples in heap pages [cite:2]."
        report = verify_citation_grounding(answer_lex, sources, swap_margin=0.2)
        self.assertEqual(report.results[0].status, "swapped_citation")
        self.assertEqual(report.results[0].best_source_id, 1)

    def test_detects_ungrounded_and_invalid_index(self):
        sources = [SourceSpan(1, "BM25+ normalizes document length.")]
        answer = "Uncited claim here. Bad citation index [cite:9]."
        report = verify_citation_grounding(answer, sources)
        self.assertEqual([r.status for r in report.results], ["ungrounded", "invalid_index"])

    def test_helpers_and_validation_errors(self):
        self.assertEqual(extract_citations("A [cite:2] B [cite:1] C [cite:2]"), [2, 1])
        self.assertEqual(extract_numbers("Saved $1,200 or 45% in 12ms [cite:1]"), ["$1200", "45%", "12ms"])
        with self.assertRaises(GroundingError):
            SourceSpan(0, "invalid id")
        with self.assertRaises(GroundingError):
            verify_citation_grounding("", [SourceSpan(1, "ok")])

    def test_cli_demo_and_input_file(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        demo = json.loads(buf.getvalue())
        self.assertEqual(demo["grounded_count"], 1)
        self.assertEqual(demo["flagged_count"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ground.json"
            p.write_text(
                json.dumps(
                    {
                        "sources": [{"cite_id": 1, "text": "Token budget is 4096 tokens."}],
                        "answer_text": "Token budget is 4096 tokens [cite:1].",
                    }
                ),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(out.getvalue())["grounding_score"], 1.0)
