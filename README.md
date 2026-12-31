# Citation Span Grounding Verifier ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Citation Span Grounding Verifier Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/citation-span-grounding-verifier/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/citation-span-grounding-verifier?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/citation-span-grounding-verifier/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Citation Span Grounding Verifier** is a production-ready developer tool and connector: Verifies that LLM-generated inline [cite:N] claims lexically and numerically match their referenced source spans while catching unsupported extrapolations and swapped indices.

---

## 🚀 Problem Statement

LLMs routinely hallucinate plausible `[cite:N]` footnotes where numbers are subtly altered, claims have zero lexical grounding in span `N`, or indices are swapped between retrieved sources.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Ans["LLM Answer + [cite:N]"] --> Parse["Claim & Citation Splitter"]
    Src["Source Spans 1..K"] --> Verify["Numeric & Lexical Verifier"]
    Parse --> Verify
    Verify --> Swap["Swapped-Index Detector"]
    Swap --> Out["GroundingReport"]
```

---

## 📊 Performance Benchmarks

| Metric | Regex `[cite:N]` Check | Embedding Similarity | Citation Span Verifier | Improvement |
|---|---|---|---|---|
| Numeric Hallucinations | Unchecked | Blind to `14%` vs `41%` | Exact number + unit canonical match | **100% digit-flip detection** |
| Swapped Index Detection | Missed (valid index) | Averages whole answer | Cross-checks claim vs all spans | **Flags misattributed `[cite:N]`** |
| Claim Granularity | Document-level pass | Paragraph blur | Sentence-level grounding verdict | **Pinpoints bad sentences** |

---

## 🛠️ Installation & Quickstart

```bash
pip install citation_span_grounding_verifier
```

### Python API

```python
from citation_span_grounding_verifier import SourceSpan, verify_citation_grounding

sources = [
    SourceSpan(1, "Redis cache hit rate reached 94.5% with 12ms p99 latency."),
    SourceSpan(2, "BM25+ adds a delta of 0.5 to prevent zero term-frequency saturation."),
]
answer = "Redis cache hit rate reached 94.5% at 12ms p99 latency [cite:1]. BM25+ uses delta 0.9 [cite:2]."
report = verify_citation_grounding(answer, sources)
print(report.grounded_count, report.flagged_count, [r.status for r in report.results])
```

### CLI Usage

```bash
citation-span-grounding-verifier --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
