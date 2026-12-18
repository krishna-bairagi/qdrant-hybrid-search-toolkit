# Qdrant Hybrid Search Toolkit

[![CI](https://github.com/krishna-bairagi/qdrant-hybrid-search-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/qdrant-hybrid-search-toolkit/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A clean, modular, typed Python toolkit built directly on **`qdrant-client`** for **hybrid dense + sparse BM25 retrieval**, **Qdrant-native RRF & DBSF fusion**, **progressive fallback**, **post-retrieval reranking**, and **offline information retrieval evaluation (`Recall@k`, `Precision@k`, `MRR@k`, `NDCG@k`)**.

Works out of the box with zero API keys via `QdrantClient(":memory:")`, and scales seamlessly to any remote Qdrant cluster with pluggable Gemini or OpenAI dense embedders.

---

## Architecture

```mermaid
flowchart LR
    Docs["Documents (Text + Metadata)"] --> Dense["DenseEmbedder\n(HashedNgram / LocalTfidf / Gemini / OpenAI)"]
    Docs --> Sparse["BM25SparseEncoder\n(Stateful Vocab + IDF + JSON Save/Load)"]

    Dense --> Qdrant[("Qdrant Collection\nNamed Vectors: dense + sparse")]
    Sparse --> Qdrant

    Query["Search Query + Filter"] --> Engine["HybridSearchEngine"]
    Engine -->|"dense / sparse"| Qdrant
    Engine -->|"Prefetch + FusionQuery\n(RRF / Weighted RRF / DBSF)"| Qdrant

    Qdrant --> Fallback{"Hits < min_results?"}
    Fallback -->|"Yes"| Relax["Progressive Fallback\n1. Relax score_threshold\n2. Upgrade mode -> hybrid_rrf\n3. Relax metadata filter"]
    Relax --> Rerank
    Fallback -->|"No"| Rerank["Optional BaseReranker Hook"]

    Rerank --> Resp["SearchResponse\n(Results + Fallback Telemetry)"]
    Engine --> Eval["RetrievalEvaluator\nRecall@k | Precision@k | MRR@k | NDCG@k"]
```

---

## Key Features

- **4 Qdrant-Native Retrieval Modes**: `dense`, `sparse`, `hybrid_rrf` (`Prefetch` + `Fusion.RRF` or weighted `RrfQuery`), and `hybrid_dbsf` (`Prefetch` + `Fusion.DBSF`).
- **Real Stateful BM25 Sparse Encoder**: Tracks corpus vocabulary, document frequencies, and average document length to emit exact Okapi BM25 `qdrant_client.models.SparseVector` instances — with incremental `.update()` and JSON `.save()` / `.load()`. Also supports Qdrant-side `Modifier.IDF` (`use_qdrant_idf=True`).
- **Pluggable Dense Embedders**: Implements a clean `DenseEmbedder` protocol with zero-key deterministic local embedders (`HashedNgramDenseEmbedder`, `LocalTfidfDenseEmbedder`) plus optional `GeminiDenseEmbedder` (`google-genai`) and `OpenAIDenseEmbedder` (`openai`) adapters.
- **Progressive Fallback with Explicit Telemetry**: Automatically relaxes `score_threshold`, upgrades single-modality queries to hybrid, and relaxes strict metadata filters while preserving primary matches first whenever fewer than `min_results` are found — reporting `fallback_triggered`, `fallback_steps`, and `fallback_reason` on `SearchResponse`.
- **Post-Retrieval Reranking Hook**: Plug in any cross-encoder, LLM reranker, or heuristic via `BaseReranker` (includes a deterministic `TokenOverlapReranker`).
- **Exact IR Evaluation Harness**: Computes macro-averaged `Recall@k`, `Precision@k`, `MRR@k`, binary/graded `NDCG@k`, `Hit Rate@k`, and latency across query sets, with `compare_modes()` and Markdown table export.

---

## Benchmark Output

Running `examples/benchmark_demo.py` indexes a 20-document platform engineering & incident runbook corpus into in-memory Qdrant and evaluates 16 mixed queries (exact error codes, morphological/spelling variants, and multi-document conceptual queries) at `k=3`:

```bash
python examples/benchmark_demo.py
```

| Mode | Recall@3 | Precision@3 | MRR@3 | NDCG@3 | Hit Rate@3 | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | 0.9062 | 0.3333 | 0.9062 | 0.9013 | 0.9375 | 0.34 |
| `sparse` | 0.9062 | 0.3542 | 0.9375 | 0.9266 | 0.9375 | 0.26 |
| `hybrid_rrf` | 0.9688 | 0.3750 | 1.0000 | 0.9891 | 1.0000 | 0.46 |
| `hybrid_dbsf` | 0.9688 | 0.3750 | 0.9583 | 0.9579 | 1.0000 | 0.46 |

Both `hybrid_rrf` and `hybrid_dbsf` outperform single-modality `dense` and `sparse` retrieval across every ranking metric, lifting `Recall@3` from `0.9062` to `0.9688` and achieving `1.0000` `Hit Rate@3` and `1.0000` `MRR@3` under RRF.

---

## Installation

```bash
git clone https://github.com/krishna-bairagi/qdrant-hybrid-search-toolkit.git
cd qdrant-hybrid-search-toolkit

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
```

Optional cloud embedding extras:

```bash
# Google Gemini embeddings (google-genai)
uv pip install --python .venv/bin/python -e ".[gemini]"

# OpenAI embeddings (openai)
uv pip install --python .venv/bin/python -e ".[openai]"
```

---

## Quickstart

```python
from qdrant_hybrid import (
    BM25SparseEncoder,
    Document,
    HashedNgramDenseEmbedder,
    HybridSearchEngine,
)

# Zero-config in-memory Qdrant (pass url="http://localhost:6333" for remote Qdrant)
engine = HybridSearchEngine(
    collection_name="knowledge_base",
    dense_embedder=HashedNgramDenseEmbedder(dimension=384),
    sparse_encoder=BM25SparseEncoder(k1=1.5, b=0.75),
)

engine.ingest(
    [
        Document(
            id="runbook-429",
            title="ERR-429-QUOTA Rate Limit Exhaustion",
            text="Apply exponential backoff and jitter when API gateway returns ERR-429-QUOTA.",
            metadata={"domain": "incident", "severity": "sev2"},
        ),
        Document(
            id="qdrant-rrf",
            title="Qdrant Hybrid Fusion",
            text="Combine dense embeddings and BM25 sparse vectors with RRF or DBSF fusion.",
            metadata={"domain": "search", "severity": "info"},
        ),
    ]
)

response = engine.search(
    "ERR-429-QUOTA backoff strategy",
    mode="hybrid_rrf",  # "dense" | "sparse" | "hybrid_rrf" | "hybrid_dbsf"
    limit=5,
)
for hit in response.results:
    print(f"#{hit.rank} [{hit.id}] score={hit.score:.4f} — {hit.title}")
```

---

## API Guide

### 1. Metadata Filtering & Progressive Fallback

Filter using either native `qdrant_client.models.Filter` or a convenient metadata dictionary. When `min_results` is set and `enable_fallback=True`, `HybridSearchEngine` progressively relaxes constraints and returns full telemetry:

```python
from qdrant_client import models

response = engine.search(
    "ERR-429-QUOTA gateway throttling",
    mode="sparse",
    limit=3,
    query_filter=models.Filter(
        must=[models.FieldCondition(key="domain", match=models.MatchValue(value="security"))]
    ),
    min_results=3,
    enable_fallback=True,
)

print(response.fallback_triggered)  # True
print(response.effective_mode)      # "hybrid_rrf"
print(response.fallback_steps)      # ["switched_mode:sparse->hybrid_rrf", "relaxed_metadata_filter"]
print(response.fallback_reason)
```

### 2. Persisting BM25 Vocabulary & IDF Statistics

```python
encoder = BM25SparseEncoder(k1=1.5, b=0.75).fit(["doc one ...", "doc two ..."])
encoder.save("artifacts/bm25_state.json")

restored = BM25SparseEncoder.load("artifacts/bm25_state.json")
```

### 3. Custom Post-Retrieval Reranker

```python
from qdrant_hybrid import BaseReranker, SearchResult


class MetadataBoostReranker(BaseReranker):
    def rerank(
        self, query: str, results: list[SearchResult], *, top_k: int | None = None
    ) -> list[SearchResult]:
        rescored = [
            r.model_copy(
                update={"score": r.score * (1.25 if r.metadata.get("severity") == "sev1" else 1.0)}
            )
            for r in results
        ]
        rescored.sort(key=lambda r: r.score, reverse=True)
        return rescored[:top_k] if top_k is not None else rescored


response = engine.search("database outage", mode="hybrid_dbsf", reranker=MetadataBoostReranker())
```

### 4. Side-by-Side Retrieval Evaluation

```python
from qdrant_hybrid import EvalQuery, RetrievalEvaluator

evaluator = RetrievalEvaluator(engine)
queries = [
    EvalQuery(query="ERR-429-QUOTA", relevant_ids={"runbook-429"}),
    EvalQuery(
        query="hybrid dense sparse fusion",
        relevance_grades={"qdrant-rrf": 2.0},
    ),
]

comparison = evaluator.compare_modes(queries, k=3)
print(evaluator.format_markdown_table(comparison))
```

### 5. Connecting to Remote Qdrant + Cloud Embedders

```python
from qdrant_hybrid import GeminiDenseEmbedder, HybridSearchEngine

engine = HybridSearchEngine(
    collection_name="prod_docs",
    url="https://your-cluster.cloud.qdrant.io",
    api_key="your-qdrant-api-key",
    dense_embedder=GeminiDenseEmbedder(model="gemini-embedding-001", dimension=768),
    use_qdrant_idf=True,  # Delegate IDF scaling directly to Qdrant SparseVectorParams
)
```

---

## Development & Testing

```bash
# Install with dev tools
uv pip install --python .venv/bin/python -e . pytest ruff

# Run full test suite against in-memory Qdrant
.venv/bin/pytest -v

# Lint code
.venv/bin/ruff check src tests examples

# Run end-to-end benchmark demo
.venv/bin/python examples/benchmark_demo.py
```

---

## License

MIT License — Copyright (c) 2026 Krishna Bairagi. See [LICENSE](LICENSE).
