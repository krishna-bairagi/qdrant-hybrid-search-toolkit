"""Integration tests for HybridSearchEngine running against real QdrantClient(':memory:')."""

from __future__ import annotations

import pytest
from qdrant_client import models

from qdrant_hybrid import (
    BaseReranker,
    BM25SparseEncoder,
    Document,
    HashedNgramDenseEmbedder,
    HybridSearchEngine,
    LocalTfidfDenseEmbedder,
    SearchResult,
    TokenOverlapReranker,
)


@pytest.fixture()
def sample_docs() -> list[Document]:
    return [
        Document(
            id="doc-1",
            title="Qdrant Hybrid Search",
            text="Combine dense embeddings with BM25 sparse vectors using RRF and DBSF fusion.",
            metadata={"category": "search", "env": "prod", "priority": 1},
        ),
        Document(
            id="doc-2",
            title="Error Code ERR-429-RATE",
            text="Rate limit exceeded ERR-429-RATE on API gateway; apply exponential backoff.",
            metadata={"category": "incident", "env": "prod", "priority": 1},
        ),
        Document(
            id="doc-3",
            title="Postgres Connection Pooling",
            text="PgBouncer transaction pooling avoids connection exhaustion in PostgreSQL.",
            metadata={"category": "database", "env": "prod", "priority": 2},
        ),
        Document(
            id="doc-4",
            title="Kubernetes OOMKilled Exit 137",
            text="Container memory limits triggered OOMKilled status 137 in Kubernetes pods.",
            metadata={"category": "infra", "env": "staging", "priority": 3},
        ),
        Document(
            id="doc-5",
            title="JWT Key Rotation Guide",
            text="Rotate RS256 signing keys safely with overlapping JWKS cache windows.",
            metadata={"category": "security", "env": "prod", "priority": 1},
        ),
    ]


@pytest.fixture()
def engine(sample_docs: list[Document]) -> HybridSearchEngine:
    eng = HybridSearchEngine(
        collection_name="test_hybrid",
        dense_embedder=HashedNgramDenseEmbedder(dimension=256),
        sparse_encoder=BM25SparseEncoder(),
    )
    count = eng.ingest(sample_docs, batch_size=2)
    assert count == len(sample_docs)
    return eng


def test_ingest_and_collection_count(engine: HybridSearchEngine) -> None:
    assert engine.count() == 5


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid_rrf", "hybrid_dbsf"])
def test_all_four_retrieval_modes_return_relevant_top_hit(
    engine: HybridSearchEngine, mode: str
) -> None:
    response = engine.search("ERR-429-RATE gateway backoff", mode=mode, limit=3)  # type: ignore[arg-type]
    assert response.mode == mode
    assert response.effective_mode == mode
    assert response.fallback_triggered is False
    assert len(response.results) >= 1
    assert response.results[0].id == "doc-2"
    assert response.results[0].rank == 1
    assert response.results[0].metadata["category"] == "incident"


def test_weighted_rrf_search_supported(engine: HybridSearchEngine) -> None:
    response = engine.search(
        "Qdrant RRF DBSF hybrid vectors",
        mode="hybrid_rrf",
        limit=3,
        rrf_k=60,
        rrf_weights=(0.6, 0.4),
    )
    assert len(response.results) == 3
    assert response.results[0].id == "doc-1"


def test_qdrant_native_modifier_idf_mode(sample_docs: list[Document]) -> None:
    eng = HybridSearchEngine(
        collection_name="test_native_idf",
        use_qdrant_idf=True,
    )
    eng.ingest(sample_docs)
    response = eng.search("PgBouncer PostgreSQL pooling", mode="sparse", limit=2)
    assert len(response.results) >= 1
    assert response.results[0].id == "doc-3"


def test_metadata_filtering_with_qdrant_filter_and_dict(engine: HybridSearchEngine) -> None:
    native_filter = models.Filter(
        must=[
            models.FieldCondition(key="category", match=models.MatchValue(value="database")),
        ]
    )
    resp_native = engine.search(
        "Qdrant hybrid vectors",
        mode="hybrid_rrf",
        limit=5,
        query_filter=native_filter,
    )
    assert len(resp_native.results) == 1
    assert resp_native.results[0].id == "doc-3"
    assert resp_native.results[0].metadata["category"] == "database"

    resp_dict = engine.search(
        "rotation keys or memory limits",
        mode="hybrid_rrf",
        limit=5,
        query_filter={"category": ["security", "infra"]},
    )
    returned_categories = {r.metadata["category"] for r in resp_dict.results}
    assert returned_categories.issubset({"security", "infra"})
    assert len(resp_dict.results) == 2


def test_progressive_fallback_relaxes_strict_filter_and_reports_telemetry(
    engine: HybridSearchEngine,
) -> None:
    # Only 1 document matches category='security', but we request min_results=3
    response = engine.search(
        "ERR-429-RATE api gateway",
        mode="sparse",
        limit=3,
        query_filter={"category": "security"},
        min_results=3,
        enable_fallback=True,
    )
    assert response.fallback_triggered is True
    assert response.fallback_reason is not None
    assert "relaxed_metadata_filter" in response.fallback_steps
    assert response.effective_mode == "hybrid_rrf"
    assert len(response.results) == 3
    assert [r.rank for r in response.results] == [1, 2, 3]
    # Backfilled results should now include the exact ERR-429-RATE match
    assert "doc-2" in {r.id for r in response.results}


def test_progressive_fallback_relaxes_score_threshold(engine: HybridSearchEngine) -> None:
    # Impossibly high score threshold forces score threshold relaxation
    response = engine.search(
        "Qdrant hybrid RRF",
        mode="dense",
        limit=2,
        score_threshold=0.999999,
        min_results=2,
        enable_fallback=True,
    )
    assert response.fallback_triggered is True
    assert "relaxed_score_threshold" in response.fallback_steps
    assert len(response.results) == 2


def test_fallback_disabled_preserves_strict_empty_result(engine: HybridSearchEngine) -> None:
    response = engine.search(
        "totallyunknownquerytokenxyz",
        mode="sparse",
        limit=3,
        min_results=2,
        enable_fallback=False,
    )
    assert response.fallback_triggered is False
    assert response.fallback_steps == []
    assert response.results == []


def test_custom_reranker_hook_reorders_results(engine: HybridSearchEngine) -> None:
    class BoostDocIdReranker(BaseReranker):
        def __init__(self, target_id: str) -> None:
            self.target_id = target_id

        def rerank(
            self,
            query: str,
            results: list[SearchResult],
            *,
            top_k: int | None = None,
        ) -> list[SearchResult]:
            boosted = [
                r.model_copy(update={"score": 99.0 if r.id == self.target_id else r.score})
                for r in results
            ]
            boosted.sort(key=lambda r: r.score, reverse=True)
            return boosted[:top_k] if top_k is not None else boosted

    response = engine.search(
        "Qdrant hybrid search",
        mode="hybrid_rrf",
        limit=3,
        rerank_candidates=5,
        reranker=BoostDocIdReranker("doc-5"),
    )
    assert response.reranked is True
    assert len(response.results) == 3
    assert response.results[0].id == "doc-5"
    assert response.results[0].rank == 1


def test_builtin_token_overlap_reranker_and_local_tfidf_embedder(
    sample_docs: list[Document],
) -> None:
    eng = HybridSearchEngine(
        collection_name="test_tfidf_rerank",
        dense_embedder=LocalTfidfDenseEmbedder(dimension=32),
        reranker=TokenOverlapReranker(),
    )
    eng.ingest(sample_docs)
    response = eng.search("Kubernetes OOMKilled exit 137", mode="hybrid_dbsf", limit=3)
    assert response.reranked is True
    assert response.results[0].id == "doc-4"
