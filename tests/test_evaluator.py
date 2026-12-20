"""Unit and integration tests for IR evaluation metrics and multi-mode comparison."""

from __future__ import annotations

import math

import pytest

from qdrant_hybrid import (
    Document,
    EvalQuery,
    HybridSearchEngine,
    RetrievalEvaluator,
    average_precision_at_k,
    dcg_at_k,
    format_comparison_table,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_exact_recall_and_precision_at_k() -> None:
    retrieved = ["d1", "d2", "d3", "d4", "d5"]
    relevant = {"d2", "d4", "d9"}

    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(2 / 3)
    assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(1 / 3)
    assert precision_at_k(retrieved, relevant, k=5) == pytest.approx(2 / 5)

    # Deduplication safeguard: repeated IDs in retrieved should not inflate metrics
    assert recall_at_k(["d2", "d2", "d2"], relevant, k=3) == pytest.approx(1 / 3)
    assert precision_at_k(["d2", "d2", "d2"], relevant, k=3) == pytest.approx(1 / 3)


def test_exact_mrr_at_k() -> None:
    relevant = {"d3", "d5"}
    assert mrr_at_k(["d3", "d1", "d2"], relevant, k=3) == pytest.approx(1.0)
    assert mrr_at_k(["d1", "d3", "d5"], relevant, k=3) == pytest.approx(0.5)
    assert mrr_at_k(["d1", "d2", "d3"], relevant, k=3) == pytest.approx(1 / 3)
    assert mrr_at_k(["d1", "d2", "d4"], relevant, k=3) == pytest.approx(0.0)


def test_exact_average_precision_at_k() -> None:
    relevant = {"d2", "d4"}
    # Hits at ranks 2 (P@2=1/2) and 4 (P@4=2/4) -> AP@4 = (0.5 + 0.5) / 2 = 0.5
    assert average_precision_at_k(["d1", "d2", "d3", "d4"], relevant, k=4) == pytest.approx(0.5)
    # Perfect ranking -> 1.0
    assert average_precision_at_k(["d2", "d4", "d1"], relevant, k=3) == pytest.approx(1.0)
    # Deduplication safeguard & edge cases
    assert average_precision_at_k(["d2", "d2", "d4"], relevant, k=3) == pytest.approx(1.0)
    assert average_precision_at_k(["d1", "d3"], relevant, k=3) == pytest.approx(0.0)
    assert average_precision_at_k(["d2"], set(), k=3) == pytest.approx(0.0)
    assert average_precision_at_k(["d2"], relevant, k=0) == pytest.approx(0.0)


def test_exact_binary_and_graded_ndcg_at_k() -> None:
    # Binary relevance: relevant={d2, d3}, retrieved=[d1, d2, d3]
    # DCG@3  = 0 + 1/log2(3) + 1/log2(4)
    # IDCG@3 = 1/log2(2) + 1/log2(3)
    expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(4))
    expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
    assert ndcg_at_k(["d1", "d2", "d3"], {"d2", "d3"}, k=3) == pytest.approx(
        expected_dcg / expected_idcg
    )

    # Perfect ranking yields 1.0
    assert ndcg_at_k(["d2", "d3", "d1"], {"d2", "d3"}, k=3) == pytest.approx(1.0)

    # Graded relevance: gains are (2^rel - 1) / log2(rank + 1)
    grades = {"d1": 3.0, "d2": 1.0}
    # Retrieved [d2, d1]: DCG = (2^1 - 1)/log2(2) + (2^3 - 1)/log2(3) = 1 + 7/log2(3)
    # Ideal     [d1, d2]: IDCG = (2^3 - 1)/log2(2) + (2^1 - 1)/log2(3) = 7 + 1/log2(3)
    dcg_val = 1.0 + 7.0 / math.log2(3)
    idcg_val = 7.0 + 1.0 / math.log2(3)
    assert dcg_at_k(["d2", "d1"], grades, k=2) == pytest.approx(dcg_val)
    assert ndcg_at_k(["d2", "d1"], grades, k=2) == pytest.approx(dcg_val / idcg_val)


def test_eval_query_validation() -> None:
    with pytest.raises(ValueError, match="at least one relevant"):
        EvalQuery(query="empty relevance")

    q = EvalQuery(query="graded", relevance_grades={"d1": 2.0, "d2": 0.0})
    assert q.relevant_ids == {"d1"}
    assert q.get_relevance_grades()["d1"] == 2.0


def test_evaluator_compare_modes_and_markdown_table() -> None:
    engine = HybridSearchEngine(collection_name="eval_test")
    engine.ingest(
        [
            Document(
                id="d-rrf",
                title="Reciprocal Rank Fusion",
                text="Qdrant hybrid RRF and DBSF fuse dense and sparse retrieval lists.",
            ),
            Document(
                id="d-err",
                title="Incident ERR-503-POOL",
                text="ERR-503-POOL happens when PgBouncer database pool runs out of connections.",
            ),
            Document(
                id="d-k8s",
                title="Kubernetes HPA Autoscaling",
                text="Scale stateless pods horizontally with custom Prometheus metrics.",
            ),
        ]
    )
    queries = [
        EvalQuery(query="Qdrant hybrid RRF DBSF", relevant_ids={"d-rrf"}),
        EvalQuery(query="ERR-503-POOL pgbouncer", relevant_ids={"d-err"}),
        EvalQuery(query="Kubernetes horizontal pod autoscaling", relevant_ids={"d-k8s"}),
    ]

    evaluator = RetrievalEvaluator(engine)
    results = evaluator.compare_modes(queries, k=3)
    assert set(results.keys()) == {"dense", "sparse", "hybrid_rrf", "hybrid_dbsf"}

    for mode, metrics in results.items():
        assert metrics.mode == mode
        assert metrics.k == 3
        assert metrics.num_queries == 3
        assert 0.0 <= metrics.recall_at_k <= 1.0
        assert 0.0 <= metrics.mrr_at_k <= 1.0
        assert 0.0 <= metrics.ndcg_at_k <= 1.0
        assert len(metrics.per_query) == 3

    table = format_comparison_table(results)
    assert "| Mode | Recall@3 | Precision@3 | MRR@3 | NDCG@3 |" in table
    assert "`hybrid_rrf`" in table
    assert "`hybrid_dbsf`" in table
