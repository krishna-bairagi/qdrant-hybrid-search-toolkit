"""Information retrieval evaluation metrics and multi-mode comparison harness."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from qdrant_hybrid.engine import HybridSearchEngine
from qdrant_hybrid.models import EvalQuery, QueryEvalDetail, RetrievalMetrics, RetrievalMode


def _dedupe_top_k(retrieved_ids: Sequence[str], k: int) -> list[str]:
    """Return up to k unique retrieved document IDs preserving ranked order."""
    if k <= 0:
        return []
    seen: set[str] = set()
    unique: list[str] = []
    for doc_id in retrieved_ids:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        unique.append(doc_id)
        if len(unique) >= k:
            break
    return unique


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Compute Recall@k = |retrieved[:k] ∩ relevant| / |relevant|."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = _dedupe_top_k(retrieved_ids, k)
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Compute Precision@k = |retrieved[:k] ∩ relevant| / k."""
    if k <= 0:
        return 0.0
    top_k = _dedupe_top_k(retrieved_ids, k)
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return hits / k


def mrr_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    """Compute Mean Reciprocal Rank (single-query RR@k) for the first relevant hit."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = _dedupe_top_k(retrieved_ids, k)
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def average_precision_at_k(
    retrieved_ids: Sequence[str], relevant_ids: set[str], k: int
) -> float:
    """Compute Average Precision at k (AP@k) over deduplicated top-k results."""
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = _dedupe_top_k(retrieved_ids, k)
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in relevant_ids:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / min(len(relevant_ids), k)


def dcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_grades: Mapping[str, float],
    k: int,
) -> float:
    """Compute Discounted Cumulative Gain at k using (2^rel - 1) / log2(rank + 1)."""
    if k <= 0:
        return 0.0
    top_k = _dedupe_top_k(retrieved_ids, k)
    dcg = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        rel = relevance_grades.get(doc_id, 0.0)
        if rel > 0.0:
            dcg += (math.pow(2.0, rel) - 1.0) / math.log2(rank + 1.0)
    return dcg


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance: Mapping[str, float] | set[str],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain (NDCG@k) for binary or graded labels."""
    if k <= 0:
        return 0.0
    grades: dict[str, float] = (
        {doc_id: 1.0 for doc_id in relevance}
        if isinstance(relevance, set)
        else {doc_id: float(score) for doc_id, score in relevance.items()}
    )
    positive_grades = sorted((g for g in grades.values() if g > 0.0), reverse=True)[:k]
    if not positive_grades:
        return 0.0

    idcg = sum(
        (math.pow(2.0, rel) - 1.0) / math.log2(rank + 1.0)
        for rank, rel in enumerate(positive_grades, start=1)
    )
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(retrieved_ids, grades, k) / idcg


def format_comparison_table(results: Mapping[str, RetrievalMetrics]) -> str:
    """Format multi-mode RetrievalMetrics into a clean GitHub-flavored Markdown table."""
    if not results:
        return "No evaluation results to display."

    first = next(iter(results.values()))
    k = first.k
    header = (
        f"| Mode | Recall@{k} | Precision@{k} | MRR@{k} | NDCG@{k} | "
        f"Hit Rate@{k} | Avg Latency (ms) |"
    )
    separator = "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    rows = [header, separator]

    for mode, metrics in results.items():
        rows.append(
            f"| `{mode}` | {metrics.recall_at_k:.4f} | {metrics.precision_at_k:.4f} | "
            f"{metrics.mrr_at_k:.4f} | {metrics.ndcg_at_k:.4f} | "
            f"{metrics.hit_rate_at_k:.4f} | {metrics.avg_latency_ms:.2f} |"
        )
    return "\n".join(rows)


class RetrievalEvaluator:
    """Benchmark runner that evaluates and compares retrieval modes on a query set."""

    DEFAULT_MODES: tuple[RetrievalMode, ...] = ("dense", "sparse", "hybrid_rrf", "hybrid_dbsf")

    def __init__(self, engine: HybridSearchEngine) -> None:
        self.engine = engine

    def evaluate(
        self,
        queries: Sequence[EvalQuery],
        *,
        mode: RetrievalMode = "hybrid_rrf",
        k: int = 5,
        **search_kwargs: Any,
    ) -> RetrievalMetrics:
        """Evaluate a single retrieval mode over all queries at cutoff k."""
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        if not queries:
            return RetrievalMetrics(
                mode=mode,
                k=k,
                num_queries=0,
                recall_at_k=0.0,
                precision_at_k=0.0,
                mrr_at_k=0.0,
                ndcg_at_k=0.0,
                hit_rate_at_k=0.0,
                avg_latency_ms=0.0,
            )

        details: list[QueryEvalDetail] = []
        total_recall = 0.0
        total_precision = 0.0
        total_mrr = 0.0
        total_ndcg = 0.0
        total_hits = 0
        total_latency = 0.0

        for eval_query in queries:
            kwargs = dict(search_kwargs)
            if eval_query.metadata_filter is not None and "query_filter" not in kwargs:
                kwargs["query_filter"] = eval_query.metadata_filter

            response = self.engine.search(
                eval_query.query,
                mode=mode,
                limit=k,
                **kwargs,
            )
            retrieved_ids = [hit.id for hit in response.results]
            grades = eval_query.get_relevance_grades()

            r_score = recall_at_k(retrieved_ids, eval_query.relevant_ids, k)
            p_score = precision_at_k(retrieved_ids, eval_query.relevant_ids, k)
            m_score = mrr_at_k(retrieved_ids, eval_query.relevant_ids, k)
            n_score = ndcg_at_k(retrieved_ids, grades, k)
            is_hit = any(doc_id in eval_query.relevant_ids for doc_id in retrieved_ids[:k])

            total_recall += r_score
            total_precision += p_score
            total_mrr += m_score
            total_ndcg += n_score
            total_hits += int(is_hit)
            total_latency += response.latency_ms

            details.append(
                QueryEvalDetail(
                    query=eval_query.query,
                    retrieved_ids=retrieved_ids,
                    relevant_ids=sorted(eval_query.relevant_ids),
                    recall_at_k=round(r_score, 6),
                    precision_at_k=round(p_score, 6),
                    mrr_at_k=round(m_score, 6),
                    ndcg_at_k=round(n_score, 6),
                    hit=is_hit,
                    latency_ms=response.latency_ms,
                )
            )

        n = len(queries)
        return RetrievalMetrics(
            mode=mode,
            k=k,
            num_queries=n,
            recall_at_k=round(total_recall / n, 6),
            precision_at_k=round(total_precision / n, 6),
            mrr_at_k=round(total_mrr / n, 6),
            ndcg_at_k=round(total_ndcg / n, 6),
            hit_rate_at_k=round(total_hits / n, 6),
            avg_latency_ms=round(total_latency / n, 3),
            per_query=details,
        )

    def compare_modes(
        self,
        queries: Sequence[EvalQuery],
        *,
        modes: Sequence[RetrievalMode] = DEFAULT_MODES,
        k: int = 5,
        **search_kwargs: Any,
    ) -> dict[str, RetrievalMetrics]:
        """Benchmark multiple retrieval modes side-by-side on the same query set."""
        return {
            mode: self.evaluate(queries, mode=mode, k=k, **search_kwargs)
            for mode in modes
        }

    @staticmethod
    def format_markdown_table(results: Mapping[str, RetrievalMetrics]) -> str:
        """Render a comparison dictionary as a Markdown table."""
        return format_comparison_table(results)
