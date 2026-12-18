"""Hybrid dense + sparse Qdrant search engine with fusion, fallback, and reranking."""

from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from qdrant_client import QdrantClient, models

from qdrant_hybrid.embedders import (
    BM25SparseEncoder,
    DenseEmbedder,
    HashedNgramDenseEmbedder,
    default_tokenize,
)
from qdrant_hybrid.models import Document, RetrievalMode, SearchResponse, SearchResult

_RESERVED_ID_KEY = "_doc_id"
_RESERVED_TEXT_KEY = "_text"
_RESERVED_TITLE_KEY = "_title"
_RESERVED_KEYS = frozenset({_RESERVED_ID_KEY, _RESERVED_TEXT_KEY, _RESERVED_TITLE_KEY})


class BaseReranker(ABC):
    """Abstract hook for post-retrieval reranking (cross-encoder, LLM, or heuristic)."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        *,
        top_k: int | None = None,
    ) -> list[SearchResult]:
        """Re-score and re-order candidate SearchResults for a given query."""


class TokenOverlapReranker(BaseReranker):
    """Lightweight deterministic reranker blending retrieval score with query-token coverage."""

    def __init__(self, *, score_weight: float = 0.65, overlap_weight: float = 0.35) -> None:
        self.score_weight = score_weight
        self.overlap_weight = overlap_weight

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        *,
        top_k: int | None = None,
    ) -> list[SearchResult]:
        if not results:
            return []

        query_tokens = set(default_tokenize(query, remove_stopwords=True))
        max_score = max((r.score for r in results), default=1.0) or 1.0

        rescored: list[SearchResult] = []
        for item in results:
            norm_score = item.score / max_score if max_score > 0 else 0.0
            doc_text = f"{item.title} {item.text}" if item.title else item.text
            doc_tokens = set(default_tokenize(doc_text, remove_stopwords=True))
            overlap = (len(query_tokens & doc_tokens) / len(query_tokens)) if query_tokens else 0.0
            blended = self.score_weight * norm_score + self.overlap_weight * overlap
            rescored.append(item.model_copy(update={"score": round(blended, 6)}))

        rescored.sort(key=lambda r: r.score, reverse=True)
        limited = rescored[:top_k] if top_k is not None else rescored
        return [item.model_copy(update={"rank": idx}) for idx, item in enumerate(limited, start=1)]


def _doc_id_to_point_id(doc_id: str) -> str:
    """Convert an arbitrary string document ID to a deterministic UUID for Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id))


def build_qdrant_filter(
    query_filter: models.Filter | dict[str, Any] | None,
) -> models.Filter | None:
    """Convert a simple metadata dict or native Qdrant Filter into models.Filter."""
    if query_filter is None:
        return None
    if isinstance(query_filter, models.Filter):
        return query_filter
    if not query_filter:
        return None

    conditions: list[models.FieldCondition] = []
    for key, value in query_filter.items():
        if isinstance(value, (list, tuple, set)):
            conditions.append(
                models.FieldCondition(key=key, match=models.MatchAny(any=list(value)))
            )
        else:
            conditions.append(
                models.FieldCondition(key=key, match=models.MatchValue(value=value))
            )
    return models.Filter(must=conditions)


class HybridSearchEngine:
    """Production Qdrant hybrid search engine supporting dense, sparse, RRF, and DBSF.

    Works out of the box with in-memory Qdrant (`QdrantClient(":memory:")`) or any remote
    Qdrant deployment via `url` and `api_key`.
    """

    DENSE_VECTOR_NAME = "dense"
    SPARSE_VECTOR_NAME = "sparse"

    def __init__(
        self,
        collection_name: str = "documents",
        *,
        client: QdrantClient | None = None,
        url: str | None = None,
        api_key: str | None = None,
        dense_embedder: DenseEmbedder | None = None,
        sparse_encoder: BM25SparseEncoder | None = None,
        reranker: BaseReranker | None = None,
        distance: models.Distance = models.Distance.COSINE,
        use_qdrant_idf: bool = False,
        rrf_k: int | None = None,
        rrf_weights: tuple[float, float] | None = None,
        recreate_collection: bool = False,
    ) -> None:
        if client is not None:
            self.client = client
        elif url is not None:
            self.client = QdrantClient(url=url, api_key=api_key)
        else:
            self.client = QdrantClient(":memory:")

        self.collection_name = collection_name
        self.dense_embedder: DenseEmbedder = dense_embedder or HashedNgramDenseEmbedder()
        self.sparse_encoder: BM25SparseEncoder = sparse_encoder or BM25SparseEncoder()
        self.reranker = reranker
        self.distance = distance
        self.use_qdrant_idf = use_qdrant_idf
        self.rrf_k = rrf_k
        self.rrf_weights = rrf_weights

        self.ensure_collection(recreate=recreate_collection)

    def ensure_collection(self, *, recreate: bool = False) -> None:
        """Create the named dense + sparse Qdrant collection if needed."""
        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            sparse_params = (
                models.SparseVectorParams(modifier=models.Modifier.IDF)
                if self.use_qdrant_idf
                else models.SparseVectorParams()
            )
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    self.DENSE_VECTOR_NAME: models.VectorParams(
                        size=self.dense_embedder.dimension,
                        distance=self.distance,
                    )
                },
                sparse_vectors_config={
                    self.SPARSE_VECTOR_NAME: sparse_params,
                },
            )

    def count(self) -> int:
        """Return exact number of indexed points in the collection."""
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)

    def ingest(
        self,
        documents: Sequence[Document],
        *,
        batch_size: int = 64,
        refit_sparse: bool | None = None,
    ) -> int:
        """Embed and upsert a batch of documents into Qdrant.

        Args:
            documents: Sequence of Document objects to index.
            batch_size: Number of points per Qdrant upsert batch.
            refit_sparse: True to reset and refit BM25 on these documents, False to
                preserve existing BM25 stats, or None (default) to incrementally update.

        Returns:
            Number of ingested documents.
        """
        if not documents:
            return 0
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        texts = [doc.full_text for doc in documents]

        # Fit or incrementally update BM25 statistics before encoding sparse vectors
        if refit_sparse is True:
            self.sparse_encoder.fit(texts)
        elif refit_sparse is None:
            self.sparse_encoder.update(texts)

        # Auto-fit stateful dense embedders (e.g. LocalTfidfDenseEmbedder) on first ingest
        if hasattr(self.dense_embedder, "is_fitted") and not self.dense_embedder.is_fitted:
            self.dense_embedder.fit(texts)  # type: ignore[attr-defined]

        dense_vectors = self.dense_embedder.embed_documents(texts)
        sparse_vectors = self.sparse_encoder.encode_documents(texts, apply_idf=False)

        total = 0
        for start in range(0, len(documents), batch_size):
            batch_docs = documents[start : start + batch_size]
            batch_dense = dense_vectors[start : start + batch_size]
            batch_sparse = sparse_vectors[start : start + batch_size]

            points: list[models.PointStruct] = []
            for doc, dvec, svec in zip(batch_docs, batch_dense, batch_sparse, strict=True):
                payload = dict(doc.metadata)
                payload[_RESERVED_ID_KEY] = doc.id
                payload[_RESERVED_TEXT_KEY] = doc.text
                if doc.title is not None:
                    payload[_RESERVED_TITLE_KEY] = doc.title

                points.append(
                    models.PointStruct(
                        id=_doc_id_to_point_id(doc.id),
                        vector={
                            self.DENSE_VECTOR_NAME: dvec,
                            self.SPARSE_VECTOR_NAME: svec,
                        },
                        payload=payload,
                    )
                )

            self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
            total += len(points)

        return total

    def _to_search_results(self, points: Sequence[models.ScoredPoint]) -> list[SearchResult]:
        results: list[SearchResult] = []
        for rank, point in enumerate(points, start=1):
            payload = dict(point.payload or {})
            doc_id = str(payload.get(_RESERVED_ID_KEY, point.id))
            text = str(payload.get(_RESERVED_TEXT_KEY, ""))
            title = payload.get(_RESERVED_TITLE_KEY)
            metadata = {k: v for k, v in payload.items() if k not in _RESERVED_KEYS}
            results.append(
                SearchResult(
                    id=doc_id,
                    text=text,
                    title=str(title) if title is not None else None,
                    score=float(point.score),
                    rank=rank,
                    metadata=metadata,
                )
            )
        return results

    def _execute_query(
        self,
        *,
        mode: RetrievalMode,
        dense_vec: list[float],
        sparse_vec: models.SparseVector,
        limit: int,
        prefetch_limit: int,
        qfilter: models.Filter | None,
        score_threshold: float | None,
        rrf_k: int | None,
        rrf_weights: tuple[float, float] | None,
    ) -> list[SearchResult]:
        if mode == "dense":
            resp = self.client.query_points(
                collection_name=self.collection_name,
                query=dense_vec,
                using=self.DENSE_VECTOR_NAME,
                query_filter=qfilter,
                limit=limit,
                score_threshold=score_threshold,
                with_payload=True,
            )
            return self._to_search_results(resp.points)

        if mode == "sparse":
            if not sparse_vec.indices:
                return []
            resp = self.client.query_points(
                collection_name=self.collection_name,
                query=sparse_vec,
                using=self.SPARSE_VECTOR_NAME,
                query_filter=qfilter,
                limit=limit,
                score_threshold=score_threshold,
                with_payload=True,
            )
            return self._to_search_results(resp.points)

        if mode in ("hybrid_rrf", "hybrid_dbsf"):
            prefetches: list[models.Prefetch] = [
                models.Prefetch(
                    query=dense_vec,
                    using=self.DENSE_VECTOR_NAME,
                    filter=qfilter,
                    limit=prefetch_limit,
                )
            ]
            if sparse_vec.indices:
                prefetches.append(
                    models.Prefetch(
                        query=sparse_vec,
                        using=self.SPARSE_VECTOR_NAME,
                        filter=qfilter,
                        limit=prefetch_limit,
                    )
                )

            if mode == "hybrid_rrf":
                effective_k = rrf_k if rrf_k is not None else self.rrf_k
                effective_weights = rrf_weights if rrf_weights is not None else self.rrf_weights
                if (effective_k is not None or effective_weights is not None) and len(
                    prefetches
                ) == 2:
                    fusion_query: models.FusionQuery | models.RrfQuery = models.RrfQuery(
                        rrf=models.Rrf(
                            k=effective_k,
                            weights=list(effective_weights) if effective_weights else None,
                        )
                    )
                else:
                    fusion_query = models.FusionQuery(fusion=models.Fusion.RRF)
            else:
                fusion_query = models.FusionQuery(fusion=models.Fusion.DBSF)

            resp = self.client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetches,
                query=fusion_query,
                query_filter=qfilter,
                limit=limit,
                score_threshold=score_threshold,
                with_payload=True,
            )
            return self._to_search_results(resp.points)

        raise ValueError(f"Unsupported retrieval mode: {mode}")

    @staticmethod
    def _merge_results(
        primary: list[SearchResult],
        secondary: list[SearchResult],
        limit: int,
    ) -> list[SearchResult]:
        """Preserve higher-specificity primary hits first and backfill with secondary hits."""
        merged: list[SearchResult] = []
        seen: set[str] = set()
        for item in (*primary, *secondary):
            if item.id in seen:
                continue
            seen.add(item.id)
            merged.append(item.model_copy(update={"rank": len(merged) + 1}))
            if len(merged) >= limit:
                break
        return merged

    def search(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rrf",
        limit: int = 10,
        prefetch_limit: int | None = None,
        query_filter: models.Filter | dict[str, Any] | None = None,
        score_threshold: float | None = None,
        min_results: int | None = None,
        enable_fallback: bool = True,
        fallback_mode: RetrievalMode = "hybrid_rrf",
        reranker: BaseReranker | None = None,
        apply_reranker: bool = True,
        rerank_candidates: int | None = None,
        rrf_k: int | None = None,
        rrf_weights: tuple[float, float] | None = None,
    ) -> SearchResponse:
        """Execute search across dense, sparse, hybrid_rrf, or hybrid_dbsf modes.

        Supports metadata filtering, score thresholds, progressive fallback when fewer
        than `min_results` hits are returned, and optional post-retrieval reranking.
        """
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")

        start_ts = time.perf_counter()
        active_reranker = (reranker or self.reranker) if apply_reranker else None
        fetch_limit = max(limit, rerank_candidates or (limit * 2 if active_reranker else limit))
        pf_limit = prefetch_limit or max(fetch_limit * 3, 20)
        qfilter = build_qdrant_filter(query_filter)

        dense_vec = self.dense_embedder.embed_query(query)
        sparse_vec = self.sparse_encoder.encode_query(query, apply_idf=not self.use_qdrant_idf)

        effective_mode: RetrievalMode = mode
        results = self._execute_query(
            mode=effective_mode,
            dense_vec=dense_vec,
            sparse_vec=sparse_vec,
            limit=fetch_limit,
            prefetch_limit=pf_limit,
            qfilter=qfilter,
            score_threshold=score_threshold,
            rrf_k=rrf_k,
            rrf_weights=rrf_weights,
        )

        initial_count = len(results)
        fallback_steps: list[str] = []
        target_min = min(min_results, limit) if min_results is not None else None

        if enable_fallback and target_min is not None and len(results) < target_min:
            # Step 1: Relax strict score_threshold while keeping filter and mode
            if score_threshold is not None:
                relaxed = self._execute_query(
                    mode=effective_mode,
                    dense_vec=dense_vec,
                    sparse_vec=sparse_vec,
                    limit=fetch_limit,
                    prefetch_limit=pf_limit,
                    qfilter=qfilter,
                    score_threshold=None,
                    rrf_k=rrf_k,
                    rrf_weights=rrf_weights,
                )
                results = self._merge_results(results, relaxed, fetch_limit)
                fallback_steps.append("relaxed_score_threshold")

            # Step 2: Upgrade single-modality mode to fallback_mode (typically hybrid_rrf)
            if len(results) < target_min and effective_mode != fallback_mode:
                previous_mode = effective_mode
                effective_mode = fallback_mode
                upgraded = self._execute_query(
                    mode=effective_mode,
                    dense_vec=dense_vec,
                    sparse_vec=sparse_vec,
                    limit=fetch_limit,
                    prefetch_limit=pf_limit,
                    qfilter=qfilter,
                    score_threshold=None,
                    rrf_k=rrf_k,
                    rrf_weights=rrf_weights,
                )
                results = self._merge_results(results, upgraded, fetch_limit)
                fallback_steps.append(f"switched_mode:{previous_mode}->{effective_mode}")

            # Step 3: Relax metadata filter while preserving already-matched filtered hits first
            if len(results) < target_min and qfilter is not None:
                unfiltered = self._execute_query(
                    mode=effective_mode,
                    dense_vec=dense_vec,
                    sparse_vec=sparse_vec,
                    limit=fetch_limit,
                    prefetch_limit=pf_limit,
                    qfilter=None,
                    score_threshold=None,
                    rrf_k=rrf_k,
                    rrf_weights=rrf_weights,
                )
                results = self._merge_results(results, unfiltered, fetch_limit)
                fallback_steps.append("relaxed_metadata_filter")

        reranked = False
        if active_reranker is not None and results:
            results = active_reranker.rerank(query, results, top_k=limit)
            results = [
                item.model_copy(update={"rank": idx}) for idx, item in enumerate(results, start=1)
            ]
            reranked = True
        else:
            results = [
                item.model_copy(update={"rank": idx})
                for idx, item in enumerate(results[:limit], start=1)
            ]

        elapsed_ms = (time.perf_counter() - start_ts) * 1000.0
        fallback_triggered = len(fallback_steps) > 0
        fallback_reason = (
            f"Initial '{mode}' search returned {initial_count} results (< min_results={target_min}); "
            f"applied fallback steps: {', '.join(fallback_steps)}."
            if fallback_triggered
            else None
        )

        return SearchResponse(
            query=query,
            mode=mode,
            effective_mode=effective_mode,
            results=results,
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
            fallback_steps=fallback_steps,
            reranked=reranked,
            latency_ms=round(elapsed_ms, 3),
        )
