"""Core Pydantic v2 data models for the Qdrant Hybrid Search Toolkit."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

RetrievalMode = Literal["dense", "sparse", "hybrid_rrf", "hybrid_dbsf"]


class Document(BaseModel):
    """A document to be indexed into Qdrant with dense and sparse representations."""

    id: str = Field(..., min_length=1, description="Unique logical identifier for the document.")
    text: str = Field(..., min_length=1, description="Main document text content.")
    title: str | None = Field(default=None, description="Optional document title.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary JSON-serializable metadata stored in the Qdrant payload.",
    )

    @property
    def full_text(self) -> str:
        """Return title + text combined for embedding and lexical indexing."""
        if self.title:
            return f"{self.title}\n{self.text}"
        return self.text


class SearchResult(BaseModel):
    """A single ranked search hit returned by HybridSearchEngine."""

    id: str = Field(..., description="Original logical document ID.")
    text: str = Field(..., description="Document text content.")
    score: float = Field(..., description="Similarity, fusion, or reranker score.")
    rank: int = Field(..., ge=1, description="1-based rank position in the result list.")
    title: str | None = Field(default=None, description="Optional document title.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="User metadata associated with the document.",
    )


class SearchResponse(BaseModel):
    """Structured search response including progressive fallback telemetry."""

    query: str = Field(..., description="Original query string.")
    mode: RetrievalMode = Field(..., description="Requested retrieval mode.")
    effective_mode: RetrievalMode = Field(
        ...,
        description="Final retrieval mode used (may differ from mode if fallback triggered).",
    )
    results: list[SearchResult] = Field(default_factory=list)
    fallback_triggered: bool = Field(
        default=False,
        description="True when progressive fallback executed to satisfy min_results.",
    )
    fallback_reason: str | None = Field(
        default=None,
        description="Human-readable explanation of why fallback occurred.",
    )
    fallback_steps: list[str] = Field(
        default_factory=list,
        description="Ordered list of fallback steps applied.",
    )
    reranked: bool = Field(
        default=False,
        description="True when a post-retrieval reranker re-ordered the results.",
    )
    latency_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="End-to-end search latency in milliseconds.",
    )


class EvalQuery(BaseModel):
    """An evaluation query paired with ground-truth relevant document IDs."""

    query: str = Field(..., min_length=1, description="Query string to evaluate.")
    relevant_ids: set[str] = Field(
        default_factory=set,
        description="Set of ground-truth relevant document IDs (binary relevance = 1.0).",
    )
    relevance_grades: dict[str, float] = Field(
        default_factory=dict,
        description="Optional graded relevance scores (doc_id -> gain >= 0) for NDCG@k.",
    )
    metadata_filter: dict[str, Any] | None = Field(
        default=None,
        description="Optional metadata equality/membership filter for filtered retrieval eval.",
    )
    description: str | None = Field(
        default=None,
        description="Optional note describing the query type (e.g. exact-code, conceptual).",
    )

    @model_validator(mode="after")
    def _validate_relevance(self) -> EvalQuery:
        for doc_id, grade in self.relevance_grades.items():
            if grade < 0:
                raise ValueError(f"Relevance grade for '{doc_id}' must be non-negative, got {grade}")
            if grade > 0:
                self.relevant_ids.add(doc_id)

        if not self.relevant_ids:
            raise ValueError("EvalQuery must specify at least one relevant document ID.")
        return self

    def get_relevance_grades(self) -> dict[str, float]:
        """Return a unified doc_id -> relevance grade mapping."""
        grades = {doc_id: 1.0 for doc_id in self.relevant_ids}
        grades.update(self.relevance_grades)
        return grades


class QueryEvalDetail(BaseModel):
    """Per-query retrieval metrics for fine-grained error analysis."""

    query: str
    retrieved_ids: list[str]
    relevant_ids: list[str]
    recall_at_k: float
    precision_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    hit: bool
    latency_ms: float = 0.0


class RetrievalMetrics(BaseModel):
    """Aggregated retrieval benchmark metrics for a single search mode."""

    mode: str
    k: int = Field(..., ge=1)
    num_queries: int = Field(..., ge=0)
    recall_at_k: float = Field(..., ge=0.0, le=1.0)
    precision_at_k: float = Field(..., ge=0.0, le=1.0)
    mrr_at_k: float = Field(..., ge=0.0, le=1.0)
    ndcg_at_k: float = Field(..., ge=0.0, le=1.0)
    hit_rate_at_k: float = Field(..., ge=0.0, le=1.0)
    avg_latency_ms: float = Field(default=0.0, ge=0.0)
    per_query: list[QueryEvalDetail] = Field(default_factory=list)
