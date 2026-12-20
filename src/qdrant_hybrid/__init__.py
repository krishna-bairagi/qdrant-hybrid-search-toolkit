"""Qdrant Hybrid Search & Retrieval Evaluation Toolkit."""

from qdrant_hybrid.embedders import (
    BM25SparseEncoder,
    DenseEmbedder,
    GeminiDenseEmbedder,
    HashedNgramDenseEmbedder,
    LocalTfidfDenseEmbedder,
    OpenAIDenseEmbedder,
    default_tokenize,
)
from qdrant_hybrid.engine import (
    BaseReranker,
    HybridSearchEngine,
    TokenOverlapReranker,
    build_qdrant_filter,
)
from qdrant_hybrid.evaluator import (
    RetrievalEvaluator,
    average_precision_at_k,
    dcg_at_k,
    format_comparison_table,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from qdrant_hybrid.models import (
    Document,
    EvalQuery,
    QueryEvalDetail,
    RetrievalMetrics,
    RetrievalMode,
    SearchResponse,
    SearchResult,
)

__all__ = [
    "BM25SparseEncoder",
    "BaseReranker",
    "DenseEmbedder",
    "Document",
    "EvalQuery",
    "GeminiDenseEmbedder",
    "HashedNgramDenseEmbedder",
    "HybridSearchEngine",
    "LocalTfidfDenseEmbedder",
    "OpenAIDenseEmbedder",
    "QueryEvalDetail",
    "RetrievalEvaluator",
    "RetrievalMetrics",
    "RetrievalMode",
    "SearchResponse",
    "SearchResult",
    "TokenOverlapReranker",
    "average_precision_at_k",
    "build_qdrant_filter",
    "dcg_at_k",
    "default_tokenize",
    "format_comparison_table",
    "mrr_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
]

__version__ = "0.1.0"
