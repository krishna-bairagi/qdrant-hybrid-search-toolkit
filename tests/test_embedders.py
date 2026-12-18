"""Unit tests for dense embedders and the stateful BM25 sparse encoder."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import models

from qdrant_hybrid.embedders import (
    BM25SparseEncoder,
    DenseEmbedder,
    HashedNgramDenseEmbedder,
    LocalTfidfDenseEmbedder,
    default_tokenize,
)


def test_default_tokenize_filters_stopwords_and_preserves_codes() -> None:
    tokens = default_tokenize("The ERR-429-QUOTA is triggered on API v2!")
    assert "err" in tokens
    assert "429" in tokens
    assert "quota" in tokens
    assert "v2" in tokens
    assert "the" not in tokens
    assert "is" not in tokens


def test_hashed_ngram_dense_embedder_protocol_and_determinism() -> None:
    embedder = HashedNgramDenseEmbedder(dimension=128)
    assert isinstance(embedder, DenseEmbedder)
    assert embedder.dimension == 128

    v1 = embedder.embed_query("Qdrant hybrid dense sparse search")
    v2 = embedder.embed_query("Qdrant hybrid dense sparse search")
    v3 = embedder.embed_query("PostgreSQL autovacuum tuning")

    assert len(v1) == 128
    assert v1 == v2
    assert math.isclose(float(np.linalg.norm(v1)), 1.0, rel_tol=1e-5)

    # Semantically closer morphological query should score higher than unrelated text
    v_morph = embedder.embed_query("Qdrant hybridization searching")
    assert float(np.dot(v1, v_morph)) > float(np.dot(v1, v3))


def test_local_tfidf_dense_embedder_fit_and_similarity() -> None:
    corpus = [
        "Kubernetes pods OOMKilled memory limits cgroup",
        "Kubernetes horizontal pod autoscaler prometheus scaling",
        "PostgreSQL vacuum dead tuples bloat maintenance",
        "PostgreSQL B-Tree GIN indexes SQL query planning",
        "Qdrant hybrid search RRF DBSF vector database",
    ]
    embedder = LocalTfidfDenseEmbedder(dimension=16)
    assert isinstance(embedder, DenseEmbedder)
    assert not embedder.is_fitted

    doc_vecs = embedder.embed_documents(corpus)
    assert embedder.is_fitted
    assert len(doc_vecs) == len(corpus)
    assert all(len(v) == 16 for v in doc_vecs)

    q_vec = embedder.embed_query("kubernetes pod memory oom")
    sims = [float(np.dot(q_vec, dv)) for dv in doc_vecs]
    assert int(np.argmax(sims)) == 0


def test_bm25_sparse_encoder_weights_and_idf_ranking() -> None:
    corpus = [
        "qdrant vector database hybrid search",
        "qdrant scalar quantization memory reduction",
        "postgres btree index vacuum tuning",
        "redis cache stampede singleflight ERR-909",
    ]
    encoder = BM25SparseEncoder(k1=1.5, b=0.75).fit(corpus)
    assert encoder.is_fitted
    assert encoder.num_docs == 4
    assert encoder.vocab_size > 0
    assert encoder.avg_doc_len > 0

    # Rare term ("err" or "909") must have strictly higher IDF than frequent term ("qdrant")
    assert encoder.idf("909") > encoder.idf("qdrant")

    doc_vec = encoder.encode_document(corpus[3])
    query_vec = encoder.encode_query("ERR-909 redis")
    assert isinstance(doc_vec, models.SparseVector)
    assert isinstance(query_vec, models.SparseVector)
    assert doc_vec.indices == sorted(doc_vec.indices)
    assert query_vec.indices == sorted(query_vec.indices)
    assert all(v > 0 for v in doc_vec.values)
    assert all(v > 0 for v in query_vec.values)

    # Unknown query terms produce an empty sparse vector cleanly
    empty_vec = encoder.encode_query("zzzzunseenterm")
    assert empty_vec.indices == []
    assert empty_vec.values == []


def test_bm25_sparse_encoder_save_and_load_json(tmp_path: Path) -> None:
    corpus = [
        "Qdrant supports Reciprocal Rank Fusion and DBSF",
        "BM25 sparse vectors match exact error codes like ERR-429",
    ]
    encoder = BM25SparseEncoder(k1=1.2, b=0.8).fit(corpus)
    save_path = tmp_path / "bm25_stats.json"
    encoder.save(save_path)

    restored = BM25SparseEncoder.load(save_path)
    assert restored.k1 == pytest.approx(1.2)
    assert restored.b == pytest.approx(0.8)
    assert restored.num_docs == encoder.num_docs
    assert restored.vocab == encoder.vocab
    assert restored.doc_freqs == encoder.doc_freqs
    assert restored.avg_doc_len == pytest.approx(encoder.avg_doc_len)

    orig_q = encoder.encode_query("ERR-429 sparse fusion")
    rest_q = restored.encode_query("ERR-429 sparse fusion")
    assert orig_q.indices == rest_q.indices
    assert orig_q.values == pytest.approx(rest_q.values)


def test_bm25_sparse_encoder_incremental_update() -> None:
    encoder = BM25SparseEncoder().fit(["alpha beta gamma"])
    assert encoder.num_docs == 1
    initial_vocab = encoder.vocab_size

    encoder.update(["delta epsilon alpha"])
    assert encoder.num_docs == 2
    assert encoder.vocab_size == initial_vocab + 2
    assert encoder.doc_freqs["alpha"] == 2
    assert encoder.doc_freqs["delta"] == 1
