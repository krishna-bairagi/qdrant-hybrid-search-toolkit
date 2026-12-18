"""Pluggable dense embedders and stateful BM25 sparse encoder for Qdrant."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from qdrant_client import models

DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
        "this",
        "these",
        "those",
        "into",
        "onto",
        "their",
        "there",
        "can",
        "could",
        "should",
        "would",
    }
)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def default_tokenize(
    text: str,
    *,
    remove_stopwords: bool = True,
    min_token_length: int = 2,
    stopwords: frozenset[str] = DEFAULT_STOPWORDS,
) -> list[str]:
    """Lowercase alphanumeric tokenizer suitable for technical text and codes."""
    raw_tokens = _TOKEN_PATTERN.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) < min_token_length:
            continue
        if remove_stopwords and tok in stopwords:
            continue
        tokens.append(tok)
    return tokens


@runtime_checkable
class DenseEmbedder(Protocol):
    """Protocol implemented by all dense embedding providers."""

    @property
    def dimension(self) -> int:
        """Dimensionality of output dense vectors."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode a batch of documents into dense float vectors."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Encode a single search query into a dense float vector."""
        ...


def _stable_hash_u64(feature: str, seed: str = "qdrant-hybrid-v1") -> int:
    """Return a deterministic unsigned 64-bit hash across Python runs and platforms."""
    digest = hashlib.blake2b(f"{seed}:{feature}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def _l2_normalize(vec: np.ndarray) -> list[float]:
    """L2-normalize a 1D vector, returning zeros if the norm is zero."""
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return vec.astype(np.float32).tolist()


class HashedNgramDenseEmbedder:
    """Zero-key, deterministic dense embedder using signed word + char n-gram hashing.

    Combines word unigrams, word bigrams, and character n-grams projected into a fixed
    L2-normalized space using BLAKE2b feature hashing. Works completely offline and
    deterministically across processes without external model downloads or API keys.
    """

    def __init__(
        self,
        dimension: int = 384,
        *,
        char_ngram_range: tuple[int, int] = (3, 5),
        include_word_bigrams: bool = True,
        word_weight: float = 1.4,
        bigram_weight: float = 1.2,
        char_weight: float = 0.65,
        remove_stopwords: bool = True,
        seed: str = "qdrant-hybrid-v1",
    ) -> None:
        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}")
        if char_ngram_range[0] <= 0 or char_ngram_range[0] > char_ngram_range[1]:
            raise ValueError(f"Invalid char_ngram_range: {char_ngram_range}")

        self._dimension = dimension
        self.char_ngram_range = char_ngram_range
        self.include_word_bigrams = include_word_bigrams
        self.word_weight = word_weight
        self.bigram_weight = bigram_weight
        self.char_weight = char_weight
        self.remove_stopwords = remove_stopwords
        self.seed = seed

    @property
    def dimension(self) -> int:
        return self._dimension

    def _encode_single(self, text: str) -> list[float]:
        vec = np.zeros(self._dimension, dtype=np.float64)
        tokens = default_tokenize(text, remove_stopwords=self.remove_stopwords)
        if not tokens:
            return vec.astype(np.float32).tolist()

        # Sublinear TF weighting on word unigrams
        word_counts = Counter(tokens)
        for token, count in word_counts.items():
            tf = 1.0 + math.log(count)
            self._add_feature(vec, f"w:{token}", self.word_weight * tf)

        # Word bigrams capture local phrase semantics
        if self.include_word_bigrams and len(tokens) >= 2:
            bigrams = Counter(zip(tokens, tokens[1:], strict=False))
            for (left, right), count in bigrams.items():
                tf = 1.0 + math.log(count)
                self._add_feature(vec, f"b:{left}_{right}", self.bigram_weight * tf)

        # Character n-grams provide morphological / subword resilience
        min_n, max_n = self.char_ngram_range
        char_counts: Counter[str] = Counter()
        for token in tokens:
            padded = f"<{token}>"
            tok_len = len(padded)
            for n in range(min_n, max_n + 1):
                if tok_len < n:
                    continue
                for i in range(tok_len - n + 1):
                    char_counts[padded[i : i + n]] += 1

        for ngram, count in char_counts.items():
            tf = 1.0 + math.log(count)
            self._add_feature(vec, f"c:{ngram}", self.char_weight * tf)

        return _l2_normalize(vec)

    def _add_feature(self, vec: np.ndarray, feature: str, weight: float) -> None:
        h = _stable_hash_u64(feature, seed=self.seed)
        idx = h % self._dimension
        sign = 1.0 if ((h >> 63) == 0) else -1.0
        vec[idx] += sign * weight

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_single(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode_single(text)


class LocalTfidfDenseEmbedder:
    """Zero-key corpus-fitted TF-IDF + Truncated SVD (LSA) dense embedder.

    Learns latent semantic co-occurrence structure directly from the indexed corpus using
    deterministic SVD over a word + character n-gram TF-IDF matrix. Captures conceptual
    and topic similarity even when queries share few exact tokens with target documents.
    """

    def __init__(
        self,
        dimension: int = 128,
        *,
        char_ngram_range: tuple[int, int] | None = (3, 4),
        remove_stopwords: bool = True,
        min_df: int = 1,
    ) -> None:
        if dimension <= 0:
            raise ValueError(f"dimension must be positive, got {dimension}")
        self._dimension = dimension
        self.char_ngram_range = char_ngram_range
        self.remove_stopwords = remove_stopwords
        self.min_df = min_df

        self._vocab: dict[str, int] = {}
        self._idf: np.ndarray | None = None
        self._projection: np.ndarray | None = None
        self._is_fitted: bool = False

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def _extract_features(self, text: str) -> list[str]:
        tokens = default_tokenize(text, remove_stopwords=self.remove_stopwords)
        features = [f"w:{tok}" for tok in tokens]
        if self.char_ngram_range is not None:
            min_n, max_n = self.char_ngram_range
            for tok in tokens:
                padded = f"<{tok}>"
                for n in range(min_n, max_n + 1):
                    if len(padded) < n:
                        continue
                    for i in range(len(padded) - n + 1):
                        features.append(f"c:{padded[i : i + n]}")
        return features

    def fit(self, texts: Sequence[str]) -> LocalTfidfDenseEmbedder:
        """Fit TF-IDF vocabulary, IDF weights, and deterministic SVD projection matrix."""
        if not texts:
            raise ValueError("Cannot fit LocalTfidfDenseEmbedder on an empty corpus.")

        doc_features = [self._extract_features(t) for t in texts]
        df_counter: Counter[str] = Counter()
        for feats in doc_features:
            for feat in set(feats):
                df_counter[feat] += 1

        kept_terms = sorted(term for term, df in df_counter.items() if df >= self.min_df)
        self._vocab = {term: idx for idx, term in enumerate(kept_terms)}
        n_docs = len(texts)
        n_terms = len(self._vocab)

        if n_terms == 0:
            self._idf = np.zeros(0, dtype=np.float64)
            self._projection = np.zeros((0, self._dimension), dtype=np.float64)
            self._is_fitted = True
            return self

        idf = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df_counter[term])) + 1.0 for term in kept_terms],
            dtype=np.float64,
        )
        self._idf = idf

        tfidf = np.zeros((n_docs, n_terms), dtype=np.float64)
        for row_idx, feats in enumerate(doc_features):
            counts = Counter(feats)
            for feat, cnt in counts.items():
                col_idx = self._vocab.get(feat)
                if col_idx is not None:
                    tfidf[row_idx, col_idx] = (1.0 + math.log(cnt)) * idf[col_idx]
            row_norm = float(np.linalg.norm(tfidf[row_idx]))
            if row_norm > 0.0:
                tfidf[row_idx] /= row_norm

        # Deterministic truncated SVD: tfidf = U @ diag(S) @ Vt
        _, _, vt = np.linalg.svd(tfidf, full_matrices=False)
        k = min(self._dimension, vt.shape[0])
        components = vt[:k].copy()

        # Canonicalize SVD signs deterministically using largest-magnitude entry per row
        for i in range(k):
            max_idx = int(np.argmax(np.abs(components[i])))
            if components[i, max_idx] < 0:
                components[i] *= -1.0

        projection = np.zeros((n_terms, self._dimension), dtype=np.float64)
        projection[:, :k] = components.T
        self._projection = projection
        self._is_fitted = True
        return self

    def _transform_single(self, text: str) -> list[float]:
        if not self._is_fitted or self._idf is None or self._projection is None:
            raise RuntimeError(
                "LocalTfidfDenseEmbedder must be fitted via .fit(texts) before transforming."
            )
        if len(self._vocab) == 0:
            return [0.0] * self._dimension

        feats = self._extract_features(text)
        counts = Counter(feats)
        vec = np.zeros(len(self._vocab), dtype=np.float64)
        for feat, cnt in counts.items():
            idx = self._vocab.get(feat)
            if idx is not None:
                vec[idx] = (1.0 + math.log(cnt)) * self._idf[idx]

        projected = vec @ self._projection
        return _l2_normalize(projected)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not self._is_fitted:
            self.fit(texts)
        return [self._transform_single(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._transform_single(text)


class GeminiDenseEmbedder:
    """Optional Google Gemini dense embedding adapter using the official google-genai SDK."""

    def __init__(
        self,
        *,
        model: str = "gemini-embedding-001",
        dimension: int = 768,
        api_key: str | None = None,
    ) -> None:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ImportError(
                "google-genai is required for GeminiDenseEmbedder. "
                "Install it with: pip install 'qdrant-hybrid-search-toolkit[gemini]'"
            ) from exc

        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "A Gemini API key must be provided via api_key or the GEMINI_API_KEY env var."
            )

        self._client = genai.Client(api_key=resolved_key)
        self._types = types
        self.model = model
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.models.embed_content(
            model=self.model,
            contents=list(texts),
            config=self._types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self._dimension,
            ),
        )
        return [list(emb.values) for emb in response.embeddings]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], task_type="RETRIEVAL_QUERY")[0]


class OpenAIDenseEmbedder:
    """Optional OpenAI dense embedding adapter using the official openai SDK."""

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        dimension: int = 1536,
        api_key: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "openai is required for OpenAIDenseEmbedder. "
                "Install it with: pip install 'qdrant-hybrid-search-toolkit[openai]'"
            ) from exc

        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "An OpenAI API key must be provided via api_key or the OPENAI_API_KEY env var."
            )

        self._client = OpenAI(api_key=resolved_key)
        self.model = model
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.embeddings.create(
            model=self.model,
            input=list(texts),
            dimensions=self._dimension,
        )
        return [list(item.embedding) for item in response.data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class BM25SparseEncoder:
    """Stateful Okapi BM25 sparse vector encoder producing Qdrant models.SparseVector.

    Tracks corpus vocabulary, document frequencies, and average document length so that
    dot products between encoded document vectors and encoded query vectors match exact
    Okapi BM25 scoring. Supports full JSON serialization via save()/load().
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        remove_stopwords: bool = True,
        min_token_length: int = 2,
        tokenizer: Callable[[str], list[str]] | None = None,
    ) -> None:
        if k1 < 0:
            raise ValueError(f"k1 must be non-negative, got {k1}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must be between 0.0 and 1.0, got {b}")

        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self.min_token_length = min_token_length
        self._custom_tokenizer = tokenizer

        self.vocab: dict[str, int] = {}
        self.doc_freqs: dict[str, int] = {}
        self.num_docs: int = 0
        self.total_doc_len: int = 0

    @property
    def avg_doc_len(self) -> float:
        """Mean token length across all fitted documents."""
        if self.num_docs == 0:
            return 0.0
        return self.total_doc_len / self.num_docs

    @property
    def vocab_size(self) -> int:
        """Number of unique indexed terms in the vocabulary."""
        return len(self.vocab)

    @property
    def is_fitted(self) -> bool:
        """Return True if at least one document has been fitted."""
        return self.num_docs > 0

    def tokenize(self, text: str) -> list[str]:
        """Tokenize text using the configured or default tokenizer."""
        if self._custom_tokenizer is not None:
            return self._custom_tokenizer(text)
        return default_tokenize(
            text,
            remove_stopwords=self.remove_stopwords,
            min_token_length=self.min_token_length,
        )

    def fit(self, corpus: Sequence[str]) -> BM25SparseEncoder:
        """Reset corpus statistics and fit vocabulary / IDF weights on corpus."""
        self.vocab.clear()
        self.doc_freqs.clear()
        self.num_docs = 0
        self.total_doc_len = 0
        return self.update(corpus)

    def update(self, corpus: Sequence[str]) -> BM25SparseEncoder:
        """Incrementally update corpus statistics with additional documents."""
        for text in corpus:
            tokens = self.tokenize(text)
            self.num_docs += 1
            self.total_doc_len += len(tokens)
            for term in set(tokens):
                if term not in self.vocab:
                    self.vocab[term] = len(self.vocab)
                self.doc_freqs[term] = self.doc_freqs.get(term, 0) + 1
        return self

    def idf(self, term: str) -> float:
        """Compute Lucene-style strictly positive BM25 IDF for a term."""
        if self.num_docs == 0:
            return 0.0
        df = self.doc_freqs.get(term, 0)
        return math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def encode_document(self, text: str, *, apply_idf: bool = False) -> models.SparseVector:
        """Encode a document into a Qdrant SparseVector with BM25 TF-length weighting.

        By default `apply_idf=False` so document weights store the BM25 term-frequency
        component while query vectors carry IDF (or Qdrant applies Modifier.IDF).
        """
        tokens = self.tokenize(text)
        if not tokens or not self.vocab:
            return models.SparseVector(indices=[], values=[])

        counts = Counter(tokens)
        doc_len = len(tokens)
        avgdl = self.avg_doc_len if self.avg_doc_len > 0.0 else float(doc_len)

        entries: list[tuple[int, float]] = []
        for term, tf in counts.items():
            idx = self.vocab.get(term)
            if idx is None:
                continue
            denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
            weight = (tf * (self.k1 + 1.0)) / denom if denom > 0.0 else 0.0
            if apply_idf:
                weight *= self.idf(term)
            if weight > 0.0:
                entries.append((idx, float(weight)))

        entries.sort(key=lambda pair: pair[0])
        return models.SparseVector(
            indices=[idx for idx, _ in entries],
            values=[val for _, val in entries],
        )

    def encode_documents(
        self, texts: Sequence[str], *, apply_idf: bool = False
    ) -> list[models.SparseVector]:
        """Encode a batch of documents into Qdrant SparseVectors."""
        return [self.encode_document(t, apply_idf=apply_idf) for t in texts]

    def encode_query(self, text: str, *, apply_idf: bool = True) -> models.SparseVector:
        """Encode a query into a Qdrant SparseVector.

        Set `apply_idf=False` when the Qdrant collection uses `Modifier.IDF` so IDF
        is not applied twice.
        """
        tokens = self.tokenize(text)
        if not tokens or not self.vocab:
            return models.SparseVector(indices=[], values=[])

        counts = Counter(tokens)
        entries: list[tuple[int, float]] = []
        for term, qtf in counts.items():
            idx = self.vocab.get(term)
            if idx is None:
                continue
            weight = float(qtf) * self.idf(term) if apply_idf else float(qtf)
            if weight > 0.0:
                entries.append((idx, float(weight)))

        entries.sort(key=lambda pair: pair[0])
        return models.SparseVector(
            indices=[idx for idx, _ in entries],
            values=[val for _, val in entries],
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize encoder parameters and corpus statistics to a JSON-safe dict."""
        return {
            "schema_version": self.SCHEMA_VERSION,
            "k1": self.k1,
            "b": self.b,
            "remove_stopwords": self.remove_stopwords,
            "min_token_length": self.min_token_length,
            "num_docs": self.num_docs,
            "total_doc_len": self.total_doc_len,
            "vocab": self.vocab,
            "doc_freqs": self.doc_freqs,
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        tokenizer: Callable[[str], list[str]] | None = None,
    ) -> BM25SparseEncoder:
        """Reconstruct a BM25SparseEncoder from a dictionary produced by to_dict()."""
        encoder = cls(
            k1=float(data["k1"]),
            b=float(data["b"]),
            remove_stopwords=bool(data.get("remove_stopwords", True)),
            min_token_length=int(data.get("min_token_length", 2)),
            tokenizer=tokenizer,
        )
        encoder.num_docs = int(data["num_docs"])
        encoder.total_doc_len = int(data["total_doc_len"])
        encoder.vocab = {str(k): int(v) for k, v in data["vocab"].items()}
        encoder.doc_freqs = {str(k): int(v) for k, v in data["doc_freqs"].items()}
        return encoder

    def save(self, path: str | Path) -> Path:
        """Save encoder vocabulary and BM25 statistics to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return target

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        tokenizer: Callable[[str], list[str]] | None = None,
    ) -> BM25SparseEncoder:
        """Load a BM25SparseEncoder from a JSON file created by save()."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw, tokenizer=tokenizer)
