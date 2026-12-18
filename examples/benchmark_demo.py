"""End-to-end Qdrant Hybrid Search benchmark comparing dense, sparse, RRF, and DBSF.

Run with:
    .venv/bin/python examples/benchmark_demo.py
"""

from __future__ import annotations

from qdrant_hybrid import (
    BM25SparseEncoder,
    Document,
    EvalQuery,
    HashedNgramDenseEmbedder,
    HybridSearchEngine,
    RetrievalEvaluator,
)


def build_sample_corpus() -> list[Document]:
    """Build a realistic 20-document platform engineering & RAG knowledge base."""
    return [
        Document(
            id="doc-qdrant-rrf",
            title="Reciprocal Rank Fusion in Qdrant",
            text=(
                "Qdrant supports hybrid search by combining dense vector prefetch and sparse BM25 "
                "prefetch using Reciprocal Rank Fusion (RRF) or Distribution-Based Score Fusion "
                "(DBSF). RRF combines rank positions without requiring calibrated score scales."
            ),
            metadata={"domain": "search", "service": "qdrant", "tier": "core"},
        ),
        Document(
            id="doc-qdrant-quant",
            title="Scalar and Binary Quantization for Vector Memory Reduction",
            text=(
                "Enable int8 scalar quantization or binary quantization in Qdrant to compress "
                "high-dimensional embeddings by up to 32x while preserving high recall via "
                "oversampling and rescoring on original float32 vectors."
            ),
            metadata={"domain": "search", "service": "qdrant", "tier": "optimization"},
        ),
        Document(
            id="doc-qdrant-filter",
            title="Payload Indexing and Filtered HNSW Traversal",
            text=(
                "Create keyword, integer, or datetime payload indexes on frequently filtered "
                "fields so Qdrant builds filterable HNSW graph edges and avoids linear scans "
                "during tenant-scoped vector retrieval."
            ),
            metadata={"domain": "search", "service": "qdrant", "tier": "core"},
        ),
        Document(
            id="doc-bm25-sparse",
            title="Okapi BM25 Sparse Vectors and IDF Weighting",
            text=(
                "Sparse lexical vectors encode exact token frequencies normalized by document "
                "length with parameters k1 and b, weighted by inverse document frequency (IDF) "
                "for crisp matching of rare SKUs, API flags, and error codes."
            ),
            metadata={"domain": "search", "service": "retrieval", "tier": "core"},
        ),
        Document(
            id="doc-err-429",
            title="Runbook ERR-429-QUOTA: Upstream Rate Limit Exhaustion",
            text=(
                "Error code ERR-429-QUOTA triggers when a tenant exceeds the sliding-window "
                "token bucket limit on the API gateway. Mitigate with exponential backoff, "
                "jitter, and adaptive client-side concurrency throttling."
            ),
            metadata={"domain": "incident", "service": "gateway", "severity": "sev2"},
        ),
        Document(
            id="doc-err-503",
            title="Runbook ERR-503-POOL: PostgreSQL Connection Pool Starvation",
            text=(
                "Error code ERR-503-POOL indicates PgBouncer transaction pool saturation caused "
                "by long-running idle-in-transaction sessions. Inspect pg_stat_activity and "
                "terminate stuck transactions holding row locks."
            ),
            metadata={"domain": "incident", "service": "postgres", "severity": "sev1"},
        ),
        Document(
            id="doc-err-701",
            title="Runbook ERR-701-JWT: Asymmetric Signing Key Rotation Failure",
            text=(
                "Error code ERR-701-JWT occurs when JWKS cache TTL outlives an emergency RS256 "
                "key rotation. Force an immediate JWKS refresh on edge authorizers and verify "
                "the kid header matches the active public certificate."
            ),
            metadata={"domain": "security", "service": "auth", "severity": "sev1"},
        ),
        Document(
            id="doc-k8s-oom",
            title="Diagnosing Kubernetes OOMKilled Exit Code 137",
            text=(
                "Containers terminated with OOMKilled and exit status 137 exceeded their cgroup "
                "memory limit. Profile heap allocations, tune GOMEMLIMIT or Python worker "
                "max-requests-jitter, and review Pod memory requests versus limits."
            ),
            metadata={"domain": "infra", "service": "kubernetes", "tier": "runbook"},
        ),
        Document(
            id="doc-k8s-hpa",
            title="Horizontal Pod Autoscaler Custom Prometheus Metrics",
            text=(
                "Configure Kubernetes HPA v2 with Prometheus adapter metrics such as queue depth "
                "and p95 inference latency to scale stateless worker deployments proactively "
                "before CPU saturation occurs."
            ),
            metadata={"domain": "infra", "service": "kubernetes", "tier": "scaling"},
        ),
        Document(
            id="doc-pg-vacuum",
            title="PostgreSQL Autovacuum Tuning and Dead Tuple Bloat",
            text=(
                "High-churn update tables accumulate dead tuples that degrade index scans and "
                "risk transaction ID wraparound. Lower autovacuum_vacuum_scale_factor and raise "
                "autovacuum_vacuum_cost_limit on write-heavy tables."
            ),
            metadata={"domain": "database", "service": "postgres", "tier": "optimization"},
        ),
        Document(
            id="doc-pg-hnsw",
            title="PostgreSQL Index Maintenance and B-Tree vs GIN",
            text=(
                "Use B-Tree indexes for equality and range predicates on scalar columns, while "
                "GIN inverted indexes accelerate JSONB containment queries and full-text "
                "tsvector searches across document fields."
            ),
            metadata={"domain": "database", "service": "postgres", "tier": "core"},
        ),
        Document(
            id="doc-redis-cache",
            title="Redis Stampede Prevention with Probabilistic Early Expiration",
            text=(
                "Prevent cache stampedes and thundering herds when hot keys expire by combining "
                "request coalescing (singleflight locks), soft TTL refresh-ahead, and jittered "
                "key expiration policies."
            ),
            metadata={"domain": "caching", "service": "redis", "tier": "architecture"},
        ),
        Document(
            id="doc-kafka-lag",
            title="Kafka Consumer Group Rebalancing and Partition Lag",
            text=(
                "Frequent consumer group rebalances stall throughput and spike partition lag. "
                "Adopt CooperativeStickyAssignor, set appropriate max.poll.interval.ms, and "
                "offload slow downstream I/O from the poll loop."
            ),
            metadata={"domain": "streaming", "service": "kafka", "tier": "runbook"},
        ),
        Document(
            id="doc-grpc-deadline",
            title="gRPC Deadline Propagation and Retry Hedging",
            text=(
                "Always propagate context deadlines across microservice hops so cancelled "
                "requests abort downstream database work instead of wasting compute. Pair "
                "idempotent RPCs with bounded retry policies."
            ),
            metadata={"domain": "networking", "service": "grpc", "tier": "architecture"},
        ),
        Document(
            id="doc-otel-trace",
            title="OpenTelemetry Distributed Tracing and Tail Sampling",
            text=(
                "Instrument HTTP and gRPC boundaries with W3C traceparent headers and deploy "
                "OpenTelemetry Collector tail-based sampling to retain 100 percent of error "
                "and high-latency traces while downsampling healthy traffic."
            ),
            metadata={"domain": "observability", "service": "otel", "tier": "core"},
        ),
        Document(
            id="doc-rag-chunk",
            title="Semantic Chunking and Overlap Strategies for RAG Pipelines",
            text=(
                "Split long technical specifications along structural headings with 10 to 15 "
                "percent token overlap so retrieval chunks retain surrounding context without "
                "diluting embedding specificity."
            ),
            metadata={"domain": "search", "service": "rag", "tier": "architecture"},
        ),
        Document(
            id="doc-rag-eval",
            title="Offline Retrieval Evaluation with Recall, MRR, and NDCG",
            text=(
                "Measure retrieval quality independently from LLM generation using curated "
                "query-relevance judgments. Track Recall@k for candidate coverage, MRR@k for "
                "first-hit ranking, and NDCG@k for graded ranking fidelity."
            ),
            metadata={"domain": "search", "service": "rag", "tier": "evaluation"},
        ),
        Document(
            id="doc-sec-mtls",
            title="Zero-Trust Service Mesh Mutual TLS Enforcement",
            text=(
                "Enforce strict mutual TLS between internal workloads using SPIFFE identities "
                "and short-lived X.509 certificates rotated automatically every 24 hours."
            ),
            metadata={"domain": "security", "service": "mesh", "tier": "core"},
        ),
        Document(
            id="doc-gpu-batch",
            title="Dynamic Micro-Batching for Embedding Inference Servers",
            text=(
                "Group concurrent embedding requests into bounded micro-batches with a 15ms "
                "max queue wait to maximize GPU tensor-core utilization while keeping tail "
                "latency predictable."
            ),
            metadata={"domain": "ml-infra", "service": "inference", "tier": "optimization"},
        ),
        Document(
            id="doc-ci-canary",
            title="Automated Canary Rollouts with Error Budget Gates",
            text=(
                "Shift 5 percent of production traffic to canary pods and automatically roll "
                "back deployments if 5xx error rates or p99 latency regressions breach SLO "
                "error budgets over a 10-minute observation window."
            ),
            metadata={"domain": "delivery", "service": "ci-cd", "tier": "core"},
        ),
    ]


def build_eval_queries() -> list[EvalQuery]:
    """Curated 16-query eval set mixing exact codes, typos/stems, and multi-doc conceptual queries."""
    return [
        EvalQuery(
            query="ERR-429-QUOTA",
            relevant_ids={"doc-err-429"},
            description="Exact incident code lookup",
        ),
        EvalQuery(
            query="ERR-503-POOL",
            relevant_ids={"doc-err-503"},
            description="Exact Postgres error code",
        ),
        EvalQuery(
            query="ERR-701-JWT",
            relevant_ids={"doc-err-701"},
            description="Exact security runbook code",
        ),
        EvalQuery(
            query="hybrid vector search fusion combining dense and lexical sparse signals",
            relevant_ids={"doc-qdrant-rrf", "doc-bm25-sparse"},
            relevance_grades={"doc-qdrant-rrf": 2.0, "doc-bm25-sparse": 1.0},
            description="Multi-document hybrid search architecture",
        ),
        EvalQuery(
            query="quantisation oversampled rescorer compressing embedding vectors",
            relevant_ids={"doc-qdrant-quant"},
            description="Morphological / UK spelling variants (no exact stem matches)",
        ),
        EvalQuery(
            query="filterable tenant payload indices hnsw graph",
            relevant_ids={"doc-qdrant-filter"},
            description="Pluralization / morphological variation",
        ),
        EvalQuery(
            query="kubernetes container killed status 137 cgroups",
            relevant_ids={"doc-k8s-oom"},
            description="Exit code + plural variant",
        ),
        EvalQuery(
            query="autoscaling stateless kubernetes workers using prometheus queue metrics",
            relevant_ids={"doc-k8s-hpa"},
            description="Conceptual scaling query",
        ),
        EvalQuery(
            query="postgres autovacuumming dead tuple bloat wraparound",
            relevant_ids={"doc-pg-vacuum"},
            description="Typo + singular/plural mismatch",
        ),
        EvalQuery(
            query="postgresql inverted jsonb fulltext indexing",
            relevant_ids={"doc-pg-hnsw"},
            description="Compound word / morphological variant",
        ),
        EvalQuery(
            query="preventing cache stampeding thundering herd hot keys expiring",
            relevant_ids={"doc-redis-cache"},
            description="Gerund / stem variations",
        ),
        EvalQuery(
            query="CooperativeStickyAssignor rebalancing partition",
            relevant_ids={"doc-kafka-lag"},
            description="Exact Kafka class identifier",
        ),
        EvalQuery(
            query="propagating cancelled rpc timeouts across microservices",
            relevant_ids={"doc-grpc-deadline"},
            description="Conceptual gRPC deadline question",
        ),
        EvalQuery(
            query="opentelemetry traceparent tailsampling error traces",
            relevant_ids={"doc-otel-trace"},
            description="Compound token + exact header name",
        ),
        EvalQuery(
            query="evaluating retriever quality recall mrr ndcg metrics",
            relevant_ids={"doc-rag-eval", "doc-rag-chunk"},
            relevance_grades={"doc-rag-eval": 2.0, "doc-rag-chunk": 1.0},
            description="RAG pipeline evaluation & chunking",
        ),
        EvalQuery(
            query="spiffe x509 mutual tls certificate rotation",
            relevant_ids={"doc-sec-mtls", "doc-err-701"},
            relevance_grades={"doc-sec-mtls": 2.0, "doc-err-701": 1.0},
            description="Zero-trust mTLS & certificate rotation",
        ),
    ]


def main() -> None:
    corpus = build_sample_corpus()
    queries = build_eval_queries()

    engine = HybridSearchEngine(
        collection_name="engineering_kb",
        dense_embedder=HashedNgramDenseEmbedder(dimension=64),
        sparse_encoder=BM25SparseEncoder(k1=1.5, b=0.75),
    )
    ingested = engine.ingest(corpus)
    print(f"Indexed {ingested} documents into in-memory Qdrant collection '{engine.collection_name}'.")
    print(f"BM25 vocabulary size: {engine.sparse_encoder.vocab_size} unique terms.\n")

    evaluator = RetrievalEvaluator(engine)
    comparison = evaluator.compare_modes(queries, k=3)

    print(f"=== Retrieval Benchmark (k=3 across {len(queries)} queries) ===")
    print(evaluator.format_markdown_table(comparison))

    # Demonstrate metadata filtering + progressive fallback
    print("\n=== Progressive Fallback Demo ===")
    strict_response = engine.search(
        "ERR-503-POOL database pool saturation",
        mode="sparse",
        limit=3,
        query_filter={"domain": "security"},  # intentionally mismatched strict filter
        min_results=3,
        enable_fallback=True,
    )
    print(f"Requested mode:     {strict_response.mode}")
    print(f"Effective mode:     {strict_response.effective_mode}")
    print(f"Fallback triggered: {strict_response.fallback_triggered}")
    print(f"Fallback steps:     {strict_response.fallback_steps}")
    print(f"Fallback reason:    {strict_response.fallback_reason}")
    print("Top hits:")
    for hit in strict_response.results:
        print(f"  #{hit.rank} [{hit.id}] (score={hit.score:.4f}) - {hit.title}")


if __name__ == "__main__":
    main()
