#!/usr/bin/env python3
"""
Contextual RAG — End-to-end Retrieval-Augmented Generation
with contextual embeddings, hybrid search, reranking, and graph retrieval.

Supported LLM providers: Gemini, Groq, Anthropic, OpenAI
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))
load_dotenv()

from src.config import RAGConfig
from src.pipeline.indexer import IndexingPipeline
from src.pipeline.query import QueryPipeline


def setup_demo_data():
    sample_dir = Path(__file__).parent / "data" / "sample_docs"
    sample_dir.mkdir(parents=True, exist_ok=True)

    db_benchmark = sample_dir / "database_benchmark.md"
    if not db_benchmark.exists():
        db_benchmark.write_text(
            """# Database Performance Benchmark (January 2026)

## Testing Methodology
We used YCSB 0.18.0 with 1 billion records and uniform distribution.
Each test ran 2 million operations across varying thread counts.

## Hardware Configuration
All benchmarks were conducted on the z3-highmem-14 instance
with 128 vCPUs and 448 GB RAM.

### MongoDB Setup
MongoDB was configured with WiredTiger storage engine and 100GB cache.
Read concern was set to majority, write concern to acknowledged.

### FerretDB Setup
FerretDB 2.0 was deployed with PostgreSQL backend.
Connection pool size was set to 200.

### EloqDoc Setup
EloqDoc used local NVMe storage rather than network-attached disks.
This was the key differentiator in performance.

## Results

### Read Throughput
Read throughput peaked at 8,000 QPS for MongoDB and 10,000 QPS for FerretDB.
However, EloqDoc reached 129,000 QPS at 512 threads due to its use of local
NVMe storage rather than network-attached disks.

### Write Throughput
Write throughput showed a smaller gap: MongoDB achieved 5,000 QPS,
FerretDB 6,200 QPS, and EloqDoc 45,000 QPS.

### Latency Comparison
P99 latency for reads: MongoDB 45ms, FerretDB 38ms, EloqDoc 4ms.
The local NVMe storage reduced latency by 60% compared to network-attached disks.

## Conclusion
EloqDoc's use of local NVMe storage provides a 16x performance advantage
over traditional network-attached database configurations
in high-concurrency read workloads.
""",
            encoding="utf-8",
        )

    lambda_cold_starts = sample_dir / "lambda_cold_starts.md"
    if not lambda_cold_starts.exists():
        lambda_cold_starts.write_text(
            """# Optimizing AWS Lambda Cold Starts

## Overview
Cold starts occur when Lambda needs to initialize a new execution environment.
This adds latency to function invocations.

## Key Strategies

### 1. Provisioned Concurrency
Provisioned concurrency keeps a specified number of execution environments
initialized and ready. This eliminates cold starts entirely
for the provisioned capacity.

### 2. VPC Configuration
Lambda functions in a VPC require ENI (Elastic Network Interface) creation,
which adds 10-15 seconds to cold starts. Use VPC peering or NAT gateways
to minimize this overhead.

### 3. SnapStart (Java/Python)
SnapStart takes a snapshot of the initialized execution environment
and resumes from it on invocation. This reduces cold start latency
from seconds to sub-100ms for Java functions.

### 4. Memory Allocation
Increasing memory allocation also increases CPU allocation,
which can speed up initialization time.
Functions with 1024MB or more initialize faster.

### 5. Language Runtime
Node.js and Python have the fastest cold starts (~100ms).
Java and .NET are slower (~1-5s) due to JVM/runtime initialization.
Use SnapStart for Java to mitigate this.

## Benchmark Results
| Strategy | Cold Start Latency | Cost Impact |
|---|---|---|
| No optimization | 2-5s | Baseline |
| Provisioned Concurrency | ~10ms | +100% |
| SnapStart | ~100ms | No additional cost |
| 1024MB Memory | ~1s | +60% |
| Python + VPC | ~3s | Baseline + VPC costs |
""",
            encoding="utf-8",
        )

    return [str(db_benchmark), str(lambda_cold_starts)]


def print_config(config: RAGConfig):
    print(f"  LLM provider : {config.llm_provider}")
    print(f"  LLM model    : {config.llm_model}")
    print(f"  Hybrid search: {config.use_hybrid}")
    print(f"  Reranker     : {config.use_reranker}")
    print(f"  Graph        : {config.use_graph}")
    print(f"  Contextual   : {config.use_contextual_embeddings}")
    print(f"  API key      : {'[set]' if config.has_api_key else '[not set]'}")


def main():
    print("=" * 70)
    print("  CONTEXTUAL RAG - Full Pipeline Demo")
    print("=" * 70)

    config = RAGConfig(
        use_hybrid=True,
        use_reranker=True,
        use_graph=True,
        use_contextual_embeddings=True,
        similarity_threshold=0.30,
        top_k_initial=100,
        top_k_final=5,
    )

    print("\n[Config]")
    print_config(config)

    print("\n[1/5] Setting up demo documents...")
    doc_paths = setup_demo_data()
    print(f"       Ready: {len(doc_paths)} sample documents")

    print("\n[2/5] Initializing indexing pipeline...")
    indexer = IndexingPipeline(config)

    print("\n[3/5] Indexing documents (structural chunking + contextual embeddings)...")
    for doc_path in doc_paths:
        result = indexer.index_document(
            filepath=doc_path,
            chunk_strategy="structural",
            collection_name="rag_demo",
        )
        print(f"       Indexed '{result['source']}' -> {result['num_chunks']} chunks")

    print("\n[4/5] Initializing query pipeline...")
    query_pipeline = QueryPipeline(config)
    query_pipeline.set_graph(indexer.graph)

    print("\n[5/5] Running sample queries...")
    print("-" * 70)

    sample_queries = [
        "What was the read throughput of EloqDoc and why was it so fast?",
        "How do I reduce cold starts in Lambda?",
        "What is the pricing for this database?",
    ]

    for q in sample_queries:
        print(f"\n  Q: {q}")
        result = query_pipeline.query(
            query=q,
            collection_name="rag_demo",
            top_k=5,
        )

        if result.get("fallback_triggered"):
            print(f"  >> {result['answer']}")
        else:
            print(f"  A: {result['answer']}")

        num_ctx = len(result.get("contexts", []))
        scores = result.get("scores", [])
        print(f"  [retrieved {num_ctx} chunks, scores: {', '.join(f'{s:.3f}' for s in scores)}]")

    print()
    print("=" * 70)
    print("  Demo complete.")
    print()
    print("  To use an LLM for smart summaries & answers:")
    print("    1. Copy .env.example to .env")
    print("    2. Set your API key (GEMINI_API_KEY, GROQ_API_KEY, etc.)")
    print("    3. Run again")
    print()
    print("  Without an LLM key, the system still demonstrates:")
    print("    - Structural/semantic chunking")
    print("    - Hybrid retrieval (BM25 + vector)")
    print("    - Cross-encoder reranking")
    print("    - Graph-based relationship traversal")
    print("=" * 70)


if __name__ == "__main__":
    main()
