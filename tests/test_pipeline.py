import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import RAGConfig
from src.chunking.semantic import SemanticChunker
from src.chunking.structural import StructuralChunker
from src.chunking.agentic import AgenticChunker
from src.retrieval.hybrid import BM25
from src.retrieval.reranker import Reranker
from src.utils.helpers import cosine_similarity, extract_entities, threshold_fallback
from src.chunking.base import Chunk


SAMPLE_TEXT = """# Database Performance Benchmark

## Methodology
We used YCSB 0.18.0 with 1 billion records.

## Results
Read throughput peaked at 8,000 QPS for MongoDB and 10,000 QPS for FerretDB.
EloqDoc reached 129,000 QPS due to local NVMe storage.

## Conclusion
Local NVMe provides a 16x advantage."""


def test_semantic_chunker():
    chunker = SemanticChunker(max_chunk_size=100, similarity_threshold=0.5)
    result = chunker.chunk(SAMPLE_TEXT)
    assert len(result.chunks) > 0
    assert result.strategy == "semantic"
    for chunk in result.chunks:
        assert len(chunk.content) > 0


def test_structural_chunker():
    chunker = StructuralChunker(max_chunk_size=512)
    result = chunker.chunk(SAMPLE_TEXT)
    assert len(result.chunks) > 0
    assert "structural" in result.strategy


def test_agentic_chunker():
    chunker = AgenticChunker()
    result = chunker.chunk(SAMPLE_TEXT)
    assert len(result.chunks) > 0
    assert result.strategy == "agentic"


def test_bm25():
    docs = [
        "MongoDB achieved 8000 QPS read throughput",
        "FerretDB achieved 10000 QPS",
        "EloqDoc reached 129000 QPS with NVMe",
    ]
    bm25 = BM25()
    bm25.fit(docs)
    results = bm25.search("NVMe throughput", top_k=2)
    assert len(results) <= 2
    for r in results:
        assert r["score"] > 0
        assert r["source"] == "bm25"


def test_reranker():
    reranker = Reranker()
    candidates = [
        {"content": "MongoDB achieved 8000 QPS read throughput", "score": 0.5},
        {"content": "The weather is nice today", "score": 0.8},
    ]
    results = reranker.rerank("database performance", candidates, top_k=2)
    assert len(results) == 2
    assert results[0]["rerank_score"] >= results[1]["rerank_score"]


def test_cosine_similarity():
    a = [1.0, 0.0, 0.0]
    b = [1.0, 0.0, 0.0]
    c = [0.0, 1.0, 0.0]
    assert abs(cosine_similarity(a, b) - 1.0) < 1e-6
    assert abs(cosine_similarity(a, c)) < 1e-6


def test_extract_entities():
    text = "Sarah Chen leads Project Phoenix for Q4 2025 roadmap."
    entities = extract_entities(text)
    assert len(entities) > 0


def test_threshold_fallback():
    result = threshold_fallback(0.3, 0.5, "Some content")
    assert "don't have enough information" in result
    result = threshold_fallback(0.7, 0.5, "Some content")
    assert result == "Some content"


def test_chunk_contextual_summary():
    chunk = Chunk(
        content="Read throughput peaked at 8,000 QPS.",
        metadata={"source": "benchmark.md"},
        chunk_id="test-1",
    )
    chunk.contextual_summary = "This is from a database benchmark."
    ctx = chunk.contextualized_content
    assert "database benchmark" in ctx
    assert "8,000 QPS" in ctx


def test_config_defaults():
    config = RAGConfig()
    assert config.llm_provider in ("gemini", "groq", "anthropic", "openai")
    assert config.use_hybrid is True
    assert config.use_reranker is True
