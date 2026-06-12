# Contextual RAG

An end-to-end **Retrieval-Augmented Generation** system that combines contextual embeddings, hybrid search, cross-encoder reranking, and graph-based retrieval to deliver accurate answers from a document collection.

```
                      ┌──────────────────────────────────────────────────────────┐
                      │                    Contextual RAG                        │
                      └──────────────────────────────────────────────────────────┘
                                    │
          ┌─────────────────────────┼─────────────────────────────┐
          │                         │                             │
          ▼                         ▼                             ▼
   ┌─────────────┐         ┌───────────────┐           ┌──────────────────┐
   │  Chunking   │ ──────▶ │  Embedding    │ ────────▶ │   Retrieval      │
   │             │         │  & Storage    │           │   & Ranking      │
   └─────────────┘         └───────────────┘           └──────────────────┘
          │                                                    │
          │ ┌────────────┐         ┌───────────┐               │
          │ │ Semantic   │         │ ChromaDB  │               │ ┌──────────────┐
          │ │ Structural │ ──────▶ │ Vector    │               │ │ Hybrid       │
          │ │ Agentic    │         │ Store     │               │ │ Search       │
          │ └────────────┘         └───────────┘               │ │ (BM25+Vector)│
          │                                                    │ │              │
          │ ┌────────────┐         ┌───────────┐               │ │ Reranker     │
          │ │ Contextual │ ──────▶ │ Summarizer│               │ │ (Cross-Enc)  │
          │ │ Embeddings │         │ (LLM)     │               │ │              │
          │ └────────────┘         └───────────┘               │ │ Graph        │
          │                                                    │ │ Traversal    │
          │                                                    │ └──────────────┘
          │                                                    │
          ▼                                                    ▼
   ┌───────────────────────────────────────────────────────────────────────────┐
   │                        LLM Answer Generation                              │
   │            (Gemini / Groq / Anthropic / OpenAI)                           │
   └───────────────────────────────────────────────────────────────────────────┘
```

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Chunking Strategies](#chunking-strategies)
- [Retrieval Pipeline](#retrieval-pipeline)
- [API Reference](#api-reference)
- [Running Tests](#running-tests)
- [Sample Output](#sample-output)
- [Troubleshooting](#troubleshooting)

---

## Features

| Feature | Description |
|---|---|
| **Hybrid Search** | Combines BM25 keyword matching with dense vector embeddings for robust retrieval |
| **Contextual Embeddings** | LLM-generated summaries prepended to each chunk before embedding, improving vector similarity |
| **Cross-Encoder Reranking** | Fine-tunes initial results with a cross-encoder model for precision |
| **Graph Traversal** | Entity-relationship graph built from chunk content enables multi-hop discovery |
| **3 Chunking Strategies** | Semantic (cosine-similarity), Structural (markdown/HTML/plain), Agentic (LLM-guided) |
| **Multi-LLM Support** | Works with Gemini, Groq, Anthropic, and OpenAI; auto-detects provider from API key |
| **Fallback Logic** | Configurable similarity threshold gracefully degrades when no relevant content found |
| **Persistent Vector Store** | ChromaDB on disk — reindexing not needed across restarts |

---

## Project Structure

```
rag-contextual/
├── main.py                         # Demo entry point
├── pyproject.toml                  # Dependencies & build config
├── .env.example                    # Environment variable template
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── config.py                   # RAGConfig — all tunable parameters
│   │
│   ├── chunking/
│   │   ├── __init__.py
│   │   ├── base.py                 # Chunk / ChunkResult dataclasses
│   │   ├── semantic.py             # Sentence-transformer similarity splitter
│   │   ├── structural.py           # Markdown/HTML/plain-text structure splitter
│   │   └── agentic.py              # LLM-guided semantic breakpoint detection
│   │
│   ├── embedding/
│   │   ├── __init__.py
│   │   ├── contextual.py           # ChromaDB wrapper — embed & store, search
│   │   └── summarizer.py           # LLM-powered chunk context summarizer
│   │
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── hybrid.py               # BM25 + vector score fusion
│   │   ├── reranker.py             # Cross-encoder (ms-marco-MiniLM) reranker
│   │   └── graph.py                # NetworkX entity-relationship graph
│   │
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── indexer.py              # Full indexing pipeline (chunk → embed → store → graph)
│   │   └── query.py                # Full query pipeline (retrieve → rerank → graph → generate)
│   │
│   └── utils/
│       ├── __init__.py
│       ├── helpers.py              # cosine_similarity, extract_entities, format_context, etc.
│       └── llm.py                  # LLM client factory + generation (Gemini/Groq/Anthropic/OpenAI)
│
├── data/
│   └── sample_docs/
│       ├── database_benchmark.md   # Database performance comparison (9 chunks)
│       └── lambda_cold_starts.md   # AWS Lambda optimization guide (7 chunks)
│
└── tests/
    ├── __init__.py
    └── test_pipeline.py            # 10 unit tests covering all modules
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager

### Setup

```bash
# Clone the repository
git clone <repo-url>
cd rag-contextual

# Create virtual environment and install dependencies
uv venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

uv sync

# Configure API keys
cp .env.example .env
```

Edit `.env` and set at least one API key:

```ini
# Provider is auto-detected from the first non-empty API key
GROQ_API_KEY=gsk_your_key_here
# or GEMINI_API_KEY=...
# or ANTHROPIC_API_KEY=...
# or OPENAI_API_KEY=...
```

### Run the Demo

```bash
uv run python main.py
```

The demo:
1. Creates 2 sample documents (database benchmark + Lambda cold starts)
2. Indexes them (structural chunking → contextual embeddings → ChromaDB → graph)
3. Runs 3 queries to showcase retrieval + LLM answer generation

### Index Your Own Documents

```python
from src.config import RAGConfig
from src.pipeline.indexer import IndexingPipeline

config = RAGConfig()
indexer = IndexingPipeline(config)

# Single file
result = indexer.index_document("path/to/doc.md", chunk_strategy="structural")

# Directory of .md files
results = indexer.index_directory("data/docs", glob_pattern="*.md")
```

---

## Configuration

All configuration lives in `src/config.py` via the `RAGConfig` dataclass. Override any field:

```python
config = RAGConfig(
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    cross_encoder_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
    chunk_size=512,
    top_k_initial=50,         # Candidates before reranking
    top_k_final=5,            # Final results after reranking
    similarity_threshold=0.45, # Below this → fallback ("I don't know")
    bm25_weight=0.3,          # BM25 contribution in hybrid score
    vector_weight=0.7,        # Vector contribution in hybrid score
    use_hybrid=True,
    use_reranker=True,
    use_graph=False,
    use_contextual_embeddings=True,
)
```

Alternatively, set via environment variables in `.env`:

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | auto-detect | `gemini`, `groq`, `anthropic`, or `openai` |
| `LLM_MODEL` | auto-detect | Model name for the chosen provider |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer for vectors |
| `CROSS_ENCODER_MODEL` | `ms-marco-MiniLM-L-6-v2` | Cross-encoder for reranking |
| `CHUNK_SIZE` | 512 | Max words per chunk |
| `TOP_K_INITIAL` | 50 | Initial candidate pool size |
| `TOP_K_FINAL` | 5 | Final result count |
| `SIMILARITY_THRESHOLD` | 0.45 | Minimum score for fallback |

### LLM Provider Auto-Detection

The system scans your API keys in this order and picks the first non-empty one:

1. `GEMINI_API_KEY` → provider `gemini`, model `gemini-2.0-flash`
2. `GROQ_API_KEY` → provider `groq`, model `llama-3.3-70b-versatile`
3. `ANTHROPIC_API_KEY` → provider `anthropic`, model `claude-sonnet-4-20250514`
4. `OPENAI_API_KEY` → provider `openai`, model `gpt-4o`

Override detection by setting `LLM_PROVIDER` and `LLM_MODEL` explicitly.

---

## Chunking Strategies

### 1. Structural Chunker (`"structural"`)

Detects document format and splits accordingly:

- **Markdown**: Uses `MarkdownHeaderTextSplitter` — splits on `#`, `##`, `###`, `####` headers
- **HTML**: Uses `HTMLSemanticPreservingSplitter` — preserves tables, code blocks, lists
- **Plain text**: Paragraph-based splitting with max-size enforcement

```python
from src.chunking.structural import StructuralChunker
chunker = StructuralChunker(max_chunk_size=512)
result = chunker.chunk(document_text)
```

### 2. Semantic Chunker (`"semantic"`)

Uses sentence-transformer embeddings to detect topic shifts:

- Splits text into sentences
- Computes cosine similarity between adjacent sentence embeddings
- Breaks when similarity drops below threshold AND minimum chunk size is met

```python
from src.chunking.semantic import SemanticChunker
chunker = SemanticChunker(similarity_threshold=0.6, max_chunk_size=512)
result = chunker.chunk(document_text)
```

### 3. Agentic Chunker (`"agentic"`)

Uses an LLM to identify logical breakpoints:

- Sends the entire document to the LLM with a system prompt
- LLM returns JSON with line-number breakpoints
- Falls back to heuristic (heading-based) when LLM is unavailable

```python
from src.chunking.agentic import AgenticChunker
chunker = AgenticChunker(llm_client=some_client, model="gpt-4")
result = chunker.chunk(document_text)
```

```
                    ┌─────────────────────┐
                    │   Raw Document      │
                    └──────────┬──────────┘
                               │
            ┌──────────────────┼──────────────────┐
            ▼                  ▼                  ▼
   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
   │  Structural  │   │   Semantic   │   │   Agentic    │
   │              │   │              │   │              │
   │ # Heading    │   │ Sentence     │   │ LLM finds    │
   │ ## Subhead   │   │ embeddings + │   │ logical      │
   │ Paragraphs   │   │ cosine sim   │   │ breakpoints  │
   └──────────────┘   └──────────────┘   └──────────────┘
          │                   │                   │
          └───────────────────┼───────────────────┘
                              ▼
                    ┌─────────────────────┐
                    │   Chunks with      │
                    │   Metadata         │
                    └─────────────────────┘
```

---

## Retrieval Pipeline

```
   User Query: "How do I reduce cold starts in Lambda?"
          │
          ▼
 ┌────────────────┐
 │  1. Hybrid     │  BM25 keyword scores + Dense vector scores
 │    Search      │  ─── weighted fusion (BM25×0.3, Vector×0.7)
 │    (top_k=50)  │
 └───────┬────────┘
         │ 50 candidates
         ▼
 ┌────────────────┐
 │  2. Graph     │  Entity extraction + BFS traversal
 │    Traversal  │  ─── adds related chunks via entity links
 │    (optional) │
 └───────┬────────┘
         │ up to 50 candidates
         ▼
 ┌────────────────┐
 │  3. Cross-Enc │  ms-marco-MiniLM-L-6-v2 reranking
 │    Reranker   │  ─── precise relevance scoring (sigmoid-normalized)
 │    (top_k=10) │
 └───────┬────────┘
         │ 10 reranked candidates
         ▼
 ┌────────────────┐
 │  4. Threshold │  score < 0.45 * 0.6 → filtered out
 │    Filter     │  ─── if all filtered → fallback response
 │    (top_k=5)  │
 └───────┬────────┘
         │ 5 final candidates
         ▼
 ┌────────────────┐
 │  5. LLM Gen   │  Context + Query → LLM generates answer
 │    Answer      │  ─── Gemini / Groq / Anthropic / OpenAI
 └────────────────┘
```

### Score Flow

```
                    Vector         BM25       Hybrid        Reranker
                  (cosine sim)  (BM25 score)  (fused)    (cross-encoder)

Chunk A (relevant)    0.85         0.45        0.73         0.97
Chunk B (partial)     0.62         0.30        0.52         0.82
Chunk C (irrelevant)  0.15         0.10        0.14         0.12

                                              ×0.7       ×0.3
                                        vector_wt + bm25_wt
```

### Fallback Behavior

When all retrieved chunks fall below `similarity_threshold × 0.6`, the system returns:

```
I don't have enough information to answer that question.
```

This prevents hallucinations when the document collection lacks relevant content.

---

## API Reference

### `RAGConfig`

| Field | Type | Default | Description |
|---|---|---|---|
| `embedding_model` | `str` | `all-MiniLM-L6-v2` | Sentence transformer model name |
| `cross_encoder_model` | `str` | `ms-marco-MiniLM-L-6-v2` | Cross-encoder for reranking |
| `chunk_size` | `int` | 512 | Max words per chunk |
| `top_k_initial` | `int` | 50 | Candidates before reranking |
| `top_k_final` | `int` | 5 | Results after reranking |
| `similarity_threshold` | `float` | 0.45 | Min score; below = fallback |
| `bm25_weight` | `float` | 0.3 | BM25 contribution in hybrid score |
| `vector_weight` | `float` | 0.7 | Vector contribution in hybrid score |
| `max_graph_hops` | `int` | 2 | BFS depth for graph traversal |
| `use_hybrid` | `bool` | True | Enable BM25 + vector fusion |
| `use_reranker` | `bool` | True | Enable cross-encoder reranking |
| `use_graph` | `bool` | False | Enable graph traversal |
| `use_contextual_embeddings` | `bool` | True | Prepend LLM summaries to embeddings |
| `persist_directory` | `str` | `chroma_db/` | ChromaDB storage path |
| `llm_provider` | `str` | auto-detect | `gemini`, `groq`, `anthropic`, `openai` |
| `llm_model` | `str` | auto-detect | Model for chosen provider |
| `has_api_key` | `bool` | (property) | Whether the active provider has a key set |

### `IndexingPipeline`

```python
IndexingPipeline(config)

.index_document(filepath, chunk_strategy, collection_name)     → dict
.index_directory(directory, chunk_strategy, collection_name)   → list[dict]
```

- `chunk_strategy`: `"structural"`, `"semantic"`, or `"agentic"`
- `collection_name`: ChromaDB collection (default `"rag_docs"`)

Returns dict with `source`, `strategy`, `num_chunks`, `num_stored`, `chunks`, `stats`.

### `QueryPipeline`

```python
QueryPipeline(config)

.set_graph(graph_retriever)    # Attach graph from indexer

.retrieve(query, collection_name, top_k, where_filter)          → list[dict]
.query(query, collection_name, top_k, where_filter)             → dict
```

`.query()` returns:
```python
{
    "query": "...",
    "answer": "...",                           # LLM-generated answer
    "contexts": [...],                         # Retrieved chunks
    "scores": [0.997, 0.998, ...],             # Reranker scores
    "fallback_triggered": False,               # True if no relevant content
}
```

---

## Running Tests

```bash
# Run all 10 tests
uv run pytest tests/ -v

# Run with coverage
uv run pytest tests/ --cov=src

# Run specific test
uv run pytest tests/test_pipeline.py::test_bm25 -v
```

### Test Coverage

| Test | What it verifies |
|---|---|
| `test_semantic_chunker` | Splits text by semantic similarity threshold |
| `test_structural_chunker` | Splits markdown by heading structure |
| `test_agentic_chunker` | Falls back to heuristic breakpoints |
| `test_bm25` | BM25 scores > 0, correct source label |
| `test_reranker` | Cross-encoder ranks relevant content higher |
| `test_cosine_similarity` | Identical vectors = 1.0, orthogonal = 0.0 |
| `test_extract_entities` | Extracts proper nouns and acronyms |
| `test_threshold_fallback` | Returns fallback message below threshold |
| `test_chunk_contextual_summary` | Contextualized content prepends summary |
| `test_config_defaults` | Default config has valid provider and flags |

---

## Sample Output

```
======================================================================
  CONTEXTUAL RAG - Full Pipeline Demo
======================================================================

[Config]
  LLM provider : groq
  LLM model    : llama-3.3-70b-versatile
  Hybrid search: True
  Reranker     : True
  Graph        : True
  Contextual   : True
  API key      : [set]

[3/5] Indexing documents (structural chunking + contextual embeddings)...
       Indexed 'database_benchmark.md' -> 9 chunks
       Indexed 'lambda_cold_starts.md' -> 7 chunks

[5/5] Running sample queries...
----------------------------------------------------------------------

  Q: What was the read throughput of EloqDoc and why was it so fast?
  A: The read throughput of EloqDoc peaked at 129,000 QPS. It was so fast
     because it used local NVMe storage, rather than network-attached disks,
     which provided a 16x performance advantage.
  [retrieved 5 chunks, scores: 0.997, 0.997, 0.767, 0.767, 0.480]

  Q: How do I reduce cold starts in Lambda?
  A: To reduce cold starts in Lambda, you can use several strategies:

     1. **SnapStart** — Reduces Java cold starts from seconds to sub-100ms
     2. **VPC peering or NAT gateways** — Minimizes ENI creation overhead
     3. **Provisioned Concurrency** — Eliminates cold starts entirely
  [retrieved 5 chunks, scores: 0.998, 0.998, 0.987, 0.987, 0.901]

  Q: What is the pricing for this database?
  >> I don't have enough information to answer that question.
  [retrieved 0 chunks, scores: ]
```

---

## Troubleshooting

### "To generate a full answer, set a valid API key..."

The LLM call failed (e.g., rate limit, invalid key). Check:
- Your API key is set correctly in `.env`
- You haven't exceeded the provider's rate limit (Groq free tier: 100K TPD)
- The provider/model combination is valid

### No chunks retrieved for a query

Increase the initial search breadth:
```python
RAGConfig(top_k_initial=100, similarity_threshold=0.30)
```

### Duplicate chunk IDs in ChromaDB

Chunk IDs include the source filename stem (e.g., `database_benchmark-0`). If you still see collisions, manually clear ChromaDB:

```bash
rm -rf chroma_db/
```

### BM25 not matching terms

BM25 tokenizes on word boundaries (`\w+`), stripping punctuation. Ensure your query doesn't contain special characters that would affect matching.

---

## Dependencies

```
├── sentence-transformers  — Embedding model & cross-encoder
├── chromadb               — Persistent vector store
├── numpy                  — Numerical operations
├── langchain-text-splitters — Markdown/HTML splitting
├── beautifulsoup4         — HTML parsing
├── networkx               — Entity-relationship graph
├── python-dotenv          — Environment variable loading
├── google-genai           — Gemini API (optional)
├── groq                   — Groq API (optional)
├── anthropic              — Anthropic API (optional)
└── openai                 — OpenAI API (optional)
```

Install with optional provider support:

```bash
# Minimal (Gemini + Groq included by default)
uv sync

# All providers
uv sync --all-extras

# Specific additional provider
uv sync --extra anthropic
```

---

## License

MIT
