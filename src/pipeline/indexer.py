import os
from typing import Any

from ..config import RAGConfig
from ..chunking.base import ChunkResult
from ..chunking.semantic import SemanticChunker
from ..chunking.structural import StructuralChunker
from ..chunking.agentic import AgenticChunker
from ..embedding.contextual import ContextualEmbedder
from ..embedding.summarizer import ChunkSummarizer
from ..retrieval.graph import GraphRetriever
from ..utils.helpers import read_document


class IndexingPipeline:
    def __init__(self, config: RAGConfig | None = None):
        self.config = config or RAGConfig()
        self.summarizer = ChunkSummarizer(self.config)
        self.embedder = ContextualEmbedder(self.config, summarizer=self.summarizer)
        self.semantic_chunker = SemanticChunker(
            model_name=self.config.embedding_model,
            max_chunk_size=self.config.chunk_size,
        )
        self.structural_chunker = StructuralChunker(
            max_chunk_size=self.config.chunk_size,
        )
        self.agentic_chunker = AgenticChunker(
            max_chunk_size=self.config.chunk_size,
        )
        self.graph = GraphRetriever(max_hops=self.config.max_graph_hops)

    def index_document(
        self,
        filepath: str,
        chunk_strategy: str = "structural",
        collection_name: str = "rag_docs",
        additional_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Document not found: {filepath}")

        full_text = read_document(filepath)
        source_name = os.path.basename(filepath)
        source_stem = os.path.splitext(source_name)[0].replace(" ", "_")

        metadata = {
            "source": source_name,
            "filepath": filepath,
            "strategy": chunk_strategy,
        }
        if additional_metadata:
            metadata.update(additional_metadata)

        if chunk_strategy == "semantic":
            chunk_result = self.semantic_chunker.chunk(full_text, metadata)
        elif chunk_strategy == "agentic":
            chunk_result = self.agentic_chunker.chunk(full_text, metadata)
        else:
            chunk_result = self.structural_chunker.chunk(full_text, metadata)

        for i, c in enumerate(chunk_result.chunks):
            c.chunk_id = f"{source_stem}-{i}"

        num_stored = self.embedder.embed_and_store(
            chunks=chunk_result.chunks,
            full_document=full_text if self.config.use_contextual_embeddings else "",
            collection_name=collection_name,
        )

        if self.config.use_graph:
            chunk_dicts = [
                {
                    "id": c.chunk_id,
                    "content": c.content,
                    "metadata": c.metadata,
                }
                for c in chunk_result.chunks
            ]
            self.graph.build_from_chunks(chunk_dicts)

        return {
            "source": source_name,
            "strategy": chunk_strategy,
            "num_chunks": len(chunk_result.chunks),
            "num_stored": num_stored,
            "chunks": chunk_result.chunks,
            "stats": chunk_result.stats,
        }

    def index_directory(
        self,
        directory: str,
        chunk_strategy: str = "structural",
        collection_name: str = "rag_docs",
        glob_pattern: str = "*.md",
    ) -> list[dict[str, Any]]:
        import glob as glob_mod

        results = []
        pattern = os.path.join(directory, glob_pattern)
        for filepath in glob_mod.glob(pattern):
            try:
                result = self.index_document(
                    filepath=filepath,
                    chunk_strategy=chunk_strategy,
                    collection_name=collection_name,
                    additional_metadata={"directory": directory},
                )
                results.append(result)
            except Exception as e:
                results.append({
                    "source": os.path.basename(filepath),
                    "error": str(e),
                })
        return results
