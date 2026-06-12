import json
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from typing import Any

from ..chunking.base import Chunk
from ..config import RAGConfig
from .summarizer import ChunkSummarizer


_CHROMA_SCALAR_TYPES = (str, int, float, bool)


def _chroma_safe_metadata(meta: dict) -> dict:
    safe = {}
    for k, v in meta.items():
        if isinstance(v, _CHROMA_SCALAR_TYPES):
            safe[k] = v
        elif isinstance(v, (list, tuple)):
            safe[k] = json.dumps(v)
        elif isinstance(v, dict):
            safe[k] = json.dumps(v)
        elif v is None:
            safe[k] = ""
        else:
            safe[k] = str(v)
    return safe


class ContextualEmbedder:
    def __init__(self, config: RAGConfig, summarizer: ChunkSummarizer | None = None):
        self.config = config
        self.model = SentenceTransformer(config.embedding_model)
        self.summarizer = summarizer or ChunkSummarizer(config)

        self.chroma_client = chromadb.PersistentClient(
            path=config.persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )

    def get_or_create_collection(self, name: str = "rag_docs"):
        return self.chroma_client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def embed_and_store(
        self,
        chunks: list[Chunk],
        full_document: str = "",
        collection_name: str = "rag_docs",
        batch_size: int = 32,
    ) -> int:
        collection = self.get_or_create_collection(collection_name)

        contexts_to_embed: list[str] = []
        all_metadatas: list[dict[str, Any]] = []
        all_ids: list[str] = []
        original_contents: list[str] = []

        for chunk in chunks:
            if self.config.use_contextual_embeddings and full_document:
                summary = self.summarizer.generate_summary(chunk.content, full_document)
                chunk.contextual_summary = summary
                text_to_embed = chunk.contextualized_content
            else:
                text_to_embed = chunk.content

            contexts_to_embed.append(text_to_embed)
            original_contents.append(chunk.content)

            meta = dict(chunk.metadata)
            meta.update({
                "original_content": chunk.content[:500],
                "has_summary": bool(chunk.contextual_summary),
                "chunk_id": chunk.chunk_id,
            })
            all_metadatas.append(_chroma_safe_metadata(meta))
            all_ids.append(chunk.chunk_id or f"chunk-{len(all_ids)}")

        for i in range(0, len(contexts_to_embed), batch_size):
            batch_texts = contexts_to_embed[i:i + batch_size]
            batch_metas = all_metadatas[i:i + batch_size]
            batch_ids = all_ids[i:i + batch_size]

            embeddings = self.model.encode(batch_texts, show_progress_bar=False).tolist()

            collection.add(
                embeddings=embeddings,
                documents=original_contents[i:i + batch_size],
                metadatas=batch_metas,
                ids=batch_ids,
            )

        return len(chunks)

    def search(
        self,
        query: str,
        collection_name: str = "rag_docs",
        n_results: int = 10,
        where_filter: dict | None = None,
    ) -> list[dict[str, Any]]:
        collection = self.get_or_create_collection(collection_name)
        query_embedding = self.model.encode([query], show_progress_bar=False).tolist()[0]

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                raw_distance = results["distances"][0][i] if results["distances"] else 1.0
                vector_score = max(0.0, 1.0 - raw_distance)
                output.append({
                    "id": results["ids"][0][i],
                    "content": results["documents"][0][i] if results["documents"] else "",
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": vector_score,
                    "vector_score": vector_score,
                    "source": "vector",
                })
        return output
