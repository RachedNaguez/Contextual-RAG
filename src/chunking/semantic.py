import numpy as np
from sentence_transformers import SentenceTransformer

from .base import Chunk, ChunkResult


class SemanticChunker:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_chunk_size: int = 512,
        similarity_threshold: float = 0.6,
        min_chunk_size: int = 50,
    ):
        self.model = SentenceTransformer(model_name)
        self.max_chunk_size = max_chunk_size
        self.similarity_threshold = similarity_threshold
        self.min_chunk_size = min_chunk_size

    def _split_sentences(self, text: str) -> list[str]:
        import re
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def chunk(self, text: str, metadata: dict | None = None) -> ChunkResult:
        sentences = self._split_sentences(text)
        if not sentences:
            return ChunkResult(chunks=[], strategy="semantic")

        embeddings = self.model.encode(sentences, show_progress_bar=False)
        chunks = []
        current_chunk_sentences: list[str] = []
        current_chunk_start = 0

        for i in range(len(sentences)):
            current_chunk_sentences.append(sentences[i])
            current_text = " ".join(current_chunk_sentences)
            current_len = len(current_text.split())

            if i < len(sentences) - 1:
                sim = float(np.dot(embeddings[i], embeddings[i + 1]) / (
                    np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i + 1])
                    + 1e-10
                ))
            else:
                sim = 1.0

            should_split = (
                current_len >= self.max_chunk_size
                or (sim < self.similarity_threshold and current_len >= self.min_chunk_size)
            )

            if should_split:
                chunk_text = " ".join(current_chunk_sentences)
                chunk_meta = dict(metadata or {})
                chunk_meta.update({
                    "strategy": "semantic",
                    "chunk_size": current_len,
                    "sentence_start": current_chunk_start,
                    "sentence_end": i,
                })
                chunk_id = f"semantic-{len(chunks)}"
                chunks.append(Chunk(
                    content=chunk_text,
                    metadata=chunk_meta,
                    chunk_id=chunk_id,
                ))
                current_chunk_sentences = []
                current_chunk_start = i + 1

        if current_chunk_sentences:
            chunk_text = " ".join(current_chunk_sentences)
            chunk_meta = dict(metadata or {})
            chunk_meta.update({
                "strategy": "semantic",
                "chunk_size": len(chunk_text.split()),
                "sentence_start": current_chunk_start,
                "sentence_end": len(sentences) - 1,
            })
            chunks.append(Chunk(
                content=chunk_text,
                metadata=chunk_meta,
                chunk_id=f"semantic-{len(chunks)}",
            ))

        stats = {"num_chunks": len(chunks), "method": "semantic_similarity"}
        return ChunkResult(chunks=chunks, strategy="semantic", stats=stats)
