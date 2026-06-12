import math
import re
from collections import Counter
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from ..config import RAGConfig
from .reranker import Reranker


def _bm25_tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter] = []
        self.doc_lengths: list[int] = []
        self.avg_doc_length: float = 0.0
        self.num_docs: int = 0
        self.idf: dict[str, float] = {}

    def fit(self, documents: list[str]):
        self.num_docs = len(documents)
        tokenized = [_bm25_tokenize(d) for d in documents]
        self.doc_lengths = [len(tokens) for tokens in tokenized]
        self.avg_doc_length = sum(self.doc_lengths) / max(self.num_docs, 1)
        self.doc_freqs = [Counter(tokens) for tokens in tokenized]

        df: Counter = Counter()
        for tokens in tokenized:
            for term in set(tokens):
                df[term] += 1

        self.idf = {
            term: math.log(1 + (self.num_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        query_terms = _bm25_tokenize(query)
        scores = np.zeros(self.num_docs)

        for term in query_terms:
            if term not in self.idf:
                continue
            idf_val = self.idf[term]
            for i in range(self.num_docs):
                tf = self.doc_freqs[i].get(term, 0)
                if tf > 0:
                    numerator = tf * (self.k1 + 1)
                    denominator = tf + self.k1 * (
                        1 - self.b + self.b * self.doc_lengths[i] / self.avg_doc_length
                    )
                    scores[i] += idf_val * (numerator / denominator)

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append({
                    "index": int(idx),
                    "score": float(scores[idx]),
                    "source": "bm25",
                })
        return results


class HybridRetriever:
    def __init__(
        self,
        config: RAGConfig,
        vector_store,
        reranker: Reranker | None = None,
    ):
        self.config = config
        self.vector_store = vector_store
        self.reranker = reranker
        self.bm25 = BM25()
        self._bm25_fitted = False

    def _get_all_documents(self, collection_name: str = "rag_docs") -> list[str]:
        collection = self.vector_store.get_or_create_collection(collection_name)
        all_data = collection.get(include=["documents"])
        return all_data.get("documents", [])

    def _fit_bm25(self, collection_name: str = "rag_docs"):
        docs = self._get_all_documents(collection_name)
        if docs:
            self.bm25.fit(docs)
            self._bm25_fitted = True

    def retrieve(
        self,
        query: str,
        collection_name: str = "rag_docs",
        top_k_initial: int | None = None,
        top_k_final: int | None = None,
        where_filter: dict | None = None,
    ) -> list[dict[str, Any]]:
        top_k_initial = top_k_initial or self.config.top_k_initial
        top_k_final = top_k_final or self.config.top_k_final

        vector_results = self.vector_store.search(
            query=query,
            collection_name=collection_name,
            n_results=top_k_initial,
            where_filter=where_filter,
        )

        if self.config.use_hybrid:
            if not self._bm25_fitted:
                self._fit_bm25(collection_name)

            if self._bm25_fitted:
                bm25_results = self.bm25.search(query, top_k=top_k_initial)

                doc_map = {}
                for vr in vector_results:
                    doc_map[vr["id"]] = vr

                merged = {}
                bm25_weight = self.config.bm25_weight
                vector_weight = self.config.vector_weight

                for vr in vector_results:
                    vs = vr.get("vector_score", vr["score"])
                    merged[vr["id"]] = {
                        **vr,
                        "vector_score": vs,
                        "score": vr["score"] * vector_weight,
                        "bm25_score": 0.0,
                    }

                for br in bm25_results:
                    doc_id = f"chunk-{br['index']}"
                    if doc_id in merged:
                        merged[doc_id]["score"] += br["score"] * bm25_weight
                        merged[doc_id]["bm25_score"] = br["score"]
                    elif br["index"] < len(self._get_all_documents(collection_name)):
                        docs = self._get_all_documents(collection_name)
                        if br["index"] < len(docs):
                            merged[doc_id] = {
                                "id": doc_id,
                                "content": docs[br["index"]],
                                "metadata": {},
                                "score": br["score"] * bm25_weight,
                                "bm25_score": br["score"],
                                "source": "bm25",
                            }

                candidates = sorted(merged.values(), key=lambda x: x["score"], reverse=True)
            else:
                candidates = vector_results
        else:
            candidates = vector_results

        if self.config.use_reranker and self.reranker:
            reranked = self.reranker.rerank(query, candidates, top_k=top_k_final)
            return reranked

        return candidates[:top_k_final]
