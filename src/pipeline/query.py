from typing import Any

from ..config import RAGConfig
from ..embedding.contextual import ContextualEmbedder
from ..retrieval.hybrid import HybridRetriever
from ..retrieval.reranker import Reranker
from ..retrieval.graph import GraphRetriever
from ..utils.helpers import format_context_for_llm
from ..utils.llm import llm_generate, create_llm_client


class QueryPipeline:
    def __init__(self, config: RAGConfig | None = None):
        self.config = config or RAGConfig()
        self.reranker = Reranker(model_name=self.config.cross_encoder_model)
        self.embedder = ContextualEmbedder(self.config)
        self.retriever = HybridRetriever(
            config=self.config,
            vector_store=self.embedder,
            reranker=self.reranker,
        )
        self.graph = GraphRetriever(max_hops=self.config.max_graph_hops)
        self._llm_client = None

    def _get_llm_client(self) -> Any:
        if self._llm_client is None:
            try:
                self._llm_client = create_llm_client(self.config)
            except Exception:
                self._llm_client = None
        return self._llm_client

    def set_graph(self, graph: GraphRetriever):
        self.graph = graph

    def retrieve(
        self,
        query: str,
        collection_name: str = "rag_docs",
        top_k: int | None = None,
        where_filter: dict | None = None,
        use_fallback: bool = True,
    ) -> list[dict[str, Any]]:
        top_k = top_k or self.config.top_k_final

        candidates = self.retriever.retrieve(
            query=query,
            collection_name=collection_name,
            top_k_final=top_k * 2,
            where_filter=where_filter,
        )

        if self.config.use_graph and self.graph:
            graph_results = self.graph.traverse(
                seed_chunks=candidates,
                max_hops=self.config.max_graph_hops,
            )
            seen_ids = {c.get("id") for c in candidates if c.get("id")}
            merged = list(candidates)
            for gr in graph_results:
                if gr.get("id") not in seen_ids:
                    merged.append(gr)
            candidates = merged

        candidates = candidates[:top_k * 2]

        if use_fallback:
            filtered = []
            for c in candidates:
                vscore = c.get("vector_score", c.get("score", 0))
                rs_score = c.get("rerank_score_norm", 0.5)
                effective = rs_score if c.get("rerank_score_norm") is not None else vscore
                if effective >= self.config.similarity_threshold * 0.6:
                    filtered.append(c)
            if not filtered:
                return [
                    {
                        "content": "",
                        "metadata": {"fallback": True},
                        "score": 0.0,
                        "fallback_message": "I don't have enough information to answer that question.",
                    }
                ]
            return filtered[:top_k]

        return candidates[:top_k]

    def query(
        self,
        query: str,
        collection_name: str = "rag_docs",
        top_k: int | None = None,
        where_filter: dict | None = None,
    ) -> dict[str, Any]:
        retrieved = self.retrieve(
            query=query,
            collection_name=collection_name,
            top_k=top_k,
            where_filter=where_filter,
        )

        if retrieved and retrieved[0].get("metadata", {}).get("fallback"):
            return {
                "query": query,
                "answer": retrieved[0]["fallback_message"],
                "contexts": [],
                "scores": [],
                "fallback_triggered": True,
            }

        context_text = format_context_for_llm(retrieved)
        scores = [
            c.get("rerank_score_norm", c.get("score", 0))
            for c in retrieved
        ]

        answer = self._generate_answer(query=query, context=context_text)

        return {
            "query": query,
            "answer": answer,
            "contexts": retrieved,
            "scores": scores,
            "fallback_triggered": False,
        }

    def _generate_answer(self, query: str, context: str) -> str:
        client = self._get_llm_client()
        if client is None:
            return self._default_answer(query, context)

        prompt = f"""You are a helpful assistant. Use the following context to answer the user's question. If the context doesn't contain enough information to answer, say "I don't have enough information to answer that."

Context:
{context}

Question: {query}

Answer:"""

        try:
            result = llm_generate(
                client=client,
                provider=self.config.llm_provider,
                model=self.config.llm_model,
                prompt=prompt,
                max_tokens=1000,
            )
            if result:
                return result
        except Exception:
            pass

        return self._default_answer(query, context)

    def _default_answer(self, query: str, context: str) -> str:
        if not context.strip():
            return "I don't have enough information to answer that question."
        return (
            f"To generate a full answer, set a valid API key for "
            f"{self.config.llm_provider} in the .env file.\n\n"
            f"Retrieved context available ({len(context)} chars)."
        )
