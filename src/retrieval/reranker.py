import math
from typing import Any

from sentence_transformers import CrossEncoder


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []

        pairs = []
        for cand in candidates:
            content = cand.get("content", cand.get("page_content", ""))
            pairs.append((query, content))

        if not pairs:
            return candidates[:top_k]

        scores = self.model.predict(pairs)

        for i, cand in enumerate(candidates):
            raw = float(scores[i])
            cand["rerank_score"] = raw
            cand["rerank_score_norm"] = round(_sigmoid(raw), 4)

        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]
