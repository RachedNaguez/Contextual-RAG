import re
import math
from typing import Any
import numpy as np


def read_document(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a_arr = np.array(a, dtype=np.float64)
    b_arr = np.array(b, dtype=np.float64)
    denom = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
    if denom == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / denom)


def extract_entities(text: str) -> list[str]:
    patterns = [
        r"\b[A-Z][a-z]+ [A-Z][a-z]+\b",
        r"\b[A-Z][a-z0-9]+(?: [A-Z][a-z0-9]+)*\b",
        r"\b[A-Z]{2,}\b",
    ]
    entities = set()
    for pat in patterns:
        for match in re.finditer(pat, text):
            entities.add(match.group())
    return list(entities)


def merge_chunks_and_relationships(
    seed_chunks: list[dict[str, Any]],
    related: list[dict[str, Any]],
    max_items: int = 5,
) -> list[dict[str, Any]]:
    seen = set()
    merged = []
    for item in seed_chunks + related:
        cid = id(item) if isinstance(item, dict) else hash(str(item))
        if cid not in seen:
            seen.add(cid)
            merged.append(item)
    return merged[:max_items]


def threshold_fallback(
    score: float,
    threshold: float,
    content: str,
    fallback_msg: str = "I don't have enough information to answer that question.",
) -> str:
    if score < threshold:
        return fallback_msg
    return content


def format_context_for_llm(contexts: list[dict[str, Any]]) -> str:
    parts = []
    for i, ctx in enumerate(contexts, 1):
        source = ctx.get("metadata", {}).get("source", "unknown")
        content = ctx.get("content", ctx.get("page_content", ""))
        parts.append(f"[{i}] (Source: {source})\n{content}")
    return "\n\n---\n\n".join(parts)
