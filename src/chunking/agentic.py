import json
import re
from typing import Optional

from .base import Chunk, ChunkResult


class AgenticChunker:
    def __init__(
        self,
        llm_client=None,
        model: str = "claude-sonnet-4-20250514",
        max_chunk_size: int = 512,
    ):
        self.llm_client = llm_client
        self.model = model
        self.max_chunk_size = max_chunk_size

    def _call_llm(self, prompt: str) -> str:
        if self.llm_client is None:
            return self._heuristic_breaks(prompt)
        try:
            if hasattr(self.llm_client, "messages") and hasattr(self.llm_client, "create"):
                response = self.llm_client.messages.create(
                    model=self.model,
                    max_tokens=2000,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.content[0].text
            elif hasattr(self.llm_client, "chat") and hasattr(self.llm_client.chat, "completions"):
                response = self.llm_client.chat.completions.create(
                    model=self.model.replace("claude", "gpt-4"),
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.choices[0].message.content
            else:
                return self._heuristic_breaks(prompt)
        except Exception:
            return self._heuristic_breaks(prompt)

    def _heuristic_breaks(self, text: str) -> str:
        return json.dumps({"breakpoints": []})

    def chunk(self, text: str, metadata: Optional[dict] = None) -> ChunkResult:
        system_prompt = """You are an expert document analyzer. Given a document, identify the logical breakpoints where one coherent section ends and another begins.

Return your answer as JSON with a single key "breakpoints" containing a list of integer line numbers (0-indexed) where breaks should occur.

Guidelines:
- Break at major topic shifts
- Break between distinct sections/paragraphs
- Keep chunks roughly 200-500 words
- Do NOT break mid-sentence
- Prioritize semantic coherence over exact size"""

        user_prompt = f"{system_prompt}\n\nDocument:\n{text}"

        result = self._call_llm(user_prompt)

        breakpoints = []
        try:
            parsed = json.loads(result)
            breakpoints = parsed.get("breakpoints", [])
        except (json.JSONDecodeError, TypeError):
            breakpoints = self._fallback_breakpoints(text)

        lines = text.split("\n")
        chunks = []
        start = 0

        for bp in sorted(breakpoints):
            if bp <= start or bp >= len(lines):
                continue
            chunk_text = "\n".join(lines[start:bp]).strip()
            if not chunk_text:
                start = bp
                continue
            chunk_meta = dict(metadata or {})
            chunk_meta.update({
                "strategy": "agentic",
                "line_start": start,
                "line_end": bp - 1,
            })
            chunks.append(Chunk(
                content=chunk_text,
                metadata=chunk_meta,
                chunk_id=f"agentic-{len(chunks)}",
            ))
            start = bp

        remaining = "\n".join(lines[start:]).strip()
        if remaining:
            chunk_meta = dict(metadata or {})
            chunk_meta.update({
                "strategy": "agentic",
                "line_start": start,
                "line_end": len(lines) - 1,
            })
            chunks.append(Chunk(
                content=remaining,
                metadata=chunk_meta,
                chunk_id=f"agentic-{len(chunks)}",
            ))

        stats = {"num_chunks": len(chunks), "method": "agentic_llm"}
        return ChunkResult(chunks=chunks, strategy="agentic", stats=stats)

    def _fallback_breakpoints(self, text: str) -> list[int]:
        lines = text.split("\n")
        breakpoints = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            if re.match(r"^#{1,6}\s", stripped):
                breakpoints.append(i)
            elif re.match(r"^={3,}$", stripped) or re.match(r"^\-{3,}$", stripped):
                breakpoints.append(i)
            elif stripped.isupper() and len(stripped) > 3 and len(stripped) < 80:
                breakpoints.append(i)
        return breakpoints
