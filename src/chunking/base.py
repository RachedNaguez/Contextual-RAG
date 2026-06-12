from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_id: str = ""
    contextual_summary: str = ""

    @property
    def contextualized_content(self) -> str:
        if self.contextual_summary:
            return f"{self.contextual_summary}\n\n{self.content}"
        return self.content


@dataclass
class ChunkResult:
    chunks: list[Chunk]
    strategy: str = ""
    stats: dict[str, Any] = field(default_factory=dict)
