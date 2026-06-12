from typing import Any, Optional

from ..config import RAGConfig
from ..utils.llm import llm_generate, create_llm_client


CONTEXT_SUMMARIZER_PROMPT = """Here is the document:
<document>
{{FULL_DOCUMENT}}
</document>

Here is the chunk we want to situate within the document:
<chunk>
{{CHUNK_CONTENT}}
</chunk>

Please provide a concise context (2-3 sentences) that explains what this chunk is about and where it fits in the document. This context will be prepended to the chunk to improve retrieval. Focus on: what the chunk discusses, which section it belongs to, and any key entities or concepts it references."""


class ChunkSummarizer:
    def __init__(self, config: RAGConfig | None = None):
        self.config = config or RAGConfig()
        self.client: Any = None
        if (
            self.config.use_contextual_embeddings
            and self.config.gemini_api_key
            or self.config.groq_api_key
            or self.config.anthropic_api_key
            or self.config.openai_api_key
        ):
            try:
                self.client = create_llm_client(self.config)
            except Exception:
                self.client = None

    def generate_summary(self, chunk_content: str, full_document: str) -> str:
        if self.client is None:
            return self._default_summary(chunk_content)

        prompt = CONTEXT_SUMMARIZER_PROMPT.replace(
            "{{FULL_DOCUMENT}}", full_document
        ).replace("{{CHUNK_CONTENT}}", chunk_content)

        try:
            result = llm_generate(
                client=self.client,
                provider=self.config.llm_provider,
                model=self.config.llm_model,
                prompt=prompt,
                max_tokens=300,
            )
            if result:
                return result
        except Exception:
            pass

        return self._default_summary(chunk_content)

    def _default_summary(self, chunk_content: str) -> str:
        first_line = chunk_content.strip().split("\n")[0][:100]
        words = chunk_content.split()
        return f"This chunk discusses: {first_line}... It contains approximately {len(words)} words."
