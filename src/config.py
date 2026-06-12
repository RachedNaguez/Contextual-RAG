import os
from dataclasses import dataclass, field
from typing import Optional


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    return os.getenv(key, default)


_PROVIDER_KEY_MAP = {
    "gemini": ("GEMINI_API_KEY", "gemini-2.0-flash"),
    "groq": ("GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "anthropic": ("ANTHROPIC_API_KEY", "claude-sonnet-4-20250514"),
    "openai": ("OPENAI_API_KEY", "gpt-4o"),
}


def _detect_provider() -> str:
    configured = _env("LLM_PROVIDER")
    if configured and configured.strip():
        return configured.lower()
    for provider, (key_var, _) in _PROVIDER_KEY_MAP.items():
        val = os.getenv(key_var)
        if val and val.strip():
            return provider
    return "gemini"


def _provider_model(provider: str) -> str:
    configured = _env("LLM_MODEL")
    if configured:
        return configured
    info = _PROVIDER_KEY_MAP.get(provider)
    return info[1] if info else "gemini-2.0-flash"


@dataclass
class RAGConfig:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k_initial: int = 50
    top_k_final: int = 5
    similarity_threshold: float = 0.45
    bm25_weight: float = 0.3
    vector_weight: float = 0.7
    max_graph_hops: int = 2
    use_hybrid: bool = True
    use_reranker: bool = True
    use_graph: bool = False
    use_contextual_embeddings: bool = True
    persist_directory: str = field(
        default_factory=lambda: os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "chroma_db"
        )
    )

    llm_provider: str = field(default_factory=_detect_provider)
    llm_model: str = ""

    gemini_api_key: Optional[str] = field(
        default_factory=lambda: _env("GEMINI_API_KEY")
    )
    groq_api_key: Optional[str] = field(
        default_factory=lambda: _env("GROQ_API_KEY")
    )
    anthropic_api_key: Optional[str] = field(
        default_factory=lambda: _env("ANTHROPIC_API_KEY")
    )
    openai_api_key: Optional[str] = field(
        default_factory=lambda: _env("OPENAI_API_KEY")
    )
    cohere_api_key: Optional[str] = field(
        default_factory=lambda: _env("COHERE_API_KEY")
    )

    def __post_init__(self):
        if not self.llm_model:
            self.llm_model = _provider_model(self.llm_provider)
        for key in ("gemini", "groq", "anthropic", "openai", "cohere"):
            attr = f"{key}_api_key"
            val = getattr(self, attr)
            if val is None:
                env_key = f"{key.upper()}_API_KEY"
                setattr(self, attr, os.getenv(env_key))

    @property
    def has_api_key(self) -> bool:
        provider_key_attr = f"{self.llm_provider}_api_key"
        return bool(getattr(self, provider_key_attr, None))
