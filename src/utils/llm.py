from typing import Any, Optional

from ..config import RAGConfig


def create_llm_client(config: RAGConfig) -> Any:
    provider = config.llm_provider.lower()

    if provider == "gemini":
        return _create_gemini_client(config)
    elif provider == "groq":
        return _create_groq_client(config)
    elif provider == "anthropic":
        return _create_anthropic_client(config)
    elif provider == "openai":
        return _create_openai_client(config)
    else:
        return None


def _create_gemini_client(config: RAGConfig) -> Optional[Any]:
    if not config.gemini_api_key:
        return None
    try:
        from google import genai
        client = genai.Client(api_key=config.gemini_api_key)
        return client
    except ImportError:
        return None


def _create_groq_client(config: RAGConfig) -> Optional[Any]:
    if not config.groq_api_key:
        return None
    try:
        from groq import Groq
        return Groq(api_key=config.groq_api_key)
    except ImportError:
        return None


def _create_anthropic_client(config: RAGConfig) -> Optional[Any]:
    if not config.anthropic_api_key:
        return None
    try:
        import anthropic
        return anthropic.Anthropic(api_key=config.anthropic_api_key)
    except ImportError:
        return None


def _create_openai_client(config: RAGConfig) -> Optional[Any]:
    if not config.openai_api_key:
        return None
    try:
        from openai import OpenAI
        return OpenAI(api_key=config.openai_api_key)
    except ImportError:
        return None


def llm_generate(
    client: Any,
    provider: str,
    model: str,
    prompt: str,
    max_tokens: int = 1000,
) -> str:
    provider = provider.lower()

    try:
        if provider == "gemini":
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config={"max_output_tokens": max_tokens},
            )
            return response.text.strip()

        elif provider == "groq":
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()

        elif provider == "anthropic":
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text.strip()

        elif provider == "openai":
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content.strip()

    except Exception as e:
        return f""

    return ""
