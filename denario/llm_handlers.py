from __future__ import annotations

from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from .key_manager import KeyManager
from .llm import resolve_provider


def build_chat_model(
    *,
    model: str,
    temperature: float | None,
    keys: KeyManager,
    provider: str | None = None,
) -> Any:
    """Instantiate the LangChain chat model for the configured provider."""

    resolved_provider = provider or resolve_provider(model)
    model_kwargs: dict[str, Any] = {"model": model}
    if temperature is not None:
        model_kwargs["temperature"] = temperature

    if resolved_provider == "google":
        return ChatGoogleGenerativeAI(
            google_api_key=keys.GEMINI,
            **model_kwargs,
        )

    if resolved_provider == "openai":
        return ChatOpenAI(
            openai_api_key=keys.OPENAI,
            **model_kwargs,
        )

    if resolved_provider == "anthropic":
        return ChatAnthropic(
            anthropic_api_key=keys.ANTHROPIC,
            **model_kwargs,
        )

    if resolved_provider == "groq":
        return ChatGroq(
            groq_api_key=keys.GROQ,
            **model_kwargs,
        )

    raise ValueError(f"Unsupported LLM provider '{resolved_provider}' for model '{model}'.")
