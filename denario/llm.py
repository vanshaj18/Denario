from pydantic import BaseModel
from typing import Dict

class LLM(BaseModel):
    """LLM base model"""
    name: str
    """Name/identifier of the model."""
    max_output_tokens: int
    """Maximum output tokens allowed."""
    temperature: float | None
    """Temperature of the model."""
    provider: str | None = None
    """LLM provider: openai, google, anthropic, or groq. Inferred from name when omitted."""

gemini20flash = LLM(name="gemini-2.0-flash",
                    max_output_tokens=8192,
                    temperature=0.7)
"""`gemini-2.0-flash` model."""

gemini25flash = LLM(name="gemini-2.5-flash",
                    max_output_tokens=65536,
                    temperature=0.7)
"""`gemini-2.5-flash` model."""

gemini25pro = LLM(name="gemini-2.5-pro",
                  max_output_tokens=65536,
                  temperature=0.7)
"""`gemini-2.5-pro` model."""

o3mini = LLM(name="o3-mini-2025-01-31",
             max_output_tokens=100000,
             temperature=None)
"""`o3-mini` model."""

gpt4o = LLM(name="gpt-4o-2024-11-20",
            max_output_tokens=16384,
            temperature=0.5)
"""`gpt-4o` model."""

gpt41 = LLM(name="gpt-4.1-2025-04-14",
            max_output_tokens=16384,
            temperature=0.5)
"""`gpt-4.1` model."""

gpt41mini = LLM(name="gpt-4.1-mini",
                max_output_tokens=16384,
                temperature=0.5)
"""`gpt-4.1-mini` model."""

gpt4omini = LLM(name="gpt-4o-mini-2024-07-18",
                max_output_tokens=16384,
                temperature=0.5)
"""`gpt-4o-mini` model."""

gpt45 = LLM(name="gpt-4.5-preview-2025-02-27",
            max_output_tokens=16384,
            temperature=0.5)
"""`gpt-4.5-preview` model."""

gpt5 = LLM(name="gpt-5",
           max_output_tokens=128000,
           temperature=None)
"""`gpt-5` model """

gpt5mini = LLM(name="gpt-5-mini",
               max_output_tokens=128000,
               temperature=None)
"""`gpt-5-mini` model."""

claude37sonnet = LLM(name="claude-3-7-sonnet-20250219",
                     max_output_tokens=64000,
                     temperature=0)
"""`claude-3-7-sonnet` model."""

claude4opus = LLM(name="claude-opus-4-20250514",
                   max_output_tokens=32000,
                   temperature=0)
"""`claude-4-Opus` model."""

claude41opus = LLM(name="claude-opus-4-1-20250805",
                   max_output_tokens=32000,
                   temperature=0)
"""`claude-4.1-Opus` model."""

llama3370b = LLM(name="llama-3.3-70b-versatile",
                 max_output_tokens=32768,
                 temperature=0.5,
                 provider="groq")
"""`llama-3.3-70b-versatile` model on Groq."""

llama318b = LLM(name="llama-3.1-8b-instant",
                max_output_tokens=8192,
                temperature=0.5,
                provider="groq")
"""`llama-3.1-8b-instant` model on Groq."""

mixtral8x7b = LLM(name="mixtral-8x7b-32768",
                  max_output_tokens=32768,
                  temperature=0.5,
                  provider="groq")
"""`mixtral-8x7b-32768` model on Groq."""

gemma29b = LLM(name="gemma2-9b-it",
               max_output_tokens=8192,
               temperature=0.5,
               provider="groq")
"""`gemma2-9b-it` model on Groq."""


def resolve_provider(model_name: str) -> str:
    """Resolve the API provider for a model name."""

    if model_name in models and models[model_name].provider:
        return models[model_name].provider  # type: ignore[return-value]

    if "gemini" in model_name:
        return "google"
    if any(key in model_name for key in ["gpt", "o3"]):
        return "openai"
    if "claude" in model_name or "anthropic" in model_name:
        return "anthropic"

    raise KeyError(
        f"Cannot infer LLM provider for '{model_name}'. "
        f"Select a configured model from: {list(models.keys())}"
    )


models : Dict[str, LLM] = {
                            "gemini-2.0-flash" : gemini20flash,
                            "gemini-2.5-flash" : gemini25flash,
                            "gemini-2.5-pro" : gemini25pro,
                            "o3-mini" : o3mini,
                            "gpt-4o" : gpt4o,
                            "gpt-4.1" : gpt41,
                            "gpt-4.1-mini" : gpt41mini,
                            "gpt-4o-mini" : gpt4omini,
                            "gpt-4.5" : gpt45,
                            "gpt-5" : gpt5,
                            "gpt-5-mini" : gpt5mini,
                            "claude-3.7-sonnet" : claude37sonnet,
                            "claude-4-opus" : claude4opus,
                            "claude-4.1-opus" : claude41opus,
                            "llama-3.3-70b-versatile" : llama3370b,
                            "llama-3.1-8b-instant" : llama318b,
                            "mixtral-8x7b-32768" : mixtral8x7b,
                            "gemma2-9b-it" : gemma29b,
                           }
"""Dictionary with the available models."""
