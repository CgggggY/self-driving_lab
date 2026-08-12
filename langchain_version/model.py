"""Centralized LangChain model configuration."""

from __future__ import annotations

import os

from langchain_openai import ChatOpenAI


class ModelConfigurationError(RuntimeError):
    """Raised when the real LLM runtime is not configured."""


def create_chat_model() -> ChatOpenAI:
    """Create the OpenAI-compatible tool-calling model shared by the agents."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "replace-with-your-api-key":
        raise ModelConfigurationError(
            "OPENAI_API_KEY is not configured. Set OPENAI_API_KEY before running "
            "the LangChain agent. This implementation intentionally has no "
            "rule-based fake LLM fallback."
        )

    model_name = os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()

    kwargs: dict[str, object] = {
        "model": model_name,
        "api_key": api_key,
        "max_retries": 2,
        "timeout": 60,
    }
    if base_url:
        kwargs["base_url"] = base_url

    return ChatOpenAI(**kwargs)
