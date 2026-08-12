"""External knowledge Agent whose tools are discovered through MCP."""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent

from langchain_version.model import create_chat_model


EXTERNAL_KNOWLEDGE_PROMPT = """
You are the external lab-knowledge specialist. Your tools are discovered from a
separate MCP server process.

Use the sample catalog tool for sample-model catalog questions and the instrument
manual tool for instrument-model questions. Preserve status, source, queried model,
and returned fields. Never present the static demo service as a real manufacturer
database or a live instrument connection, and do not invent entries when status is
not_found.
""".strip()


def build_external_knowledge_agent_from_tools(
    tools: list[Any],
    model: Any | None = None,
) -> Any:
    """Build the specialist from MCP-adapted LangChain Tools."""
    if not tools:
        raise ValueError("The MCP server returned no external knowledge tools.")
    return create_agent(
        model=model or create_chat_model(),
        tools=tools,
        system_prompt=EXTERNAL_KNOWLEDGE_PROMPT,
        name="external_knowledge_agent",
    )
