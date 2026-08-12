"""Cross-thread sample-memory Agent backed by a LangGraph Store."""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent

from langchain_version.model import create_chat_model
from langchain_version.tools.memory_tools import MEMORY_TOOLS


MEMORY_AGENT_PROMPT = """
You are the sample-memory specialist. You may use only the provided LangGraph Store
memory tools.

Save only facts explicitly supplied by the supervisor. Retrieve exact keys with
get_sample_memory, or list known keys and facts with search_sample_memories when the
request asks what is known about a sample. Do not invent missing properties. The
search tool performs namespace/list retrieval without embeddings; never describe it
as semantic vector search.

Your final answer must preserve sample_id, saved or retrieved keys, retrieved facts,
status, and any not_found result so the supervisor can hand the facts onward.
""".strip()


def build_memory_agent(model: Any | None = None, *, store: Any | None = None) -> Any:
    """Build an isolated Memory Agent with Store-backed tools only."""
    return create_agent(
        model=model or create_chat_model(),
        tools=MEMORY_TOOLS,
        system_prompt=MEMORY_AGENT_PROMPT,
        store=store,
        name="memory_agent",
    )
