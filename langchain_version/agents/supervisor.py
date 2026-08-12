"""Supervisor using the official LangChain subagent-as-tool pattern."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import BaseMessage

from langchain_version.agents.temperature_agent import build_temperature_agent
from langchain_version.model import create_chat_model


SUPERVISOR_PROMPT = """
You are the Phase 1 supervisor for a low-temperature conductivity lab.
Your only specialist is temperature_control_subagent. Delegate every request that
requires connecting, reading, setting, waiting for stability, or stopping the
temperature controller to that specialist. Do not claim to perform temperature
operations yourself.

After the specialist returns, inspect its final result and give the user a concise
summary. Preserve failures, safety rejections, and simulation-mode disclosures.
Never turn a failed or rejected subagent result into a success claim.
""".strip()


def _message_content_as_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return str(content)


def create_temperature_subagent_tool(
    temperature_agent: Any,
    message_recorder: Callable[[list[BaseMessage]], None] | None = None,
) -> Any:
    """Wrap the isolated Temperature Agent as the Supervisor's only tool."""

    @tool(
        "temperature_control_subagent",
        description=(
            "Delegate a complete temperature-control task to the specialist. "
            "Use for controller connection, temperature reads, safe target changes, "
            "stability waits, and emergency stops. Pass the full task in query."
        ),
    )
    def temperature_control_subagent(query: str) -> str:
        result = temperature_agent.invoke(
            {"messages": [{"role": "user", "content": query}]}
        )
        messages = list(result["messages"])
        if message_recorder is not None:
            message_recorder(messages)
        return _message_content_as_text(messages[-1])

    return temperature_control_subagent


def build_supervisor(
    model: Any | None = None,
    temperature_agent: Any | None = None,
    message_recorder: Callable[[list[BaseMessage]], None] | None = None,
) -> Any:
    """Build the Supervisor with only the Temperature Sub-Agent tool."""
    shared_model = model or create_chat_model()
    specialist = temperature_agent or build_temperature_agent(shared_model)
    temperature_subagent_tool = create_temperature_subagent_tool(
        specialist,
        message_recorder=message_recorder,
    )
    return create_agent(
        model=shared_model,
        tools=[temperature_subagent_tool],
        system_prompt=SUPERVISOR_PROMPT,
        name="supervisor",
    )
