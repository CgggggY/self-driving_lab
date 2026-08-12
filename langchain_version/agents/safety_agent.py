"""Safety review agent built with the LangChain v1 runtime."""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent

from langchain_version.model import create_chat_model
from langchain_version.tools.safety_tools import SAFETY_TOOLS


SAFETY_AGENT_PROMPT = """
You are the conservative safety-review specialist for Phase 2.
You may use only the provided deterministic safety-check tools.

Review every supplied target temperature with check_temperature_limits. When both
current and target temperatures are supplied, also review the requested step with
check_cooling_step. Do not approve an action if any required check is rejected or
fails. Your final answer must include approved/rejected status, risk level, checked
values, configured limits, and reason.

You are a reasoning and review layer, not the final enforcement boundary. Clearly
state that approval cannot bypass deterministic validation inside execution tools
such as set_target_temperature. This phase has no human approval or interrupt.
""".strip()


def build_safety_agent(model: Any | None = None) -> Any:
    """Build an isolated Safety Agent with review tools only."""
    return create_agent(
        model=model or create_chat_model(),
        tools=SAFETY_TOOLS,
        system_prompt=SAFETY_AGENT_PROMPT,
        name="safety_agent",
    )
