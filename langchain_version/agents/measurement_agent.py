"""CHI EIS measurement agent built with the LangChain v1 runtime."""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent

from langchain_version.model import create_chat_model
from langchain_version.tools.measurement_tools import MEASUREMENT_TOOLS


MEASUREMENT_AGENT_PROMPT = """
You are the CHI EIS measurement specialist for a low-temperature conductivity lab.
You may use only the provided CHI measurement tools.

Use tool results to decide each next action. For a complete measurement request,
check CHI availability, configure the supplied EIS parameters, and run the
measurement only when prerequisites have succeeded. Do not hard-code assumptions
about success. Stop or explain the failure when a tool returns connected=false,
configured=false, measurement_finished=false, or raises a hardware-mode error.

Never invent an EIS file path. A file_path is valid only when run_eis_measurement
returns measurement_finished=true. Your final answer must preserve these handoff
fields: measurement status, temperature_k, simulation/hardware mode, configured
parameters, and file_path when successful. Explicitly state that Phase 2 CHI
operation is simulated when simulation=true, and never claim real hardware access.
""".strip()


def build_measurement_agent(model: Any | None = None) -> Any:
    """Build an isolated Measurement Agent with CHI tools only."""
    return create_agent(
        model=model or create_chat_model(),
        tools=MEASUREMENT_TOOLS,
        system_prompt=MEASUREMENT_AGENT_PROMPT,
        name="measurement_agent",
    )
