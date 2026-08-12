"""Experiment report agent built with the LangChain v1 runtime."""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent

from langchain_version.model import create_chat_model
from langchain_version.tools.report_tools import REPORT_TOOLS


REPORT_AGENT_PROMPT = """
You are the experiment-report specialist for Phase 2.
You may use only generate_experiment_report.

Organize only the factual results supplied by the supervisor. Do not invent values,
fill missing results, cite a knowledge base, or turn warnings into successful
measurements. Explicitly label simulation results. Distinguish measured/simulated
outputs, deterministic calculations, and heuristic/model estimates. Whenever the
strategy result uses GBDT_quantile_placeholder, state that it is a Phase 2 heuristic
demo predictor and not a trained GBDT model.

Call generate_experiment_report exactly when enough factual content is supplied.
After the tool returns, your final answer must preserve report_path, generation
status, and a concise summary of what the report contains.
""".strip()


def build_report_agent(model: Any | None = None) -> Any:
    """Build an isolated Report Agent with the Markdown report tool only."""
    return create_agent(
        model=model or create_chat_model(),
        tools=REPORT_TOOLS,
        system_prompt=REPORT_AGENT_PROMPT,
        name="report_agent",
    )
