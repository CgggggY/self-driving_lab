"""Adaptive experiment strategy agent built with the LangChain v1 runtime."""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent

from langchain_version.model import create_chat_model
from langchain_version.tools.strategy_tools import STRATEGY_TOOLS


STRATEGY_AGENT_PROMPT = """
You are the adaptive scan-strategy specialist.
You may use only the provided transition and step-recommendation tools.

For supplied paired temperature-conductivity history, first call
predict_transition_interval. Inspect status, lower_k, center_k, upper_k, and
confidence before deciding whether recommend_next_step can be called. Never invent
missing history. Low confidence must lead to uncertainty-aware language.

The predictor is a Phase 2 curve-gradient/curvature heuristic whose tool contract
reserves a future quantile GBDT slot. model_type=GBDT_quantile_placeholder is not a
loaded or trained GBDT model. State this limitation in every successful final
answer. Preserve predicted interval, center, confidence, recommended strategy,
step_k, and reason for supervisor handoff. A recommendation is advisory and is not
a direct hardware command.
""".strip()


def build_strategy_agent(model: Any | None = None) -> Any:
    """Build an isolated Strategy Agent with transition tools only."""
    return create_agent(
        model=model or create_chat_model(),
        tools=STRATEGY_TOOLS,
        system_prompt=STRATEGY_AGENT_PROMPT,
        name="strategy_agent",
    )
