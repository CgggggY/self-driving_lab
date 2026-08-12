"""EIS data-processing agent built with the LangChain v1 runtime."""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent

from langchain_version.model import create_chat_model
from langchain_version.tools.data_processing_tools import DATA_PROCESSING_TOOLS


DATA_PROCESSING_AGENT_PROMPT = """
You are the EIS and conductivity data-processing specialist.
You may use only the provided deterministic data tools.

Read the requested EIS file first and inspect status and point count. Fit Rb only
from arrays returned by a successful read. Treat fit status=warning, including
min_zreal_fallback, as an uncertainty warning rather than a high-confidence fit.
Do not continue from status=failed. Calculate conductivity only when the user or
supervisor explicitly supplies positive sample thickness and electrode area; never
guess geometry. Use fit_arrhenius only when paired temperature-conductivity data
are supplied and sufficient.

Your final answer must preserve file_path, valid point count, Rb in ohms, fit
method, fit status/quality and warning, thickness_cm, area_cm2, conductivity_s_cm,
and Arrhenius result if requested. Distinguish deterministic calculation from
physical interpretation and recommend review when fit quality is weak.
""".strip()


def build_data_processing_agent(model: Any | None = None) -> Any:
    """Build an isolated Data Processing Agent with EIS/data tools only."""
    return create_agent(
        model=model or create_chat_model(),
        tools=DATA_PROCESSING_TOOLS,
        system_prompt=DATA_PROCESSING_AGENT_PROMPT,
        name="data_processing_agent",
    )
