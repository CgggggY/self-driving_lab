"""Supervisor using LangChain's official subagent-as-tool pattern."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import tool
from langchain_core.messages import BaseMessage

from langchain_version.agents.data_processing_agent import build_data_processing_agent
from langchain_version.agents.measurement_agent import build_measurement_agent
from langchain_version.agents.memory_agent import build_memory_agent
from langchain_version.agents.report_agent import build_report_agent
from langchain_version.agents.safety_agent import build_safety_agent
from langchain_version.agents.strategy_agent import build_strategy_agent
from langchain_version.agents.temperature_agent import build_temperature_agent
from langchain_version.model import create_chat_model


TraceRecorder = Callable[[str, list[BaseMessage]], None]


SUPERVISOR_PROMPT = """
You are the Phase 2 supervisor for a low-temperature conductivity lab. You decide
WHO should act next; each specialist decides HOW to execute its domain task.

Your available specialists are:
- temperature_control_subagent: connect, read, set, stabilize, or stop temperature.
- measurement_subagent: check CHI, configure EIS, and run an EIS measurement.
- data_processing_subagent: read EIS files, fit Rb, calculate conductivity, and
  optionally fit an Arrhenius relation.
- strategy_subagent: estimate a transition interval and recommend a temperature step.
- safety_subagent: review temperature limits and cooling-step risk.
- report_subagent: write a factual Markdown experiment report.
- memory_subagent: save or retrieve cross-thread sample and experiment knowledge
  from the application's LangGraph Store.
- external_knowledge_subagent, when available: query tools hosted by a separate MCP
  process, such as the demo sample catalog or instrument manual service.

Delegate domain work through these tools. You do not possess atomic laboratory
tools and must never claim to execute them directly. For multi-stage tasks, use the
final result from one specialist to construct the next specialist query, preserving
exact values and paths. Example handoffs include a stable temperature to Measurement,
an EIS file_path plus explicit sample geometry to Data Processing, and conductivity
history plus the new result to Strategy.

Use minimal delegation. Only call specialists that are necessary to satisfy the
current user's goal.
Do not execute a complete experiment pipeline unless the user requests a complete
experiment. After every specialist result, first ask whether the user's goal is
already satisfied. If it is, stop and answer rather than calling unrelated downstream
specialists. In particular:
- A temperature-only request must not automatically trigger Measurement, Data
  Processing, Strategy, Safety, or Report.
- A data-analysis-only request with a valid file and required geometry must not
  trigger Temperature or Measurement first.
- A safety-review-only request must review risk without executing the requested
  temperature or hardware action.
- Generate a report only when the user requests one or the larger task explicitly
  requires one.
- Use Memory Agent for facts the user asks to remember or retrieve across threads.
- Use External Knowledge Agent only for explicitly requested external catalog/manual
  information; MCP is not application memory.
- Safety Agent is not mandatory before every ordinary temperature action because
  execution tools enforce hard safety limits. Use Safety Agent for explicit safety
  review, risk assessment, unusual or large steps, or ambiguous/high-risk actions.

After every specialist result, decide whether to stop, retry, or ask another necessary
specialist. Never reinterpret rejected, warning, failed, missing, or NotImplemented
results as success. Never invent a file path, sample geometry, measurement, fit value,
or model output. Safety approval is advisory and cannot bypass deterministic checks
in execution tools.

Temperature and CHI are simulation-only in Phase 2. The transition predictor is a
curve-shape heuristic named GBDT_quantile_placeholder, not a loaded or trained GBDT.
Preserve these limitations in handoffs and in the final answer. Generate a report
only from actual results returned during this run.
""".strip()


SUBAGENT_DESCRIPTIONS = {
    "temperature_control_subagent": (
        "Delegate a complete temperature-control task: controller connection, reads, "
        "safe target changes, stability waits, or emergency stop."
    ),
    "measurement_subagent": (
        "Delegate a complete CHI EIS measurement task: availability check, parameter "
        "configuration, measurement execution, and file-path reporting."
    ),
    "data_processing_subagent": (
        "Delegate EIS analysis: file reading, Rb fit, conductivity with explicitly "
        "provided geometry, and optional Arrhenius fitting."
    ),
    "strategy_subagent": (
        "Delegate transition-interval estimation and next temperature-step advice "
        "from an explicitly supplied temperature-conductivity history."
    ),
    "safety_subagent": (
        "Delegate deterministic review of target-temperature limits and cooling-step risk."
    ),
    "report_subagent": (
        "Delegate generation of a factual Markdown report from supplied results only."
    ),
    "memory_subagent": (
        "Save or retrieve cross-thread sample and experiment facts through the "
        "application's shared LangGraph Store."
    ),
}

SUBAGENT_LABELS = {
    "temperature_control_subagent": "Temperature Agent",
    "measurement_subagent": "Measurement Agent",
    "data_processing_subagent": "Data Processing Agent",
    "strategy_subagent": "Strategy Agent",
    "safety_subagent": "Safety Agent",
    "report_subagent": "Report Agent",
    "memory_subagent": "Memory Agent",
}


HITL_INTERRUPT_POLICY = {
    "temperature_control_subagent": {
        "allowed_decisions": ["approve", "edit", "reject"]
    },
    "measurement_subagent": {
        "allowed_decisions": ["approve", "reject"]
    },
    "data_processing_subagent": False,
    "strategy_subagent": False,
    "safety_subagent": False,
    "report_subagent": False,
    "memory_subagent": False,
    "external_knowledge_subagent": False,
}


def _message_content_as_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return str(content)


def create_subagent_tool(
    tool_name: str,
    description: str,
    subagent: Any,
    agent_label: str,
    message_recorder: TraceRecorder | None = None,
) -> Any:
    """Wrap one isolated specialist Agent as a Supervisor tool."""

    @tool(tool_name, description=description)
    def subagent_tool(query: str) -> str:
        result = subagent.invoke(
            {"messages": [{"role": "user", "content": query}]}
        )
        messages = list(result["messages"])
        if message_recorder is not None:
            message_recorder(agent_label, messages)
        return _message_content_as_text(messages[-1])

    return subagent_tool


def create_async_subagent_tool(
    tool_name: str,
    description: str,
    subagent: Any,
    agent_label: str,
    message_recorder: TraceRecorder | None = None,
) -> Any:
    """Wrap an async specialist, such as an MCP-backed Agent, as a tool."""

    @tool(tool_name, description=description)
    async def async_subagent_tool(query: str) -> str:
        result = await subagent.ainvoke(
            {"messages": [{"role": "user", "content": query}]}
        )
        messages = list(result["messages"])
        if message_recorder is not None:
            message_recorder(agent_label, messages)
        return _message_content_as_text(messages[-1])

    return async_subagent_tool


def create_temperature_subagent_tool(
    temperature_agent: Any,
    message_recorder: Callable[[list[BaseMessage]], None] | None = None,
) -> Any:
    """Preserve the Phase 1 helper while using the generic wrapper internally."""

    recorder = None
    if message_recorder is not None:
        recorder = lambda _label, messages: message_recorder(messages)
    return create_subagent_tool(
        tool_name="temperature_control_subagent",
        description=SUBAGENT_DESCRIPTIONS["temperature_control_subagent"],
        subagent=temperature_agent,
        agent_label="Temperature Agent",
        message_recorder=recorder,
    )


def build_supervisor(
    model: Any | None = None,
    specialist_agents: dict[str, Any] | None = None,
    message_recorder: TraceRecorder | None = None,
    temperature_agent: Any | None = None,
    checkpointer: Any | None = None,
    store: Any | None = None,
    enable_hitl: bool = False,
    external_knowledge_agent: Any | None = None,
) -> Any:
    """Build a Supervisor that owns only high-level Sub-Agent tools."""
    shared_model = model or create_chat_model()
    specialists = dict(specialist_agents) if specialist_agents is not None else {
        "temperature_control_subagent": temperature_agent
        or build_temperature_agent(shared_model),
        "measurement_subagent": build_measurement_agent(shared_model),
        "data_processing_subagent": build_data_processing_agent(shared_model),
        "strategy_subagent": build_strategy_agent(shared_model),
        "safety_subagent": build_safety_agent(shared_model),
        "report_subagent": build_report_agent(shared_model),
        "memory_subagent": build_memory_agent(shared_model, store=store),
    }

    descriptions = dict(SUBAGENT_DESCRIPTIONS)
    labels = dict(SUBAGENT_LABELS)
    if external_knowledge_agent is not None:
        specialists["external_knowledge_subagent"] = external_knowledge_agent
        descriptions["external_knowledge_subagent"] = (
            "Query an external demo sample catalog or instrument manual through "
            "MCP-adapted tools hosted by a separate process."
        )
        labels["external_knowledge_subagent"] = "External Knowledge Agent"

    expected = set(descriptions)
    missing = expected.difference(specialists)
    extra = set(specialists).difference(expected)
    if missing or extra:
        raise ValueError(
            f"Specialist mapping mismatch. missing={sorted(missing)}, extra={sorted(extra)}"
        )

    subagent_tools = [
        create_subagent_tool(
            tool_name=tool_name,
            description=descriptions[tool_name],
            subagent=specialists[tool_name],
            agent_label=labels[tool_name],
            message_recorder=message_recorder,
        )
        for tool_name in descriptions
        if tool_name != "external_knowledge_subagent"
    ]
    if external_knowledge_agent is not None:
        subagent_tools.append(
            create_async_subagent_tool(
                tool_name="external_knowledge_subagent",
                description=descriptions["external_knowledge_subagent"],
                subagent=external_knowledge_agent,
                agent_label=labels["external_knowledge_subagent"],
                message_recorder=message_recorder,
            )
        )
    middleware = []
    if enable_hitl:
        if checkpointer is None:
            raise ValueError("HITL requires a checkpointer for interrupt/resume state.")
        middleware.append(
            HumanInTheLoopMiddleware(
                interrupt_on=HITL_INTERRUPT_POLICY,
                description_prefix="Lab action pending human review",
            )
        )
    return create_agent(
        model=shared_model,
        tools=subagent_tools,
        system_prompt=SUPERVISOR_PROMPT,
        middleware=middleware,
        checkpointer=checkpointer,
        store=store,
        name="supervisor",
    )
