"""Phase 3 tests for checkpointing, Store memory, HITL, and MCP."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from langchain_version.agents.external_knowledge_agent import (
    build_external_knowledge_agent_from_tools,
)
from langchain_version.agents.memory_agent import build_memory_agent
from langchain_version.agents.supervisor import build_supervisor
from langchain_version.mcp.client import load_external_lab_tools
from langchain_version.runtime.persistence import (
    create_async_runtime_resources,
    create_runtime_resources,
)
from langchain_version.tests.scripted_model import (
    ReactiveToolCallingModel,
    ScriptedToolCallingModel,
    tool_call,
)


SUBAGENT_NAMES = [
    "temperature_control_subagent",
    "measurement_subagent",
    "data_processing_subagent",
    "strategy_subagent",
    "safety_subagent",
    "report_subagent",
    "memory_subagent",
]


class _FailIfInvokedAgent:
    def __init__(self, label: str) -> None:
        self.label = label

    def invoke(self, _input: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError(f"Unexpected specialist invocation: {self.label}")


class _CountingAgent:
    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, _input: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        return {"messages": [AIMessage(content="Temperature specialist executed.")]}


def _specialists(**overrides: Any) -> dict[str, Any]:
    mapping = {name: _FailIfInvokedAgent(name) for name in SUBAGENT_NAMES}
    mapping.update(overrides)
    return mapping


def _last_human_text(messages: list[BaseMessage]) -> str:
    humans = [message for message in messages if isinstance(message, HumanMessage)]
    return str(humans[-1].content) if humans else ""


class Phase3RuntimeTests(unittest.TestCase):
    def test_a_checkpointer_is_same_thread_not_cross_thread(self) -> None:
        def respond(messages: list[BaseMessage], _index: int) -> AIMessage:
            human_count = sum(isinstance(message, HumanMessage) for message in messages)
            return AIMessage(content=f"visible_human_messages={human_count}")

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "checkpoints.sqlite"
            thread_a = {"configurable": {"thread_id": "checkpoint-thread-a"}}
            thread_b = {"configurable": {"thread_id": "checkpoint-thread-b"}}
            with create_runtime_resources(checkpoint_path) as runtime:
                supervisor = build_supervisor(
                    model=ReactiveToolCallingModel(responder=respond),
                    specialist_agents=_specialists(),
                    checkpointer=runtime.checkpointer,
                    store=runtime.store,
                )
                first = supervisor.invoke(
                    {"messages": [{"role": "user", "content": "First turn"}]},
                    config=thread_a,
                )

            # Reopen the SQLite checkpointer to prove disk-backed thread persistence.
            with create_runtime_resources(checkpoint_path) as reopened_runtime:
                reopened_supervisor = build_supervisor(
                    model=ReactiveToolCallingModel(responder=respond),
                    specialist_agents=_specialists(),
                    checkpointer=reopened_runtime.checkpointer,
                    store=reopened_runtime.store,
                )
                second = reopened_supervisor.invoke(
                    {
                        "messages": [
                            {"role": "user", "content": "What did we just do?"}
                        ]
                    },
                    config=thread_a,
                )
                isolated = reopened_supervisor.invoke(
                    {"messages": [{"role": "user", "content": "Fresh thread"}]},
                    config=thread_b,
                )

        self.assertEqual(first["messages"][-1].content, "visible_human_messages=1")
        self.assertEqual(second["messages"][-1].content, "visible_human_messages=2")
        self.assertEqual(isolated["messages"][-1].content, "visible_human_messages=1")

    def test_b_store_memory_crosses_threads_when_store_is_shared(self) -> None:
        def memory_respond(messages: list[BaseMessage], _index: int) -> AIMessage:
            if isinstance(messages[-1], ToolMessage):
                return AIMessage(content=str(messages[-1].content))
            query = _last_human_text(messages).lower()
            if "remember" in query:
                return tool_call(
                    "save_sample_memory",
                    {
                        "sample_id": "YSZ-001",
                        "memory_key": "basic_properties",
                        "value": {"material": "YSZ", "thickness_cm": 0.1},
                    },
                    "memory-save",
                )
            return tool_call(
                "search_sample_memories",
                {"sample_id": "YSZ-001", "limit": 20},
                "memory-search",
            )

        def supervisor_respond(messages: list[BaseMessage], _index: int) -> AIMessage:
            if isinstance(messages[-1], ToolMessage):
                return AIMessage(content=str(messages[-1].content))
            query = _last_human_text(messages)
            return tool_call(
                "memory_subagent",
                {"query": query},
                "supervisor-memory",
            )

        with create_runtime_resources(":memory:") as runtime:
            memory_model = ReactiveToolCallingModel(responder=memory_respond)
            memory_agent = build_memory_agent(memory_model, store=runtime.store)
            supervisor = build_supervisor(
                model=ReactiveToolCallingModel(responder=supervisor_respond),
                specialist_agents=_specialists(memory_subagent=memory_agent),
                checkpointer=runtime.checkpointer,
                store=runtime.store,
            )
            saved = supervisor.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Remember facts for sample YSZ-001.",
                        }
                    ]
                },
                config={"configurable": {"thread_id": "store-thread-a"}},
            )
            retrieved = supervisor.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "What do we know about YSZ-001?",
                        }
                    ]
                },
                config={"configurable": {"thread_id": "store-thread-b"}},
            )

        self.assertIn("stored_facts", str(saved["messages"][-1].content))
        self.assertIn("thickness_cm", str(retrieved["messages"][-1].content))
        self.assertEqual(
            memory_model.bound_tool_names,
            ["save_sample_memory", "get_sample_memory", "search_sample_memories"],
        )

    def test_c_hitl_interrupts_then_approve_executes(self) -> None:
        temperature = _CountingAgent()
        model = ScriptedToolCallingModel(
            responses=[
                tool_call(
                    "temperature_control_subagent",
                    {"query": "Set and stabilize at 260 K."},
                    "hitl-temperature-approve",
                ),
                AIMessage(content="Approved temperature action completed."),
            ]
        )
        with create_runtime_resources(":memory:") as runtime:
            supervisor = build_supervisor(
                model=model,
                specialist_agents=_specialists(
                    temperature_control_subagent=temperature
                ),
                checkpointer=runtime.checkpointer,
                store=runtime.store,
                enable_hitl=True,
            )
            config = {"configurable": {"thread_id": "hitl-approve-thread"}}
            pending = supervisor.invoke(
                {"messages": [{"role": "user", "content": "Set 260 K."}]},
                config=config,
            )
            self.assertIn("__interrupt__", pending)
            request = pending["__interrupt__"][0].value
            self.assertEqual(
                request["action_requests"][0]["name"],
                "temperature_control_subagent",
            )
            self.assertEqual(temperature.calls, 0)

            resumed = supervisor.invoke(
                Command(resume={"decisions": [{"type": "approve"}]}),
                config=config,
            )

        self.assertEqual(temperature.calls, 1)
        self.assertEqual(
            resumed["messages"][-1].content,
            "Approved temperature action completed.",
        )

    def test_d_hitl_reject_prevents_temperature_execution(self) -> None:
        temperature = _CountingAgent()
        model = ScriptedToolCallingModel(
            responses=[
                tool_call(
                    "temperature_control_subagent",
                    {"query": "Set and stabilize at 260 K."},
                    "hitl-temperature-reject",
                ),
                AIMessage(content="The rejected action was not executed."),
            ]
        )
        with create_runtime_resources(":memory:") as runtime:
            supervisor = build_supervisor(
                model=model,
                specialist_agents=_specialists(
                    temperature_control_subagent=temperature
                ),
                checkpointer=runtime.checkpointer,
                store=runtime.store,
                enable_hitl=True,
            )
            config = {"configurable": {"thread_id": "hitl-reject-thread"}}
            pending = supervisor.invoke(
                {"messages": [{"role": "user", "content": "Set 260 K."}]},
                config=config,
            )
            self.assertIn("__interrupt__", pending)
            resumed = supervisor.invoke(
                Command(
                    resume={
                        "decisions": [
                            {
                                "type": "reject",
                                "message": "Operator rejected the action.",
                            }
                        ]
                    }
                ),
                config=config,
            )

        self.assertEqual(temperature.calls, 0)
        self.assertEqual(
            resumed["messages"][-1].content,
            "The rejected action was not executed.",
        )


class Phase3MCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_e_mcp_tools_are_discovered_and_called_through_agent(self) -> None:
        tools = await load_external_lab_tools()
        self.assertEqual(
            [tool.name for tool in tools],
            ["lookup_sample_catalog", "get_instrument_manual"],
        )
        external_model = ScriptedToolCallingModel(
            responses=[
                tool_call(
                    "lookup_sample_catalog",
                    {"sample_model": "YSZ-8"},
                    "mcp-catalog-call",
                ),
                AIMessage(
                    content=(
                        "YSZ-8 is listed by the static demo external catalog as an "
                        "oxygen-ion conductor."
                    )
                ),
            ]
        )
        external_agent = build_external_knowledge_agent_from_tools(
            tools,
            model=external_model,
        )
        traces: list[tuple[str, list[BaseMessage]]] = []
        supervisor_model = ScriptedToolCallingModel(
            responses=[
                tool_call(
                    "external_knowledge_subagent",
                    {"query": "Look up sample model YSZ-8 in the demo catalog."},
                    "supervisor-mcp",
                ),
                AIMessage(content="External demo catalog lookup completed."),
            ]
        )
        async with await create_async_runtime_resources(":memory:") as runtime:
            supervisor = build_supervisor(
                model=supervisor_model,
                specialist_agents=_specialists(),
                checkpointer=runtime.checkpointer,
                store=runtime.store,
                external_knowledge_agent=external_agent,
                message_recorder=lambda label, messages: traces.append(
                    (label, messages)
                ),
            )
            result = await supervisor.ainvoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "What does the demo catalog say about YSZ-8?",
                        }
                    ]
                },
                config={"configurable": {"thread_id": "mcp-test-thread"}},
            )

        top_calls = [
            call["name"]
            for message in result["messages"]
            if isinstance(message, AIMessage)
            for call in message.tool_calls
        ]
        self.assertEqual(top_calls, ["external_knowledge_subagent"])
        self.assertEqual([label for label, _ in traces], ["External Knowledge Agent"])
        nested_tool_messages = [
            message
            for message in traces[0][1]
            if isinstance(message, ToolMessage)
        ]
        self.assertEqual(
            [message.name for message in nested_tool_messages],
            ["lookup_sample_catalog"],
        )
        self.assertIn("YSZ-8", str(nested_tool_messages[0].content))


if __name__ == "__main__":
    unittest.main()
