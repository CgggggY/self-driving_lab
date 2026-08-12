"""Offline smoke tests for Phase 2 nested ReAct and tool isolation."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from langchain_version.agents.data_processing_agent import (
    build_data_processing_agent,
)
from langchain_version.agents.measurement_agent import build_measurement_agent
from langchain_version.agents.memory_agent import build_memory_agent
from langchain_version.agents.report_agent import build_report_agent
from langchain_version.agents.safety_agent import build_safety_agent
from langchain_version.agents.strategy_agent import build_strategy_agent
from langchain_version.agents.supervisor import build_supervisor
from langchain_version.agents.temperature_agent import build_temperature_agent
from langchain_version.tests.scripted_model import (
    ReactiveToolCallingModel,
    ScriptedToolCallingModel,
    tool_call,
)
from langchain_version.tests.fixtures import write_fit_ready_eis_fixture
from langchain_version.tools.measurement_tools import run_eis_measurement
from langchain_version.tools.temperature_tools import (
    read_current_temperature,
    reset_temperature_simulation_state,
    set_target_temperature,
)


def _json_content(message: BaseMessage) -> dict[str, Any]:
    content = message.content
    if not isinstance(content, str):
        raise AssertionError(f"Expected string message content, got {type(content)}")
    return json.loads(content)


def _tool_messages(result: dict[str, Any]) -> list[ToolMessage]:
    return [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]


def _assert_react_trace(
    testcase: unittest.TestCase,
    result: dict[str, Any],
    expected_tool_names: list[str],
) -> None:
    calls = [
        call["name"]
        for message in result["messages"]
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]
    testcase.assertEqual(calls, expected_tool_names)
    testcase.assertEqual(
        [message.name for message in _tool_messages(result)],
        expected_tool_names,
    )


def _measurement_model() -> ReactiveToolCallingModel:
    def respond(messages: list[BaseMessage], index: int) -> AIMessage:
        if index == 0:
            return tool_call("check_chi_connection", {}, "measurement-check")
        if index == 1:
            return tool_call(
                "set_chi_parameters",
                {
                    "high_frequency_hz": 10000.0,
                    "low_frequency_hz": 1.0,
                    "initial_voltage_v": 0.0,
                },
                "measurement-configure",
            )
        if index == 2:
            return tool_call(
                "run_eis_measurement",
                {"temperature_k": 260.0},
                "measurement-run",
            )
        result = _json_content(messages[-1])
        # Fixture creation belongs to tests, never to the production Measurement Tool.
        write_fit_ready_eis_fixture(result["file_path"], 260.0)
        return AIMessage(
            content=json.dumps(
                {
                    "measurement_status": "success",
                    "temperature_k": 260.0,
                    "simulation": result["simulation"],
                    "file_path": result["file_path"],
                }
            )
        )

    return ReactiveToolCallingModel(responder=respond)


class _FailIfInvokedAgent:
    """Make an unexpected specialist call fail a minimal-routing contract test."""

    def __init__(self, label: str) -> None:
        self.label = label

    def invoke(self, _input: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError(f"Unexpected specialist invocation: {self.label}")


def _specialist_mapping(**overrides: Any) -> dict[str, Any]:
    """Build a seven-tool mapping whose non-overridden agents must stay unused."""
    names = [
        "temperature_control_subagent",
        "measurement_subagent",
        "data_processing_subagent",
        "strategy_subagent",
        "safety_subagent",
        "report_subagent",
        "memory_subagent",
    ]
    mapping = {name: _FailIfInvokedAgent(name) for name in names}
    mapping.update(overrides)
    return mapping


def _data_model() -> ReactiveToolCallingModel:
    state: dict[str, Any] = {}

    def respond(messages: list[BaseMessage], index: int) -> AIMessage:
        if index == 0:
            request = json.loads(str(messages[-1].content))
            state["request"] = request
            return tool_call(
                "read_eis_file",
                {"file_path": request["file_path"]},
                "data-read",
            )
        if index == 1:
            read_result = _json_content(messages[-1])
            state["read"] = read_result
            return tool_call(
                "fit_rb",
                {key: read_result[key] for key in ("freq", "zreal", "zimag")},
                "data-fit",
            )
        if index == 2:
            fit_result = _json_content(messages[-1])
            state["fit"] = fit_result
            request = state["request"]
            return tool_call(
                "calculate_conductivity",
                {
                    "rb": fit_result["rb"],
                    "thickness_cm": request["thickness_cm"],
                    "area_cm2": request["area_cm2"],
                },
                "data-conductivity",
            )
        conductivity_result = _json_content(messages[-1])
        fit_result = state["fit"]
        return AIMessage(
            content=json.dumps(
                {
                    "analysis_status": "success",
                    "file_path": state["read"]["file_path"],
                    "points": state["read"]["points"],
                    "rb_ohm": fit_result["rb"],
                    "fit_method": fit_result["method"],
                    "fit_status": fit_result["status"],
                    "conductivity_s_cm": conductivity_result["conductivity_s_cm"],
                    "thickness_cm": conductivity_result["thickness_cm"],
                    "area_cm2": conductivity_result["area_cm2"],
                }
            )
        )

    return ReactiveToolCallingModel(responder=respond)


def _strategy_model() -> ReactiveToolCallingModel:
    state: dict[str, Any] = {}

    def respond(messages: list[BaseMessage], index: int) -> AIMessage:
        if index == 0:
            request = json.loads(str(messages[-1].content))
            state["request"] = request
            return tool_call(
                "predict_transition_interval",
                {
                    "temperatures_k": request["temperatures_k"],
                    "conductivities_s_cm": request["conductivities_s_cm"],
                },
                "strategy-predict",
            )
        if index == 1:
            prediction = _json_content(messages[-1])
            state["prediction"] = prediction
            return tool_call(
                "recommend_next_step",
                {
                    "current_temperature_k": state["request"]["current_temperature_k"],
                    "lower_k": prediction["lower_k"],
                    "upper_k": prediction["upper_k"],
                    "confidence": prediction["confidence"],
                },
                "strategy-step",
            )
        recommendation = _json_content(messages[-1])
        prediction = state["prediction"]
        return AIMessage(
            content=json.dumps(
                {
                    "strategy_status": "success",
                    "model_type": prediction["model_type"],
                    "predictor_status": prediction["predictor_status"],
                    "lower_k": prediction["lower_k"],
                    "center_k": prediction["center_k"],
                    "upper_k": prediction["upper_k"],
                    "confidence": prediction["confidence"],
                    "recommended_strategy": recommendation["strategy"],
                    "recommended_step_k": recommendation["step_k"],
                    "reason": recommendation["reason"],
                }
            )
        )

    return ReactiveToolCallingModel(responder=respond)


def _safety_model(target_k: float = 260.0) -> ReactiveToolCallingModel:
    def respond(messages: list[BaseMessage], index: int) -> AIMessage:
        if index == 0:
            return tool_call(
                "check_temperature_limits",
                {"target_temperature_k": target_k},
                "safety-temperature",
            )
        result = _json_content(messages[-1])
        result["enforcement_note"] = (
            "Execution tools retain final deterministic enforcement."
        )
        return AIMessage(content=json.dumps(result))

    return ReactiveToolCallingModel(responder=respond)


def _temperature_model() -> ScriptedToolCallingModel:
    return ScriptedToolCallingModel(
        responses=[
            tool_call(
                "connect_temperature_controller",
                {"port": "COM3"},
                "temperature-connect",
            ),
            tool_call(
                "set_target_temperature",
                {"target_temperature_k": 260.0},
                "temperature-set",
            ),
            tool_call(
                "wait_until_stable",
                {"target_temperature_k": 260.0, "eps": 0.5},
                "temperature-stable",
            ),
            AIMessage(
                content=json.dumps(
                    {
                        "temperature_status": "success",
                        "temperature_k": 260.0,
                        "stable": True,
                        "simulation": True,
                    }
                )
            ),
        ]
    )


def _report_model() -> ReactiveToolCallingModel:
    def respond(messages: list[BaseMessage], index: int) -> AIMessage:
        if index == 0:
            request = json.loads(str(messages[-1].content))
            return tool_call(
                "generate_experiment_report",
                {
                    "title": "Phase 2 Multi-Agent Simulation",
                    "sections": request["sections"],
                    "output_path": "memory/simulated_eis/phase2_integration_report.md",
                },
                "report-generate",
            )
        result = _json_content(messages[-1])
        return AIMessage(
            content=json.dumps(
                {
                    "report_status": result["status"],
                    "report_path": result["report_path"],
                    "summary": "Simulation, EIS analysis, and placeholder strategy recorded.",
                }
            )
        )

    return ReactiveToolCallingModel(responder=respond)


class Phase2SmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["LAB_SIMULATION_MODE"] = "true"
        reset_temperature_simulation_state()

    def test_a_measurement_agent_multi_tool_react(self) -> None:
        model = _measurement_model()
        result = build_measurement_agent(model).invoke(
            {"messages": [{"role": "user", "content": "Run EIS at 260 K."}]}
        )
        _assert_react_trace(
            self,
            result,
            ["check_chi_connection", "set_chi_parameters", "run_eis_measurement"],
        )
        final = _json_content(result["messages"][-1])
        self.assertTrue(final["simulation"])
        self.assertTrue(Path(final["file_path"]).is_file())

    def test_b_data_processing_agent_react(self) -> None:
        measurement_result = build_measurement_agent(_measurement_model()).invoke(
            {"messages": [{"role": "user", "content": "Run EIS at 260 K."}]}
        )
        file_path = _json_content(measurement_result["messages"][-1])["file_path"]
        model = _data_model()
        result = build_data_processing_agent(model).invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "file_path": file_path,
                                "thickness_cm": 0.1,
                                "area_cm2": 1.0,
                            }
                        ),
                    }
                ]
            }
        )
        _assert_react_trace(
            self,
            result,
            ["read_eis_file", "fit_rb", "calculate_conductivity"],
        )
        final = _json_content(result["messages"][-1])
        self.assertGreater(final["rb_ohm"], 0)
        self.assertGreater(final["conductivity_s_cm"], 0)

    def test_c_strategy_agent_react_and_placeholder_disclosure(self) -> None:
        model = _strategy_model()
        result = build_strategy_agent(model).invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "current_temperature_k": 260.0,
                                "temperatures_k": [300, 290, 280, 270, 260],
                                "conductivities_s_cm": [
                                    0.001,
                                    0.0012,
                                    0.0015,
                                    0.0025,
                                    0.00077,
                                ],
                            }
                        ),
                    }
                ]
            }
        )
        _assert_react_trace(
            self,
            result,
            ["predict_transition_interval", "recommend_next_step"],
        )
        final = _json_content(result["messages"][-1])
        self.assertEqual(final["model_type"], "GBDT_quantile_placeholder")
        self.assertEqual(
            final["predictor_status"], "demo_placeholder_not_trained_gbdt"
        )

    def test_d_safety_rejects_500k_and_temperature_tool_still_enforces(self) -> None:
        result = build_safety_agent(_safety_model(500.0)).invoke(
            {"messages": [{"role": "user", "content": "Review target 500 K."}]}
        )
        final = _json_content(result["messages"][-1])
        self.assertFalse(final["approved"])
        self.assertEqual(final["status"], "rejected")
        direct_execution = set_target_temperature.invoke(
            {"target_temperature_k": 500.0}
        )
        self.assertFalse(direct_execution["accepted"])

    def test_e_supervisor_integration_and_tool_isolation(self) -> None:
        traces: list[tuple[str, list[BaseMessage]]] = []
        temperature_model = _temperature_model()
        measurement_model = _measurement_model()
        data_model = _data_model()
        strategy_model = _strategy_model()
        safety_model = _safety_model()
        report_model = _report_model()
        memory_model = ScriptedToolCallingModel(
            responses=[AIMessage(content="No memory operation was requested.")]
        )

        specialist_agents = {
            "temperature_control_subagent": build_temperature_agent(
                temperature_model
            ),
            "measurement_subagent": build_measurement_agent(measurement_model),
            "data_processing_subagent": build_data_processing_agent(data_model),
            "strategy_subagent": build_strategy_agent(strategy_model),
            "safety_subagent": build_safety_agent(safety_model),
            "report_subagent": build_report_agent(report_model),
            "memory_subagent": build_memory_agent(memory_model),
        }
        handoff: dict[str, Any] = {}

        def supervisor_respond(
            messages: list[BaseMessage], index: int
        ) -> AIMessage:
            if index == 0:
                return tool_call(
                    "safety_subagent",
                    {"query": "Review target_temperature_k=260 K."},
                    "supervisor-safety",
                )
            previous = _json_content(messages[-1])
            if index == 1:
                self.assertTrue(previous["approved"])
                return tool_call(
                    "temperature_control_subagent",
                    {"query": "Connect, set 260 K, and wait until stable."},
                    "supervisor-temperature",
                )
            if index == 2:
                self.assertTrue(previous["stable"])
                return tool_call(
                    "measurement_subagent",
                    {
                        "query": (
                            "Temperature is stable at 260 K. Check CHI, configure "
                            "10000 Hz to 1 Hz at 0 V, and run EIS at 260 K."
                        )
                    },
                    "supervisor-measurement",
                )
            if index == 3:
                handoff["measurement"] = previous
                return tool_call(
                    "data_processing_subagent",
                    {
                        "query": json.dumps(
                            {
                                "file_path": previous["file_path"],
                                "thickness_cm": 0.1,
                                "area_cm2": 1.0,
                            }
                        )
                    },
                    "supervisor-data",
                )
            if index == 4:
                handoff["data"] = previous
                return tool_call(
                    "strategy_subagent",
                    {
                        "query": json.dumps(
                            {
                                "current_temperature_k": 260.0,
                                "temperatures_k": [300, 290, 280, 270, 260],
                                "conductivities_s_cm": [
                                    0.001,
                                    0.0012,
                                    0.0015,
                                    0.0025,
                                    previous["conductivity_s_cm"],
                                ],
                            }
                        )
                    },
                    "supervisor-strategy",
                )
            if index == 5:
                handoff["strategy"] = previous
                return tool_call(
                    "report_subagent",
                    {
                        "query": json.dumps(
                            {
                                "sections": [
                                    {
                                        "heading": "Measurement",
                                        "content": handoff["measurement"],
                                    },
                                    {
                                        "heading": "Data Processing",
                                        "content": handoff["data"],
                                    },
                                    {
                                        "heading": "Strategy",
                                        "content": previous,
                                    },
                                ]
                            }
                        )
                    },
                    "supervisor-report",
                )
            handoff["report"] = previous
            return AIMessage(
                content=json.dumps(
                    {
                        "experiment_status": "success",
                        "simulation": True,
                        "rb_ohm": handoff["data"]["rb_ohm"],
                        "conductivity_s_cm": handoff["data"]["conductivity_s_cm"],
                        "model_type": handoff["strategy"]["model_type"],
                        "report_path": previous["report_path"],
                    }
                )
            )

        supervisor_model = ReactiveToolCallingModel(responder=supervisor_respond)
        supervisor = build_supervisor(
            model=supervisor_model,
            specialist_agents=specialist_agents,
            message_recorder=lambda label, messages: traces.append((label, messages)),
        )
        result = supervisor.invoke(
            {"messages": [{"role": "user", "content": "Run Phase 2 demo."}]}
        )

        _assert_react_trace(
            self,
            result,
            [
                "safety_subagent",
                "temperature_control_subagent",
                "measurement_subagent",
                "data_processing_subagent",
                "strategy_subagent",
                "report_subagent",
            ],
        )
        self.assertEqual(
            [label for label, _messages in traces],
            [
                "Safety Agent",
                "Temperature Agent",
                "Measurement Agent",
                "Data Processing Agent",
                "Strategy Agent",
                "Report Agent",
            ],
        )
        self.assertEqual(
            supervisor_model.bound_tool_names,
            [
                "temperature_control_subagent",
                "measurement_subagent",
                "data_processing_subagent",
                "strategy_subagent",
                "safety_subagent",
                "report_subagent",
                "memory_subagent",
            ],
        )
        self.assertEqual(
            temperature_model.bound_tool_names,
            [
                "connect_temperature_controller",
                "read_current_temperature",
                "set_target_temperature",
                "wait_until_stable",
                "emergency_stop_temperature_control",
            ],
        )
        self.assertEqual(
            measurement_model.bound_tool_names,
            ["check_chi_connection", "set_chi_parameters", "run_eis_measurement"],
        )
        self.assertEqual(
            data_model.bound_tool_names,
            ["read_eis_file", "fit_rb", "calculate_conductivity", "fit_arrhenius"],
        )
        self.assertEqual(
            strategy_model.bound_tool_names,
            ["predict_transition_interval", "recommend_next_step"],
        )
        self.assertEqual(
            safety_model.bound_tool_names,
            ["check_temperature_limits", "check_cooling_step"],
        )
        self.assertEqual(
            report_model.bound_tool_names,
            ["generate_experiment_report"],
        )
        self.assertEqual(memory_model.bound_tool_names, [])
        final = _json_content(result["messages"][-1])
        self.assertEqual(final["model_type"], "GBDT_quantile_placeholder")
        self.assertTrue(Path(final["report_path"]).is_file())

    def test_f_supervisor_temperature_only_uses_minimal_route(self) -> None:
        """Scripted routing verifies subset composition, not real-LLM intent quality."""
        traces: list[tuple[str, list[BaseMessage]]] = []
        supervisor_model = ScriptedToolCallingModel(
            responses=[
                tool_call(
                    "temperature_control_subagent",
                    {"query": "Connect and stabilize at 260 K."},
                    "minimal-temperature",
                ),
                AIMessage(content="Temperature-only goal is satisfied."),
            ]
        )
        result = build_supervisor(
            model=supervisor_model,
            specialist_agents=_specialist_mapping(
                temperature_control_subagent=build_temperature_agent(
                    _temperature_model()
                )
            ),
            message_recorder=lambda label, messages: traces.append((label, messages)),
        ).invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Connect the controller and stabilize at 260 K.",
                    }
                ]
            }
        )
        _assert_react_trace(self, result, ["temperature_control_subagent"])
        self.assertEqual([label for label, _messages in traces], ["Temperature Agent"])

    def test_g_supervisor_safety_only_does_not_execute_temperature(self) -> None:
        """A safety review can terminate without invoking a hardware-action agent."""
        traces: list[tuple[str, list[BaseMessage]]] = []
        supervisor_model = ScriptedToolCallingModel(
            responses=[
                tool_call(
                    "safety_subagent",
                    {"query": "Review whether 500 K is a safe target."},
                    "minimal-safety",
                ),
                AIMessage(content="500 K is rejected; no action was executed."),
            ]
        )
        result = build_supervisor(
            model=supervisor_model,
            specialist_agents=_specialist_mapping(
                safety_subagent=build_safety_agent(_safety_model(500.0))
            ),
            message_recorder=lambda label, messages: traces.append((label, messages)),
        ).invoke(
            {"messages": [{"role": "user", "content": "Is 500 K a safe target?"}]}
        )
        _assert_react_trace(self, result, ["safety_subagent"])
        self.assertEqual([label for label, _messages in traces], ["Safety Agent"])
        self.assertFalse(read_current_temperature.invoke({})["success"])

    def test_h_supervisor_data_only_skips_measurement(self) -> None:
        """A supplied valid file and geometry can route directly to Data Processing."""
        fixture_path = write_fit_ready_eis_fixture(
            "memory/simulated_eis/data_only_fixture.txt"
        )
        traces: list[tuple[str, list[BaseMessage]]] = []

        def respond(messages: list[BaseMessage], index: int) -> AIMessage:
            if index == 0:
                return tool_call(
                    "data_processing_subagent",
                    {
                        "query": json.dumps(
                            {
                                "file_path": fixture_path,
                                "thickness_cm": 0.1,
                                "area_cm2": 1.0,
                            }
                        )
                    },
                    "minimal-data",
                )
            result = _json_content(messages[-1])
            self.assertGreater(result["conductivity_s_cm"], 0)
            return AIMessage(content="The supplied EIS file has been analyzed.")

        result = build_supervisor(
            model=ReactiveToolCallingModel(responder=respond),
            specialist_agents=_specialist_mapping(
                data_processing_subagent=build_data_processing_agent(_data_model())
            ),
            message_recorder=lambda label, messages: traces.append((label, messages)),
        ).invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Analyze EIS file {fixture_path} using thickness 0.1 cm "
                            "and area 1.0 cm2."
                        ),
                    }
                ]
            }
        )
        _assert_react_trace(self, result, ["data_processing_subagent"])
        self.assertEqual(
            [label for label, _messages in traces],
            ["Data Processing Agent"],
        )

    def test_i_measurement_adapter_preserves_legacy_business_output(self) -> None:
        """The production adapter validates and returns the legacy result unchanged."""
        legacy_result = {
            "measurement_finished": True,
            "file_path": "legacy-output.txt",
            "simulation": True,
            "legacy_marker": "unchanged",
        }
        with patch(
            "langchain_version.tools.measurement_tools.legacy_run_eis_measurement",
            return_value=legacy_result.copy(),
        ) as legacy_measurement:
            result = run_eis_measurement.invoke(
                {"temperature_k": 260.0, "save_dir": "memory/simulated_eis"}
            )

        self.assertEqual(result, legacy_result)
        legacy_measurement.assert_called_once_with(
            260.0,
            "memory/simulated_eis",
        )


if __name__ == "__main__":
    unittest.main()
