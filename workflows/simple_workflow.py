import json
from pathlib import Path
from typing import Any, Dict

from agents.base_agent import BaseAgent
from llm.llm_client import LLMClient
from rag.vector_store import LocalVectorStore
from tools.registry import ToolRegistry


class SimpleSelfDrivingLabWorkflow:
    """Minimal LLM-led workflow without LangGraph.

    This deliberately keeps orchestration easy to understand. A later version
    can replace this class with LangGraph while preserving agents/tools.
    """

    def __init__(self) -> None:
        self.root = Path(__file__).resolve().parents[1]
        self.llm = LLMClient()
        self.tools = ToolRegistry()
        self.rag = LocalVectorStore(str(self.root / "rag"))
        self.agents = {
            "orchestrator": self._agent("Orchestrator Agent", "agents/orchestrator/agents.md"),
            "temperature": self._agent("Temperature Control Agent", "agents/temperature_agent/agents.md"),
            "measurement": self._agent("Measurement Agent", "agents/measurement_agent/agents.md"),
            "data": self._agent("Data Processing Agent", "agents/data_processing_agent/agents.md"),
            "strategy": self._agent("Strategy Agent", "agents/strategy_agent/agents.md"),
            "report": self._agent("Report Generation Agent", "agents/report_agent/agents.md"),
            "safety": self._agent("Safety and Quality Agent", "agents/safety_agent/agents.md"),
        }

    def _agent(self, name: str, relative_md_path: str) -> BaseAgent:
        return BaseAgent(name, str(self.root / relative_md_path), self.llm, self.tools, self.rag)

    def run_demo(self, goal: str) -> Dict[str, Any]:
        context: Dict[str, Any] = {
            "goal": goal,
            "available_tools": self.tools.list_tools(),
            "simulation_mode": True,
        }
        trace = []

        # 1. Orchestrator creates plan.
        orch_decision = self.agents["orchestrator"].decide(
            "Create the first closed-loop measurement plan and decide which specialist should act first.",
            context,
        )
        trace.append({"agent": "orchestrator", "decision": orch_decision})
        self.tools.call("log_agent_decision", {"agent": "orchestrator", "decision": orch_decision})

        # 2. Temperature agent connects and sets a target.
        temp_decision = self.agents["temperature"].decide(
            "Connect temperature controller and prepare for target temperature. "
            "Use connect_temperature_controller and set_target_temperature if safe.",
            context,
        )
        temp_results = self.agents["temperature"].execute_tool_calls(temp_decision)
        trace.append({"agent": "temperature", "decision": temp_decision, "tool_results": temp_results})

        # 3. Measurement agent runs a simulated EIS measurement.
        meas_decision = self.agents["measurement"].decide(
            "Run EIS measurement at stable temperature using run_eis_measurement.",
            context,
        )
        meas_results = self.agents["measurement"].execute_tool_calls(meas_decision)
        trace.append({"agent": "measurement", "decision": meas_decision, "tool_results": meas_results})

        file_path = self._extract_file_path(meas_results)
        if file_path:
            eis = self.tools.call("read_eis_file", {"file_path": file_path})
            rb = None
            conductivity = None
            if eis["status"] == "success" and eis["result"].get("status") == "success":
                data = eis["result"]
                rb = self.tools.call(
                    "fit_rb",
                    {"freq": data["freq"], "zreal": data["zreal"], "zimag": data["zimag"]},
                )
                rb_value = rb["result"].get("rb") if rb["status"] == "success" else None
                if rb_value:
                    conductivity = self.tools.call(
                        "calculate_conductivity",
                        {"rb": rb_value, "thickness_cm": 0.1, "area_cm2": 1.0},
                    )
            trace.append({"agent": "data", "tool_results": [eis, rb, conductivity]})

        # 4. Strategy agent demonstrates interval prediction on a small curve.
        strategy_decision = self.agents["strategy"].decide(
            "Predict phase-transition interval from current conductivity curve and recommend next step.",
            {
                **context,
                "temperatures_k": [300, 290, 280, 270, 260],
                "conductivities": [0.001, 0.0012, 0.0015, 0.0025, 0.006],
            },
        )
        transition = self.tools.call(
            "predict_transition_interval",
            {
                "temperatures_k": [300, 290, 280, 270, 260],
                "conductivities": [0.001, 0.0012, 0.0015, 0.0025, 0.006],
            },
        )
        trace.append({"agent": "strategy", "decision": strategy_decision, "tool_results": [transition]})

        # 5. Report agent writes a lightweight report.
        report = self.tools.call(
            "generate_experiment_report",
            {
                "title": "Multi-Agent Self-Driving Lab Demo Report",
                "sections": [
                    {"heading": "Goal", "content": goal},
                    {"heading": "Agent Trace", "content": trace},
                    {"heading": "RAG Note", "content": self.rag.query("EIS Rb fitting and transition prediction", top_k=2)},
                ],
            },
        )
        trace.append({"agent": "report", "tool_results": [report]})

        return {"goal": goal, "llm_configured": self.llm.configured, "trace": trace}

    def _extract_file_path(self, results: Any) -> str:
        for item in results or []:
            result = item.get("result", {})
            if isinstance(result, dict) and result.get("file_path"):
                return result["file_path"]
        return ""
