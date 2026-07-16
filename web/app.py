import json
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.vector_store import LocalVectorStore
from tools.memory_tools import read_experiment_state
from workflows.simple_workflow import SimpleSelfDrivingLabWorkflow


app = Flask(
    __name__,
    template_folder=str(Path(__file__).resolve().parent / "templates"),
    static_folder=str(Path(__file__).resolve().parent / "static"),
)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/run", methods=["POST"])
def run_workflow():
    payload = request.get_json(silent=True) or {}
    goal = payload.get(
        "goal",
        "Measure low-temperature conductivity from 300 K to 180 K, identify possible phase-transition interval, and adapt cooling step.",
    )
    simulation_mode = bool(payload.get("simulation_mode", True))
    os.environ["LAB_SIMULATION_MODE"] = "true" if simulation_mode else "false"

    workflow = SimpleSelfDrivingLabWorkflow()
    result = workflow.run_demo(goal)
    result["report_markdown"] = _read_report()
    return jsonify(result)


@app.route("/api/state", methods=["GET"])
def get_state():
    return jsonify(read_experiment_state())


@app.route("/api/rag", methods=["POST"])
def rag_query():
    payload = request.get_json(silent=True) or {}
    query = payload.get("query", "EIS Rb fitting and phase transition prediction")
    store = LocalVectorStore(str(ROOT / "rag"))
    return jsonify({"query": query, "results": store.query(query, top_k=5)})


@app.route("/api/report", methods=["GET"])
def report():
    return jsonify({"markdown": _read_report()})


@app.route("/api/agents", methods=["GET"])
def agents():
    agent_root = ROOT / "agents"
    result = {}
    for path in sorted(agent_root.glob("*/agents.md")):
        result[path.parent.name] = path.read_text(encoding="utf-8")
    return jsonify(result)


def _read_report() -> str:
    path = ROOT / "memory" / "report.md"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7860, debug=True)
