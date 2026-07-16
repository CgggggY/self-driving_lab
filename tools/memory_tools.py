import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
MEMORY_DIR = ROOT / "memory"


def read_experiment_state() -> Dict[str, Any]:
    """Read the current structured experiment state."""
    return json.loads((MEMORY_DIR / "experiment_state.json").read_text(encoding="utf-8"))


def update_experiment_state(**updates: Any) -> Dict[str, Any]:
    """Update selected fields in experiment_state.json."""
    path = MEMORY_DIR / "experiment_state.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    state.update(updates)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return state


def append_measurement_history(record: Dict[str, Any]) -> Dict[str, Any]:
    """Append one measurement record."""
    path = MEMORY_DIR / "measurement_history.json"
    history = json.loads(path.read_text(encoding="utf-8"))
    record = {"timestamp": datetime.now().isoformat(timespec="seconds"), **record}
    history.append(record)
    path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"count": len(history), "latest": record}


def log_agent_decision(agent: str, decision: Dict[str, Any]) -> Dict[str, Any]:
    """Append an agent decision trace to agent_logs.jsonl."""
    path = MEMORY_DIR / "agent_logs.jsonl"
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "agent": agent, "decision": decision}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"logged": True}
