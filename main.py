import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from workflows.simple_workflow import SimpleSelfDrivingLabWorkflow


if __name__ == "__main__":
    os.environ.setdefault("LAB_SIMULATION_MODE", "true")
    goal = (
        "Measure low-temperature conductivity from 300 K to 180 K, "
        "identify possible phase-transition interval, and adapt cooling step."
    )
    workflow = SimpleSelfDrivingLabWorkflow()
    result = workflow.run_demo(goal)
    print(json.dumps(result, ensure_ascii=False, indent=2))
