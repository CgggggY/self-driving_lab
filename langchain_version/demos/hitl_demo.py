"""Demonstrate high-level subagent approval and checkpointed resume."""

from __future__ import annotations

import argparse

from langgraph.types import Command

from langchain_version.agents.supervisor import build_supervisor
from langchain_version.model import ModelConfigurationError
from langchain_version.runtime.persistence import create_runtime_resources


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Phase 3 HITL demo.")
    parser.add_argument("--thread-id", default="hitl-demo-001")
    parser.add_argument("--decision", choices=["approve", "reject"], default="approve")
    args = parser.parse_args()
    config = {"configurable": {"thread_id": args.thread_id}}

    try:
        with create_runtime_resources() as runtime:
            supervisor = build_supervisor(
                checkpointer=runtime.checkpointer,
                store=runtime.store,
                enable_hitl=True,
            )
            pending = supervisor.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Set and stabilize temperature at 260 K.",
                        }
                    ]
                },
                config=config,
            )
            interrupts = pending.get("__interrupt__", [])
            if not interrupts:
                print("No interrupt was produced; inspect the model's selected route.")
                print(pending["messages"][-1].content)
                return 1

            request = interrupts[0].value
            print("Pending action requests:")
            for action in request["action_requests"]:
                print(f"- action={action['name']} args={action['args']}")

            decision = {"type": args.decision}
            if args.decision == "reject":
                decision["message"] = "Rejected by the Phase 3 demo operator."
            resumed = supervisor.invoke(
                Command(resume={"decisions": [decision]}),
                config=config,
            )
            print("Final:", resumed["messages"][-1].content)
    except ModelConfigurationError as exc:
        print(f"Configuration error: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
