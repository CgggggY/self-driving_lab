"""Command-line entry point for the LangChain Phase 2 supervisor."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from langchain_version.agents.supervisor import build_supervisor
from langchain_version.model import ModelConfigurationError


DEFAULT_TASK = """
In simulation mode, complete this low-temperature conductivity experiment:
1. Review safety, connect the temperature controller, set the target to 260 K,
   and wait until it is stable.
2. Check CHI, configure EIS with high frequency 10000 Hz, low frequency 1 Hz,
   and initial voltage 0 V, then run an EIS measurement at 260 K.
3. Analyze the generated EIS file using sample thickness 0.1 cm and electrode
   area 1.0 cm2. Report Rb, fit method/status, and conductivity.
4. Combine the new 260 K conductivity result with this existing history:
   temperatures_k=[300, 290, 280, 270]
   conductivities_s_cm=[0.001, 0.0012, 0.0015, 0.0025]
   Estimate a possible transition interval and recommend the next temperature step.
5. Generate a Markdown summary report at memory/report.md. Clearly mark
   simulations and the GBDT_quantile_placeholder limitation.
Stop rather than inventing data when any required stage fails.
""".strip()


def _print_messages(title: str, messages: list[BaseMessage]) -> None:
    print(f"\n=== {title} ===")
    for index, message in enumerate(messages, start=1):
        print(f"\n[{index}] {type(message).__name__}")
        if isinstance(message, AIMessage) and message.tool_calls:
            print(f"tool_calls: {message.tool_calls}")
        if isinstance(message, ToolMessage):
            print(f"tool_name: {message.name}")
        if message.content:
            print(message.content)


def _final_content(result: dict[str, Any]) -> Any:
    return result["messages"][-1].content


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the Phase 2 LangChain multi-agent supervisor."
    )
    parser.add_argument("task", nargs="?", default=DEFAULT_TASK)
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print Supervisor and invoked specialist message histories.",
    )
    args = parser.parse_args()

    specialist_runs: list[tuple[str, list[BaseMessage]]] = []
    try:
        supervisor = build_supervisor(
            message_recorder=lambda label, messages: specialist_runs.append(
                (label, messages)
            )
        )
        result = supervisor.invoke(
            {"messages": [{"role": "user", "content": args.task}]}
        )
    except ModelConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    print("\nSupervisor final answer:")
    print(_final_content(result))

    if args.trace:
        _print_messages("Supervisor Messages", list(result["messages"]))
        run_counts: dict[str, int] = {}
        for label, messages in specialist_runs:
            run_counts[label] = run_counts.get(label, 0) + 1
            _print_messages(
                f"{label} Messages (run {run_counts[label]})",
                messages,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
