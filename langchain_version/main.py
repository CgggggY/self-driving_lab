"""Command-line entry point for the LangChain Phase 1 supervisor."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from langchain_version.agents.supervisor import build_supervisor
from langchain_version.model import ModelConfigurationError


DEFAULT_TASK = (
    "Connect the temperature controller, set the target temperature to 260 K, "
    "wait until it is stable, and report the result."
)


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
        description="Run the Phase 1 LangChain supervisor in temperature simulation mode."
    )
    parser.add_argument("task", nargs="?", default=DEFAULT_TASK)
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print Supervisor and Temperature Agent message histories.",
    )
    args = parser.parse_args()

    temperature_runs: list[list[BaseMessage]] = []
    try:
        supervisor = build_supervisor(
            message_recorder=lambda messages: temperature_runs.append(messages)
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
        _print_messages("Supervisor messages", list(result["messages"]))
        for index, messages in enumerate(temperature_runs, start=1):
            _print_messages(f"Temperature Agent messages (run {index})", messages)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
