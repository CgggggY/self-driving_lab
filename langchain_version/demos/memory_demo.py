"""Demonstrate Store memory shared across two Supervisor threads."""

from __future__ import annotations

from langchain_version.agents.supervisor import build_supervisor
from langchain_version.model import ModelConfigurationError
from langchain_version.runtime.persistence import create_runtime_resources


def main() -> int:
    try:
        with create_runtime_resources() as runtime:
            supervisor = build_supervisor(
                checkpointer=runtime.checkpointer,
                store=runtime.store,
            )
            saved = supervisor.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "Remember that sample YSZ-001 has material YSZ and "
                                "thickness_cm 0.1 under memory key basic_properties."
                            ),
                        }
                    ]
                },
                config={"configurable": {"thread_id": "memory-save-thread"}},
            )
            print("Thread A:", saved["messages"][-1].content)

            retrieved = supervisor.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "What do we know about sample YSZ-001?",
                        }
                    ]
                },
                config={"configurable": {"thread_id": "memory-read-thread"}},
            )
            print("Thread B:", retrieved["messages"][-1].content)
            print(
                "The two threads share Store memory only because this process shares "
                "one InMemoryStore instance."
            )
    except ModelConfigurationError as exc:
        print(f"Configuration error: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
