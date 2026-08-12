"""Demonstrate Supervisor delegation to an MCP-backed external Agent."""

from __future__ import annotations

import asyncio

from langchain_version.agents.supervisor import build_supervisor
from langchain_version.mcp.client import build_external_knowledge_agent
from langchain_version.model import ModelConfigurationError, create_chat_model
from langchain_version.runtime.persistence import create_async_runtime_resources


async def async_main() -> int:
    try:
        model = create_chat_model()
        external_agent = await build_external_knowledge_agent(model)
        traces = []
        async with await create_async_runtime_resources() as runtime:
            supervisor = build_supervisor(
                model=model,
                checkpointer=runtime.checkpointer,
                store=runtime.store,
                external_knowledge_agent=external_agent,
                message_recorder=lambda label, messages: traces.append((label, messages)),
            )
            result = await supervisor.ainvoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "Look up the demo external catalog information for "
                                "sample model YSZ-8."
                            ),
                        }
                    ]
                },
                config={"configurable": {"thread_id": "mcp-demo-001"}},
            )
            print("Supervisor:", result["messages"][-1].content)
            for label, messages in traces:
                print(f"\n=== {label} Messages ===")
                for message in messages:
                    print(type(message).__name__, message.content)
    except ModelConfigurationError as exc:
        print(f"Configuration error: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main()))
