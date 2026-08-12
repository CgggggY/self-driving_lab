"""Load MCP-adapted tools and create the external knowledge specialist."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from langchain_mcp_adapters.client import MultiServerMCPClient

from langchain_version.agents.external_knowledge_agent import (
    build_external_knowledge_agent_from_tools,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def create_external_lab_mcp_client() -> MultiServerMCPClient:
    """Configure a stdio client that spawns the local FastMCP demo server."""
    return MultiServerMCPClient(
        {
            "external_lab_knowledge": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", "langchain_version.mcp.server"],
                "cwd": str(REPOSITORY_ROOT),
            }
        }
    )


async def load_external_lab_tools() -> list[Any]:
    """Discover LangChain Tools from the external MCP process."""
    client = create_external_lab_mcp_client()
    return await client.get_tools(server_name="external_lab_knowledge")


async def build_external_knowledge_agent(model: Any | None = None) -> Any:
    """Build an Agent from tools discovered through the MCP adapter."""
    tools = await load_external_lab_tools()
    return build_external_knowledge_agent_from_tools(tools=tools, model=model)
