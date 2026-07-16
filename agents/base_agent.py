from pathlib import Path
from typing import Any, Dict, List

from llm.llm_client import LLMClient
from rag.vector_store import LocalVectorStore
from tools.registry import ToolRegistry


class BaseAgent:
    """Base class for LLM-led lab agents."""

    def __init__(
        self,
        name: str,
        agent_md_path: str,
        llm: LLMClient,
        tools: ToolRegistry,
        rag: LocalVectorStore,
    ) -> None:
        self.name = name
        self.agent_md_path = Path(agent_md_path)
        self.llm = llm
        self.tools = tools
        self.rag = rag
        self.instructions = self.agent_md_path.read_text(encoding="utf-8")

    def decide(self, task: str, context: Dict[str, Any]) -> Dict[str, Any]:
        retrieved = self.rag.query(task, top_k=3)
        knowledge = "\n\n".join(item["text"] for item in retrieved)
        schema = {
            "status": "success | warning | failed",
            "next_action": "string",
            "tool_calls": [{"tool": "tool_name", "arguments": {}}],
            "requires_human_approval": False,
            "reasoning_summary": "short explanation grounded in data and retrieved knowledge",
        }
        return self.llm.structured_decision(
            system_prompt=(
                f"You are {self.name}.\n\n"
                f"{self.instructions}\n\n"
                "Use tools only when needed. Think as a domain expert, not as a function dispatcher. "
                "Ground scientific explanations in retrieved knowledge when available."
            ),
            user_prompt=f"Task:\n{task}\n\nContext:\n{context}\n\nRetrieved knowledge:\n{knowledge}",
            schema_hint=schema,
        )

    def execute_tool_calls(self, decision: Dict[str, Any]) -> List[Dict[str, Any]]:
        results = []
        for call in decision.get("tool_calls", []):
            tool_name = call.get("tool")
            arguments = call.get("arguments", {})
            results.append(self.tools.call(tool_name, arguments))
        return results
