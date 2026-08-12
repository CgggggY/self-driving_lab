"""LangGraph Store-backed tools for cross-thread sample memory."""

from __future__ import annotations

from typing import Any

from langchain.tools import ToolRuntime, tool


def _store(runtime: ToolRuntime):
    if runtime.store is None:
        raise RuntimeError("No LangGraph Store was injected into the Memory Agent.")
    return runtime.store


def _namespace(sample_id: str) -> tuple[str, str]:
    normalized = sample_id.strip()
    if not normalized:
        raise ValueError("sample_id is required")
    return ("samples", normalized)


@tool
def save_sample_memory(
    sample_id: str,
    memory_key: str,
    value: dict[str, Any],
    runtime: ToolRuntime,
) -> dict[str, Any]:
    """Save one factual sample memory under (samples, sample_id)."""
    key = memory_key.strip()
    if not key:
        return {"status": "failed", "sample_id": sample_id, "error": "memory_key is required"}
    if not value:
        return {"status": "failed", "sample_id": sample_id, "error": "value cannot be empty"}
    namespace = _namespace(sample_id)
    _store(runtime).put(namespace, key, value)
    return {
        "status": "success",
        "sample_id": namespace[1],
        "memory_key": key,
        "stored_facts": value,
        "storage": "LangGraph Store",
    }


@tool
def get_sample_memory(
    sample_id: str,
    memory_key: str,
    runtime: ToolRuntime,
) -> dict[str, Any]:
    """Get one exact sample memory by key without inventing missing facts."""
    namespace = _namespace(sample_id)
    key = memory_key.strip()
    if not key:
        return {"status": "failed", "sample_id": sample_id, "error": "memory_key is required"}
    item = _store(runtime).get(namespace, key)
    if item is None:
        return {
            "status": "not_found",
            "sample_id": namespace[1],
            "memory_key": key,
            "retrieved_facts": None,
        }
    return {
        "status": "success",
        "sample_id": namespace[1],
        "memory_key": item.key,
        "retrieved_facts": item.value,
    }


@tool
def search_sample_memories(
    sample_id: str,
    runtime: ToolRuntime,
    limit: int = 20,
) -> dict[str, Any]:
    """List stored memories for a sample; this is not semantic vector search."""
    namespace = _namespace(sample_id)
    if limit <= 0:
        return {"status": "failed", "sample_id": sample_id, "error": "limit must be positive"}
    items = _store(runtime).search(namespace, limit=min(limit, 100))
    memories = [{"memory_key": item.key, "facts": item.value} for item in items]
    return {
        "status": "success",
        "sample_id": namespace[1],
        "retrieved_keys": [item["memory_key"] for item in memories],
        "retrieved_facts": memories,
        "search_mode": "namespace_list_without_embeddings",
    }


MEMORY_TOOLS = [save_sample_memory, get_sample_memory, search_sample_memories]
