"""Lifecycle management for SQLite checkpoints and a shared LangGraph Store."""

from __future__ import annotations

from contextlib import AbstractContextManager
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.memory import InMemoryStore


DEFAULT_CHECKPOINT_PATH = Path(__file__).resolve().parent / "checkpoints.sqlite"


@dataclass
class RuntimeResources(AbstractContextManager["RuntimeResources"]):
    """Own runtime objects whose lifetimes span multiple Supervisor invocations."""

    checkpointer: SqliteSaver
    store: InMemoryStore
    _checkpointer_context: AbstractContextManager[SqliteSaver]

    def __enter__(self) -> "RuntimeResources":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the SQLite connection; the in-memory Store then becomes unreachable."""
        self._checkpointer_context.__exit__(None, None, None)


@dataclass
class AsyncRuntimeResources(AbstractAsyncContextManager["AsyncRuntimeResources"]):
    """Async counterpart used by MCP-backed Agent execution."""

    checkpointer: AsyncSqliteSaver
    store: InMemoryStore
    _checkpointer_context: AbstractAsyncContextManager[AsyncSqliteSaver]

    async def __aenter__(self) -> "AsyncRuntimeResources":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the asynchronous SQLite connection."""
        await self._checkpointer_context.__aexit__(None, None, None)


def create_runtime_resources(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    *,
    store: InMemoryStore | None = None,
) -> RuntimeResources:
    """Create a disk-backed thread checkpointer and process-local shared Store."""
    path = Path(checkpoint_path)
    if str(checkpoint_path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
        connection_string = str(path)
    else:
        connection_string = ":memory:"

    context = SqliteSaver.from_conn_string(connection_string)
    checkpointer = context.__enter__()
    checkpointer.setup()
    return RuntimeResources(
        checkpointer=checkpointer,
        store=store or InMemoryStore(),
        _checkpointer_context=context,
    )


async def create_async_runtime_resources(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    *,
    store: InMemoryStore | None = None,
) -> AsyncRuntimeResources:
    """Create async SQLite checkpoints for MCP/ainvoke flows."""
    path = Path(checkpoint_path)
    if str(checkpoint_path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
        connection_string = str(path)
    else:
        connection_string = ":memory:"

    context = AsyncSqliteSaver.from_conn_string(connection_string)
    checkpointer = await context.__aenter__()
    await checkpointer.setup()
    return AsyncRuntimeResources(
        checkpointer=checkpointer,
        store=store or InMemoryStore(),
        _checkpointer_context=context,
    )
