"""Deterministic model for exercising the real create_agent runtime in tests."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import PrivateAttr

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedToolCallingModel(BaseChatModel):
    """Return predefined AI messages while recording LangChain tool binding."""

    responses: list[AIMessage]
    _index: int = PrivateAttr(default=0)
    _bound_tool_names: list[str] = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-calling-smoke-model"

    @property
    def bound_tool_names(self) -> list[str]:
        return self._bound_tool_names

    def bind_tools(self, tools, **kwargs):
        self._bound_tool_names = [tool.name for tool in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self._index >= len(self.responses):
            raise AssertionError("Scripted model ran out of responses.")
        message = self.responses[self._index]
        self._index += 1
        return ChatResult(generations=[ChatGeneration(message=message)])


def tool_call(name: str, arguments: dict, call_id: str) -> AIMessage:
    """Create one AIMessage containing a standard LangChain tool call."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": arguments,
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


class ReactiveToolCallingModel(BaseChatModel):
    """Use a callback to choose each response from the current message context."""

    _responder: Callable[[list[BaseMessage], int], AIMessage] = PrivateAttr()
    _index: int = PrivateAttr(default=0)
    _bound_tool_names: list[str] = PrivateAttr(default_factory=list)

    def __init__(
        self,
        responder: Callable[[list[BaseMessage], int], AIMessage],
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self._responder = responder

    @property
    def _llm_type(self) -> str:
        return "reactive-tool-calling-smoke-model"

    @property
    def bound_tool_names(self) -> list[str]:
        return self._bound_tool_names

    def bind_tools(self, tools, **kwargs):
        self._bound_tool_names = [tool.name for tool in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        message = self._responder(list(messages), self._index)
        self._index += 1
        return ChatResult(generations=[ChatGeneration(message=message)])
