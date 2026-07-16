import json
import os
from typing import Any, Dict, List, Optional

import requests


class LLMClient:
    """Small OpenAI-compatible client used by all agents.

    The project is intentionally LLM-led: agents ask the model to reason and
    return structured JSON decisions. Tools only execute approved actions.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.api_key != "replace-with-your-api-key")

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.2) -> str:
        if not self.configured:
            return self._offline_response(messages)

        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]

    def structured_decision(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_hint: Dict[str, Any],
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"{user_prompt}\n\nReturn JSON only. Required schema example:\n"
                    f"{json.dumps(schema_hint, ensure_ascii=False, indent=2)}"
                ),
            },
        ]
        text = self.chat(messages, temperature=temperature)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {
                "status": "parse_error",
                "raw_response": text,
                "next_action": "request_human_review",
                "reasoning_summary": "LLM response was not valid JSON.",
            }

    def _offline_response(self, messages: List[Dict[str, str]]) -> str:
        """Deterministic fallback so the scaffold can run without an API key."""
        last_user = messages[-1]["content"] if messages else ""
        if "Context:" in last_user:
            joined = last_user.split("Context:", 1)[0]
        else:
            joined = "\n".join(m["content"] for m in messages[-2:])
        lower = joined.lower()
        tool_calls = []
        if "run eis measurement" in lower or "eis measurement" in lower:
            action = "run_eis_measurement"
            tool_calls = [{"tool": "run_eis_measurement", "arguments": {"temperature_k": 260.0}}]
        elif "predict phase-transition" in lower or "transition interval" in lower or "相变" in joined:
            action = "predict_transition_interval"
        elif "analyze eis" in lower or "fit rb" in lower:
            action = "analyze_eis_data"
        elif "set target temperature" in lower or "target temperature" in lower:
            action = "set_target_temperature"
            tool_calls = [{"tool": "set_target_temperature", "arguments": {"target_temperature_k": 260.0}}]
        elif "connect temperature" in lower or "connect_temperature_controller" in joined:
            action = "connect_temperature_controller"
            tool_calls = [{"tool": "connect_temperature_controller", "arguments": {"port": "COM3"}}]
        elif "temperature" in lower or "温度" in joined:
            action = "check_temperature_status"
        elif "report" in lower or "报告" in joined:
            action = "generate_report"
        else:
            action = "plan_next_measurement"
        return json.dumps(
            {
                "status": "offline_demo",
                "next_action": action,
                "tool_calls": tool_calls,
                "requires_human_approval": False,
                "reasoning_summary": "No API key configured; using deterministic demo decision.",
            },
            ensure_ascii=False,
        )
