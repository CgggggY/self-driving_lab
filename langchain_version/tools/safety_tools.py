"""Deterministic review tools for Phase 2 safety decisions."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from langchain.tools import tool


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SAFETY_LIMITS_PATH = REPOSITORY_ROOT / "configs" / "safety_limits.json"


def _load_limits() -> dict[str, Any]:
    try:
        return json.loads(SAFETY_LIMITS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot load safety limits: {exc}") from exc


@tool
def check_temperature_limits(target_temperature_k: float) -> dict[str, Any]:
    """Review a target against configured minimum and maximum temperatures."""
    limits = _load_limits()["temperature_k"]
    minimum = float(limits["min"])
    maximum = float(limits["max"])
    approved = math.isfinite(target_temperature_k) and minimum <= target_temperature_k <= maximum
    return {
        "status": "approved" if approved else "rejected",
        "approved": approved,
        "risk_level": "low" if approved else "high",
        "target_temperature_k": target_temperature_k,
        "allowed_range_k": [minimum, maximum],
        "reason": (
            "Target is inside the configured temperature range."
            if approved
            else "Target is outside the configured temperature range."
        ),
    }


@tool
def check_cooling_step(
    current_temperature_k: float,
    target_temperature_k: float,
) -> dict[str, Any]:
    """Review the absolute temperature step against cooling.max_step_k."""
    max_step = float(_load_limits()["cooling"]["max_step_k"])
    step = abs(current_temperature_k - target_temperature_k)
    approved = all(
        math.isfinite(value) for value in (current_temperature_k, target_temperature_k)
    ) and step <= max_step
    return {
        "status": "approved" if approved else "rejected",
        "approved": approved,
        "risk_level": "low" if approved else "high",
        "current_temperature_k": current_temperature_k,
        "target_temperature_k": target_temperature_k,
        "requested_step_k": step,
        "max_step_k": max_step,
        "reason": (
            "Requested step is within the configured limit."
            if approved
            else "Requested step exceeds the configured maximum."
        ),
    }


SAFETY_TOOLS = [check_temperature_limits, check_cooling_step]
