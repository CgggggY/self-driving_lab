"""Safe simulation tools for the temperature-control sub-agent."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

from langchain.tools import tool


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SAFETY_LIMITS_PATH = REPOSITORY_ROOT / "configs" / "safety_limits.json"


@dataclass
class _SimulationState:
    connected: bool = False
    port: str | None = None
    current_temperature_k: float = 300.0
    target_temperature_k: float | None = None
    emergency_stopped: bool = False


_STATE = _SimulationState()
_STATE_LOCK = Lock()


def _simulation_mode() -> bool:
    return os.getenv("LAB_SIMULATION_MODE", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _temperature_limits() -> tuple[float, float]:
    try:
        config = json.loads(SAFETY_LIMITS_PATH.read_text(encoding="utf-8"))
        limits = config["temperature_k"]
        minimum = float(limits["min"])
        maximum = float(limits["max"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot load temperature safety limits from {SAFETY_LIMITS_PATH}: {exc}"
        ) from exc

    if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum >= maximum:
        raise RuntimeError("Temperature safety limits are invalid.")
    return minimum, maximum


def reset_temperature_simulation_state() -> None:
    """Reset in-memory simulation state. Intended for demos and tests."""
    with _STATE_LOCK:
        _STATE.connected = False
        _STATE.port = None
        _STATE.current_temperature_k = 300.0
        _STATE.target_temperature_k = None
        _STATE.emergency_stopped = False


@tool
def connect_temperature_controller(port: str = "COM3") -> dict[str, Any]:
    """Connect to the temperature controller on the requested serial port."""
    if not _simulation_mode():
        raise NotImplementedError(
            "Temperature-controller hardware mode is not implemented in Phase 1."
        )

    normalized_port = port.strip()
    if not normalized_port:
        return {
            "connected": False,
            "simulation": True,
            "error": "A non-empty serial port is required.",
        }

    with _STATE_LOCK:
        _STATE.connected = True
        _STATE.port = normalized_port
        _STATE.emergency_stopped = False
        return {
            "connected": True,
            "port": normalized_port,
            "simulation": True,
            "current_temperature_k": _STATE.current_temperature_k,
        }


@tool
def read_current_temperature() -> dict[str, Any]:
    """Read the current temperature and controller status."""
    if not _simulation_mode():
        raise NotImplementedError(
            "Temperature-controller hardware mode is not implemented in Phase 1."
        )

    with _STATE_LOCK:
        if not _STATE.connected:
            return {
                "success": False,
                "simulation": True,
                "error": "Temperature controller is not connected.",
            }
        return {
            "success": True,
            "temperature_k": _STATE.current_temperature_k,
            "target_temperature_k": _STATE.target_temperature_k,
            "emergency_stopped": _STATE.emergency_stopped,
            "simulation": True,
        }


@tool
def set_target_temperature(target_temperature_k: float) -> dict[str, Any]:
    """Set a target temperature after deterministic tool-layer safety checks."""
    minimum, maximum = _temperature_limits()

    if not math.isfinite(target_temperature_k):
        return {
            "accepted": False,
            "target_temperature_k": target_temperature_k,
            "allowed_range_k": [minimum, maximum],
            "error": "Target temperature must be a finite number.",
        }
    if target_temperature_k < minimum or target_temperature_k > maximum:
        return {
            "accepted": False,
            "target_temperature_k": target_temperature_k,
            "allowed_range_k": [minimum, maximum],
            "error": "Target temperature is outside the configured safety range.",
        }

    if not _simulation_mode():
        raise NotImplementedError(
            "Temperature-controller hardware mode is not implemented in Phase 1."
        )

    with _STATE_LOCK:
        if not _STATE.connected:
            return {
                "accepted": False,
                "target_temperature_k": target_temperature_k,
                "allowed_range_k": [minimum, maximum],
                "simulation": True,
                "error": "Temperature controller is not connected.",
            }
        if _STATE.emergency_stopped:
            return {
                "accepted": False,
                "target_temperature_k": target_temperature_k,
                "allowed_range_k": [minimum, maximum],
                "simulation": True,
                "error": "Temperature control is emergency-stopped; reconnect first.",
            }

        _STATE.target_temperature_k = float(target_temperature_k)
        return {
            "accepted": True,
            "target_temperature_k": _STATE.target_temperature_k,
            "allowed_range_k": [minimum, maximum],
            "simulation": True,
        }


@tool
def wait_until_stable(
    target_temperature_k: float,
    eps: float = 0.5,
) -> dict[str, Any]:
    """Wait until simulated temperature is within eps kelvin of the target."""
    if not math.isfinite(eps) or eps <= 0:
        return {
            "stable": False,
            "target_temperature_k": target_temperature_k,
            "error": "eps must be a positive finite number.",
        }
    if not _simulation_mode():
        raise NotImplementedError(
            "Temperature-controller hardware mode is not implemented in Phase 1."
        )

    with _STATE_LOCK:
        if not _STATE.connected:
            return {
                "stable": False,
                "target_temperature_k": target_temperature_k,
                "simulation": True,
                "error": "Temperature controller is not connected.",
            }
        if _STATE.emergency_stopped:
            return {
                "stable": False,
                "target_temperature_k": target_temperature_k,
                "simulation": True,
                "error": "Temperature control is emergency-stopped.",
            }
        if _STATE.target_temperature_k is None:
            return {
                "stable": False,
                "target_temperature_k": target_temperature_k,
                "simulation": True,
                "error": "No target temperature has been accepted.",
            }
        if abs(_STATE.target_temperature_k - target_temperature_k) > 1e-9:
            return {
                "stable": False,
                "target_temperature_k": target_temperature_k,
                "accepted_target_temperature_k": _STATE.target_temperature_k,
                "simulation": True,
                "error": "Requested stability target does not match the accepted target.",
            }

    time.sleep(0.05)
    with _STATE_LOCK:
        _STATE.current_temperature_k = _STATE.target_temperature_k
        deviation = abs(_STATE.current_temperature_k - target_temperature_k)
        return {
            "stable": deviation <= eps,
            "temperature_k": _STATE.current_temperature_k,
            "target_temperature_k": target_temperature_k,
            "deviation_k": deviation,
            "eps_k": eps,
            "simulation": True,
        }


@tool
def emergency_stop_temperature_control(reason: str = "") -> dict[str, Any]:
    """Stop temperature control and clear the active target immediately."""
    if not _simulation_mode():
        raise NotImplementedError(
            "Temperature-controller hardware mode is not implemented in Phase 1."
        )

    with _STATE_LOCK:
        _STATE.emergency_stopped = True
        _STATE.target_temperature_k = None
        return {
            "stopped": True,
            "reason": reason.strip() or "No reason supplied.",
            "simulation": True,
        }


TEMPERATURE_TOOLS = [
    connect_temperature_controller,
    read_current_temperature,
    set_target_temperature,
    wait_until_stable,
    emergency_stop_temperature_control,
]
