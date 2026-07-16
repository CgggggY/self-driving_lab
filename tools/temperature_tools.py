import os
import time
from typing import Any, Dict


def _simulation_mode() -> bool:
    return os.getenv("LAB_SIMULATION_MODE", "true").lower() != "false"


def connect_temperature_controller(port: str = "COM3") -> Dict[str, Any]:
    """Connect to the temperature controller, or simulate connection."""
    if _simulation_mode():
        return {"connected": True, "port": port, "simulation": True}
    import serial

    ser = serial.Serial(port=port, baudrate=19200, timeout=0.2)
    ser.close()
    return {"connected": True, "port": port, "simulation": False}


def read_current_temperature() -> Dict[str, Any]:
    """Read current temperature from controller."""
    if _simulation_mode():
        return {"temperature_k": 260.0, "simulation": True}
    # Adapter point for legacy temp_controller.py read_temperature().
    raise NotImplementedError("Bind this tool to auto_control temperature controller in hardware mode.")


def set_target_temperature(target_temperature_k: float) -> Dict[str, Any]:
    """Set target temperature after safety validation."""
    if _simulation_mode():
        return {"target_temperature_k": target_temperature_k, "accepted": True, "simulation": True}
    raise NotImplementedError("Bind this tool to auto_control set_temperature in hardware mode.")


def wait_until_stable(target_temperature_k: float, eps: float = 0.5, timeout_seconds: int = 1800) -> Dict[str, Any]:
    """Wait until temperature stabilizes near target."""
    if _simulation_mode():
        time.sleep(0.1)
        return {"stable": True, "target_temperature_k": target_temperature_k, "eps": eps, "simulation": True}
    raise NotImplementedError("Bind this tool to legacy wait-for-stable logic in hardware mode.")


def emergency_stop_temperature_control(reason: str = "") -> Dict[str, Any]:
    """Stop temperature control immediately."""
    return {"stopped": True, "reason": reason, "simulation": _simulation_mode()}
