import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


def _simulation_mode() -> bool:
    return os.getenv("LAB_SIMULATION_MODE", "true").lower() != "false"


def check_chi_connection() -> Dict[str, Any]:
    """Check CHI workstation availability."""
    if _simulation_mode():
        return {"connected": True, "simulation": True}
    raise NotImplementedError("Bind to auto_control.open_CHI in hardware mode.")


def set_chi_parameters(high_frequency_hz: float, low_frequency_hz: float, initial_voltage_v: float) -> Dict[str, Any]:
    """Configure EIS parameters in CHI software."""
    if _simulation_mode():
        return {
            "configured": True,
            "high_frequency_hz": high_frequency_hz,
            "low_frequency_hz": low_frequency_hz,
            "initial_voltage_v": initial_voltage_v,
            "simulation": True,
        }
    raise NotImplementedError("Bind to chi_parameter_setter.py in hardware mode.")


def run_eis_measurement(temperature_k: float, save_dir: str = "memory/simulated_eis") -> Dict[str, Any]:
    """Run one EIS measurement and return the data file path."""
    if _simulation_mode():
        root = Path(__file__).resolve().parents[1]
        target_dir = root / save_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"eis_{temperature_k:.1f}K_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        lines = ["Freq\tZreal\tZimag"]
        for i in range(30):
            freq = 10000 / (1.3 ** i)
            zreal = 100 + (300 - temperature_k) * 0.8 + i * 0.5
            zimag = -20 / (1 + i * 0.2)
            lines.append(f"{freq:.4f}\t{zreal:.6f}\t{zimag:.6f}")
        path.write_text("\n".join(lines), encoding="utf-8")
        return {"measurement_finished": True, "file_path": str(path), "simulation": True}
    raise NotImplementedError("Bind to auto_control.run_chi.run_chi_measurement in hardware mode.")
