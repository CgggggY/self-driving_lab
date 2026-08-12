"""LangChain adapters for the existing CHI measurement functions."""

from __future__ import annotations

import math
from typing import Any

from langchain.tools import tool

from tools.chi_measurement_tools import (
    check_chi_connection as legacy_check_chi_connection,
    run_eis_measurement as legacy_run_eis_measurement,
    set_chi_parameters as legacy_set_chi_parameters,
)


@tool
def check_chi_connection() -> dict[str, Any]:
    """Check whether the CHI workstation is available and report its mode."""
    return legacy_check_chi_connection()


@tool
def set_chi_parameters(
    high_frequency_hz: float,
    low_frequency_hz: float,
    initial_voltage_v: float,
) -> dict[str, Any]:
    """Validate and configure the frequency range and initial EIS voltage."""
    values = (high_frequency_hz, low_frequency_hz, initial_voltage_v)
    if not all(math.isfinite(value) for value in values):
        return {"configured": False, "error": "All CHI parameters must be finite."}
    if low_frequency_hz <= 0 or high_frequency_hz <= low_frequency_hz:
        return {
            "configured": False,
            "error": "Require high_frequency_hz > low_frequency_hz > 0.",
        }
    return legacy_set_chi_parameters(
        high_frequency_hz=high_frequency_hz,
        low_frequency_hz=low_frequency_hz,
        initial_voltage_v=initial_voltage_v,
    )


@tool
def run_eis_measurement(
    temperature_k: float,
    save_dir: str = "memory/simulated_eis",
) -> dict[str, Any]:
    """Run one EIS measurement and return a file path only when it succeeds."""
    if not math.isfinite(temperature_k) or temperature_k <= 0:
        return {
            "measurement_finished": False,
            "temperature_k": temperature_k,
            "error": "Measurement temperature must be a positive finite value.",
        }
    return legacy_run_eis_measurement(temperature_k, save_dir)


MEASUREMENT_TOOLS = [
    check_chi_connection,
    set_chi_parameters,
    run_eis_measurement,
]
