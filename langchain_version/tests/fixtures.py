"""Test-only scientific fixtures for deterministic Phase 2 smoke tests."""

from __future__ import annotations

import math
from pathlib import Path


def write_fit_ready_eis_fixture(file_path: str, temperature_k: float = 260.0) -> str:
    """Write deterministic EIS data that exercises the legacy Rb fitter."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rb_ohm = 100.0 + (300.0 - temperature_k) * 0.8
    lines = ["Freq\tZreal\tZimag"]
    for index in range(30):
        frequency_hz = 10000.0 / (1.3**index)
        deterministic_noise = 0.08 * math.sin(index * 1.7)
        zreal = rb_ohm + 2.0 * index + deterministic_noise
        zimag = -(index + 1.0 + 0.04 * math.cos(index * 1.3))
        lines.append(f"{frequency_hz:.4f}\t{zreal:.6f}\t{zimag:.6f}")
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)
