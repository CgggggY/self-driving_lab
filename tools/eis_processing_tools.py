import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.signal import savgol_filter
from sklearn.linear_model import LinearRegression


def read_eis_file(file_path: str) -> Dict[str, Any]:
    """Read a simplified EIS text file with Freq/Zreal/Zimag columns."""
    rows: List[List[float]] = []
    for line in Path(file_path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip() or line.lower().startswith("freq"):
            continue
        parts = line.replace(",", "\t").split()
        if len(parts) >= 3:
            try:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
            except ValueError:
                continue
    arr = np.array(rows, dtype=float)
    if arr.size == 0:
        return {"status": "failed", "error": "No valid EIS rows found"}
    return {
        "status": "success",
        "freq": arr[:, 0].tolist(),
        "zreal": arr[:, 1].tolist(),
        "zimag": arr[:, 2].tolist(),
        "points": len(arr),
    }


def _filter(freq: np.ndarray, zreal: np.ndarray, zimag: np.ndarray) -> Dict[str, np.ndarray]:
    if len(zreal) < 7:
        return {"freq": freq, "zreal": zreal, "zimag": zimag}
    smooth_real = savgol_filter(zreal, window_length=7, polyorder=3, mode="interp")
    smooth_imag = savgol_filter(zimag, window_length=7, polyorder=3, mode="interp")
    real_std = np.nanstd(zreal - smooth_real) or 1.0
    imag_std = np.nanstd(zimag - smooth_imag) or 1.0
    mask = (np.abs(zreal - smooth_real) < 3 * real_std) & (np.abs(zimag - smooth_imag) < 3 * imag_std)
    return {"freq": freq[mask], "zreal": zreal[mask], "zimag": zimag[mask]}


def fit_rb(freq: List[float], zreal: List[float], zimag: List[float]) -> Dict[str, Any]:
    """Fit Rb using high-frequency linear extrapolation with a simple fallback."""
    freq_arr = np.array(freq, dtype=float)
    zr = np.array(zreal, dtype=float)
    zi = np.abs(np.array(zimag, dtype=float))
    filtered = _filter(freq_arr, zr, zi)
    zr = filtered["zreal"]
    zi = filtered["zimag"]
    if len(zr) < 5:
        return {"status": "failed", "error": "Too few points for Rb fitting"}

    corr = np.corrcoef(zr, zi)[0, 1] if len(zr) > 2 else 0.0
    if np.isfinite(corr) and abs(corr) >= 0.95:
        reg = LinearRegression().fit(zr.reshape(-1, 1), zi)
        rb = -reg.intercept_ / reg.coef_[0] if reg.coef_[0] != 0 else float(np.min(zr))
        return {
            "status": "success",
            "rb": max(float(rb), 0.1),
            "method": "linear_high_frequency",
            "correlation": float(abs(corr)),
            "filtered_points": len(zr),
        }

    # Fallback mirrors the legacy progressive/relaxed idea without hiding uncertainty.
    rb = float(np.min(zr))
    return {
        "status": "warning",
        "rb": max(rb, 0.1),
        "method": "min_zreal_fallback",
        "correlation": float(abs(corr)) if np.isfinite(corr) else 0.0,
        "reason": "Linear relation was weak; result should be reviewed by Data Processing Agent.",
    }


def calculate_conductivity_tool(rb: float, thickness_cm: float, area_cm2: float) -> Dict[str, Any]:
    """Calculate conductivity sigma = L / (Rb * A)."""
    if rb <= 0 or thickness_cm <= 0 or area_cm2 <= 0:
        return {"status": "failed", "error": "rb, thickness, and area must be positive"}
    return {"conductivity_s_cm": thickness_cm / (rb * area_cm2)}


def fit_arrhenius(temperatures_k: List[float], conductivities: List[float]) -> Dict[str, Any]:
    """Fit ln(sigma) = ln(sigma0) - Ea/R * 1/T."""
    if len(temperatures_k) < 3:
        return {"status": "failed", "error": "At least three points are required"}
    T = np.array(temperatures_k, dtype=float)
    sigma = np.array(conductivities, dtype=float)
    mask = (T > 0) & (sigma > 0)
    if mask.sum() < 3:
        return {"status": "failed", "error": "At least three positive points are required"}
    x = (1 / T[mask]).reshape(-1, 1)
    y = np.log(sigma[mask])
    reg = LinearRegression().fit(x, y)
    R = 8.314
    ea_j_mol = -reg.coef_[0] * R
    return {
        "status": "success",
        "activation_energy_kj_mol": float(ea_j_mol / 1000),
        "sigma0": float(math.exp(reg.intercept_)),
        "r2": float(reg.score(x, y)),
    }
