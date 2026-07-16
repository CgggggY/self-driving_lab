from typing import Any, Dict, List

import numpy as np


def _shape_features(temperatures_k: List[float], conductivities: List[float]) -> Dict[str, float]:
    T = np.array(temperatures_k, dtype=float)
    S = np.array(conductivities, dtype=float)
    order = np.argsort(T)
    T = T[order]
    S = S[order]
    if len(T) < 3:
        return {"points": float(len(T)), "shape_score": 0.0, "max_gradient": 0.0, "max_curvature": 0.0}
    grad = np.diff(S) / np.maximum(np.diff(T), 1e-9)
    curv = np.diff(grad) / np.maximum(np.diff(T[:-1]), 1e-9)
    max_g = float(np.max(np.abs(grad))) if len(grad) else 0.0
    max_c = float(np.max(np.abs(curv))) if len(curv) else 0.0
    shape_score = 0.6 * (max_g / (1 + max_g)) + 0.4 * (max_c / (1 + max_c))
    return {"points": float(len(T)), "shape_score": shape_score, "max_gradient": max_g, "max_curvature": max_c}


def predict_transition_interval(temperatures_k: List[float], conductivities: List[float]) -> Dict[str, Any]:
    """Predict phase-transition interval.

    This scaffold reserves the GBDT quantile model slot. In demo mode it uses
    curve-shape heuristics, but the tool contract matches a q25/q50/q75 GBDT.
    """
    if len(temperatures_k) < 3:
        return {"status": "warning", "reason": "Need more points", "confidence": 0.0}
    T = np.array(temperatures_k, dtype=float)
    S = np.array(conductivities, dtype=float)
    features = _shape_features(temperatures_k, conductivities)
    grad = np.abs(np.diff(S) / np.maximum(np.diff(T), 1e-9))
    idx = int(np.argmax(grad)) if len(grad) else max(0, len(T) // 2)
    center = float((T[idx] + T[min(idx + 1, len(T) - 1)]) / 2)
    half_width = max(1.0, 8.0 * (1 - features["shape_score"]))
    confidence = 0.6 * (1 / (1 + 2 * half_width)) + 0.4 * features["shape_score"]
    return {
        "status": "success",
        "model_type": "GBDT_quantile_placeholder",
        "lower_k": center - half_width,
        "center_k": center,
        "upper_k": center + half_width,
        "confidence": float(confidence),
        "features": features,
    }


def recommend_next_step(current_temperature_k: float, lower_k: float, upper_k: float, confidence: float) -> Dict[str, Any]:
    """Recommend coarse/fine scan action from predicted interval."""
    if confidence < 0.35:
        return {"strategy": "human_review_or_dense_sampling", "step_k": 2.0, "reason": "Low confidence"}
    if lower_k <= current_temperature_k <= upper_k:
        return {"strategy": "fine_scan", "step_k": 1.0, "reason": "Inside predicted transition interval"}
    return {"strategy": "coarse_scan", "step_k": 10.0, "reason": "Outside predicted transition interval"}
