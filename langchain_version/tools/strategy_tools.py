"""LangChain adapters for transition estimation and scan-step selection."""

from __future__ import annotations

import math
from typing import Any

from langchain.tools import tool

from tools.transition_prediction_tools import (
    predict_transition_interval as legacy_predict_transition_interval,
    recommend_next_step as legacy_recommend_next_step,
)


@tool
def predict_transition_interval(
    temperatures_k: list[float],
    conductivities_s_cm: list[float],
) -> dict[str, Any]:
    """Estimate a transition interval with the demo GBDT-quantile placeholder."""
    if len(temperatures_k) != len(conductivities_s_cm):
        return {"status": "failed", "error": "Temperature and conductivity lengths differ."}
    if not all(math.isfinite(value) for value in temperatures_k + conductivities_s_cm):
        return {"status": "failed", "error": "History values must be finite."}
    ordered_history = sorted(zip(temperatures_k, conductivities_s_cm))
    ordered_temperatures = [item[0] for item in ordered_history]
    ordered_conductivities = [item[1] for item in ordered_history]
    result = legacy_predict_transition_interval(
        ordered_temperatures,
        ordered_conductivities,
    )
    result["predictor_status"] = "demo_placeholder_not_trained_gbdt"
    return result


@tool
def recommend_next_step(
    current_temperature_k: float,
    lower_k: float,
    upper_k: float,
    confidence: float,
) -> dict[str, Any]:
    """Recommend a coarse, fine, or review-oriented temperature step."""
    if lower_k > upper_k:
        return {"status": "failed", "error": "lower_k cannot exceed upper_k."}
    if not 0 <= confidence <= 1:
        return {"status": "failed", "error": "confidence must be between 0 and 1."}
    result = legacy_recommend_next_step(
        current_temperature_k=current_temperature_k,
        lower_k=lower_k,
        upper_k=upper_k,
        confidence=confidence,
    )
    result["status"] = "success"
    result["current_temperature_k"] = current_temperature_k
    return result


STRATEGY_TOOLS = [predict_transition_interval, recommend_next_step]
