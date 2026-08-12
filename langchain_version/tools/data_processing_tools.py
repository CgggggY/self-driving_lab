"""LangChain adapters for deterministic EIS and conductivity calculations."""

from __future__ import annotations

from typing import Any

from langchain.tools import tool

from tools.eis_processing_tools import (
    calculate_conductivity_tool as legacy_calculate_conductivity,
    fit_arrhenius as legacy_fit_arrhenius,
    fit_rb as legacy_fit_rb,
    read_eis_file as legacy_read_eis_file,
)


@tool
def read_eis_file(file_path: str) -> dict[str, Any]:
    """Read an EIS file and return numeric arrays plus the valid point count."""
    if not file_path.strip():
        return {"status": "failed", "file_path": file_path, "error": "file_path is required"}
    try:
        result = legacy_read_eis_file(file_path)
    except OSError as exc:
        return {"status": "failed", "file_path": file_path, "error": str(exc)}
    result["file_path"] = file_path
    return result


@tool
def fit_rb(
    freq: list[float],
    zreal: list[float],
    zimag: list[float],
) -> dict[str, Any]:
    """Fit bulk resistance Rb and expose method and fit-quality status."""
    if not (len(freq) == len(zreal) == len(zimag)):
        return {"status": "failed", "error": "EIS arrays must have equal lengths."}
    return legacy_fit_rb(freq=freq, zreal=zreal, zimag=zimag)


@tool
def calculate_conductivity(
    rb: float,
    thickness_cm: float,
    area_cm2: float,
) -> dict[str, Any]:
    """Calculate conductivity in S/cm from Rb and explicit sample geometry."""
    result = legacy_calculate_conductivity(
        rb=rb,
        thickness_cm=thickness_cm,
        area_cm2=area_cm2,
    )
    result.update(
        {
            "rb_ohm": rb,
            "thickness_cm": thickness_cm,
            "area_cm2": area_cm2,
        }
    )
    return result


@tool
def fit_arrhenius(
    temperatures_k: list[float],
    conductivities_s_cm: list[float],
) -> dict[str, Any]:
    """Fit an Arrhenius relation when at least three valid paired points exist."""
    if len(temperatures_k) != len(conductivities_s_cm):
        return {"status": "failed", "error": "Temperature and conductivity lengths differ."}
    return legacy_fit_arrhenius(temperatures_k, conductivities_s_cm)


DATA_PROCESSING_TOOLS = [
    read_eis_file,
    fit_rb,
    calculate_conductivity,
    fit_arrhenius,
]
