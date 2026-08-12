"""LangChain adapter for deterministic Markdown report generation."""

from __future__ import annotations

from typing import Any

from langchain.tools import tool

from tools.report_tools import generate_experiment_report as legacy_generate_report


@tool
def generate_experiment_report(
    title: str,
    sections: list[dict[str, Any]],
    output_path: str = "memory/report.md",
) -> dict[str, Any]:
    """Write a Markdown report from factual, explicitly supplied report sections."""
    if not title.strip():
        return {"status": "failed", "error": "Report title is required."}
    if not sections:
        return {"status": "failed", "error": "At least one report section is required."}
    result = legacy_generate_report(title=title, sections=sections, output_path=output_path)
    result["status"] = "success"
    result["format"] = "markdown"
    return result


REPORT_TOOLS = [generate_experiment_report]
