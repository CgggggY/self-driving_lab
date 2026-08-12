"""FastMCP stdio server exposing static demo external lab knowledge."""

from __future__ import annotations

from typing import Any

from fastmcp import FastMCP


mcp = FastMCP("External Lab Knowledge Demo")

SAMPLE_CATALOG = {
    "YSZ-8": {
        "material": "8 mol% yttria-stabilized zirconia",
        "category": "oxygen-ion conductor",
        "demo_notes": "Common solid-electrolyte reference material.",
    },
    "YSZ-3": {
        "material": "3 mol% yttria-stabilized zirconia",
        "category": "structural ceramic",
        "demo_notes": "Included only as static MCP demonstration data.",
    },
}

INSTRUMENT_MANUALS = {
    "CHI660E": {
        "instrument": "CHI660E electrochemical workstation",
        "demo_guidance": "Verify frequency range and save path before starting EIS.",
    },
    "LAKESHORE336": {
        "instrument": "Lake Shore Model 336 temperature controller",
        "demo_guidance": "Confirm sensor channel and safety limits before changing setpoint.",
    },
}


@mcp.tool
def lookup_sample_catalog(sample_model: str) -> dict[str, Any]:
    """Look up a sample in the static demo external catalog."""
    normalized = sample_model.strip().upper()
    item = SAMPLE_CATALOG.get(normalized)
    if item is None:
        return {
            "status": "not_found",
            "sample_model": normalized,
            "source": "static_demo_external_catalog",
        }
    return {
        "status": "success",
        "sample_model": normalized,
        "catalog_entry": item,
        "source": "static_demo_external_catalog",
    }


@mcp.tool
def get_instrument_manual(instrument_model: str) -> dict[str, Any]:
    """Get a short entry from the static demo external instrument manual service."""
    normalized = instrument_model.replace(" ", "").strip().upper()
    item = INSTRUMENT_MANUALS.get(normalized)
    if item is None:
        return {
            "status": "not_found",
            "instrument_model": normalized,
            "source": "static_demo_external_manual_service",
        }
    return {
        "status": "success",
        "instrument_model": normalized,
        "manual_entry": item,
        "source": "static_demo_external_manual_service",
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
