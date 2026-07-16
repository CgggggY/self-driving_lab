import json
from pathlib import Path
from typing import Any, Dict, List


def generate_experiment_report(title: str, sections: List[Dict[str, Any]], output_path: str = "memory/report.md") -> Dict[str, Any]:
    """Generate a Markdown report from structured sections."""
    root = Path(__file__).resolve().parents[1]
    path = root / output_path
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""]
    for section in sections:
        lines.append(f"## {section.get('heading', 'Section')}")
        content = section.get("content", "")
        if isinstance(content, (dict, list)):
            content = "```json\n" + json.dumps(content, ensure_ascii=False, indent=2) + "\n```"
        lines.extend([str(content), ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    return {"report_path": str(path)}
