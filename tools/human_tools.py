import os
from typing import Any, Dict


def request_human_approval(reason: str, proposed_action: str, risk_level: str = "medium") -> Dict[str, Any]:
    """Human-in-the-loop approval gate for risky actions."""
    mode = os.getenv("HUMAN_APPROVAL_MODE", "console")
    if mode == "auto_approve_demo":
        return {"approved": True, "mode": mode, "reason": "demo auto approval"}
    print("\n[Human approval required]")
    print(f"Risk level: {risk_level}")
    print(f"Reason: {reason}")
    print(f"Proposed action: {proposed_action}")
    answer = input("Approve? Type yes to continue: ").strip().lower()
    return {"approved": answer == "yes", "mode": mode}
