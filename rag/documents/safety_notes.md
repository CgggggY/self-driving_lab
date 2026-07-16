# Experimental Safety Notes

LLM agents must not directly control laboratory hardware without rule-based safety checks. Temperature limits, maximum cooling step, timeout, device connection state, and emergency stop behavior should be enforced by deterministic tools.

Human-in-the-loop confirmation is required for hardware actions with medium or high risk, low-confidence model predictions, repeated measurement failures, and data quality conflicts between analysis modules.

Every agent decision should be logged with input context, selected action, tool calls, safety checks, and whether human approval was required.
