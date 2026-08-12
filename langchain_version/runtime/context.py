"""Small immutable invocation context for Phase 3 demos."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LabContext:
    """Identity metadata available to runtime-aware tools and middleware."""

    user_id: str = "demo-user"
