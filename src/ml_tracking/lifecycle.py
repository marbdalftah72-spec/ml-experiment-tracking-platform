"""State machines for runs and model stages."""
from __future__ import annotations

from .errors import StateTransitionError

RUN_TRANSITIONS: dict[str, set[str]] = {
    "scheduled": {"running", "killed"},
    "running": {"finished", "failed", "killed"},
    "finished": set(),
    "failed": {"scheduled"},   # a failed run may be rescheduled for retry
    "killed": set(),
}

STAGE_TRANSITIONS: dict[str, set[str]] = {
    "none": {"staging", "production", "archived"},
    "staging": {"production", "archived", "none"},
    "production": {"archived", "staging"},
    "archived": {"staging"},
}

TERMINAL_RUN_STATUSES = {"finished", "killed"}


def can_transition_run(current: str, target: str) -> bool:
    return target in RUN_TRANSITIONS.get(current, set())


def assert_run_transition(current: str, target: str) -> None:
    if current == target:
        raise StateTransitionError(f"run is already {current!r}")
    if not can_transition_run(current, target):
        raise StateTransitionError(
            f"illegal run transition {current!r} -> {target!r}; "
            f"allowed: {sorted(RUN_TRANSITIONS.get(current, set())) or 'none'}")


def can_transition_stage(current: str, target: str) -> bool:
    return target in STAGE_TRANSITIONS.get(current, set())


def assert_stage_transition(current: str, target: str) -> None:
    if current == target:
        raise StateTransitionError(f"model version is already in stage {current!r}")
    if not can_transition_stage(current, target):
        raise StateTransitionError(
            f"illegal stage transition {current!r} -> {target!r}; "
            f"allowed: {sorted(STAGE_TRANSITIONS.get(current, set())) or 'none'}")
