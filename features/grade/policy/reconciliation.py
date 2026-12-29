"""Coalesce missed ownership information without losing an intervening edit."""

# pg-book: technical-report/en#grade-policy.node-output

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    revision: int = 0
    phase: Literal["idle", "pending", "applying"] = "idle"


@dataclass(frozen=True)
class Event:
    kind: Literal["invalidate", "reset", "inventory", "refreshed"]
    revision: Optional[int] = None
    same_generation: bool = False
    complete: bool = False
    delivered: bool = False


@dataclass(frozen=True)
class Effects:
    action: Optional[str] = None


def new() -> State:
    return State()


def step(state: State, event: Event) -> tuple[State, Effects]:
    if event.kind == "reset":
        return State(state.revision + 1), Effects()
    if event.kind == "invalidate":
        return State(state.revision + 1, "pending"), Effects("schedule")
    if event.revision != state.revision or state.phase == "idle":
        return state, Effects()
    if event.kind == "inventory" and state.phase == "pending":
        if event.complete and event.same_generation:
            return State(state.revision, "applying"), Effects("refresh")
        return state, Effects("schedule")
    if event.kind == "refreshed" and state.phase == "applying":
        if event.complete and event.same_generation and event.delivered:
            return State(state.revision), Effects()
        return State(state.revision, "pending"), Effects("schedule")
    return state, Effects()


def observed(demand: Optional[str], requested: Optional[str], indexed: bool,
             armed: bool, failed: bool, protected: bool) -> bool:
    """Refresh means accepted demand or verified protection, not completed baking."""
    if armed or not indexed:
        return False
    return demand is not None and demand == requested and (not failed or protected)
