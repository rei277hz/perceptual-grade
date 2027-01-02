"""Fence replacement of Blender IDs until the new Grade inventory is current."""

# pg-book: technical-report/en#grade-policy.resources

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    generation: int
    phase: Literal["ready", "changing", "invalidating", "inventory", "repairing"]


@dataclass(frozen=True)
class Event:
    kind: Literal[
        "begin", "reset", "finish", "invalidated", "invalidation_failed",
        "tick", "render", "released", "inventoried", "inspected", "published",
        "verified", "deferred", "failed",
    ]
    generation: int
    scope: Optional[str] = None
    drift: bool = False
    pending: bool = False
    current: bool = False
    inventory_complete: bool = False


@dataclass(frozen=True)
class Effects:
    action: Optional[str] = None
    scheduler_phase: Optional[str] = None
    retry_ms: Optional[int] = None


def new() -> State:
    return State(0, "ready")


def recovering(state: State) -> bool:
    return state.phase == "inventory" or state.phase == "repairing"


def admits(state: State, ordinary: bool, matching_permit: bool, in_scope: bool) -> bool:
    if ordinary:
        return state.phase == "ready"
    return recovering(state) and matching_permit and in_scope


def inventory_effect(complete: bool, same_generation: bool) -> Effects:
    """Only a complete current scan can replace ownership or establish absence."""
    if complete and same_generation:
        return Effects("accept_inventory")
    return Effects(retry_ms=20)


def containment(current: bool, complete: bool, protected: bool, retried: bool) -> Effects:
    """One immediate retry is possible while a synchronous render is parked."""
    if not current:
        return Effects()
    if complete and protected:
        return Effects("confirmed")
    if not retried:
        return Effects("repeat")
    return Effects("unconfirmed")


def fallback(current: bool, admitted: bool) -> Effects:
    """A deferred node effect loses its authority when its demand changes."""
    if not current:
        return Effects()
    if not admitted:
        return Effects(retry_ms=20)
    return Effects("apply")


def fallback_receipt(current: bool, deferred: bool, error: bool,
                     installed: bool, asynchronous: bool) -> Effects:
    """A scoped render or recovery pass owns its own failed attempts."""
    if not current:
        return Effects()
    if deferred or not installed:
        # A rejected pending graph is an installation failure. Its caller
        # must fail closed instead of repeatedly attempting a preview.
        if asynchronous and (deferred or error):
            return Effects("retry", retry_ms=20)
        return Effects("unconfirmed")
    return Effects("confirmed")


def failure_notice(failed: bool, marked: bool, verified: bool) -> Optional[str]:
    """The graph can lag the decision in either direction during publication."""
    if failed or marked:
        if verified:
            return "magenta"
        return "unprotected"
    return None


def startup_ready(inventory_ready: bool, frame_due: bool, preparing: bool) -> bool:
    """A lifecycle poll must not preempt its own Grade or Stack producers."""
    return not inventory_ready or frame_due or not preparing


def startup(current: bool, frame_pending: bool, grades_current: bool,
            orphaned: bool, bake_checked: bool, bake_pending: bool) -> Effects:
    """A noncurrent reader needs either a live producer or a bounded repair turn."""
    if not current:
        return Effects()
    if frame_pending:
        return Effects(retry_ms=20)
    if not grades_current:
        if orphaned:
            return Effects("repair", retry_ms=200)
        return Effects(retry_ms=20)
    if not bake_checked:
        return Effects("reconcile_bake")
    if bake_pending:
        return Effects(retry_ms=20)
    return Effects("finish", scheduler_phase="ready")


def next_delay_ms(state: State, generation: int, retry_ms: Optional[int]) -> Optional[int]:
    """Keep a shared timer alive if a nested change replaced its current turn."""
    if generation != state.generation:
        return None if state.phase == "ready" else 20
    return retry_ms


def step(state: State, event: Event) -> tuple[State, Effects]:
    if event.generation != state.generation:
        return state, Effects()
    if event.kind == "begin":
        return State(state.generation + 1, "changing"), Effects("cleanup", "changing")
    if event.kind == "reset":
        return State(state.generation + 1, "ready"), Effects("reset")
    if state.phase == "changing" and event.kind == "finish":
        return State(state.generation, "invalidating"), Effects("invalidate")
    if state.phase == "invalidating":
        if event.kind == "invalidated":
            return State(state.generation, "inventory"), Effects(scheduler_phase="recovering")
        if event.kind == "invalidation_failed":
            return state, Effects(scheduler_phase="recovering", retry_ms=200)
        if event.kind == "tick":
            return state, Effects("invalidate")
    if event.kind == "tick" and state.phase != "ready":
        if recovering(state) and event.scope is None:
            return state, Effects("release")
        return state, Effects(retry_ms=20)
    if not recovering(state):
        return state, Effects()
    if event.kind == "render" and event.scope is None:
        return state, Effects("permit")
    if event.scope != "global":
        return state, Effects()
    if event.kind == "deferred":
        return state, Effects(retry_ms=20)
    if event.kind == "failed":
        return State(state.generation, "inventory"), Effects("fail_closed", retry_ms=200)
    if event.kind in ("inventoried", "inspected", "verified") and not event.inventory_complete:
        return state, Effects(retry_ms=20)
    if state.phase == "inventory":
        if event.kind == "released":
            return state, Effects("inventory")
        if event.kind == "inventoried":
            return State(state.generation, "repairing"), Effects("inspect")
        return state, Effects()
    if event.kind == "released":
        return state, Effects("inspect")
    if event.kind == "inspected":
        if event.drift:
            return state, Effects("refresh", retry_ms=20)
        return state, Effects("publish")
    if event.kind == "published":
        if event.drift:
            return state, Effects("refresh", retry_ms=200)
        if event.pending:
            return state, Effects(retry_ms=20)
        return state, Effects("bake")
    if event.kind == "verified":
        if event.drift:
            return state, Effects("refresh", retry_ms=20)
        if event.pending:
            return state, Effects(retry_ms=20)
        if not event.current:
            return State(state.generation, "inventory"), Effects("fail_closed", retry_ms=200)
        return State(state.generation, "ready"), Effects(scheduler_phase="ready")
    return state, Effects()
