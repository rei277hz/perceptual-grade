"""Physical ownership of a single scope or Bake capture attempt."""

# pg-book: technical-report/en#grade-policy.vectorscope

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class State:
    phase: Literal["running", "cancelling", "retry_cancel", "settling", "failed", "retired"]


@dataclass(frozen=True)
class Event:
    kind: Literal["turn", "pause", "cancel_failed", "receipt", "retirement", "shutdown"]
    current: bool
    accept_result: bool = False
    retired: bool = False
    failed: bool = False


@dataclass(frozen=True)
class Effects:
    advance: bool = False
    cancel: bool = False
    inspect: bool = False
    release: bool = False


def new() -> State:
    return State("running")


def needs_cancel_retry(state: State) -> bool:
    """A failed cancellation must get a turn ahead of queued captures."""
    return state.phase == "retry_cancel"


def step(state: State, event: Event) -> tuple[State, Effects]:
    """Only the exact attempt can release its worker and snapshot."""
    if not event.current or state.phase == "retired":
        return state, Effects()
    if event.kind == "shutdown":
        return State("settling"), Effects(inspect=True)
    if event.kind == "pause" and state.phase == "running":
        return State("cancelling"), Effects(cancel=True)
    if event.kind == "cancel_failed" and state.phase == "cancelling":
        return State("retry_cancel"), Effects()
    if event.kind == "turn":
        if needs_cancel_retry(state):
            # A lost cancellation acknowledgement must not prevent polling.
            return State("cancelling"), Effects(cancel=True, inspect=True)
        if (state.phase == "running"
                or state.phase == "cancelling" and event.accept_result):
            # A full Bake result can win the race with cooperative cancellation.
            return state, Effects(advance=True)
        return state, Effects(inspect=True)
    if event.kind == "receipt" and state.phase in ("running", "cancelling"):
        # Success, cancellation and transport errors are logical outcomes.
        # Even a thrown poll may leave a worker reading the snapshot.
        if event.failed and state.phase == "running":
            return State("failed"), Effects(inspect=True)
        return State("settling"), Effects(inspect=True)
    if event.kind == "retirement" and state.phase != "running":
        if event.retired:
            return State("retired"), Effects(release=True)
        if state.phase == "failed":
            # A failed poll can leave the child waiting for cancellation.
            return State("cancelling"), Effects(cancel=True)
    return state, Effects()
