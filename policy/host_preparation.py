"""One physical writer shared by all polled preparation lanes."""

# pg-book: technical-report/en#grade-policy.preparation

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    phase: Literal[
        "new", "queued", "running", "previewed", "cancelling",
        "finishing", "interrupted", "failing", "blocked", "retired",
    ]


@dataclass(frozen=True)
class Event:
    kind: Literal[
        "submit", "reconcile", "select", "turn", "yield", "shutdown",
        "preview", "full", "cancelled", "failure", "closed", "close_failed",
    ]
    admitted: bool = False
    demanded: bool = False
    blocked: bool = False
    available: bool = False
    selected: bool = False
    current: bool = False
    cancellable: bool = False
    preempt: bool = False
    progressive: bool = False


@dataclass(frozen=True)
class Effects:
    action: Optional[str] = None
    complete: Optional[str] = None


@dataclass(frozen=True)
class Retirement:
    delay_ms: Optional[int] = None
    reserve_gpu: bool = False


def retirement(state: State, admitted: bool, demanded: bool) -> Retirement:
    """Retry failed closes without starving scheduled failure delivery."""
    if state.phase == "blocked":
        return Retirement(200)
    if (state.phase in ("running", "previewed", "cancelling")
            and (not admitted or not demanded)):
        return Retirement(10, reserve_gpu=True)
    return Retirement()


def new() -> State:
    return State("new")


def retiring(state: State) -> bool:
    """A job in either phase needs further host turns even after yielding."""
    return state.phase in ("cancelling", "blocked")


def _queue(state: State, event: Event) -> tuple[State, Effects]:
    if (state.phase == "new" and event.kind == "submit"
            or state.phase == "queued" and event.kind == "reconcile"):
        if not event.admitted or event.blocked:
            return State("retired"), Effects(complete="failure")
        if not event.demanded:
            return State("retired"), Effects(complete="withdrawn")
        if event.kind == "submit":
            return State("queued"), Effects("enqueue")
    if (state.phase == "queued" and event.kind == "select"
            and event.available and event.selected and event.admitted
            and event.demanded and not event.blocked):
        return State("running"), Effects("claim")
    return state, Effects()


def _retirement(state: State, event: Event) -> tuple[State, Effects]:
    if state.phase == "blocked":
        if event.kind == "turn":
            return state, Effects("close")
        if event.kind == "closed":
            return State("retired"), Effects("release")
        return state, Effects()
    if event.kind == "close_failed":
        # Fail the logical request once. The writer still owns the slot.
        return State("blocked"), Effects(complete="failure")
    if event.kind != "closed":
        return state, Effects()
    if state.phase == "interrupted" and event.admitted:
        if event.demanded:
            return State("queued"), Effects("release_and_requeue")
        return State("retired"), Effects("release", complete="withdrawn")
    if state.phase == "finishing" and event.admitted:
        return State("retired"), Effects("release", complete="result")
    return State("retired"), Effects("release", complete="failure")


def step(state: State, event: Event) -> tuple[State, Effects]:
    """The adapter correlates each active event by exact work identity."""
    if state.phase in ("new", "queued"):
        return _queue(state, event)
    if state.phase == "retired" or not event.current:
        return state, Effects()
    if state.phase in ("finishing", "interrupted", "failing", "blocked"):
        return _retirement(state, event)

    if event.kind == "turn":
        if state.phase == "cancelling":
            return state, Effects("poll")
        superseded = state.phase == "previewed" and not event.demanded
        if event.cancellable and (event.preempt or superseded or not event.admitted):
            return State("cancelling"), Effects("cancel_and_poll")
        if superseded:
            return State("interrupted"), Effects("close")
        return state, Effects("poll")

    if event.kind == "yield" and state.phase != "cancelling" and event.cancellable:
        return State("cancelling"), Effects("cancel")
    if event.kind == "preview":
        if not event.progressive:
            return State("failing"), Effects("close")
        if state.phase == "running":
            return State("previewed"), Effects("preview" if event.admitted else None)
    if event.kind == "full":
        # A full result can win the race with cooperative cancellation.
        return State("finishing"), Effects("close")
    if event.kind == "cancelled" and state.phase == "cancelling":
        return State("interrupted"), Effects("close")
    if event.kind in ("failure", "cancelled", "shutdown"):
        return State("failing"), Effects("close")
    return state, Effects()
