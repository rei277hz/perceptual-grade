"""Authorize white-target work for one editor against the global drag observation."""

# pg-book: technical-report/en#grade-policy.vectorscope

from dataclasses import dataclass, replace
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    # Two equal signatures can have different owners across a rapid release/press.
    generation: int = 0
    active: Optional[str] = None
    waiting: Optional[str] = None


@dataclass(frozen=True)
class Event:
    kind: Literal["fallback", "release", "withdraw", "reconcile", "result"]
    signature: Optional[str] = None
    dragging: bool = False
    admitted: bool = False
    generation: Optional[int] = None


@dataclass(frozen=True)
class Effects:
    action: Optional[str] = None
    offer: bool = False


def new() -> State:
    return State()


def registration(needed: bool, present: bool, refresh: bool, busy: bool) -> Effects:
    if not needed:
        return Effects("withdraw" if present else None)
    return Effects(None if present else "register", offer=refresh and not busy)


def on_clear(closing: bool, cached: bool) -> Effects:
    """A closed editor can retain only a reference that can be checked again."""
    return Effects("detach" if closing and cached else "discard")


def on_recapture(same_source: bool, same_frame: bool, same_route: bool,
                 same_space: bool, same_pixels: bool) -> Effects:
    """Only a verified fresh input can bring back a detached reference."""
    if same_source and same_frame and same_route and same_space and same_pixels:
        return Effects("restore")
    return Effects("discard")


def compatible(capture: str, source_generation: int, space: str, same_frame: bool,
               previous_capture: str, previous_generation: Optional[int], previous_space: str) -> bool:
    """A previous cohort contains raw RGB samples from one editor's input."""
    return (same_frame and previous_capture == capture and previous_generation == source_generation
            and previous_space == space)


def reference(pending: bool, has_target: bool) -> Optional[str]:
    """Only a pending selection with no finished cohort may use scope center."""
    if pending:
        return "previous" if has_target else "center"
    return "current" if has_target else None


def eligible(state: State, event: Event) -> bool:
    """Only the original missing white can override global deferral."""
    if event.signature is None:
        return False
    if state.waiting is not None:
        return event.dragging and event.signature == state.waiting
    return not event.dragging


def step(state: State, event: Event) -> tuple[State, Effects]:
    if event.kind == "release" and state.waiting is None:
        # The idle search belongs to the plot. A click never took ownership.
        return state, Effects()

    if event.kind in ("release", "withdraw"):
        return State(state.generation), Effects("cancel" if state.active is not None else None)

    if event.kind == "fallback":
        # A matching preselection continues on behalf of this press.
        if state.active is not None and state.active != event.signature:
            return State(state.generation, waiting=event.signature), Effects("cancel")
        return replace(state, waiting=event.signature), Effects()

    if event.kind == "result":
        if (state.active is None or event.generation != state.generation
                or state.active != event.signature or not eligible(state, event)):
            return state, Effects()
        return State(state.generation), Effects("adopt" if state.waiting is not None else "publish")

    if state.active is not None:
        if not eligible(state, event) or event.signature != state.active:
            return replace(state, active=None), Effects("cancel")
    elif event.admitted and eligible(state, event):
        return State(state.generation + 1, event.signature, state.waiting), Effects("start")
    return state, Effects()
