"""Admission for main-thread publication, graph composition and retirement."""

# pg-book: technical-report/en#grade-policy.render-preflight

from dataclasses import dataclass, replace
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    epoch: int = 0
    callbacks: int = 0
    writer: Literal["idle", "reserved", "active"] = "idle"


@dataclass(frozen=True)
class Event:
    kind: Literal[
        "callback", "returned", "evaluation", "check", "commit", "graph",
        "confirm", "leave", "render", "quiet", "retire", "reset", "release",
    ]
    observed_epoch: Optional[int] = None
    native_clear: bool = False
    evaluating: bool = False
    # None outside a render scope. False for a scope whose exact ticket
    # failed the render-preflight policy's live lease check.
    render_authority: Optional[bool] = None
    tickets: bool = False


@dataclass(frozen=True)
class Effects:
    action: Optional[str] = None


def new() -> State:
    return State()


def exclusion(state: State, event: Event) -> Optional[str]:
    """Check tracked readers before and after the unlocked native probe."""
    if state.callbacks != 0:
        return "Image publication is deferred from a native callback"
    if event.observed_epoch != state.epoch:
        return "Blender evaluation changed during host inspection"
    if event.kind == "render" or event.render_authority is not None:
        if (event.kind not in ("graph", "retire", "render")
                or state.writer != "idle" or not event.evaluating
                or event.render_authority is None or not event.render_authority):
            return "Another native evaluation or a stale render ticket prevents Grade publication"
        return None
    if event.evaluating:
        return "Blender render or compositor evaluation is active"
    if event.kind == "confirm":
        if state.writer != "reserved":
            return "Image publication has no reservation"
    elif state.writer == "reserved" or (
            state.writer == "active" and event.kind not in ("graph", "quiet", "retire")):
        return "An image publication is already active"
    return None


def step(state: State, event: Event) -> tuple[State, Effects]:
    if event.kind == "callback":
        return replace(state, epoch=state.epoch + 1, callbacks=state.callbacks + 1), Effects()
    if event.kind == "returned":
        if state.callbacks > 0:
            return replace(state, callbacks=state.callbacks - 1), Effects()
        return state, Effects()
    if event.kind == "evaluation":
        return replace(state, epoch=state.epoch + 1), Effects()
    if event.kind == "leave":
        return replace(state, writer="idle"), Effects()

    if exclusion(state, event) is not None:
        return state, Effects()
    if event.kind == "release":
        # A reset receipt already includes native inspection. Only tracked
        # activity and pending tickets can invalidate it during shutdown.
        if event.tickets:
            return state, Effects()
        return state, Effects("release")
    if not event.native_clear:
        return state, Effects()
    if event.kind == "reset":
        return replace(state, epoch=state.epoch + 1), Effects("reset")
    if event.kind == "confirm":
        return replace(state, writer="active"), Effects("enter")
    if event.kind == "graph" and (state.writer == "active" or event.render_authority is not None):
        return state, Effects("join")
    if event.kind in ("commit", "graph"):
        return replace(state, writer="reserved"), Effects("reserve")
    return state, Effects(event.kind)
