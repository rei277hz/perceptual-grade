"""Authorize a render frame only after its exact Grade signature is published."""

# pg-book: technical-report/en#grade-policy.render-preflight

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    phase: Literal["waiting", "released", "failed"]
    scene_identity: int
    frame: int
    subframe: str
    error: Optional[str] = None


@dataclass(frozen=True)
class Event:
    kind: Literal["published", "failed"]
    scene_identity: Optional[int] = None
    frame: Optional[int] = None
    subframe: Optional[str] = None
    signature: Optional[str] = None
    published_signature: Optional[str] = None
    error: Optional[str] = None
    inventory_complete: bool = False
    bindings_verified: bool = False


@dataclass(frozen=True)
class Effects:
    action: Optional[str] = None
    error: Optional[str] = None


def new(scene_identity: int, frame: int, subframe: str) -> State:
    return State("waiting", scene_identity, frame, subframe)


def step(state: State, event: Event) -> tuple[State, Effects]:
    if state.phase != "waiting":
        return state, Effects()
    if event.kind == "failed":
        error = (event.error if event.error is not None
                 else "Grade render preflight failed")
        failed = State("failed", state.scene_identity, state.frame,
                       state.subframe, error=error)
        return failed, Effects("fail", error)
    if event.kind != "published":
        return state, Effects()
    if not event.inventory_complete:
        error = "Incomplete Grade inventory during render preflight"
        return (State("failed", state.scene_identity, state.frame, state.subframe, error),
                Effects("fail", error))
    if (event.scene_identity != state.scene_identity
            or event.frame != state.frame or event.subframe != state.subframe):
        error = "Render preflight observation changed"
        failed = State("failed", state.scene_identity, state.frame,
                       state.subframe, error=error)
        return failed, Effects("fail", error)
    if (event.signature is None or event.error is not None
            or event.published_signature != event.signature):
        error = (event.error if event.error is not None
                 else "Published Grade does not match this render frame")
        failed = State("failed", state.scene_identity, state.frame,
                       state.subframe, error=error)
        return failed, Effects("fail", error)
    if not event.bindings_verified:
        error = "Grade bindings were not verified for this render frame"
        return (State("failed", state.scene_identity, state.frame, state.subframe, error),
                Effects("fail", error))
    released = State("released", state.scene_identity, state.frame,
                     state.subframe)
    return released, Effects("release")


@dataclass(frozen=True)
class TicketEvent:
    """Gate observations for exactly one ticket, sampled under the gate lock."""

    kind: Literal[
        "request", "claim", "enter", "publish", "defer", "fail",
        "finish", "protect", "cancel", "invalidate", "reset",
    ]
    position: Optional[str] = None
    lease_epoch: Optional[int] = None
    observed_epoch: Optional[int] = None
    lease_conflict: bool = False
    occupied: bool = False
    blocked: bool = False
    entered: bool = False
    delivered: bool = False
    invalidated: bool = False
    worker: bool = False
    failure_handled: bool = False


def ticket_effect(state: State, event: TicketEvent) -> Effects:
    """Decide queue and host authority independently of the frame receipt.

    A failed receipt is terminal but can outlive both its lease and the IDs
    it addressed. Only a live failure can request an output mutation.
    """
    if event.delivered:
        return Effects()
    if event.kind == "request" and event.position is None and state.phase == "waiting":
        return Effects("queue" if event.lease_epoch is not None else "reject")
    active = event.position == "active"
    queued = event.position == "queued"
    if not active and not queued:
        return Effects()
    if event.kind == "claim" and queued and not event.occupied:
        return Effects("claim")
    if event.kind == "invalidate":
        return Effects("invalidate")
    matches = event.lease_epoch is not None and event.observed_epoch == event.lease_epoch
    if event.kind == "reset" or event.kind == "cancel" and matches:
        return Effects("detach")
    current = matches and not event.invalidated
    # A request to revoke output still needs fresh exclusive admission.
    # The worker remains parked until we finish attempting containment.
    if event.kind == "protect":
        if (state.phase == "failed" and current and not event.lease_conflict
                and not event.blocked and (active or not event.occupied)):
            return Effects("protect")
        return Effects()
    if event.kind == "finish" and state.phase == "failed":
        if (current and not event.lease_conflict and (active or not event.occupied)
                and not event.failure_handled):
            return Effects("revoke")
        return Effects("deliver")
    if event.kind == "finish" and state.phase == "released" and active:
        return Effects("deliver")
    if state.phase != "waiting":
        return Effects()
    if event.kind == "fail":
        return Effects("fail")
    if not active or not current:
        return Effects()
    if event.kind == "defer" and event.worker and not event.entered:
        return Effects("requeue")
    if event.blocked or event.lease_conflict:
        return Effects()
    if event.kind == "enter" and not event.entered:
        return Effects("enter")
    if event.kind == "publish" and event.entered:
        return Effects("publish")
    return Effects()
