"""Deliver a fatal coordinator failure to every live Grade output."""

# pg-book: technical-report/en#grade-policy.preparation

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    """One delivery obligation, created only when the coordinator fails."""

    phase: Literal["pending", "protecting", "delivered"]


@dataclass(frozen=True)
class Event:
    kind: Literal["demand", "turn", "verified"]
    current: bool = True
    admitted: bool = False
    same_generation: bool = False
    complete: bool = False
    protected: bool = False


@dataclass(frozen=True)
class Effects:
    action: Optional[str] = None


def new() -> State:
    return State("pending")


def work(failed: bool, protected: bool) -> Effects:
    """A new output can need protection even after the initial delivery."""
    if not failed:
        return Effects("prepare")
    if not protected:
        return Effects("demand")
    return Effects()


def step(state: State, event: Event) -> tuple[State, Effects]:
    if not event.current:
        return state, Effects()
    if event.kind == "demand":
        # A new reader can appear during a pass. Its predecessor's receipt
        # cannot discharge the new obligation.
        return new(), Effects()
    if event.kind == "turn" and state.phase == "pending" and event.admitted:
        return State("protecting"), Effects("protect")
    if event.kind == "verified" and state.phase == "protecting":
        if event.same_generation and event.complete and event.protected:
            return State("delivered"), Effects("acknowledge")
        return new(), Effects()
    return state, Effects()
