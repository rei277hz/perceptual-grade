"""Viewer freshness for one (scene, Grade node) binding."""

# pg-book: technical-report/en#grade-policy.node-output

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    # All pairs changed by one transaction share a registry serial. A live
    # generation survives unrelated edits, while an absent pair has no token.
    serial: int = 0
    generation: Optional[int] = None


@dataclass(frozen=True)
class Event:
    kind: Literal["publish", "membership", "restore"]
    live: bool = True
    complete: bool = True
    revision: Optional[int] = None
    previous: Optional[int] = None


@dataclass(frozen=True)
class Effects:
    reevaluate: bool = False


def new() -> State:
    return State()


def step(state: State, event: Event) -> tuple[State, Effects]:
    if event.kind == "restore":
        # Never undo a replacement. For a withdrawal there is no generation
        # to compare, so any intervening registry change invalidates rollback.
        owner = state.generation if state.generation is not None else state.serial
        if event.revision != owner:
            return state, Effects()
        return State(state.serial + 1, event.previous), Effects()
    if event.kind == "membership":
        if not event.complete or event.live == (state.generation is not None):
            return state, Effects()
    if not event.live:
        return State(state.serial + 1), Effects()
    return State(state.serial + 1, state.serial + 1), Effects(event.kind == "membership")


def accept_completion(previous: Optional[int], epoch: int, successful: bool) -> bool:
    return successful and (previous is None or epoch > previous)


def stage_completion(collected: Optional[int], pending: Optional[int],
                     epoch: int, successful: bool) -> bool:
    """Keep the first successful snapshot at the highest epoch until collection."""
    return accept_completion(collected, epoch, successful) and (
        pending is None or epoch > pending
    )


def awaiting(complete: bool, pending: bool = False, visible: bool = False,
             generation: Optional[int] = None, sampled: Optional[int] = None) -> bool:
    """Fold a visibility scan, including an empty or incomplete scan."""
    return (not complete or pending
            or (visible and (generation is None or generation != sampled)))
