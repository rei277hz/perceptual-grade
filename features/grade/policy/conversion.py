"""Authorize Grade ownership changes and the release of recovery data."""

# pg-book: technical-report/en#grade-policy.conversion

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    phase: Literal["idle", "stage", "migrate", "remove", "restore", "terminal"]


@dataclass(frozen=True)
class Event:
    kind: Literal["begin", "stage", "migrate", "remove", "restore"]
    source_present: Optional[bool] = None
    failed: bool = False
    settings_match: bool = False
    kernel_current: bool = False
    output_bound: bool = False
    connections_match: bool = False
    animation_matches: bool = False
    restored: bool = False


@dataclass(frozen=True)
class Effects:
    action: Optional[str] = None


def new() -> State:
    return State("idle")


def step(state: State, event: Event) -> tuple[State, Effects]:
    if state.phase == "idle":
        if event.kind == "begin":
            return State("stage"), Effects("stage")
        return state, Effects()
    if state.phase == "terminal" or event.kind != state.phase:
        return state, Effects()

    # Only an authorized deletion with positive absence readback can commit.
    # A Blender free callback may raise after completing the deletion.
    if state.phase == "remove" and (event.source_present is not None and not event.source_present):
        return State("terminal"), Effects("commit")
    if event.source_present is None or not event.source_present:
        return State("terminal"), Effects("block")
    if state.phase == "restore":
        if event.restored and not event.failed:
            return State("terminal"), Effects("release")
        return State("terminal"), Effects("block")
    if (state.phase == "remove" or event.failed or not event.settings_match
            or not event.kernel_current or not event.output_bound
            or not event.connections_match or not event.animation_matches):
        return State("restore"), Effects("restore")
    if state.phase == "stage":
        return State("migrate"), Effects("migrate")
    return State("remove"), Effects("remove")
