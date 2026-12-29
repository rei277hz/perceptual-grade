"""Synchronous reader transaction shared by existing and newly written Grade readers."""

# pg-book: technical-report/en#grade-policy.node-output

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    phase: Literal["idle", "checking", "delivering", "terminal"] = "idle"


@dataclass(frozen=True)
class Event:
    kind: Literal["begin", "adopt", "checked", "delivered"]
    owned: bool
    admitted: bool = False
    changed: bool = True
    verified: bool = False
    failed: bool = False


@dataclass(frozen=True)
class Effects:
    action: Optional[str] = None


def new() -> State:
    return State()


def step(state: State, event: Event) -> tuple[State, Effects]:
    if state.phase == "idle" and event.kind in ("begin", "adopt"):
        if not event.owned or not event.changed:
            return State("terminal"), Effects()
        if not event.admitted:
            return State("terminal"), Effects("retry")
        return State("checking"), Effects("verify" if event.kind == "adopt" else "write")
    if state.phase == "checking" and event.kind == "checked":
        if not event.owned:
            return State("terminal"), Effects()
        if event.failed or not event.verified:
            return State("terminal"), Effects("fail_closed")
        return State("delivering"), Effects("deliver")
    if state.phase == "delivering" and event.kind == "delivered":
        if not event.owned:
            return State("terminal"), Effects()
        if not event.verified or event.failed:
            return State("terminal"), Effects("rollback_and_close")
        return State("terminal"), Effects("commit")
    return state, Effects()


def reader_status(signature: Optional[str], desired: Optional[str], applied: Optional[str],
                  quality: Optional[str], branch: bool, output: bool, graph: bool) -> str:
    """Combine independent observations at a capture or render boundary."""
    if signature is None or signature != desired or applied != signature or quality != "full":
        return "pending"
    if not branch:
        return "branch_error"
    if not output or not graph:
        return "kernel_error"
    return "current"


def stack_install(same_owner: bool, current: Optional[str], desired: Optional[str],
                  signature: str, proposed: Optional[str], quality: str,
                  proposed_quality: Optional[str], failed: bool) -> bool:
    """The node transition must actually accept this build before a native swap."""
    return (same_owner and current is not None and current == desired and not failed
            and signature == proposed and quality == proposed_quality)
