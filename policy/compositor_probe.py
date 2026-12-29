"""One owner for probe configuration, playback, quiescence and restoration."""

# pg-book: technical-report/en#grade-policy.scheduler

from dataclasses import dataclass, replace
from typing import Literal, Optional


FRAMES_PER_PHASE = 35
PHASE_COUNT = 12


@dataclass(frozen=True)
class State:
    status: Literal["idle", "configuring", "mode", "branch", "range", "starting", "running",
                    "stopping", "draining", "restoring", "complete", "displaced"] = "idle"
    phase_index: int = 0
    frames_seen: int = 0
    reason: Optional[str] = None


@dataclass(frozen=True)
class Event:
    name: Literal["start", "links", "selected", "connected", "configured", "playback_started",
                  "frame", "playback_stopped", "cancel", "failure", "drain", "restored",
                  "restore_failed", "displaced", "retry_finalize"]
    reason: Optional[str] = None
    pending_evaluations: int = 0
    displaced: bool = False


@dataclass(frozen=True)
class Effects:
    action: Optional[str] = None


def new() -> State:
    return State()


def restore_action(links: bool, mode: bool, frame: bool, stopped: bool) -> str:
    if links and mode and frame and stopped:
        return "release"
    return "retry"


def reconcile_branch(leased: bool, verified: bool, requested: bool,
                     original: Optional[bool]) -> Optional[str]:
    """A frame may preserve the probe topology only for the same live branch."""
    if leased and verified and original == requested:
        return None
    return "synchronize"


def step(state: State, event: Event) -> tuple[State, Effects]:
    if state.status == "idle" and event.name == "start":
        return State("configuring"), Effects("reset_links")
    if state.status in ("complete", "displaced") and event.name == "retry_finalize":
        return state, Effects("finalize" if state.status == "complete" else "discard")
    if state.status in ("idle", "complete", "displaced"):
        return state, Effects()
    if event.name == "displaced" and event.displaced:
        return replace(state, status="displaced", reason=event.reason), Effects("discard")
    if event.name in ("cancel", "failure"):
        reason = event.reason if event.reason is not None else "cancelled"
        if state.status == "restoring":
            return replace(state, reason=reason), Effects("restore")
        if state.status in ("starting", "running", "stopping"):
            return replace(state, status="stopping", reason=reason), Effects("stop_playback")
        return replace(state, status="draining", reason=reason), Effects()
    if event.name == "links" and state.status == "configuring":
        return replace(state, status="mode"), Effects("select_mode")
    if event.name == "selected" and state.status == "mode":
        return replace(state, status="branch"), Effects("connect_branch")
    if event.name == "connected" and state.status == "branch":
        return replace(state, status="range"), Effects("set_range")
    if event.name == "configured" and state.status == "range":
        return replace(state, status="starting", frames_seen=1), Effects("start_playback")
    if event.name == "playback_started" and state.status == "starting":
        return replace(state, status="running"), Effects()
    if event.name == "frame" and state.status == "running":
        count = state.frames_seen + 1
        if count >= FRAMES_PER_PHASE:
            return replace(state, status="stopping", frames_seen=count), Effects("stop_playback")
        return replace(state, frames_seen=count), Effects()
    if event.name == "playback_stopped":
        if state.status == "stopping":
            return replace(state, status="draining"), Effects()
        if state.status in ("starting", "running"):
            return replace(state, status="draining", reason="playback_stopped_early"), Effects()
    if event.name == "drain" and state.status == "draining" and event.pending_evaluations == 0:
        if state.reason is not None or state.phase_index + 1 >= PHASE_COUNT:
            return replace(state, status="restoring"), Effects("restore")
        return State("configuring", state.phase_index + 1), Effects("reset_links")
    if state.status == "restoring":
        if event.name == "restored":
            return replace(state, status="complete"), Effects("finalize")
        if event.name == "restore_failed":
            return replace(state, reason="probe_restoration_failed"), Effects("restore")
    return state, Effects()
