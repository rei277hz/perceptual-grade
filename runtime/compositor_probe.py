"""Pure transition model for automated compositor branch probes."""

from dataclasses import dataclass, replace
from typing import Optional


FRAMES_PER_PHASE = 35
WARMUP_FRAMES = 5
MEASURED_FRAMES = FRAMES_PER_PHASE - WARMUP_FRAMES
_CONDITIONS = (
    ("live_connected", False, None),
    ("live_isolated", False, "baked"),
    ("baked_connected", True, None),
    ("baked_isolated", True, "live"),
)
PHASES = tuple(
    {
        "pass_index": pass_index,
        "condition": condition,
        "use_bake": use_bake,
        "disconnect_branch": disconnect_branch,
    }
    for pass_index in range(1, 4)
    for condition, use_bake, disconnect_branch in (
        _CONDITIONS[(position + pass_index - 1) % len(_CONDITIONS)]
        for position in range(len(_CONDITIONS))
    )
)


@dataclass(frozen=True)
class ProbeState:
    status: str = "idle"
    phase_index: int = 0
    frames_seen: int = 0
    reason: Optional[str] = None
    lease_held: bool = False


@dataclass(frozen=True)
class ProbeEvent:
    name: str
    reason: Optional[str] = None
    pending_evaluations: int = 0


@dataclass(frozen=True)
class Transition:
    state: ProbeState
    effects: tuple[str, ...] = ()


def phase(index):
    return PHASES[index]


def step(state, event):
    if event.name == "start" and state.status == "idle":
        return Transition(ProbeState("configuring"), ("configure_phase",))

    if event.name == "isolation_started" and state.status == "configuring":
        if phase(state.phase_index)["disconnect_branch"] is not None and not state.lease_held:
            return Transition(replace(state, lease_held=True), ("acquire_wrapper_lease",))

    if event.name == "isolation_requested" and state.status == "configuring":
        if phase(state.phase_index)["disconnect_branch"] is not None and not state.lease_held:
            return Transition(replace(state, lease_held=True), ("acquire_wrapper_lease",))

    if event.name == "links_restored" and state.lease_held:
        return Transition(replace(state, lease_held=False), ("release_wrapper_lease",))

    if event.name == "configured" and state.status == "configuring":
        return Transition(replace(state, status="starting", frames_seen=1), ("start_playback",))

    if event.name == "playback_started" and state.status == "starting":
        return Transition(replace(state, status="running"))

    if event.name == "frame" and state.status == "running":
        frames_seen = state.frames_seen + 1
        if frames_seen == FRAMES_PER_PHASE:
            return Transition(
                replace(state, status="stopping", frames_seen=frames_seen),
                ("stop_playback",),
            )
        return Transition(replace(state, frames_seen=frames_seen))

    if event.name == "playback_stopped" and state.status == "stopping":
        return Transition(replace(state, status="draining"))

    if event.name == "playback_stopped" and state.status in {"starting", "running"}:
        return Transition(replace(state, status="draining",
                                  reason=event.reason or "playback_stopped_early"))

    if event.name == "drain" and state.status == "draining":
        if event.pending_evaluations:
            return Transition(state)
        if state.reason is not None or state.phase_index + 1 == len(PHASES):
            return Transition(replace(state, status="restoring"), ("restore",))
        return Transition(replace(state, status="configuring",
                                  phase_index=state.phase_index + 1, frames_seen=0,
                                  reason=None),
                          ("configure_phase",))

    if event.name in {"cancel", "failure"} and state.status not in {"idle", "complete"}:
        reason = event.reason or ("cancelled" if event.name == "cancel" else "probe_failed")
        if state.status == "restoring":
            if event.name == "failure":
                return Transition(
                    replace(state, status="complete", reason=reason),
                    ("finalize",),
                )
            return Transition(
                replace(state, status="restoring", reason=reason),
                ("restore",),
            )
        if state.status in {"starting", "running"}:
            effects = () if state.status == "stopping" else ("stop_playback",)
            return Transition(replace(state, status="stopping", reason=reason), effects)
        if state.status == "stopping":
            return Transition(replace(state, status="stopping", reason=reason),
                              ("stop_playback",))
        if state.status in {"configuring", "draining"}:
            return Transition(replace(state, status="draining", reason=reason))
        return Transition(state)

    if event.name == "restored" and state.status == "restoring":
        return Transition(replace(state, status="complete"), ("finalize",))

    if event.name == "restore_failed" and state.status == "restoring":
        reason = state.reason or event.reason or "probe_restore_failed"
        return Transition(replace(state, status="complete", reason=reason), ("finalize",))

    return Transition(state)
