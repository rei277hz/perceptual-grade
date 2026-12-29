"""Admission and ordering policy for deferred Grade work."""

# pg-book: technical-report/en#grade-policy.scheduler

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class WorkPriority:
    """Effective ordering, which may be inherited from a dependent plot."""

    kind: str
    order: int
    foreground: bool = False
    promoted: bool = False
    preview_turn: bool = False


def is_task_kind(kind: str) -> bool:
    return (kind == "render" or kind == "lifecycle" or kind == "frame" or kind == "plot"
            or kind == "consistency" or kind == "bake")


def rank(kind: str, promoted: bool, preview_turn: bool = False) -> int:
    """Return the effective priority class without a mutable rank table."""
    if kind == "render":
        return 0
    if kind == "lifecycle":
        return 1
    if kind == "frame":
        return 2
    if preview_turn:
        return 3
    if kind == "plot" or kind == "consistency" and promoted:
        return 4
    if kind == "consistency":
        return 5
    return 6


def precedes(candidate: WorkPriority, incumbent: WorkPriority) -> bool:
    """Return whether candidate should be selected before incumbent."""
    candidate_rank = rank(candidate.kind, candidate.promoted, candidate.preview_turn)
    incumbent_rank = rank(incumbent.kind, incumbent.promoted, incumbent.preview_turn)
    if candidate_rank != incumbent_rank:
        return candidate_rank < incumbent_rank
    if candidate.kind == "plot" or candidate.promoted:
        if candidate.foreground != incumbent.foreground:
            return candidate.foreground
        return candidate.order > incumbent.order
    return candidate.order < incumbent.order


def may_preempt(candidate: WorkPriority, incumbent: WorkPriority) -> bool:
    """Authorize a cancellation request at the next worker checkpoint."""
    if rank(candidate.kind, candidate.promoted, candidate.preview_turn) < rank(
            incumbent.kind, incumbent.promoted, incumbent.preview_turn):
        return True
    return ((candidate.kind == "plot" or candidate.promoted)
            and precedes(candidate, incumbent))


def retry_delay_ms(attempt: int) -> int:
    """Bounded retry delay in milliseconds for an owner-local failure."""
    if attempt < 1:
        raise ValueError("Retry attempt must be positive")
    if attempt == 1:
        return 200
    if attempt == 2:
        return 400
    if attempt == 3:
        return 800
    if attempt == 4:
        return 1600
    return 3200


@dataclass(frozen=True)
class State:
    phase: Literal["ready", "starting", "changing", "recovering", "closed"]
    preview_key: Optional[int] = None
    preview_deadline_ns: Optional[int] = None
    owed: Optional[str] = None
    playback_scope_id: Optional[int] = None


@dataclass(frozen=True)
class Event:
    kind: Literal[
        "ready", "starting", "changing", "recovering", "closed", "select",
        "served", "pin", "unpin", "withdraw", "replace", "failed", "pause_failed",
        "settle", "release", "yield_preview",
    ]
    task_kind: Optional[str] = None
    mode: Literal["ordinary", "playback_capture", "render"] = "ordinary"
    now_ns: int = 0
    task_id: Optional[int] = None
    service_key: Optional[int] = None
    critical_id: Optional[int] = None
    frame_id: Optional[int] = None
    playback_id: Optional[int] = None
    receipt_id: Optional[int] = None
    playback_capture_id: Optional[int] = None
    render_id: Optional[int] = None
    plot_id: Optional[int] = None
    interactive_plot_id: Optional[int] = None
    preview_id: Optional[int] = None
    fallback_kind: Optional[str] = None
    fallback_id: Optional[int] = None
    plot_pending: bool = False
    preview_pending: bool = False
    preview_continues: bool = False
    interactive: bool = False
    boundary: bool = False
    running_preview: bool = False
    another_preview: bool = False
    withdraw_service: bool = False
    completed: bool = False
    resource: Optional[str] = None


@dataclass(frozen=True)
class Effects:
    dispatch_id: Optional[int] = None
    dispatch_kind: Optional[str] = None
    yield_preview: bool = False
    release_group: bool = False
    pause_id: Optional[int] = None
    report_id: Optional[int] = None
    remove_task_id: Optional[int] = None
    release_task_id: Optional[int] = None
    release_resource_id: Optional[int] = None
    release_resource: Optional[str] = None
    clear_tasks: bool = False


@dataclass(frozen=True)
class Transition:
    state: State
    effects: Effects


def owner_action(candidate: WorkPriority, owner: WorkPriority,
                 same_group: bool = False, last_owner: bool = False) -> Literal["pause", "block"]:
    """Decide whether a candidate can yield one conflicting owner."""
    if may_preempt(candidate, owner):
        return "pause"
    same_class = (rank(candidate.kind, candidate.promoted, candidate.preview_turn)
                  == rank(owner.kind, owner.promoted, owner.preview_turn))
    if (same_group and same_class and candidate.kind == owner.kind == "consistency"
            and candidate.promoted == owner.promoted
            and candidate.foreground == owner.foreground and last_owner):
        return "pause"
    return "block"


def prefer_group_turn(candidate: WorkPriority, incumbent: WorkPriority,
                      same_group: bool, last_candidate: bool,
                      last_incumbent: bool) -> bool:
    """Resolve equal priority preparations sharing one lane."""
    same_class = (rank(candidate.kind, candidate.promoted, candidate.preview_turn)
                  == rank(incumbent.kind, incumbent.promoted, incumbent.preview_turn)
                  and candidate.kind == incumbent.kind
                  and candidate.promoted == incumbent.promoted
                  and candidate.foreground == incumbent.foreground)
    if (same_group and same_class and last_candidate != last_incumbent):
        return last_candidate
    return precedes(candidate, incumbent)


def _dispatch(task_id: Optional[int], kind: str) -> Effects:
    return Effects(dispatch_id=task_id, dispatch_kind=kind)


def _choose(state: State, event: Event) -> Transition:
    if event.mode == "render":
        return Transition(
            state,
            _dispatch(event.render_id, "critical")
            if event.render_id is not None and _phase_admits("render", state.phase)
            else Effects(),
        )
    if state.phase == "starting" or state.phase == "recovering":
        if event.mode != "ordinary" or event.boundary:
            return Transition(state, Effects())
        if event.critical_id is not None:
            return Transition(state, _dispatch(event.critical_id, "critical"))
        if (state.phase == "starting" and event.fallback_id is not None
                and event.fallback_kind == "consistency"):
            return Transition(state, _dispatch(event.fallback_id, "fallback"))
        return Transition(state, Effects())
    if state.phase != "ready":
        return Transition(state, Effects())
    if event.mode == "playback_capture":
        if (event.critical_id is not None or event.frame_id is not None
                or event.playback_id is not None or event.receipt_id is not None):
            return Transition(state, Effects())
        return Transition(state, _dispatch(event.playback_capture_id, "playback"))
    if event.critical_id is not None:
        return Transition(state, Effects() if event.boundary
                          else _dispatch(event.critical_id, "critical"))
    if event.frame_id is not None:
        return Transition(state, _dispatch(event.frame_id, "frame"))
    if (state.playback_scope_id is not None
            and event.playback_id == state.playback_scope_id):
        return Transition(state, _dispatch(event.playback_id, "playback"))
    if state.playback_scope_id is not None:
        return Transition(state, _dispatch(event.receipt_id, "receipt"))
    if event.boundary:
        return Transition(state, _dispatch(event.preview_id, "preview"))

    preview_due = (state.preview_key is not None
                   and state.preview_deadline_ns is not None
                   and event.now_ns >= state.preview_deadline_ns)
    if state.owed == "plot" and event.plot_id is not None:
        return Transition(state, _dispatch(event.plot_id, "plot"))
    if state.owed == "preview" and event.preview_id is not None:
        return Transition(state, _dispatch(event.preview_id, "preview"))
    if event.preview_id is not None:
        if event.interactive_plot_id is not None:
            return Transition(state, _dispatch(event.interactive_plot_id, "plot"))
        if preview_due and event.plot_id is not None:
            return Transition(state, _dispatch(event.plot_id, "plot"))
        return Transition(state, _dispatch(event.preview_id, "preview"))
    if event.plot_id is not None:
        return Transition(state, _dispatch(event.plot_id, "plot"))
    return Transition(state, _dispatch(event.fallback_id, "fallback"))


def _served(state: State, event: Event) -> Transition:
    preview_key = state.preview_key
    deadline = state.preview_deadline_ns
    owed = state.owed
    if event.task_kind == "preview":
        if event.service_key is not None and preview_key != event.service_key:
            preview_key = event.service_key
            deadline = event.now_ns + 100_000_000
            owed = None
        if not event.preview_continues:
            preview_key = None
            deadline = None
            owed = "plot" if event.plot_pending else None
        elif event.interactive:
            owed = "plot"
        elif owed == "preview":
            owed = None
        elif (deadline is not None and event.now_ns >= deadline and event.plot_pending):
            owed = "plot"
    elif event.task_kind == "plot" and event.preview_pending:
        if event.service_key is not None and preview_key != event.service_key:
            preview_key = event.service_key
            deadline = event.now_ns + 100_000_000
            owed = None
        if event.interactive or owed == "plot" or (
                deadline is not None and event.now_ns >= deadline):
            owed = "preview"
    elif event.task_kind == "plot" and owed == "plot":
        owed = None
    return Transition(
        State(state.phase, preview_key, deadline, owed, state.playback_scope_id),
        Effects(),
    )


def preempt_effect(candidate: WorkPriority, owner: WorkPriority,
                   same_group: bool, last_owner: bool, owner_id: int) -> Effects:
    """Return a pause effect only when policy authorizes preemption."""
    return Effects(
        pause_id=owner_id
        if owner_action(candidate, owner, same_group, last_owner) == "pause"
        else None,
    )


def new() -> State:
    return State("ready")


def _phase_admits(kind: str, phase: str) -> bool:
    if phase == "closed" or phase == "changing":
        return False
    return (phase == "ready" or kind == "render" or kind == "lifecycle"
            or phase == "starting" and kind == "consistency")


def step(state: State, event: Event) -> tuple[State, Effects]:
    """Allow ordinary dispatch only after lifecycle recovery completes."""
    if state.phase == "closed":
        return state, Effects()
    if event.kind == "select":
        transition = _choose(state, event)
        return transition.state, transition.effects
    if event.kind == "served":
        transition = _served(state, event)
        return transition.state, transition.effects
    if event.kind == "pin":
        return State(state.phase, state.preview_key, state.preview_deadline_ns,
                     state.owed, event.task_id), Effects()
    if event.kind == "unpin":
        playback_scope_id = (None if event.task_id is None
                             or state.playback_scope_id == event.task_id
                             else state.playback_scope_id)
        return State(state.phase, state.preview_key, state.preview_deadline_ns,
                     state.owed, playback_scope_id), Effects()
    if event.kind == "withdraw":
        preview_key = (None if event.service_key == state.preview_key
                       else state.preview_key)
        playback_scope_id = (None if event.task_id == state.playback_scope_id
                             else state.playback_scope_id)
        return State(state.phase, preview_key,
                     None if preview_key is None else state.preview_deadline_ns,
                     None if preview_key is None else state.owed,
                     playback_scope_id), Effects(
                         pause_id=event.task_id,
                         remove_task_id=event.task_id,
                     )
    if event.kind == "replace":
        preview_key = (None if event.withdraw_service and event.service_key == state.preview_key
                       else state.preview_key)
        playback_scope_id = (None if event.task_id == state.playback_scope_id
                             else state.playback_scope_id)
        return State(state.phase, preview_key,
                     None if preview_key is None else state.preview_deadline_ns,
                     None if preview_key is None else state.owed,
                     playback_scope_id), Effects(pause_id=event.task_id)
    if event.kind == "failed":
        return state, Effects(pause_id=event.task_id, report_id=event.task_id)
    if event.kind == "pause_failed":
        return state, Effects(report_id=event.task_id)
    if event.kind == "settle":
        return state, Effects(
            remove_task_id=event.task_id if event.completed else None,
            release_task_id=event.task_id if event.completed else None,
        )
    if event.kind == "release":
        return state, Effects(
            release_resource_id=event.task_id
            if event.task_id is not None and event.resource is not None else None,
            release_resource=event.resource if event.task_id is not None else None,
        )
    if event.kind == "yield_preview":
        allowed = event.running_preview and event.another_preview
        return State(state.phase,
                     None if allowed else state.preview_key,
                     None if allowed else state.preview_deadline_ns,
                     "plot" if allowed and event.plot_pending else (
                         None if allowed else state.owed),
                     state.playback_scope_id), Effects(
                         yield_preview=allowed, release_group=allowed,
                     )
    if event.kind == "ready":
        return new(), Effects()
    if event.kind == "starting":
        return State("starting"), Effects()
    if event.kind == "changing":
        return State("changing"), Effects()
    if event.kind == "recovering":
        return State("recovering"), Effects()
    if event.kind == "closed":
        return State("closed"), Effects(clear_tasks=True)
    return state, Effects()


def admitted(kind: str, phase: Literal[
        "ready", "starting", "changing", "recovering", "closed"]) -> bool:
    """Return whether a task class may enter the scheduler phase."""
    return _phase_admits(kind, phase)

