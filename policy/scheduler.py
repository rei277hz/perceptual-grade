"""Admission and ordering policy for deferred Grade work."""

# pg-book: technical-report/en#grade-policy.scheduler

from dataclasses import dataclass
from typing import Literal, Optional


# Lower ranks run first. A promoted prerequisite inherits the plot's rank.
PRIORITY_RENDER = 0
PRIORITY_LIFECYCLE = 1
PRIORITY_RETIREMENT = 2
PRIORITY_FRAME = 3
PRIORITY_PREVIEW = 4
PRIORITY_PLOT = 5
PRIORITY_CONSISTENCY = 6
PRIORITY_BAKE = 7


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
            or kind == "consistency" or kind == "bake" or kind == "retirement"
            or kind == "output_retry")


def rank(kind: str, promoted: bool, preview_turn: bool = False) -> int:
    """Return the effective priority class without a mutable rank table."""
    if kind == "render":
        return PRIORITY_RENDER
    if kind in ("lifecycle", "output_retry"):
        return PRIORITY_LIFECYCLE
    if kind == "retirement":
        return PRIORITY_RETIREMENT
    if kind == "frame":
        return PRIORITY_FRAME
    if preview_turn:
        return PRIORITY_PREVIEW
    if kind == "plot" or kind == "consistency" and promoted:
        return PRIORITY_PLOT
    if kind == "consistency":
        return PRIORITY_CONSISTENCY
    return PRIORITY_BAKE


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


def service_identity(serial: int, previous: Optional[int]) -> int:
    """Replacements keep the preview turn earned by the first submission."""
    return serial if previous is None else previous


def next_retry_attempt(attempt: int) -> int:
    """The fifth failure and all subsequent failures have the same delay."""
    return attempt + 1 if attempt < 5 else 5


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
        "served", "cached_plot", "pin", "unpin", "withdraw", "replace", "failed", "pause_failed",
        "settle", "release", "yield_preview",
    ]
    task_kind: Optional[str] = None
    mode: Literal["ordinary", "playback_capture", "render", "alongside_retirement"] = "ordinary"
    now_ns: int = 0
    # For a preview yield this identifies the currently running preview.
    # After a preview or editor refresh it names the live plot submission.
    task_id: Optional[int] = None
    # A served plot names the waiting preview service, if any.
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
    preview_continues: bool = False
    interactive: bool = False
    boundary: bool = False
    another_preview: bool = False
    completed: bool = False
    resource: Optional[str] = None


@dataclass(frozen=True)
class Effects:
    """One operation on one submission. Only dispatch and partial release need detail."""

    action: Optional[str] = None
    task_id: Optional[int] = None
    dispatch_kind: Optional[str] = None
    resource: Optional[str] = None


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
    return Effects() if task_id is None else Effects("dispatch", task_id, kind)


def independent_service(kind: str, preview: bool, cached: bool,
                        resource: bool, prerequisite: bool, playback: bool) -> bool:
    """Only independent CPU work may run alongside a retiring Stack writer."""
    return (not resource and not prerequisite and not playback
            and (kind == "consistency" and preview or kind == "plot" and cached))


def allows_cached_start(kind: str, in_backoff: bool) -> bool:
    """A deferred socket write can coexist with analysis of immutable samples."""
    return kind == "output_retry" and not in_backoff


def _choose(state: State, event: Event) -> Effects:
    if event.mode == "render":
        if _phase_admits("render", state.phase):
            return _dispatch(event.render_id, "critical")
        return Effects()
    if state.phase == "starting" or state.phase == "recovering":
        if event.mode != "ordinary" or event.boundary:
            return Effects()
        if event.critical_id is not None:
            return _dispatch(event.critical_id, "critical")
        if (state.phase == "starting" and event.fallback_id is not None
                and event.fallback_kind == "consistency"):
            return _dispatch(event.fallback_id, "fallback")
        return Effects()
    if state.phase != "ready":
        return Effects()
    if event.mode == "alongside_retirement":
        if (event.critical_id is not None or event.frame_id is not None
                or event.boundary or state.playback_scope_id is not None):
            return Effects()
    if event.mode == "playback_capture":
        if (event.critical_id is not None or event.frame_id is not None
                or event.playback_id is not None or event.receipt_id is not None):
            return Effects()
        return _dispatch(event.playback_capture_id, "playback")
    if event.critical_id is not None:
        return Effects() if event.boundary else _dispatch(event.critical_id, "critical")
    if event.frame_id is not None:
        return _dispatch(event.frame_id, "frame")
    if (state.playback_scope_id is not None
            and event.playback_id == state.playback_scope_id):
        return _dispatch(event.playback_id, "playback")
    if state.playback_scope_id is not None:
        return _dispatch(event.receipt_id, "receipt")
    if event.boundary:
        return _dispatch(event.preview_id, "preview")

    preview_due = (state.preview_key is not None
                   and state.preview_deadline_ns is not None
                   and event.now_ns >= state.preview_deadline_ns)
    if state.owed == "plot" and event.plot_id is not None:
        return _dispatch(event.plot_id, "plot")
    if state.owed == "preview" and event.preview_id is not None:
        return _dispatch(event.preview_id, "preview")
    if event.preview_id is not None:
        if event.interactive_plot_id is not None:
            return _dispatch(event.interactive_plot_id, "plot")
        if preview_due and event.plot_id is not None:
            return _dispatch(event.plot_id, "plot")
        return _dispatch(event.preview_id, "preview")
    if event.plot_id is not None:
        return _dispatch(event.plot_id, "plot")
    if event.mode == "alongside_retirement":
        return Effects()
    return _dispatch(event.fallback_id, "fallback")


def _served(state: State, event: Event) -> State:
    preview_key = state.preview_key
    deadline = state.preview_deadline_ns
    owed = state.owed
    preview = event.task_kind == "preview"
    competing = event.task_kind == "plot" and event.service_key is not None
    if (preview or competing) and event.service_key is not None and preview_key != event.service_key:
        preview_key = event.service_key
        deadline = event.now_ns + 100_000_000
        owed = None
    if preview:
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
    elif competing:
        if event.interactive or owed == "plot" or (
                deadline is not None and event.now_ns >= deadline):
            owed = "preview"
    elif event.task_kind == "plot" and owed == "plot":
        owed = None
    return State(state.phase, preview_key, deadline, owed, state.playback_scope_id)


def preempt_effect(candidate: WorkPriority, owner: WorkPriority,
                   same_group: bool, last_owner: bool, owner_id: int) -> Effects:
    """Return a pause effect only when policy authorizes preemption."""
    if owner_action(candidate, owner, same_group, last_owner) == "pause":
        return Effects("pause", owner_id)
    return Effects()


def new() -> State:
    return State("ready")


def _phase_admits(kind: str, phase: str) -> bool:
    if phase == "closed" or phase == "changing":
        return False
    return (phase == "ready" or kind in ("render", "lifecycle", "output_retry", "retirement")
            or phase == "starting" and kind == "consistency")


def _live_plot(state: State, event: Event) -> bool:
    """Recheck the offered submission after host callbacks can change the queue."""
    return (
        state.phase == "ready" and state.playback_scope_id is None
        and event.critical_id is None and event.frame_id is None
        and event.plot_id is not None and event.task_id == event.plot_id
    )


def step(state: State, event: Event) -> tuple[State, Effects]:
    """Allow ordinary dispatch only after lifecycle recovery completes."""
    if state.phase == "closed":
        return state, Effects()
    if event.kind == "select":
        return state, _choose(state, event)
    if event.kind == "cached_plot":
        # Restrict the ordinary choice to an exact editor offer. Readiness
        # callbacks can replace a task or add higher-priority work.
        if _live_plot(state, event) and event.interactive and state.owed != "preview":
            return state, Effects("dispatch", event.plot_id, "cached_plot")
        return state, Effects()
    if event.kind == "served":
        # A preview or Output retry may check the plot runnable alongside it.
        # Collection is not a second service turn. Preserve the next choice.
        after = _served(state, event)
        if (event.task_kind in ("preview", "output_retry") and not event.boundary
                and _live_plot(state, event)):
            return after, Effects("check_plot", event.plot_id)
        return after, Effects()
    if event.kind == "pin":
        return State(state.phase, state.preview_key, state.preview_deadline_ns,
                     state.owed, event.task_id), Effects()
    if event.kind == "unpin":
        playback_scope_id = (None if event.task_id is None
                             or state.playback_scope_id == event.task_id
                             else state.playback_scope_id)
        return State(state.phase, state.preview_key, state.preview_deadline_ns,
                     state.owed, playback_scope_id), Effects()
    if event.kind in ("withdraw", "replace"):
        # A replacement supplies a service key only when it ends preview service.
        preview_key = None if event.service_key == state.preview_key else state.preview_key
        playback_scope_id = (None if event.task_id == state.playback_scope_id
                             else state.playback_scope_id)
        updated = State(state.phase, preview_key,
                        None if preview_key is None else state.preview_deadline_ns,
                        None if preview_key is None else state.owed,
                        playback_scope_id)
        action = "remove_and_pause" if event.kind == "withdraw" else "pause"
        return updated, Effects() if event.task_id is None else Effects(action, event.task_id)
    if event.task_id is not None:
        if event.kind == "failed":
            return state, Effects("pause_and_report", event.task_id)
        if event.kind == "pause_failed":
            return state, Effects("report", event.task_id)
        if event.kind == "settle" and event.completed:
            return state, Effects("remove_and_release", event.task_id)
        if event.kind == "release" and event.resource is not None:
            return state, Effects("release_resource", event.task_id, resource=event.resource)
        if event.kind == "yield_preview" and event.another_preview:
            updated = State(state.phase, owed="plot" if event.plot_pending else None,
                            playback_scope_id=state.playback_scope_id)
            return updated, Effects("yield_preview", event.task_id)
    if event.kind == "ready":
        return new(), Effects()
    if event.kind == "starting":
        return State("starting"), Effects()
    if event.kind == "changing":
        return State("changing"), Effects()
    if event.kind == "recovering":
        return State("recovering"), Effects()
    if event.kind == "closed":
        return State("closed"), Effects("clear_tasks")
    return state, Effects()


def admitted(kind: str, phase: Literal[
        "ready", "starting", "changing", "recovering", "closed"]) -> bool:
    """Return whether a task class may enter the scheduler phase."""
    return _phase_admits(kind, phase)

