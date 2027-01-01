"""One active preparation, one latest demand, and staged results."""

# pg-book: technical-report/en#grade-policy.preparation

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    desired_signature: Optional[str]
    running_signature: Optional[str]


@dataclass(frozen=True)
class Event:
    kind: Literal[
        "request", "preparation_preview", "preparation_result", "preparation_withdrawn",
    ]
    signature: Optional[str] = None
    error: Optional[str] = None


@dataclass(frozen=True)
class Effects:
    prepare_signature: Optional[str] = None
    preview_signature: Optional[str] = None
    result_signature: Optional[str] = None
    error: Optional[str] = None


def new() -> State:
    return State(None, None)


def serial_admission(demanded: bool) -> Literal["prepare", "withdrawn"]:
    """An obsolete queue entry has no backend outcome, even if demand returns."""
    return "prepare" if demanded else "withdrawn"


def step(state: State, event: Event) -> tuple[State, Effects]:
    """Finish active work before starting the latest requested replacement.

    A preview receipt publishes an intermediate result while the active job
    remains demanded. A cooperative host job may be retired after preview when
    its request is superseded; its stale failure then starts the latest request.
    Otherwise the final receipt retires the job and starts the latest request.
    A superseded final success can be delivered as a pending preview. Only a
    failure of current demand is delivered. Withdrawing demand does not claim
    that the physical worker has stopped; its final receipt retires it. The
    owning runtime fences source lifetimes before dispatching receipts.
    """
    if event.kind == "request":
        prepare_signature = event.signature if state.running_signature is None else None
        running_signature = (
            prepare_signature if state.running_signature is None else state.running_signature
        )
        return State(event.signature, running_signature), Effects(
            prepare_signature=prepare_signature,
        )

    if event.kind == "preparation_preview":
        if (event.signature is not None
                and event.signature == state.running_signature
                and event.error is None):
            return state, Effects(preview_signature=event.signature)
        return state, Effects()

    if event.signature is None or event.signature != state.running_signature:
        return state, Effects()

    # Demand can return between physical withdrawal and receipt delivery.
    # No computation failed, so even an equal signature gets its next turn.
    if event.kind == "preparation_withdrawn":
        return State(state.desired_signature, state.desired_signature), Effects(
            prepare_signature=state.desired_signature,
        )

    prepare_signature = (
        state.desired_signature if state.desired_signature != event.signature else None
    )
    result_signature = (
        event.signature
        if state.desired_signature is not None
        and (event.error is None or event.signature == state.desired_signature)
        else None
    )
    return State(state.desired_signature, prepare_signature), Effects(
        prepare_signature=prepare_signature,
        result_signature=result_signature,
        error=event.error if result_signature is not None else None,
    )


def stage_receipt(same_input: bool, full: bool, preview: bool, failed: bool) -> Optional[str]:
    """The coordinator and the admitted host queue apply the same replacement rule."""
    if failed:
        return "error"
    if same_input and full and preview:
        return None
    return "success"


def collect_slot(live: bool, error: bool, preview: bool, progressive: bool) -> Optional[str]:
    if not live:
        return None
    if error:
        return "error"
    if preview and not progressive:
        return None
    return "success"


def successor(scheduled: bool, running: bool, awaiting_publication: bool,
              frame_pending: bool, current: bool, lane_busy: bool, analysis: bool) -> Optional[str]:
    """A successor cannot overtake a prior receipt or an unobserved frame."""
    if not scheduled or running or awaiting_publication or frame_pending:
        return None
    if current:
        return "withdraw"
    if lane_busy or analysis:
        return None
    return "start"


def publication_allowed(frame_changing: bool, unevaluated: bool) -> bool:
    return not frame_changing and not unevaluated


def evaluation_depth(depth: int, entering: bool) -> int:
    """Closing one scene evaluation cannot open another scene's publication gate."""
    if entering:
        return depth + 1
    return depth - 1 if depth > 0 else 0


def frame_action(current: bool, changing: bool,
                 phase: Literal["pending", "observe", "refresh", "bake"],
                 outcome: Literal["ready", "deferred", "failed", "gone"]) -> Optional[str]:
    """A scene remains queued until both Grade and Bake accepted the observation."""
    if not current:
        return None
    if outcome == "gone":
        return "release"
    if changing or outcome == "deferred":
        return "retry"
    if outcome == "failed":
        return "protect" if phase == "refresh" or phase == "bake" else "retry"
    if phase == "pending":
        return "observe"
    if phase == "observe":
        return "refresh"
    if phase == "refresh":
        return "bake"
    return "release"


def recipient(live: bool, same_state: bool, current: bool, preview: bool, failed: bool) -> Optional[str]:
    """Recheck at consumption. A displaced decision can only request a new decision."""
    if not live or not (current or (preview and not failed)):
        return None
    if not same_state:
        return "retry"
    return "apply"
