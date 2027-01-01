"""Pure lifecycle decisions for one helper process and its physical work slot."""

# pg-book: technical-report/en#grade-policy.helper

from dataclasses import dataclass, replace
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    phase: Literal[
        "stopped", "starting", "probing", "ready", "stopping", "terminating",
        "killing", "unretired", "retiring", "failed", "closed",
    ]
    owner_id: Optional[int]
    # Shutdown can start before hello, during the probe, or during work.
    owner_role: Optional[str]
    error: Optional[str]
    close_requested: bool = False


@dataclass(frozen=True)
class Event:
    kind: Literal[
        "launch", "hello", "submit", "preview", "probe_result", "result",
        "cancelled", "cancel", "failure", "shutdown", "exited", "poll",
        "eof", "timeout", "cleanup_result",
    ]
    job_id: Optional[int] = None
    next_id: Optional[int] = None
    success: bool = False
    error: Optional[str] = None
    transport: Optional[str] = None
    process_alive: bool = True
    stage: Optional[str] = None
    exit_code: Optional[int] = None


@dataclass(frozen=True)
class Action:
    kind: Literal[
        "clear_deadline", "deadline", "launch", "accept", "pump", "dispatch",
        "publish_preview", "publish_result", "publish_failure", "publish_cancelled",
        "send_cancel", "send_shutdown", "terminate", "kill", "fail_queued",
        "cancel_queued", "cleanup",
    ]
    job_id: Optional[int] = None
    error: Optional[str] = None
    stage: Optional[str] = None


@dataclass(frozen=True)
class Effects:
    actions: tuple[Action, ...] = ()


def new() -> State:
    return State("stopped", None, None, None)


def admitting(state: State) -> bool:
    return state.phase == "ready" and not state.close_requested


def close_pending(state: State) -> bool:
    return state.phase in ("starting", "probing", "ready", "stopping",
                           "terminating", "killing")


def close_problem(state: State) -> Optional[str]:
    if state.phase == "unretired":
        return "Helper did not physically retire"
    if state.phase == "retiring":
        return "Helper cleanup is incomplete"
    return None


def successor(active: Optional[int], selected: Optional[int], candidate: int,
              queued: bool) -> Optional[int]:
    """Retain the first waiting live job while skipping the finishing owner."""
    if selected is not None or not queued or candidate == active:
        return selected
    return candidate


def active_id(state: State) -> Optional[int]:
    """Only a dispatched owner can send receipts, including during shutdown."""
    return state.owner_id if state.owner_role in ("active_probe", "work") else None


def dispatch_allowed(state: State, identity: int, queued: bool) -> bool:
    return queued and state.owner_id == identity and (
        state.phase == "probing" and state.owner_role == "active_probe"
        or state.phase == "ready" and state.owner_role == "work"
    )


def _dispatch_next(state: State, next_id: Optional[int]) -> State:
    return replace(state, owner_id=next_id, owner_role="work" if next_id is not None else None)


def _failure(state: State, error: Optional[str]) -> tuple[State, Effects]:
    failure = state.error if state.error is not None else error
    failure = failure if failure is not None else "Helper failed"
    if state.phase in ("starting", "probing", "ready", "stopping"):
        return (
            replace(state, phase="terminating", error=failure),
            Effects((Action("deadline", stage="terminating"), Action("terminate"))),
        )
    if state.phase in ("terminating", "killing", "unretired"):
        return replace(state, error=failure), Effects()
    return state, Effects()


def _shutdown(state: State, transport: Optional[str]) -> tuple[State, Effects]:
    if transport == "channel":
        return (
            replace(state, phase="stopping", close_requested=True),
            Effects((Action("deadline", stage="stopping"), Action("send_shutdown"))),
        )
    return (
        replace(state, phase="terminating", close_requested=True),
        Effects((Action("deadline", stage="terminating"), Action("terminate"))),
    )


def _exited(state: State, event: Event) -> tuple[State, Effects]:
    if state.phase in ("stopped", "retiring", "failed", "closed"):
        return state, Effects()
    # A requested terminate/kill may report a negative signal exit status.
    planned = (state.close_requested and state.error is None
               and (event.error is None
                    or (state.phase in ("terminating", "killing", "unretired")
                        and event.exit_code is not None and event.exit_code < 0)))
    error = state.error if state.error is not None else event.error
    error = error if error is not None else "Helper exited unexpectedly"
    failure = None if planned else error
    actions = (Action("clear_deadline"),)
    if state.owner_id is not None:
        actions = actions + (Action("publish_cancelled" if planned else "publish_failure",
                                    state.owner_id, failure),)
    actions = actions + (Action("cancel_queued" if planned else "fail_queued", error=failure),
                         Action("cleanup"))
    return State("retiring", None, None, failure, state.close_requested), Effects(actions)


def _settle(state: State, completion: Action, next_id: Optional[int]) -> tuple[State, Effects]:
    actions = (completion,)
    if next_id is not None:
        actions = actions + (Action("dispatch", next_id),)
    return _dispatch_next(state, next_id), Effects(actions)


def _cancelled(state: State, event: Event) -> tuple[State, Effects]:
    if event.job_id is None or event.job_id != active_id(state):
        return state, Effects()
    if state.phase == "probing":
        return _shutdown(state, event.transport)
    if state.phase != "ready":
        return state, Effects()
    return _settle(state, Action("publish_cancelled", event.job_id), event.next_id)


def step(state: State, event: Event) -> tuple[State, Effects]:
    """Returned effects exclusively authorize transport and process mutations."""
    if event.kind == "launch":
        if state.phase != "stopped" or event.job_id is None:
            return state, Effects()
        return (
            State("starting", event.job_id, "queued_probe", None),
            Effects((Action("deadline", stage="starting"), Action("launch"))),
        )

    if event.kind == "poll":
        if state.phase in ("stopped", "retiring", "failed", "closed"):
            return state, Effects()
        if not event.process_alive:
            return _exited(state, event)
        if event.transport == "channel":
            return state, Effects((Action("pump"),))
        if event.transport == "listener" and state.phase in ("starting", "stopping"):
            return state, Effects((Action("accept"),))
        return state, Effects()

    if event.kind == "hello":
        if state.phase != "starting" or state.owner_id is None or state.owner_role != "queued_probe":
            return state, Effects()
        return (
            replace(state, phase="probing", owner_role="active_probe"),
            Effects((Action("clear_deadline"), Action("dispatch", state.owner_id))),
        )

    if event.kind == "submit":
        if not admitting(state) or event.job_id is None or state.owner_id is not None:
            return state, Effects()
        return (
            _dispatch_next(state, event.job_id),
            Effects((Action("dispatch", event.job_id),)),
        )

    if event.kind == "preview":
        if (state.phase != "ready" or state.owner_role != "work"
                or event.job_id is None or event.job_id != state.owner_id):
            return state, Effects()
        return state, Effects((Action("publish_preview", event.job_id),))

    if event.kind == "probe_result":
        if (state.phase != "probing" or state.owner_role != "active_probe"
                or event.job_id is None or event.job_id != state.owner_id):
            return state, Effects()
        if not event.success:
            error = event.error if event.error is not None else "Helper probe failed"
            return _failure(state, error)
        return State("ready", None, None, None), Effects((Action("publish_result", event.job_id),))

    if event.kind == "result":
        if (state.phase != "ready" or state.owner_role != "work"
                or event.job_id is None or event.job_id != state.owner_id):
            return state, Effects()
        return _settle(state, Action("publish_result", event.job_id), event.next_id)

    if event.kind == "cancelled":
        return _cancelled(state, event)

    if event.kind == "cancel":
        if event.job_id is None:
            return state, Effects()
        if event.job_id == state.owner_id and state.phase in ("starting", "probing"):
            return _shutdown(state, event.transport)
        if state.phase == "ready":
            if event.job_id == state.owner_id:
                return state, Effects((Action("send_cancel", event.job_id),))
            return state, Effects((Action("publish_cancelled", event.job_id),))
        return state, Effects()

    if event.kind == "failure":
        return _failure(state, event.error)

    if event.kind == "eof":
        if state.phase in ("stopping", "terminating", "killing", "unretired"):
            return state, Effects()
        return _failure(state, event.error)

    if event.kind == "timeout":
        if event.stage != state.phase:
            return state, Effects()
        if state.phase == "starting":
            return _failure(state, "Helper startup timed out")
        if state.phase == "stopping":
            return _failure(state, "Helper shutdown timed out")
        if state.phase == "terminating":
            return (
                replace(state, phase="killing"),
                Effects((Action("deadline", stage="killing"), Action("kill"))),
            )
        if state.phase == "killing":
            return (
                replace(state, phase="unretired"),
                Effects((Action("clear_deadline"),)),
            )
        return state, Effects()

    if event.kind == "shutdown":
        if state.phase == "closed":
            return state, Effects()
        if state.phase == "failed":
            return State("closed", None, None, state.error, True), Effects()
        if state.phase in ("stopped", "retiring"):
            return (State("retiring", None, None, state.error, True),
                    Effects((Action("cleanup"),)))
        if not event.process_alive:
            updated, effects = _exited(state, event)
            return replace(updated, close_requested=True), effects
        if state.phase in ("stopping", "terminating", "killing", "unretired"):
            return replace(state, close_requested=True), Effects()
        return _shutdown(state, event.transport)

    if event.kind == "exited":
        return _exited(state, event)

    if event.kind == "cleanup_result":
        if state.phase != "retiring":
            return state, Effects()
        if not event.success:
            error = state.error if state.error is not None else event.error
            return State("retiring", None, None, error,
                         state.close_requested), Effects()
        return (State("closed" if state.close_requested else "failed",
                      None, None, state.error, state.close_requested), Effects())

    raise ValueError("Unknown helper event")
