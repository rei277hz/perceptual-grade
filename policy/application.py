"""Ordered ownership of partial startup, shutdown, and timer retries."""

# pg-book: technical-report/en#grade-policy.scheduler

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    phase: Literal[
        "idle", "registered", "grade", "bake", "scope", "timing", "timer", "grade_admission",
        "bake_begin", "vectorscope_begin", "capture_retirement", "bake_finish",
        "vectorscope_finish", "feature_teardown",
    ] = "idle"


@dataclass(frozen=True)
class Event:
    kind: Literal["register", "unregister", "retry", "receipt"]
    operation: Optional[str] = None
    failed: bool = False


@dataclass(frozen=True)
class Effects:
    action: Optional[str] = None


def new() -> State:
    return State()


def starting(state: State) -> bool:
    return state.phase in ("grade", "bake", "scope", "timing", "timer")


def closing(state: State) -> bool:
    return state.phase not in ("idle", "registered") and not starting(state)


def step(state: State, event: Event) -> tuple[State, Effects]:
    if state.phase == "idle":
        if event.kind == "register":
            return State("grade"), Effects("grade")
        if event.kind == "unregister":
            return State("grade_admission"), Effects("grade_admission")
        return state, Effects()
    if state.phase == "registered":
        if event.kind == "unregister":
            return State("grade_admission"), Effects("grade_admission")
        return state, Effects()
    if event.kind in ("retry", "unregister") and closing(state):
        return state, Effects(state.phase)
    if event.kind != "receipt" or event.operation != state.phase:
        return state, Effects()
    if event.failed:
        if starting(state):
            return State("grade_admission"), Effects("grade_admission")
        return state, Effects("schedule_retry")
    if state.phase == "grade":
        return State("bake"), Effects("bake")
    if state.phase == "bake":
        return State("scope"), Effects("scope")
    if state.phase == "scope":
        return State("timing"), Effects("timing")
    if state.phase == "timing":
        return State("timer"), Effects("timer")
    if state.phase == "timer":
        return State("registered"), Effects()
    if state.phase == "grade_admission":
        return State("bake_begin"), Effects("bake_begin")
    if state.phase == "bake_begin":
        return State("vectorscope_begin"), Effects("vectorscope_begin")
    if state.phase == "vectorscope_begin":
        return State("capture_retirement"), Effects("capture_retirement")
    if state.phase == "capture_retirement":
        return State("bake_finish"), Effects("bake_finish")
    if state.phase == "bake_finish":
        return State("vectorscope_finish"), Effects("vectorscope_finish")
    if state.phase == "vectorscope_finish":
        return State("feature_teardown"), Effects("feature_teardown")
    return new(), Effects("release")


def service(phase: str, observation_failed: bool, critical: bool) -> bool:
    return phase != "closed" and (critical or not observation_failed)


def idle_probe(state: State, idle: bool, selected: bool, pending: Optional[bool]) -> Effects:
    """An absent helper may start once. A completed probe belongs to real jobs."""
    if state.phase != "registered" or not idle:
        return Effects()
    if pending is None and selected:
        return Effects("start_probe")
    if pending is not None and pending:
        return Effects("poll_probe")
    return Effects()
