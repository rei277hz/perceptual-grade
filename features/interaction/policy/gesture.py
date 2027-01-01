"""Scalar gesture permissions; collection bookkeeping belongs to the runtime."""

# pg-book: technical-report/en#grade-policy.gesture

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    serial: int = 0
    current_token: Optional[int] = None
    pending_token: Optional[int] = None


@dataclass(frozen=True)
class Effects:
    invoke_token: Optional[int] = None
    installed: bool = False
    report_failure: bool = False
    clear_registry: bool = False


@dataclass(frozen=True)
class Event:
    kind: Literal["window_seen", "handoff", "installed", "lost", "reset"]
    token: Optional[int] = None
    success: bool = False
    gesture_token: Optional[int] = None
    current_gesture_token: Optional[int] = None
    phase: Optional[str] = None


def new() -> State:
    return State()


def allocate(serial: int) -> int:
    return serial + 1


def input_allowed(current_token: Optional[int], token: Optional[int]) -> bool:
    return token is None or token == current_token


def press_handoff(token: Optional[int]) -> bool:
    return token is not None


def observer_status(current_token: Optional[int], pending_token: Optional[int],
                    token: int) -> Literal["current", "pending", "stale"]:
    if token == current_token:
        return "current"
    if token == pending_token:
        return "pending"
    return "stale"


def handoff_allowed(current_token: Optional[int], captured_token: Optional[int],
                    phase: Optional[str]) -> bool:
    return (captured_token is not None and current_token == captured_token
            and phase in ("armed", "active"))


# pg-book: technical-report/en#grade-policy.observer
def step(state: State, event: Event) -> tuple[State, Effects]:
    if event.kind == "reset":
        return State(state.serial), Effects(clear_registry=True)
    if event.kind == "installed":
        if event.token is None or event.token != state.pending_token:
            return state, Effects()
        return (State(state.serial, event.token if event.success else state.current_token),
                Effects(installed=event.success, report_failure=not event.success))
    if event.kind == "lost":
        if event.token is None:
            return state, Effects()
        if event.token == state.pending_token:
            return State(state.serial, state.current_token), Effects()
        if event.token == state.current_token:
            return State(state.serial, None, state.pending_token), Effects()
        return state, Effects()
    if event.kind == "window_seen":
        if state.current_token is not None:
            return state, Effects()
    elif (event.token is None or not input_allowed(state.current_token, event.token)
          or not handoff_allowed(event.current_gesture_token, event.gesture_token, event.phase)):
        return state, Effects()
    if state.pending_token is not None:
        return state, Effects()
    token = allocate(state.serial)
    return State(token, state.current_token, token), Effects(invoke_token=token)


def after_install(current_token: Optional[int], captured_token: Optional[int],
                  phase: Optional[str], latest: Literal["none", "move", "finish"]) -> Optional[str]:
    if captured_token is not None and current_token == captured_token:
        if latest == "finish":
            return "finish"
        if latest == "move":
            return "move"
    elif current_token is not None and phase in ("armed", "active"):
        return "handoff"
    return None


def activation_allowed(current_token: int, token: Optional[int], phase: str) -> bool:
    return token == current_token and phase == "armed"


def crossed_threshold(press_x: int, press_y: int, x: int, y: int) -> bool:
    return (x - press_x >= 3 or press_x - x >= 3
            or y - press_y >= 3 or press_y - y >= 3)


def deferred_phase(current_token: int, token: Optional[int], phase: str) -> Optional[str]:
    if token != current_token:
        return None
    if phase == "armed":
        return "finishing_armed"
    if phase == "active":
        return "finishing_active"
    return None


def observation_allowed(phase: Optional[str]) -> bool:
    return phase in ("finishing_armed", "finishing_active")


def pending_callback(phase: Optional[str], cancellation: Optional[str],
                     observer: Optional[int]) -> Optional[str]:
    """The press owns work until its observation, even if no timer could be armed."""
    if cancellation in ("restoring", "retry"):
        return None
    if observation_allowed(phase):
        return "finish"
    if observer is not None and phase in ("armed", "active"):
        return "handoff"
    return None


def window_event(captured: Optional[int], current: Optional[int],
                 visible: bool, complete: bool) -> Optional[str]:
    """A failed window scan cannot cancel a press or revoke its observer."""
    if current != captured:
        return None
    if visible:
        return "window_seen"
    if complete:
        return "window_gone"
    return None


def consume_handoff(current: int, captured: Optional[int], phase: str,
                    cancellation: Optional[str], queued: Optional[int],
                    observer: Optional[int]) -> bool:
    return (pending_callback(phase, cancellation, queued) == "handoff"
            and current == captured and queued == observer)


def finish_allowed(current_token: int, token: Optional[int]) -> bool:
    return token is not None and token == current_token


@dataclass(frozen=True)
class Resolution:
    cancellation: Optional[str] = None
    action: Optional[str] = None


def resolve(current: int, token: Optional[int],
            cancellation: Optional[str],
            kind: Literal["defer_cancel", "finish", "cancel", "discard", "retry", "restored"],
            verified: bool = False, owner_gone: bool = False, same_frame: bool = True,
            color_pair: bool = False) -> Resolution:
    """Keep the press and its participants until cancellation has settled."""
    if not finish_allowed(current, token):
        return Resolution(cancellation)
    if cancellation == "restoring":
        if kind != "restored":
            return Resolution(cancellation)
        if verified or owner_gone:
            return Resolution(action="release")
        return Resolution("retry")
    if kind == "discard" or (kind == "finish" and color_pair and not same_frame):
        # A frame change already replaced the edit. Never restore over it.
        return Resolution(action="release")
    if cancellation == "retry":
        if kind == "retry":
            if not same_frame:
                return Resolution(action="release")
            return Resolution("restoring", "restore")
        return Resolution(cancellation)
    if kind == "defer_cancel":
        return Resolution("deferred")
    if kind == "cancel" or (kind == "finish" and cancellation == "deferred"):
        if not same_frame:
            return Resolution(action="release")
        return Resolution("restoring", "restore")
    if kind == "finish":
        return Resolution(action="confirm")
    return Resolution(cancellation)


def edit_conflict(same_owner: bool, same_window: bool, exclusive: bool,
                  restoring: bool) -> bool:
    """Native widgets can share participation, but cannot take a recovery baseline."""
    return same_owner and not same_window and (exclusive or restoring)


def reset_action(current: bool, same_frame: bool,
                 phase: Literal["begin", "written", "notified"],
                 verified: bool) -> Optional[str]:
    """One gesture owns the entire batch through the final readback."""
    if not current:
        return None
    if not same_frame:
        return "discard"
    if not verified:
        return "cancel"
    if phase == "begin":
        return "write"
    if phase == "written":
        return "notify"
    return "confirm"


def frame_matches(epoch: int, current_epoch: int, same_position: bool,
                  before_evaluation: bool) -> bool:
    return epoch == current_epoch and (same_position or before_evaluation)


def author_candidate(current: int, source: Optional[int], color_pair: bool,
                     owner: Literal["native", "adapter"], same_window: bool) -> bool:
    if source is not None:
        return color_pair and current == source
    return not color_pair and (owner == "adapter" or same_window)


def author_channels(current: int, token: Optional[int], auto_key: bool,
                    cancellation: Optional[str], same_frame: bool,
                    evaluating: bool, ambiguous: bool) -> Optional[str]:
    if (not finish_allowed(current, token) or not auto_key
            or cancellation is not None or not same_frame or evaluating):
        return None
    if ambiguous:
        return "reject"
    return "record"


def insert_channel(same_binding: bool, live_value_matches: bool, curve_count: int,
                   locked: bool = False, driven: bool = False, has_nla: bool = False,
                   tweaking: bool = False) -> Literal["native", "recorded", "error"]:
    """Never insert the destination frame's evaluated value at the press frame."""
    if not same_binding or curve_count not in (0, 1) or locked or driven:
        return "error"
    if live_value_matches:
        return "native"
    if curve_count == 1 and not has_nla and not tweaking:
        return "recorded"
    return "error"


def keyframe_receipt(same_tree: bool, same_binding: bool, created: bool,
                     native: bool, verified: bool) -> Optional[str]:
    """Only verified native creation may establish a new Action and slot."""
    if not same_tree or not verified:
        return None
    if same_binding:
        return "continue"
    if native and created:
        return "adopt"
    return None


def keyframe_allowed(confirmed: bool, live: bool, changed: bool, auto_key: bool) -> bool:
    return confirmed and live and changed and auto_key


def keyframe_effect(confirmed: bool, live: bool, auto_key: bool,
                    changed: bool, ambiguous: bool) -> Optional[str]:
    if not keyframe_allowed(confirmed, live, changed or ambiguous, auto_key):
        return None
    if ambiguous:
        return "report_keyframe_error"
    return "keyframe"


def keyframe_result(owned: bool, failed: bool, error_visible: bool) -> Optional[str]:
    if not owned:
        return None
    if failed:
        return "report_keyframe_error"
    if error_visible:
        return "clear_keyframe_error"
    return None


def participant_begin(shared: bool) -> Literal["refresh", "node_begin"]:
    return "refresh" if shared else "node_begin"


def active_participant(phase: str) -> bool:
    return phase in ("active", "finishing_active")


def armed_participant(phase: str) -> bool:
    return phase in ("armed", "finishing_armed")


def participant_finish(phase: str, live: bool, changed: bool, shared: bool) -> Optional[str]:
    if live:
        if phase in ("armed", "finishing_armed") and changed:
            return "refresh"
        if phase in ("active", "finishing_active") and not shared:
            return "node_release"
    return None


def manual_undo(owner: Literal["native", "adapter"], changed: bool,
                confirmed: bool = True) -> bool:
    return owner == "adapter" and changed and confirmed
