"""Trusted gesture collection bookkeeping; scalar policy authorizes transitions."""

# pg-book: technical-report/en#grade-policy.gesture

from dataclasses import dataclass, replace
from typing import Literal, Optional

from .policy import gesture as policy


@dataclass(frozen=True)
class Target:
    node_id: int
    signature: Optional[str]
    # None records ambiguous authorship. An empty tuple means no net edit.
    authored: Optional[tuple[tuple[str, float], ...]] = ()


@dataclass(frozen=True)
class Observer:
    window_id: int
    current_token: Optional[int]
    pending_token: Optional[int]


@dataclass(frozen=True)
class Gesture:
    window_id: int
    token: int
    phase: Literal["armed", "active", "finishing_armed", "finishing_active"]
    press_x: int
    press_y: int
    undo_owner: Literal["native", "adapter"]
    targets: tuple[Target, ...]
    keyframe_frame: Optional[float] = None
    color_pair: bool = False
    cancellation: Optional[Literal["deferred", "restoring", "retry"]] = None
    handoff_observer: Optional[int] = None


@dataclass(frozen=True)
class State:
    serial: int
    observers: tuple[Observer, ...]
    gestures: tuple[Gesture, ...]


@dataclass(frozen=True)
class Action:
    kind: Literal[
        "invoke_observer", "schedule_handoff", "schedule_finish", "node_begin",
        "node_release", "refresh", "keyframe", "report_keyframe_error", "forget_node", "clear_registry",
        "report_install_failure", "write_color_pair", "restore_color_pair", "restore_native_warp",
    ]
    window_id: Optional[int] = None
    token: Optional[int] = None
    gesture_token: Optional[int] = None
    node_id: Optional[int] = None
    frame: Optional[float] = None
    color_values: Optional[tuple[float, ...]] = None
    warp_point: Optional[tuple[float, float]] = None
    rebase: bool = False
    authored: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class Effects:
    """Node begin includes refresh; the optional checkpoint follows all actions."""
    actions: tuple[Action, ...] = ()
    undo_window: Optional[int] = None


@dataclass(frozen=True)
class Event:
    kind: Literal[
        "window_seen", "window_gone", "observer_install_result", "observer_lost",
        "press", "move", "activate", "finish", "finish_requested", "finish_observed", "authored",
        "handoff_due", "node_disposed", "edit_color_pair", "cancel_color_pair",
        "discard_color_pair", "cancel_native_warp", "restore_result", "retry_restore", "reset",
    ]
    window_id: Optional[int] = None
    token: Optional[int] = None
    gesture_token: Optional[int] = None
    node_id: Optional[int] = None
    x: int = 0
    y: int = 0
    undo_owner: Literal["native", "adapter"] = "native"
    targets: tuple[Target, ...] = ()
    observed: tuple[Target, ...] = ()
    success: bool = False
    latest: Literal["none", "move", "finish"] = "none"
    cancelled: bool = False
    owner_gone: bool = False
    same_frame: bool = True
    frame: Optional[float] = None
    color_values: Optional[tuple[float, ...]] = None
    color_pair: bool = False
    warp_point: Optional[tuple[float, float]] = None
    rebase: bool = False
    edits: tuple[tuple[str, Optional[float]], ...] = ()
    evaluating: bool = False
    ambiguous: bool = False


def new() -> State:
    return State(policy.new().serial, (), ())


def has_target(targets: tuple[Target, ...], node_id: int) -> bool:
    found = False
    for target in targets:
        found = found or target.node_id == node_id
    return found


def signature_for(targets: tuple[Target, ...], node_id: int) -> Optional[str]:
    signature: Optional[str] = None
    for target in targets:
        if target.node_id == node_id:
            signature = target.signature
    return signature


def active_for(state: State, node_id: int) -> bool:
    active = False
    for gesture in state.gestures:
        active = active or (policy.active_participant(gesture.phase)
                            and has_target(gesture.targets, node_id))
    return active


def armed_for(state: State, node_id: int) -> bool:
    armed = False
    for gesture in state.gestures:
        armed = armed or (policy.armed_participant(gesture.phase)
                          and has_target(gesture.targets, node_id))
    return armed


def current_observer(state: State, window_id: int) -> Optional[int]:
    token: Optional[int] = None
    for observer in state.observers:
        if observer.window_id == window_id:
            token = observer.current_token
    return token


def pending_observer(state: State, window_id: int) -> Optional[int]:
    token: Optional[int] = None
    for observer in state.observers:
        if observer.window_id == window_id:
            token = observer.pending_token
    return token


def observer_status(state: State, window_id: int, token: int) -> Literal["current", "pending", "stale"]:
    return policy.observer_status(current_observer(state, window_id),
                                  pending_observer(state, window_id), token)


def current_gesture(state: State, window_id: int) -> Optional[int]:
    token: Optional[int] = None
    for gesture in state.gestures:
        if gesture.window_id == window_id:
            token = gesture.token
    return token


def gesture_index(gestures: tuple[Gesture, ...], window_id: int) -> Optional[int]:
    selected: Optional[int] = None
    for index in range(len(gestures)):
        if gestures[index].window_id == window_id:
            selected = index
    return selected


def editing_color(state: State, window_id: int) -> bool:
    index = gesture_index(state.gestures, window_id)
    return index is not None and state.gestures[index].color_pair


def cancellation(state: State, window_id: int) -> Optional[str]:
    index = gesture_index(state.gestures, window_id)
    return None if index is None else state.gestures[index].cancellation


def replace_gesture(gestures: tuple[Gesture, ...], index: int, gesture: Gesture) -> tuple[Gesture, ...]:
    if index < 0 or index >= len(gestures):
        return gestures
    return gestures[:index] + (gesture,) + gestures[index + 1:]


def gesture_phase(state: State, window_id: int) -> Optional[str]:
    phase: Optional[str] = None
    for gesture in state.gestures:
        if gesture.window_id == window_id:
            phase = gesture.phase
    return phase


def gesture_targets(state: State, window_id: int) -> tuple[Target, ...]:
    targets: tuple[Target, ...] = ()
    for gesture in state.gestures:
        if gesture.window_id == window_id:
            targets = gesture.targets
    return targets


def without_observer(observers: tuple[Observer, ...], window_id: int) -> tuple[Observer, ...]:
    selected: Optional[int] = None
    for index in range(len(observers)):
        if observers[index].window_id == window_id:
            selected = index
    if selected is None:
        return observers
    return observers[:selected] + observers[selected + 1:]


def without_gesture(gestures: tuple[Gesture, ...], window_id: int) -> tuple[Gesture, ...]:
    index = gesture_index(gestures, window_id)
    if index is None:
        return gestures
    return gestures[:index] + gestures[index + 1:]


def without_target(targets: tuple[Target, ...], node_id: int) -> tuple[Target, ...]:
    selected: Optional[int] = None
    for index in range(len(targets)):
        if targets[index].node_id == node_id:
            selected = index
    if selected is None:
        return targets
    return targets[:selected] + targets[selected + 1:]


def put_observer(state: State, observer: Observer) -> State:
    return replace(state, observers=without_observer(state.observers, observer.window_id)
                   + (observer,))


def pending_callbacks(state: State) -> tuple[Action, ...]:
    callbacks = []
    for gesture in state.gestures:
        kind = policy.pending_callback(gesture.phase, gesture.cancellation, gesture.handoff_observer)
        if kind == "finish":
            callbacks.append(Action("schedule_finish", gesture.window_id, gesture_token=gesture.token))
        elif kind == "handoff":
            callbacks.append(Action("schedule_handoff", gesture.window_id,
                                    gesture.handoff_observer, gesture.token))
    return tuple(callbacks)


def _schedule_handoff(state: State, window: int, observer: int,
                      effects: Effects) -> tuple[State, Effects]:
    index = gesture_index(state.gestures, window)
    gesture = replace(state.gestures[index], handoff_observer=observer)
    action = Action("schedule_handoff", window, observer, gesture.token)
    gestures = replace_gesture(state.gestures, index, gesture)
    return replace(state, gestures=gestures), replace(effects, actions=effects.actions + (action,))


def _observer_event(state: State, event: Event) -> tuple[State, Effects]:
    window = event.window_id
    if event.kind == "handoff_due":
        index = gesture_index(state.gestures, window)
        if index is None:
            return state, Effects()
        gesture = state.gestures[index]
        if not policy.consume_handoff(gesture.token, event.gesture_token, gesture.phase,
                                      gesture.cancellation, gesture.handoff_observer, event.token):
            return state, Effects()
        state = replace(state, gestures=replace_gesture(
            state.gestures, index, replace(gesture, handoff_observer=None)))
    kind = {"window_seen": "window_seen", "handoff_due": "handoff",
            "observer_install_result": "installed", "observer_lost": "lost"}[event.kind]
    before = policy.State(state.serial, current_observer(state, window),
                          pending_observer(state, window))
    color_pair = editing_color(state, window)
    native_gesture = None if color_pair else current_gesture(state, window)
    native_phase = None if color_pair else gesture_phase(state, window)
    observed, effects = policy.step(before, policy.Event(
        kind, token=event.token, success=event.success, gesture_token=event.gesture_token,
        current_gesture_token=native_gesture, phase=native_phase))
    updated = state
    if observed != before:
        updated = put_observer(replace(state, serial=observed.serial),
                               Observer(window, observed.current_token, observed.pending_token))
    actions = ()
    if effects.invoke_token is not None:
        actions += (Action("invoke_observer", window, effects.invoke_token, native_gesture),)
    if effects.report_failure:
        actions += (Action("report_install_failure", window, event.token),)
    if effects.installed:
        replay = policy.after_install(native_gesture, event.gesture_token,
                                      native_phase, event.latest)
        if replay == "finish":
            return request_finish(updated, window, event.gesture_token, event.cancelled)
        if replay == "move":
            return move(updated, window, event.gesture_token, event.x, event.y)
        if replay == "handoff":
            return _schedule_handoff(updated, window, event.token, Effects(actions))
    return updated, Effects(actions)


def activate(state: State, window_id: int, token: Optional[int]) -> tuple[State, Effects]:
    index = gesture_index(state.gestures, window_id)
    if index is None:
        return state, Effects()
    gesture = state.gestures[index]
    if gesture.cancellation is not None or not policy.activation_allowed(
            gesture.token, token, gesture.phase):
        return state, Effects()
    gestures = replace_gesture(state.gestures, index, replace(gesture, phase="active"))
    return replace(state, gestures=gestures), Effects(activation_actions(state, gesture))


def activation_actions(state: State, gesture: Gesture) -> tuple[Action, ...]:
    actions: tuple[Action, ...] = ()
    for target in gesture.targets:
        kind = policy.participant_begin(active_for(state, target.node_id))
        actions = actions + (Action(kind, node_id=target.node_id),)
    return actions


def move(state: State, window_id: int, token: Optional[int], x: int, y: int) -> tuple[State, Effects]:
    index = gesture_index(state.gestures, window_id)
    if index is None:
        return state, Effects()
    gesture = state.gestures[index]
    if policy.crossed_threshold(gesture.press_x, gesture.press_y, x, y):
        return activate(state, window_id, token)
    return state, Effects()


def request_finish(state: State, window_id: int, token: Optional[int],
                   cancelled: bool = False) -> tuple[State, Effects]:
    index = gesture_index(state.gestures, window_id)
    if index is None:
        return state, Effects()
    gesture = state.gestures[index]
    if cancelled:
        decision = policy.resolve(gesture.token, token, gesture.cancellation, "defer_cancel")
        if decision.cancellation != gesture.cancellation:
            gesture = replace(gesture, cancellation=decision.cancellation)
            state = replace(state, gestures=replace_gesture(state.gestures, index, gesture))
    if gesture.cancellation in ("restoring", "retry"):
        return state, Effects()
    phase = policy.deferred_phase(gesture.token, token, gesture.phase)
    if phase is None:
        return state, Effects()
    gestures = replace_gesture(state.gestures, index, replace(gesture, phase=phase, handoff_observer=None))
    return replace(state, gestures=gestures), Effects((
        Action("schedule_finish", window_id, gesture_token=gesture.token),))


def finish_actions(after: State, gesture: Gesture,
                   observed: tuple[Target, ...], *, confirmed: bool) -> Effects:
    actions: tuple[Action, ...] = ()
    changed = False
    for target in gesture.targets:
        live = has_target(observed, target.node_id)
        target_changed = target.signature != signature_for(observed, target.node_id)
        action = policy.participant_finish(gesture.phase, live,
                                           target_changed, active_for(after, target.node_id))
        authorization = policy.keyframe_effect(
            confirmed, live, gesture.keyframe_frame is not None,
            bool(target.authored), target.authored is None)
        if authorization == "keyframe":
            actions += (Action("keyframe", gesture_token=gesture.token,
                               node_id=target.node_id, frame=gesture.keyframe_frame,
                               authored=target.authored),)
        elif authorization == "report_keyframe_error":
            actions += (Action(authorization, node_id=target.node_id),)
        if action is not None:
            actions += (Action(action, node_id=target.node_id),)
            changed = changed or target_changed
    undo = policy.manual_undo(gesture.undo_owner, changed, confirmed)
    return Effects(actions, gesture.window_id if undo else None)


def finish(state: State, window_id: int, token: Optional[int],
           observed: tuple[Target, ...], *, kind: str = "finish",
           verified: bool = False, owner_gone: bool = False,
           same_frame: bool = True) -> tuple[State, Effects]:
    index = gesture_index(state.gestures, window_id)
    if index is None:
        return state, Effects()
    gesture = state.gestures[index]
    resolution = policy.resolve(gesture.token, token, gesture.cancellation, kind,
                                verified, owner_gone, same_frame, gesture.color_pair)
    if resolution.cancellation != gesture.cancellation:
        gesture = replace(gesture, cancellation=resolution.cancellation)
        state = replace(state, gestures=replace_gesture(state.gestures, index, gesture))
    if resolution.action is None:
        return state, Effects()
    if resolution.action == "restore":
        action = "restore_color_pair" if gesture.color_pair else "restore_native_warp"
        return state, Effects((Action(action, window_id, gesture_token=gesture.token),))
    updated = replace(state, gestures=without_gesture(state.gestures, window_id))
    return updated, finish_actions(updated, gesture, observed, confirmed=resolution.action == "confirm")


def dispose_target(state: State, node_id: int) -> tuple[State, Effects]:
    gestures: tuple[Gesture, ...] = ()
    for gesture in state.gestures:
        targets = without_target(gesture.targets, node_id)
        if targets or gesture.cancellation is not None:
            gestures = gestures + (replace(gesture, targets=targets),)
    return replace(state, gestures=gestures), Effects((Action("forget_node", node_id=node_id),))


def _record_channels(state: State, event: Event) -> tuple[State, Effects]:
    index = gesture_index(state.gestures, event.window_id)
    if index is None:
        return state, Effects()
    gesture = state.gestures[index]
    decision = policy.author_channels(gesture.token, event.gesture_token,
                                      gesture.keyframe_frame is not None, gesture.cancellation,
                                      event.same_frame, event.evaluating, event.ambiguous)
    if decision is None:
        return state, Effects()
    targets = list(gesture.targets)
    for position, target in enumerate(targets):
        if target.node_id != event.node_id or target.authored is None:
            continue
        edits = dict(target.authored)
        for name, value in event.edits:
            if value is None:
                edits.pop(name, None)
            else:
                edits[name] = value
        targets[position] = replace(target, authored=None if decision == "reject" else tuple(edits.items()))
    updated = replace(gesture, targets=tuple(targets))
    return replace(state, gestures=replace_gesture(state.gestures, index, updated)), Effects()


def step(state: State, event: Event) -> tuple[State, Effects]:
    if event.kind == "reset":
        reset, effects = policy.step(policy.State(state.serial), policy.Event("reset"))
        actions = (Action("clear_registry"),) if effects.clear_registry else ()
        return State(reset.serial, (), ()), Effects(actions)
    if event.kind == "node_disposed":
        if event.node_id is None:
            return state, Effects()
        return dispose_target(state, event.node_id)
    if event.window_id is None:
        return state, Effects()
    window = event.window_id
    if event.kind == "authored":
        return _record_channels(state, event)
    if event.kind in ("window_seen", "observer_install_result", "observer_lost", "handoff_due"):
        return _observer_event(state, event)
    if event.kind == "window_gone":
        token = current_gesture(state, window)
        updated, effects = finish(state, window, token, event.observed, kind="cancel",
                                  same_frame=event.same_frame)
        return replace(updated, observers=without_observer(updated.observers, window)), effects
    if event.kind in ("restore_result", "retry_restore"):
        return finish(state, window, event.gesture_token, event.observed,
                      kind="restored" if event.kind == "restore_result" else "retry",
                      verified=event.success, owner_gone=event.owner_gone, same_frame=event.same_frame)
    if event.kind == "finish_observed":
        if not policy.observation_allowed(gesture_phase(state, window)):
            return state, Effects()
        return finish(state, window, event.gesture_token, event.observed, same_frame=event.same_frame)
    if event.kind == "finish":
        return finish(state, window, event.gesture_token, event.observed, same_frame=event.same_frame)
    if event.kind == "cancel_native_warp":
        index = gesture_index(state.gestures, window)
        if index is None:
            return state, Effects()
        gesture = state.gestures[index]
        if (gesture.undo_owner != "native"
                or not policy.finish_allowed(gesture.token, event.gesture_token)):
            return state, Effects()
        return finish(state, window, gesture.token, event.observed, kind="cancel",
                      same_frame=event.same_frame)
    if event.kind in ("edit_color_pair", "cancel_color_pair", "discard_color_pair"):
        index = gesture_index(state.gestures, window)
        if index is None:
            return state, Effects()
        gesture = state.gestures[index]
        if not gesture.color_pair or not policy.finish_allowed(gesture.token, event.gesture_token):
            return state, Effects()
        if event.kind == "edit_color_pair":
            if (gesture.cancellation is not None or not policy.active_participant(gesture.phase)
                    or event.color_values is None):
                return state, Effects()
            return state, Effects((Action(
                "write_color_pair", gesture_token=gesture.token, color_values=event.color_values,
                warp_point=event.warp_point,
                rebase=event.rebase,
            ),))
        return finish(
            state, window, gesture.token, event.observed,
            kind="cancel" if event.kind == "cancel_color_pair" else "discard",
            same_frame=event.same_frame,
        )
    if event.kind == "activate":
        return activate(state, window, event.gesture_token)
    if event.kind in ("press", "move", "finish_requested"):
        if (editing_color(state, window)
                or not policy.input_allowed(current_observer(state, window), event.token)):
            return state, Effects()
        if event.kind == "press":
            updated, effects = finish(state, window, current_gesture(state, window),
                                      event.observed, same_frame=event.same_frame)
            if current_gesture(updated, window) is not None or len(event.targets) == 0:
                return updated, effects
            token = policy.allocate(updated.serial)
            gesture = Gesture(window, token, "armed", event.x, event.y,
                              event.undo_owner, event.targets, event.frame, event.color_pair)
            updated = replace(updated, serial=token, gestures=updated.gestures + (gesture,))
            if policy.press_handoff(event.token):
                return _schedule_handoff(updated, window, event.token, effects)
            return updated, effects
        if event.kind == "move":
            return move(state, window, event.gesture_token, event.x, event.y)
        return request_finish(state, window, event.gesture_token, event.cancelled)
    return state, Effects()
