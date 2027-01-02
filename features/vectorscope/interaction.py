"""Pointer ownership, cursor feedback, and Grade control gestures."""

from collections.abc import Callable
from dataclasses import dataclass, replace
import math
import threading
from time import perf_counter_ns
from typing import TYPE_CHECKING

import bpy

from ...kernel.spec import LIMITS
from ...kernel.settings import AppearanceSettings, D65, OUTPUT_LIMITS, OutputSettings
from ...kernel.controls import TONE_DEFAULTS, TONE_LEVEL_FIELDS
from ...kernel.warp6 import FIELD_RANGES as WARP_FIELD_RANGES, Warp6Settings
from ...runtime import timing_recording
from . import distribution_geometry, editor, geometry, output_geometry, tone_geometry, warp_geometry
from .geometry import HANDLE_AXES
from .policy import scope as policy
from .policy import white_selection
from .selection import Press
from .white_drag import WhiteDrag

if TYPE_CHECKING:
    from .runtime import WhiteDragReceipt


_POINTER_BUTTONS = {"LEFTMOUSE", "MIDDLEMOUSE", "RIGHTMOUSE", "BUTTON4MOUSE",
                    "BUTTON5MOUSE", "BUTTON6MOUSE", "BUTTON7MOUSE", "PEN", "ERASER"}
_POINTER_MOVES = {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}
_TABS = ("linear_tab", "warp_tab", "tone_tab", "output_tab")
_OUTPUT_BUTTONS = output_geometry.BUTTONS
_BUTTONS = {"close", "reset_page", *_TABS, *_OUTPUT_BUTTONS}
_TONE_CONTROLS = tone_geometry.FIELDS | distribution_geometry.FIELDS.keys()
_WARP_FAMILIES = {
    "radial": ("warp_radial_density", "warp_radial_hue_offset"),
    "midpoint": ("warp_midpoint_density", "warp_midpoint_hue"),
}


@dataclass(frozen=True)
class GestureCallbacks:
    begin: Callable
    edit: Callable
    finish: Callable
    cancel: Callable
    linear_settings: Callable
    tone_settings: Callable
    appearance_settings: Callable
    warp_settings: Callable
    warp_origin: Callable
    toning_settings: Callable
    output_settings: Callable
    toggle_output: Callable
    end_inspection: Callable
    reset_page: Callable


@dataclass(frozen=True)
class _WhiteControl:
    receipt: "WhiteDragReceipt"
    model: WhiteDrag
    pending: Press | None = None


@dataclass(frozen=True)
class _ControlHit:
    mode: str
    fields: tuple[str, ...] = ()


@dataclass
class _Drag:
    key: tuple[int, int]
    binding: tuple[int, int | None]
    frame: tuple[int, int, float]
    mode: str
    rect: tuple
    origin: tuple
    scale: float
    stage: str
    fields: tuple[str, ...] = ()
    values: tuple[float, ...] = ()
    white: _WhiteControl | None = None
    last: tuple | None = None
    token: int | None = None
    panel_position: tuple | None = None
    panel_size: float | tuple | None = None
    chart_origin: tuple | None = None
    warp_origin: object | None = None
    output_space: str | None = None


def _tone_hit(box, tone, appearance, selected, point):
    field = tone_geometry.control_at(box, tone, selected, point)
    if field is not None:
        return _ControlHit(field, tone_geometry.KNOTS.get(field, (field,)))
    rect, scale = box["appearance"], box["scale"]
    mode = distribution_geometry.control_at(rect, appearance, point, scale)
    if mode is not None:
        return _ControlHit(mode, distribution_geometry.FIELDS[mode])
    return None


def _vertical_control(stage, mode):
    return (mode.startswith("balance_") or mode in {"white_contrast", "toe_lift_ev", "merged_black_level"}
            or (mode == "exposure" and stage == "LINEAR"))


def _control_cursor(stage, mode):
    if mode in _BUTTONS:
        return "HAND_POINT"
    if mode in {"warp_field", "warp_neutral_protection"} or mode in OUTPUT_LIMITS:
        return "SCROLL_X"
    if (mode in {"header", "scope", "warp_center", "warp_radial", "warp_midpoint"}
            or mode in HANDLE_AXES or len(tone_geometry.KNOTS.get(mode, ())) == 2):
        return "SCROLL_XY"
    if mode.startswith("resize_"):
        handle = mode.removeprefix("resize_")
        return {"w": "MOVE_X", "e": "MOVE_X", "s": "MOVE_Y", "n": "MOVE_Y"}.get(
            handle, "SCROLL_XY")
    if _vertical_control(stage, mode):
        return "SCROLL_Y"
    if mode in _TONE_CONTROLS:
        return "SCROLL_X"
    return None


def _is_pointer_event(event):
    kind = event.type
    return (kind in _POINTER_MOVES or kind in _POINTER_BUTTONS
            or kind.startswith(("WHEEL", "TRACKPAD", "NDOF_")))


def _white_recording(drag):
    recording = timing_recording.active()
    if (recording is not None and drag.white is not None and recording.editor_key == drag.key
            and recording.matches_node(drag.binding[0])):
        return recording
    return None


class Interaction:
    def __init__(self, runtime, callbacks, editors, close_editor, change_stage, observe):
        self.runtime = runtime
        self.callbacks = callbacks
        self.editors = editors
        self.close_editor = close_editor
        self.change_stage = change_stage
        self.observe = observe
        self.drags = {}
        self.hover_cursors = {}
        self.control_hover = {}
        self.outside_buttons = {}

    def dragging(self, key):
        drag = self.drags.get(key[0])
        return drag is not None and drag.key == key and drag.token is not None

    def controls_held(self):
        """A click becomes a drag on the first edit, including a panel move."""
        return any(drag.token is not None or drag.panel_position is not None and drag.last is not None
                   for drag in self.drags.values())

    def hover_point(self, key):
        hover = self.control_hover.get(key[0])
        if hover is None:
            return None
        area, point = hover
        try:
            if area.as_pointer() == key[1]:
                return point
        except (AttributeError, ReferenceError, RuntimeError):
            pass
        return None

    def active_tone_feedback(self, key, box, tone, appearance):
        """Keep the pressed handle highlighted throughout a drag."""
        control = self.drags.get(key[0])
        if control is None:
            point = self.hover_point(key)
            if point is None:
                return None
            control = _tone_hit(box, tone, appearance, self.editors[key].tone_anchor, point)
        elif control.key != key:
            return None
        if control is None or control.mode not in _TONE_CONTROLS:
            return None
        return control.mode

    def active_output_control(self, key, box, output):
        space, settings, _ = output
        if not settings.compression_enabled:
            return None
        drag = self.drags.get(key[0])
        if drag is not None:
            return drag.mode if drag.key == key and drag.output_space == space else None
        point = self.hover_point(key)
        if point is not None:
            return output_geometry.control_at(box, point)
        return None

    def held_ring(self, key, window, node):
        # Show the slice from press, even before crossing the edit threshold.
        drag = self.drags.get(key[0])
        if (drag is not None and drag.key == key and drag.mode == "warp_center"
                and self._drag_is_current(drag, window, node)):
            return int(drag.fields[0].rsplit("_", 1)[1])
        return None

    def toning_feedback(self, key, window, node, box, warp, toning):
        """Derive the highlighted band and slice directly from the pointer owner."""
        held = self.held_ring(key, window, node)
        if held is not None:
            return held, True
        if key[0] not in self.drags:
            point = self.hover_point(key)
            if point is not None and geometry.contains(box["scope"], point):
                hit = warp_geometry.handle_at(box["scope"], warp, point, box["scale"], toning=toning)
                if hit is not None and hit[0] == "center":
                    return hit[1], False
        return None, False

    def release(self, key):
        drag = self.drags.get(key[0])
        if drag is not None and drag.key == key:
            self._cancel_drag(key[0])
        self._restore_hover_cursor(key[0])
        self._set_control_hover(key[0])

    def reconcile_windows(self, windows):
        for window_key in self.outside_buttons.keys() - windows:
            del self.outside_buttons[window_key]
        for window_key in self.control_hover.keys() - windows:
            del self.control_hover[window_key]

    def reset(self):
        for window_key in tuple(self.drags):
            self._cancel_drag(window_key)
        for window_key in tuple(self.hover_cursors):
            self._restore_hover_cursor(window_key)
        for window_key in tuple(self.control_hover):
            self._set_control_hover(window_key)
        self.outside_buttons.clear()

    def reconcile(self, key, window, node):
        drag = self.drags.get(key[0])
        if drag is None or drag.key != key:
            return
        if not self._drag_is_current(drag, window, node):
            self._cancel_drag(key[0])
        else:
            self._adopt_white(drag, node)

    def _restore_hover_cursor(self, window_key):
        previous = self.hover_cursors.pop(window_key, None)
        if previous is None:
            return
        window = previous[0]
        try:
            window.cursor_modal_restore()
        except (AttributeError, ReferenceError, RuntimeError):
            pass

    def _set_hover_cursor(self, window, cursor=None):
        if window is None:
            return
        try:
            window_key = int(window.as_pointer())
            previous = self.hover_cursors.get(window_key)
            if previous is not None and previous[1] == cursor:
                return
            if previous is not None:
                self._restore_hover_cursor(window_key)
            if cursor is not None:
                window.cursor_modal_set(cursor)
                self.hover_cursors[window_key] = (window, cursor)
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            pass

    def _set_control_hover(self, window_key, area=None, point=None):
        current = None if area is None else (area, point)
        previous = self.control_hover.get(window_key)
        if previous == current:
            return
        if current is None:
            self.control_hover.pop(window_key, None)
        else:
            self.control_hover[window_key] = current
        previous_area = None if previous is None else previous[0]
        if previous_area is not None and previous_area != area:
            try:
                previous_area.tag_redraw()
            except ReferenceError:
                pass
        if area is not None:
            area.tag_redraw()

    def _cancel_drag(self, window_key, *, expected=None, before_frame_change=False):
        drag = self.drags.get(window_key)
        if drag is None or policy.drag_action(
                "cancel", expected is None or expected is drag, drag.token) != "cancel":
            return
        del self.drags[window_key]
        if drag.white is not None and drag.white.pending is not None:
            self.runtime.white.release(drag.white.pending)
        recording = _white_recording(drag)
        if recording is not None:
            recording.emit("white_drag_cancel", gesture_token=drag.token)
        self._restore_hover_cursor(window_key)
        self._set_control_hover(window_key)
        manager = bpy.context.window_manager
        window = None if manager is None else next(
            (item for item in manager.windows if item.as_pointer() == window_key), None)
        if drag.panel_position is not None:
            self.editors[drag.key].position = drag.panel_position
            if drag.mode.startswith("resize_"):
                preferences = self.editors[drag.key]
                if drag.panel_size is None:
                    preferences.sizes.pop(preferences.stage, None)
                else:
                    preferences.sizes[preferences.stage] = drag.panel_size
            if window is not None and window.screen is not None:
                area = next((item for item in window.screen.areas
                             if item.as_pointer() == drag.key[1]), None)
                if area is not None:
                    area.tag_redraw()
        if drag.token is None:
            return
        restore = window is None or (editor.frame_key(window.scene) == drag.frame)
        if before_frame_change and window is not None:
            restore = window.scene.as_pointer() == drag.frame[0]
        self.callbacks.cancel(window_key, drag.token, restore)

    def _drag_is_current(self, drag, window, node):
        same_target = node is not None and editor.binding(node) == drag.binding
        preferences = self.editors.get(drag.key)
        same_stage = preferences is not None and preferences.stage == drag.stage
        same_frame = editor.frame_key(window.scene) == drag.frame
        space = None
        white_current = drag.white is None
        compression_enabled = False
        if same_target and drag.output_space is not None:
            space, settings, _ = self.callbacks.output_settings(node)
            compression_enabled = settings.compression_enabled
        if same_target and same_stage and same_frame and drag.white is not None:
            white_current = self.runtime.white_drag_current(
                drag.white.receipt, node, frame=drag.frame, stage=drag.stage,
            )
        return policy.drag_binding(same_target, same_stage, same_frame, white_current,
                                   drag.output_space, space, compression_enabled)

    def frame_change_pre(self, scene_pointer):
        """Cancel same-scene drags before animation evaluates the destination frame."""
        if threading.current_thread() is not threading.main_thread():
            return
        for window_key, drag in tuple(self.drags.items()):
            if drag.frame[0] == scene_pointer:
                self._cancel_drag(window_key, expected=drag, before_frame_change=True)

    def _control_values(self, mode, node, fields):
        if mode in OUTPUT_LIMITS:
            return (getattr(self.callbacks.output_settings(node)[1], mode),)
        if mode in tone_geometry.KNOTS or mode == "merged_black_level":
            tone = self.callbacks.tone_settings(node)
            return tuple(tone.input_ev[TONE_LEVEL_FIELDS.index(name)] if name in TONE_LEVEL_FIELDS
                         else getattr(tone, name) for name in fields)
        if mode in distribution_geometry.FIELDS:
            appearance = self.callbacks.appearance_settings(node)
            return tuple(getattr(appearance, name) for name in fields)
        if mode == "warp_center":
            index = int(fields[0].rsplit("_", 1)[1])
            return self.callbacks.toning_settings(node).targets[index]
        if mode == "warp_neutral_protection":
            return (self.callbacks.warp_settings(node).neutral_protection,)
        if mode.startswith("warp_"):
            settings = self.callbacks.warp_settings(node)
            index = int(fields[0].rsplit("_", 1)[1])
            return tuple(settings.field(field[5:].rsplit("_", 1)[0])[index] for field in fields)
        linear = self.callbacks.linear_settings(node)
        if mode == "scope":
            return linear.source_xy
        if mode in HANDLE_AXES:
            index = int(HANDLE_AXES[mode] == "yb")
            return linear.spread[index], linear.heading[index]
        if mode == "exposure":
            return (linear.exposure,)
        return (linear.balance[int(fields[0] == "yb_balance")],)

    def _control_at(self, key, node, box, point):
        for item in ("close", "reset_page", *_TABS, *_OUTPUT_BUTTONS):
            if item in box and geometry.contains(box[item], point):
                return _ControlHit(item)
        for handle, rect in box["resize_grips"].items():
            if geometry.contains(rect, point):
                return _ControlHit("resize_" + handle)
        if geometry.contains(box["header"], point):
            return _ControlHit("header")
        if "output" in box:
            if geometry.contains(box["output_histogram"], point):
                return _ControlHit("output_histogram")
            enabled = self.callbacks.output_settings(node)[1].compression_enabled
            field = output_geometry.control_at(box, point) if enabled else None
            return _ControlHit("body") if field is None else _ControlHit(field, (field,))
        if "warp_controls" in box:
            preferences = self.editors[key]
            if preferences.warp_anchor is not None:
                for field, rect in box["warp_sliders"].items():
                    if geometry.contains(rect, point):
                        return _ControlHit("warp_field", (f"warp_{field}_{preferences.warp_anchor}",))
            if geometry.contains(box["warp_neutral_protection"], point):
                return _ControlHit("warp_neutral_protection", ("warp_neutral_protection",))
            if geometry.contains(box["scope"], point):
                hit = warp_geometry.handle_at(
                    box["scope"], self.callbacks.warp_settings(node), point, box["scale"],
                    toning=self.callbacks.toning_settings(node),
                )
                if hit is not None:
                    family, index = hit
                    if family == "center":
                        return _ControlHit("warp_center",
                                           (f"toning_a_{index}", f"toning_b_{index}"))
                    fields = tuple(f"{field}_{index}" for field in _WARP_FAMILIES[family])
                    return _ControlHit("warp_" + family, fields)
            return _ControlHit("body")
        if "curve" in box:
            hit = _tone_hit(
                box, self.callbacks.tone_settings(node), self.callbacks.appearance_settings(node),
                self.editors[key].tone_anchor, point,
            )
            return hit if hit is not None else _ControlHit("body")
        if "scope" in box:
            if geometry.contains(box["exposure"], point):
                return _ControlHit("exposure", ("exposure",))
            positions = geometry.handle_positions(
                box["scope"], self.callbacks.linear_settings(node), box["scale"],
            )
            rails = geometry.balance_rails(box["scope"], positions, box["scale"])
            handle = geometry.linear_handle_at(positions, rails, point, box["scale"])
            if handle in HANDLE_AXES:
                axis = HANDLE_AXES[handle]
                return _ControlHit(handle, (axis + "_spread", axis + "_heading"))
            if handle is not None:
                axis = HANDLE_AXES[handle.removeprefix("balance_")]
                return _ControlHit(handle, (axis + "_balance",))
            if geometry.contains(box["scope"], point):
                return _ControlHit("scope", ("source_x", "source_y"))
        return _ControlHit("body")

    def _white_control(self, key, node, frame):
        inputs = self.runtime.begin_white_drag(key, node, frame=frame, allow_pending=True)
        if inputs is None:
            return None
        receipt, target, settings, output = inputs
        pending = target if isinstance(target, Press) else None
        if pending is not None:
            target = self.runtime.white.previous_target(pending)
        reference = white_selection.reference(pending is not None, target is not None)
        if reference is None:
            return None
        if reference == "center":
            model = WhiteDrag.from_center(settings)
        else:
            model = WhiteDrag.from_target(target, settings, output)
        if model is None:
            return None
        return _WhiteControl(receipt, model, None if reference == "current" else pending)

    def _adopt_white(self, drag, node):
        white = drag.white
        if white is None or white.pending is None:
            return
        pending = None
        if drag.token is None:
            # A reopened capture can verify the old samples between mouse-down
            # and the first edit. Keep waiting for the new selection in that case.
            cached = self.runtime._cached_input_analysis(white.pending.ticket)
            if cached is None:
                pending = white.pending
                target = self.runtime.white.previous_target(pending)
                if target is None or white.model.follows(target):
                    return
            else:
                target = cached.white_target
        else:
            self.runtime.white.collect(white.pending)
            target = white.pending.target
            if target is None:
                return
        # The gesture token still owns the original undo baseline. Change
        # only the response to subsequent motion, even if the pointer paused.
        payload = white.pending.payload
        settings = replace(payload.settings, linear=self.callbacks.linear_settings(node))
        model = WhiteDrag.from_target(target, settings, payload.output_settings)
        if model is None and drag.token is None:
            # A completed black plot or an unusable reference before motion
            # has the same inert control as a fresh press.
            drag.mode, drag.fields, drag.white = "body", (), None
            return
        drag.white = replace(white, pending=pending)
        if model is not None:
            drag.white = replace(drag.white, model=model)
            if drag.last is not None:
                drag.origin = drag.last

    def _press_control(self, key, node, box, point, origin, frame):
        hit = self._control_at(key, node, box, point)
        mode, fields = hit.mode, hit.fields
        white = self._white_control(key, node, frame) if mode == "scope" else None
        if mode == "scope" and white is None:
            mode, fields = "body", ()
        elif mode in tone_geometry.KNOTS:
            self.editors[key].tone_anchor = tone_geometry.KNOT_FIELDS.index(fields)
        output_space = None
        if mode in OUTPUT_LIMITS:
            output_space, settings, _ = self.callbacks.output_settings(node)
            values = (getattr(settings, mode),)
        elif mode == "header":
            values = box["rect"][0] / box["scale"], box["rect"][1] / box["scale"]
        elif white is not None:
            values = white.model.source_xy
        else:
            values = self._control_values(mode, node, fields) if fields else ()
        if mode in OUTPUT_LIMITS:
            rect = box["output_sliders"][mode]
        elif mode in distribution_geometry.FIELDS:
            rect = box["appearance"]
        elif "curve" in box and mode in _TONE_CONTROLS:
            rect = box["curve"]
        elif mode in {"warp_radial", "warp_midpoint", "warp_center"}:
            rect = box["scope"]
        elif mode == "warp_field":
            field = fields[0].removeprefix("warp_").rsplit("_", 1)[0]
            rect = box["warp_sliders"][field]
        elif mode.startswith("balance_"):
            linear = self.callbacks.linear_settings(node)
            positions = geometry.handle_positions(box["scope"], linear, box["scale"])
            rails = geometry.balance_rails(box["scope"], positions, box["scale"])
            rect = rails[mode.removeprefix("balance_")]
        else:
            rect = box["scope"] if mode in HANDLE_AXES else box.get(mode, box["rect"])
        resizing = mode.startswith("resize_")
        chart_origin = None
        if mode in {"warp_radial", "warp_midpoint", "warp_center"}:
            index = int(fields[0].rsplit("_", 1)[1])
            if mode != "warp_center":
                self.editors[key].warp_anchor = index
                self.editors[key].warp_family = mode.removeprefix("warp_")
            chart_origin = self._chart_origin(node, mode, index)
        return _Drag(key, editor.binding(node), frame, mode, rect, origin, box["scale"],
                     self.editors[key].stage,
                     fields, values, white, chart_origin=chart_origin,
                     output_space=output_space,
                     warp_origin=self.callbacks.warp_origin(node) if self._warp_shape(mode, fields) else None,
                     panel_position=self.editors[key].position if mode == "header" or resizing else None,
                     panel_size=self.editors[key].sizes.get(self.editors[key].stage) if resizing else None)

    def _plot_at(self, window, mouse):
        for area in window.screen.areas:
            key = editor.key(window, area)
            if key not in self.editors or area.type != "NODE_EDITOR":
                continue
            if not geometry.contains((area.x, area.y, area.width, area.height), mouse):
                continue
            region = next((item for item in editor.view_regions(area)
                           if geometry.contains((item.x, item.y, item.width, item.height), mouse)), None)
            node = editor.selected(area.spaces.active)
            if region is None or node is None:
                continue
            box = editor.layout(area, region, self.editors[key])
            if box is None:
                continue
            point = mouse[0] - region.x, mouse[1] - region.y
            if geometry.contains(box["rect"], point):
                return key, area, region, node, box, point
        return None

    def _control_feedback(self, window, key, area, point, mode):
        stage = self.editors[key].stage
        self._set_hover_cursor(window, _control_cursor(stage, mode))
        if (mode in {"warp_center", "output_histogram"} or mode in OUTPUT_LIMITS
                or (stage == "TONE" and mode in _TONE_CONTROLS)):
            self._set_control_hover(key[0], area, point)
        else:
            self._set_control_hover(key[0])

    def _press_plot(self, window, event):
        origin = event.mouse_x, event.mouse_y
        hit = self._plot_at(window, origin)
        if hit is None:
            return False
        key, area, region, node, box, point = hit
        with bpy.context.temp_override(window=window, area=area, region=region):
            if "scope" in box and self.editors[key].stage == "LINEAR" and geometry.contains(box["scope"], point):
                # A first press or a rapid re-press can precede the editor timer.
                self.observe(key, window, area, region, node)
            drag = self._press_control(key, node, box, point, origin, editor.frame_key(window.scene))
        self.drags[key[0]] = drag
        recording = _white_recording(drag)
        if recording is not None:
            recording.emit("white_drag_press", pointer=origin,
                           source_xy=drag.white.model.source_xy)
        self._control_feedback(window, key, area, point, drag.mode)
        area.tag_redraw()
        return True

    def _hover_plot(self, window, mouse):
        hit = self._plot_at(window, mouse)
        if hit is None:
            self._set_hover_cursor(window)
            self._set_control_hover(window.as_pointer())
            return False
        key, area, region, node, box, point = hit
        with bpy.context.temp_override(window=window, area=area, region=region):
            mode = self._control_at(key, node, box, point).mode
        self._control_feedback(window, key, area, point, mode)
        return True

    def _chart_origin(self, node, mode, index):
        warp = self.callbacks.warp_settings(node)
        if mode == "warp_center":
            view = warp_geometry.web(warp, self.callbacks.toning_settings(node))
            return view.centers[index]
        if mode == "warp_midpoint":
            return warp_geometry.midpoint_point(warp, index)
        return warp_geometry.radial_point(warp, index)

    def _drag_values(self, drag, node, mouse):
        dx, dy = mouse[0] - drag.origin[0], mouse[1] - drag.origin[1]
        if drag.output_space is not None:
            return (output_geometry.drag_value(drag.rect, drag.mode, drag.values[0], dx),)
        if drag.white is not None:
            white = drag.white
            recording = _white_recording(drag)
            if recording is None:
                return white.model.move(dx, dy, drag.rect[2])
            started = perf_counter_ns()
            try:
                return white.model.move(dx, dy, drag.rect[2])
            finally:
                recording.emit("pointer_solve", start_ns=started, end_ns=perf_counter_ns(),
                               gesture_token=drag.token)
        if drag.mode in HANDLE_AXES:
            last = drag.origin if drag.last is None else drag.last
            start = self._control_values(drag.mode, node, drag.fields)
            drag.last = mouse
            return geometry.drag_handle(drag.rect, drag.mode, *start,
                                        mouse[0] - last[0], mouse[1] - last[1])
        if drag.chart_origin is not None:
            point = (drag.chart_origin[0] + 2. * dx / drag.rect[2],
                     drag.chart_origin[1] + 2. * dy / drag.rect[3])
            if drag.mode == "warp_center":
                if dx == dy == 0.:
                    return drag.values
                index = int(drag.fields[0].rsplit("_", 1)[1])
                return warp_geometry.center_values(index, point)
            return point
        if drag.mode in {"warp_field", "warp_neutral_protection"}:
            low, high = LIMITS["warp_neutral_protection"]
            if drag.mode == "warp_field":
                field = drag.fields[0].removeprefix("warp_").rsplit("_", 1)[0]
                low, high = WARP_FIELD_RANGES[field]
            delta = dx / drag.rect[2]
            return (min(high, max(low, drag.values[0] + delta * (high - low))),)
        if drag.mode in distribution_geometry.FIELDS:
            appearance = self.callbacks.appearance_settings(node)
            return distribution_geometry.drag_values(drag.mode, drag.values, dx, dy, drag.rect,
                                                      saturation_stops=appearance.saturation_stops,
                                                      saturation_contrast=appearance.saturation_contrast)
        if drag.mode == "exposure" and self.editors[drag.key].stage == "LINEAR":
            low, high = geometry.EXPOSURE_RANGE
            value = drag.values[0] + dy / drag.rect[3] * (high - low)
            return (min(high, max(low, value)),)
        if drag.mode.startswith("balance_"):
            low, high = geometry.BALANCE_RANGE
            sign = geometry.BALANCE_SIGNS[drag.mode.removeprefix("balance_")]
            value = drag.values[0] + sign * dy / drag.rect[3] * (high - low)
            return (min(high, max(low, value)),)
        tone = self.callbacks.tone_settings(node)
        return tuple(tone_geometry.drag_value(name, value, dx, dy, drag.rect, tone)
                     for name, value in zip(drag.fields, drag.values, strict=True))

    @staticmethod
    def _warp_shape(mode, fields):
        return (mode in {"warp_radial", "warp_midpoint"} or
                (mode == "warp_field" and not fields[0].startswith("warp_exposure")))

    def _edit_drag(self, drag, node, values, *, handle_point=False, rebase=False):
        window_key = drag.key[0]
        changed = False
        unchanged = False
        if drag.token is None:
            start = tuple(drag.chart_origin) if handle_point else drag.values
            changed = values != start
            if changed:
                if drag.warp_origin is not None:
                    unchanged = self.callbacks.warp_origin(node) == drag.warp_origin
                else:
                    unchanged = self._control_values(drag.mode, node, drag.fields) == drag.values
        action = policy.drag_action("edit", self.drags.get(window_key) is drag,
                                    drag.token, changed, unchanged)
        if action == "begin":
            drag.token = self.callbacks.begin(window_key, node, drag.fields)
            action = policy.drag_action("began", self.drags.get(window_key) is drag, drag.token)
            if action == "edit":
                # Only an actual edit may borrow or cancel a running search.
                early = drag.white is not None and drag.white.pending is not None
                if early:
                    self.runtime.white.fallback(drag.white.pending)
                self.runtime.white.sync(refresh=early)
        if action == "retire":
            self.callbacks.cancel(window_key, drag.token, True)
            return False
        if action == "cancel":
            self._cancel_drag(window_key, expected=drag)
            return False
        if action != "edit":
            return self.drags.get(window_key) is drag
        options = {}
        if handle_point:
            options = {"warp_point": values}
            values = ()
        elif rebase:
            options = {"rebase": True}
        if not self.callbacks.edit(drag.key[0], drag.token, node, values, **options):
            self._cancel_drag(window_key, expected=drag)
            return False
        return self.drags.get(window_key) is drag

    def _reset_drag(self, drag, node, mouse):
        if drag.mode == "header":
            self.editors[drag.key].position = drag.values = editor.HOME
        else:
            if drag.mode in TONE_DEFAULTS:
                values = tuple(TONE_DEFAULTS[name] for name in drag.fields)
            elif drag.mode in OUTPUT_LIMITS:
                values = (getattr(OutputSettings(), drag.mode),)
            elif drag.mode == "warp_neutral_protection":
                values = (Warp6Settings.neutral_protection,)
            elif drag.white is not None:
                values = D65
            elif drag.mode in distribution_geometry.FIELDS:
                defaults = AppearanceSettings()
                values = tuple(getattr(defaults, name) for name in drag.fields)
            else:
                values = (0.,) * len(drag.fields)
            rebase = drag.warp_origin is not None
            if not self._edit_drag(drag, node, values, rebase=rebase):
                return
            drag.values = self._control_values(drag.mode, node, drag.fields)
            if drag.chart_origin is not None:
                index = int(drag.fields[0].rsplit("_", 1)[1])
                drag.chart_origin = self._chart_origin(node, drag.mode, index)
            if drag.white is not None:
                model = drag.white.model.rebase(drag.values)
                if model is None:
                    self._cancel_drag(drag.key[0], expected=drag)
                    return
                drag.white = replace(drag.white, model=model)
        drag.origin = mouse
        drag.last = None

    def _release_button(self, drag, area, region, click, node):
        if drag.mode not in _BUTTONS:
            return
        point = click[0] - region.x, click[1] - region.y
        if not geometry.contains(drag.rect, point):
            return
        if drag.mode == "close":
            self.close_editor(drag.key)
        elif drag.mode == "reset_page":
            self.callbacks.reset_page(drag.key[0], node, drag.stage)
        elif drag.mode in _OUTPUT_BUTTONS:
            self.callbacks.toggle_output(drag.key, node, drag.mode)
            if drag.mode == "affected_only":
                self.editors[drag.key].inspection_binding = editor.inspection_identity(node)
        else:
            self.change_stage(drag.key, drag.mode.removesuffix("_tab").upper())
        area.tag_redraw()

    def _drag_event(self, window, event, drag):
        window_key = window.as_pointer()
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            self._cancel_drag(window_key)
            return True
        moving = event.type in _POINTER_MOVES
        releasing = event.type == "LEFTMOUSE" and event.value == "RELEASE"
        already_dragging = drag.token is not None
        if releasing and already_dragging and drag.white is not None and drag.white.pending is not None:
            # Revoke the old search before observing the editor or applying
            # the release position. A reentrant press owns a different object.
            self.runtime.white.release(drag.white.pending)
        resetting = (event.type == "R" and (drag.fields or drag.mode == "header"))
        if resetting and (event.value != "PRESS" or getattr(event, "is_repeat", False)):
            return True
        if not (moving or releasing or resetting):
            return True
        mouse = event.mouse_x, event.mouse_y
        area = next((area for area in window.screen.areas
                     if area.as_pointer() == drag.key[1] and area.type == "NODE_EDITOR"), None)
        region = None if area is None else next(iter(editor.view_regions(area)), None)
        node = None if area is None else editor.selected(area.spaces.active)
        box = None if region is None else editor.layout(area, region, self.editors[drag.key])
        if node is None or box is None:
            self._cancel_drag(window_key)
            return True
        with bpy.context.temp_override(window=window, area=area, region=region):
            if drag.white is not None and (releasing or resetting or drag.token is None):
                # A link or viewport change can precede the next timer observation.
                self.observe(drag.key, window, area, region, node)
            if (self.drags.get(window_key) is not drag
                    or not self._drag_is_current(drag, window, node)):
                self._cancel_drag(window_key, expected=drag)
                return True
            self._adopt_white(drag, node)
            if drag.panel_position is not None and moving and mouse != drag.origin and drag.last is None:
                drag.last = mouse
                self.runtime.white.sync()
            if resetting:
                self._reset_drag(drag, node, mouse)
                area.tag_redraw()
            elif drag.mode == "header":
                self.editors[drag.key].position = tuple(
                    value + (end - start) / drag.scale
                    for value, end, start in zip(drag.values, mouse, drag.origin)
                )
                area.tag_redraw()
            elif drag.mode.startswith("resize_"):
                preferences = self.editors[drag.key]
                position, size = geometry.resize(
                    preferences.stage, drag.rect, box["bounds"], drag.mode.removeprefix("resize_"),
                    mouse[0] - drag.origin[0], mouse[1] - drag.origin[1], drag.scale,
                )
                preferences.position = position
                preferences.sizes[preferences.stage] = size
                area.tag_redraw()
            elif drag.fields:
                if _vertical_control(self.editors[drag.key].stage, drag.mode):
                    distance = abs(mouse[1] - drag.origin[1])
                elif (drag.mode in _TONE_CONTROLS and len(drag.fields) == 1) or drag.mode in OUTPUT_LIMITS:
                    distance = abs(mouse[0] - drag.origin[0])
                else:
                    distance = math.dist(mouse, drag.origin)
                if drag.token is not None or distance >= 3 * drag.scale:
                    self._edit_drag(drag, node, self._drag_values(drag, node, mouse),
                                    handle_point=drag.mode in {"warp_radial", "warp_midpoint"})
                    if drag.white is not None:
                        drag.last = mouse
                    if drag.output_space is not None or "curve" in box or drag.chart_origin is not None:
                        area.tag_redraw()
            if releasing:
                action = policy.drag_action("release", self.drags.get(window_key) is drag, drag.token)
                if action is None:
                    return True
                del self.drags[window_key]
                if not already_dragging and drag.white is not None and drag.white.pending is not None:
                    # A release can itself be the first move over the threshold.
                    self.runtime.white.release(drag.white.pending)
                if drag.mode == "warp_center":
                    area.tag_redraw()
                recording = _white_recording(drag)
                if recording is not None:
                    recording.emit("white_drag_release", gesture_token=drag.token, pointer=mouse)
                if action == "confirm":
                    self.callbacks.finish(window_key, drag.token, node)
                elif action == "button":
                    self._release_button(drag, area, region, mouse, node)
                self.runtime.white.sync()
                self._hover_plot(window, mouse)
        return True

    def pointer_event(self, window, event):
        """Own pointer input over the overlay and update hover cursors."""
        if (window is None or window.screen is None
                or not callable(getattr(window, "as_pointer", None))):
            return False
        window_key = window.as_pointer()
        drag = self.drags.get(window_key)
        if event.type == "WINDOW_DEACTIVATE":
            self._cancel_drag(window_key)
            self._restore_hover_cursor(window_key)
            self._set_control_hover(window_key)
            self.outside_buttons.pop(window_key, None)
            return False
        if drag is not None:
            return ((_is_pointer_event(event) or event.type in {"R", "ESC"})
                    and self._drag_event(window, event, drag))
        if not self.editors:
            self._restore_hover_cursor(window_key)
            return False
        if not _is_pointer_event(event):
            return False
        # Recover when Blender swallowed a native release before this router.
        if event.type in _POINTER_BUTTONS and event.value == "PRESS":
            self.outside_buttons.pop(window_key, None)
        outside = self.outside_buttons.get(window_key)
        if outside is not None:
            if event.type == outside and event.value == "RELEASE":
                self.outside_buttons.pop(window_key, None)
            return False
        mouse = event.mouse_x, event.mouse_y
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            if self._press_plot(window, event):
                return True
        elif self._hover_plot(window, mouse):
            return True
        self._restore_hover_cursor(window_key)
        self._set_control_hover(window_key)
        if event.type in _POINTER_BUTTONS and event.value == "PRESS":
            self.outside_buttons[window_key] = event.type
        return False
