"""Pointer ownership, cursor feedback, and Grade control gestures."""

from collections.abc import Callable
from dataclasses import dataclass, replace
import math
import threading
from time import perf_counter_ns
from typing import TYPE_CHECKING

import bpy

from ...kernel.prepare import nits_to_j
from ...kernel.settings import AppearanceSettings, D65, OUTPUT_LIMITS, OutputSettings
from ...kernel.tone_ui import TONE_DEFAULTS, TONE_EDITABLE_KNOTS, TONE_LEVEL_FIELDS, TONE_LIMITS, _j_to_nits
from ...kernel.warp6 import FIELD_RANGES as WARP_FIELD_RANGES, Warp6Settings
from ...runtime import timing_recording
from . import editor, geometry, output_geometry, warp_geometry
from .geometry import (
    HANDLE_AXES, SLIDER_RANGES, curve_point, tone_anchor_levels, tone_model, tone_peak_j,
)
from .white_drag import WhiteDrag

if TYPE_CHECKING:
    from .runtime import WhiteDragReceipt


_POINTER_BUTTONS = {"LEFTMOUSE", "MIDDLEMOUSE", "RIGHTMOUSE", "BUTTON4MOUSE",
                    "BUTTON5MOUSE", "BUTTON6MOUSE", "BUTTON7MOUSE", "PEN", "ERASER"}
_POINTER_MOVES = {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}
_CROSSOVERS = {"saturation_pivot", "tone_crossover", "tone_crossover_width"}
_TABS = ("linear_tab", "warp_tab", "tone_tab", "output_tab")
_OUTPUT_BUTTONS = ("limit_to_gamut", "affected_only")
_BUTTONS = {"close", "peak", *_TABS, *_OUTPUT_BUTTONS}
_APPEARANCE_CONTROLS = _CROSSOVERS | geometry.DISTRIBUTION_DRAG_FIELDS
_HIGHLIGHT_CONTROLS = _APPEARANCE_CONTROLS | OUTPUT_LIMITS.keys()
_WARP_FAMILIES = {
    "radial": ("warp_radial_spread", "warp_radial_hue_offset"),
    "perpendicular": ("warp_perpendicular_spread", "warp_perpendicular_hue_offset"),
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
    adaptance_settings: Callable
    peak_menu: Callable
    output_settings: Callable
    toggle_output: Callable
    end_inspection: Callable


@dataclass(frozen=True)
class _WhiteControl:
    receipt: "WhiteDragReceipt"
    model: WhiteDrag
    source_xy: tuple[float, float]


@dataclass(frozen=True)
class _ControlHit:
    mode: str
    fields: tuple[str, ...] = ()
    perpendicular_side: int | None = None


@dataclass
class _Drag:
    key: tuple[int, int]
    binding: tuple[int, int | None]
    frame: tuple[int, int, float]
    mode: str
    rect: tuple
    origin: tuple
    scale: float
    fields: tuple[str, ...] = ()
    values: tuple[float, ...] = ()
    white: _WhiteControl | None = None
    last: tuple | None = None
    token: int | None = None
    panel_position: tuple | None = None
    panel_size: float | tuple | None = None
    chart_origin: tuple | None = None
    perpendicular_side: int | None = None
    warp_origin: object | None = None
    output_space: str | None = None


def _tone_hit(rect, point, model, selected, scale, peak_j):
    sources, targets = tone_anchor_levels(model)
    actual = model.remap(sources * 100.) / 100.
    choices = ((math.dist(point, curve_point(rect, source, target, peak_j)),
                index != selected, index)
               for index, source in enumerate(sources) if index in TONE_EDITABLE_KNOTS
               for target in ((targets[index], actual[index])
                              if source <= peak_j and actual[index] <= peak_j
                              else (targets[index],)))
    distance, _, index = min(choices, default=(math.inf, False, None))
    return index if distance <= 7 * scale else None


def _control_cursor(stage, mode):
    if (mode in _BUTTONS
            or mode.startswith("warp_tone_")):
        return "HAND_POINT"
    if mode in {"warp_field", "warp_neutral_protection", "roll_off"}:
        return "SCROLL_X"
    if (mode in {"header", "scope", "warp_center", "warp_radial", "warp_perpendicular"}
            or mode in HANDLE_AXES or mode in OUTPUT_LIMITS):
        return "SCROLL_XY"
    if mode.startswith("resize_"):
        handle = mode.removeprefix("resize_")
        return {"w": "MOVE_X", "e": "MOVE_X", "s": "MOVE_Y", "n": "MOVE_Y"}.get(
            handle, "SCROLL_XY")
    if (mode in {"fit", "tone_crossover"} or mode.startswith("balance_")
            or (mode == "exposure" and stage == "LINEAR")):
        return "SCROLL_Y"
    if (mode in {"curve", "exposure", "saturation_pivot", "tone_crossover_width"}
            or mode in geometry.DISTRIBUTION_DRAG_FIELDS):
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

    def _hover_point(self, key):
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

    def active_appearance_control(self, key, box, tone, appearance):
        drag = self.drags.get(key[0])
        if drag is not None:
            return (drag.mode if drag.key == key
                    and drag.mode in _APPEARANCE_CONTROLS else None)
        point = self._hover_point(key)
        if point is not None:
            return geometry.appearance_control_at(
                box["appearance"], appearance, tone_peak_j(tone), point, box["scale"],
            )
        return None

    def active_output_control(self, key, box, space, settings):
        if not settings.limit_to_gamut:
            return None
        drag = self.drags.get(key[0])
        if drag is not None:
            return drag.mode if drag.key == key and drag.output_space == space else None
        point = self._hover_point(key)
        if point is not None:
            return output_geometry.control_at(box, space, settings, point)
        return None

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
        if drag is not None and drag.key == key and not self._drag_is_current(drag, window, node):
            self._cancel_drag(key[0])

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

    def _cancel_drag(self, window_key, *, before_frame_change=False):
        drag = self.drags.pop(window_key, None)
        if drag is None:
            return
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
        if (node is None or editor.binding(node) != drag.binding
                or editor.frame_key(window.scene) != drag.frame):
            return False
        if drag.output_space is not None:
            space, settings, _ = self.callbacks.output_settings(node)
            return (space == drag.output_space and settings.limit_to_gamut
                    and self.editors[drag.key].stage == "OUTPUT")
        return drag.white is None or self.runtime.white_drag_current(
            drag.white.receipt, node, frame=drag.frame, stage=self.editors[drag.key].stage,
        )

    def frame_change_pre(self, scene_pointer):
        """Cancel same-scene drags before animation evaluates the destination frame."""
        if threading.current_thread() is not threading.main_thread():
            return
        for window_key, drag in tuple(self.drags.items()):
            if drag.frame[0] == scene_pointer:
                self._cancel_drag(window_key, before_frame_change=True)

    def _control_values(self, mode, node, fields):
        if mode in OUTPUT_LIMITS:
            return (getattr(self.callbacks.output_settings(node)[1], mode),)
        if mode in ("fit", "curve"):
            tone = self.callbacks.tone_settings(node)
            return ((tone.fit,) if mode == "fit"
                    else (tone.input_nits[TONE_LEVEL_FIELDS.index(fields[0])],))
        if mode == "linear_spreads":
            return self.callbacks.linear_settings(node).spread
        if mode in _APPEARANCE_CONTROLS:
            return (getattr(self.callbacks.appearance_settings(node), mode),)
        if mode == "warp_center":
            index = int(fields[0].rsplit("_", 1)[1])
            return self.callbacks.adaptance_settings(node).targets[index]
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
        # LinearSettings uses the reference convention, opposite to the RNA controls.
        return (-linear.balance[int(fields[0] == "yb_balance")],)

    def _control_at(self, key, node, box, point):
        for item in ("close", *_TABS, *_OUTPUT_BUTTONS):
            if item in box and geometry.contains(box[item], point):
                return _ControlHit(item)
        for handle, rect in box["resize_grips"].items():
            if geometry.contains(rect, point):
                return _ControlHit("resize_" + handle)
        if geometry.contains(box["header"], point):
            return _ControlHit("header")
        if "output" in box:
            space, settings, _ = self.callbacks.output_settings(node)
            field = output_geometry.control_at(box, space, settings, point)
            return _ControlHit("body") if field is None else _ControlHit(field, (field,))
        if "warp_controls" in box:
            for index, rect in enumerate(box["warp_tones"]):
                if geometry.contains(rect, point):
                    return _ControlHit(f"warp_tone_{index}")
            preferences = self.editors[key]
            if preferences.warp_anchor is not None:
                for field, rect in box["warp_sliders"].items():
                    if geometry.contains(rect, point):
                        return _ControlHit("warp_field", (f"warp_{field}_{preferences.warp_anchor}",))
            if geometry.contains(box["warp_neutral_protection"], point):
                return _ControlHit("warp_neutral_protection", ("warp_neutral_protection",))
            if geometry.contains(box["scope"], point):
                hit = warp_geometry.handle_at(
                    box["scope"], self.callbacks.warp_settings(node),
                    None if preferences.warp_tone == 4 else preferences.warp_tone,
                    point, box["scale"], adaptance=self.callbacks.adaptance_settings(node),
                    tone=self.callbacks.tone_settings(node),
                )
                if hit is not None:
                    family, index, side = hit
                    if family == "center":
                        return _ControlHit("warp_center",
                                           (f"adaptance_a_{index}", f"adaptance_b_{index}"))
                    fields = tuple(f"{field}_{index}" for field in _WARP_FAMILIES[family])
                    return _ControlHit("warp_" + family, fields, side)
            return _ControlHit("body")
        if "curve" in box:
            x, y, w, h = box["curve"]
            # Endpoint markers straddle the plot border and the edge sliders.
            pad = 3 * box["scale"]
            if geometry.contains((x - pad, y - pad, w + 2 * pad, h + 2 * pad), point):
                tone = self.callbacks.tone_settings(node)
                index = _tone_hit(box["curve"], point, tone_model(tone),
                                  self.editors[key].tone_anchor, box["scale"], tone_peak_j(tone))
                if index is not None:
                    return _ControlHit("curve", (TONE_LEVEL_FIELDS[TONE_EDITABLE_KNOTS.index(index)],))
        if "appearance" in box:
            tone = self.callbacks.tone_settings(node)
            appearance = self.callbacks.appearance_settings(node)
            appearance_control = geometry.appearance_control_at(
                box["appearance"], appearance, tone_peak_j(tone), point, box["scale"],
            )
            if appearance_control == "linear_spreads":
                return _ControlHit(appearance_control, ("cr_spread", "yb_spread"))
            if appearance_control is not None:
                return _ControlHit(appearance_control, (appearance_control,))
        for item in SLIDER_RANGES:
            if item in box and geometry.contains(box[item], point):
                return _ControlHit(item, (item,))
        if "scope" in box:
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
        elif "peak" in box and geometry.contains(box["peak"], point):
            return _ControlHit("peak")
        return _ControlHit("body")

    def _white_control(self, key, node, frame):
        inputs = self.runtime.begin_white_drag(key, node, frame=frame)
        if inputs is None:
            return None
        receipt, target, settings = inputs
        model = WhiteDrag.from_target(target, settings)
        return None if model is None else _WhiteControl(receipt, model, settings.linear.source_xy)

    def _press_control(self, key, node, box, point, origin, frame):
        hit = self._control_at(key, node, box, point)
        mode, fields = hit.mode, hit.fields
        white = self._white_control(key, node, frame) if mode == "scope" else None
        if mode == "scope" and white is None:
            mode, fields = "body", ()
        elif mode == "curve":
            self.editors[key].tone_anchor = TONE_EDITABLE_KNOTS[TONE_LEVEL_FIELDS.index(fields[0])]
        output_space = None
        if mode in OUTPUT_LIMITS:
            output_space, settings, _ = self.callbacks.output_settings(node)
            values = (getattr(settings, mode),)
        elif mode == "header":
            values = box["rect"][0] / box["scale"], box["rect"][1] / box["scale"]
        elif white is not None:
            values = white.source_xy
        else:
            values = self._control_values(mode, node, fields) if fields else ()
        if mode in OUTPUT_LIMITS:
            rect = box["roll_off" if mode == "roll_off" else "output"]
        elif mode == "linear_spreads":
            x, y, width, height = box["appearance"]
            pivot = self.callbacks.appearance_settings(node).saturation_pivot
            rect = (x, y, width * pivot, height)
        elif mode in _APPEARANCE_CONTROLS:
            rect = box["appearance"]
        elif mode in {"warp_radial", "warp_perpendicular", "warp_center"}:
            rect = box["scope"]
        elif mode == "warp_field":
            field = fields[0].removeprefix("warp_").rsplit("_", 1)[0]
            rect = box["warp_sliders"][field]
        elif mode.startswith("warp_tone_"):
            rect = box["warp_tones"][int(mode.rsplit("_", 1)[1])]
        elif mode.startswith("balance_"):
            linear = self.callbacks.linear_settings(node)
            positions = geometry.handle_positions(box["scope"], linear, box["scale"])
            rails = geometry.balance_rails(box["scope"], positions, box["scale"])
            rect = rails[mode.removeprefix("balance_")]
        else:
            rect = box["scope"] if mode in HANDLE_AXES else box.get(mode, box["rect"])
        resizing = mode.startswith("resize_")
        chart_origin = None
        if mode in {"warp_radial", "warp_perpendicular", "warp_center"}:
            index = int(fields[0].rsplit("_", 1)[1])
            if mode != "warp_center":
                self.editors[key].warp_anchor = index
                self.editors[key].warp_family = mode.removeprefix("warp_")
            chart_origin = self._chart_origin(node, mode, index, hit.perpendicular_side)
        return _Drag(key, editor.binding(node), frame, mode, rect, origin, box["scale"],
                     fields, values, white, chart_origin=chart_origin,
                     output_space=output_space,
                     perpendicular_side=hit.perpendicular_side,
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

    def _press_plot(self, window, event):
        origin = event.mouse_x, event.mouse_y
        hit = self._plot_at(window, origin)
        if hit is None:
            return False
        key, area, region, node, box, point = hit
        with bpy.context.temp_override(window=window, area=area, region=region):
            drag = self._press_control(key, node, box, point, origin, editor.frame_key(window.scene))
        self.drags[key[0]] = drag
        recording = _white_recording(drag)
        if recording is not None:
            recording.emit("white_drag_press", pointer=origin,
                           source_xy=drag.white.source_xy)
        self._set_hover_cursor(window, _control_cursor(self.editors[key].stage, drag.mode))
        if drag.mode in _HIGHLIGHT_CONTROLS:
            self._set_control_hover(key[0], area, point)
        else:
            self._set_control_hover(key[0])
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
        self._set_hover_cursor(window, _control_cursor(self.editors[key].stage, mode))
        if mode in _HIGHLIGHT_CONTROLS:
            self._set_control_hover(key[0], area, point)
        else:
            self._set_control_hover(key[0])
        return True

    def _chart_origin(self, node, mode, index, perpendicular_side):
        warp = self.callbacks.warp_settings(node)
        if mode == "warp_center":
            view = warp_geometry.web(warp, self.callbacks.adaptance_settings(node),
                                     self.callbacks.tone_settings(node))
            return view.centers[index]
        if mode == "warp_perpendicular":
            return warp_geometry.perpendicular_point(warp, index, perpendicular_side)
        return warp_geometry.radial_point(warp, index)

    def _drag_values(self, drag, node, mouse):
        dx, dy = mouse[0] - drag.origin[0], mouse[1] - drag.origin[1]
        if drag.output_space is not None:
            return (output_geometry.drag_value(drag.rect, drag.output_space, drag.mode,
                                               drag.values[0], dx, dy, drag.scale),)
        if drag.white is not None:
            white = drag.white
            recording = _white_recording(drag)
            if recording is None:
                return white.model.move(white.source_xy, dx, dy, drag.rect[2])
            started = perf_counter_ns()
            try:
                return white.model.move(white.source_xy, dx, dy, drag.rect[2])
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
                index = int(drag.fields[0].rsplit("_", 1)[1])
                return warp_geometry.center_values(
                    index, point=point,
                    tone=self.callbacks.tone_settings(node),
                )
            return point
        if drag.mode in {"warp_field", "warp_neutral_protection"}:
            low, high = (.05, 1.)
            if drag.mode == "warp_field":
                field = drag.fields[0].removeprefix("warp_").rsplit("_", 1)[0]
                low, high = WARP_FIELD_RANGES[field]
            delta = dx / drag.rect[2]
            return (min(high, max(low, drag.values[0] + delta * (high - low))),)
        if drag.mode == "curve":
            tone = self.callbacks.tone_settings(node)
            reference = tone.reference_nits
            if dx == 0:
                return drag.values
            delta = dx / drag.rect[2]
            level = float(nits_to_j(drag.values[0], reference)) + delta * .1 * tone_peak_j(tone)
            limits = TONE_LIMITS[TONE_LEVEL_FIELDS.index(drag.fields[0])]
            low, high = nits_to_j(limits, reference)
            return (_j_to_nits(float(min(high, max(low, level))), reference),)
        if drag.mode == "linear_spreads":
            return geometry.drag_linear_spreads(drag.values, dx, drag.rect[2])
        if drag.mode in geometry.DISTRIBUTION_DRAG_FIELDS:
            appearance = self.callbacks.appearance_settings(node)
            return (geometry.drag_appearance_gain(
                drag.rect, drag.mode, drag.values[0], dx, appearance,
            ),)
        if drag.mode == "saturation_pivot":
            return (geometry.drag_saturation_pivot(drag.rect, drag.values[0], dx),)
        if drag.mode == "tone_crossover_width":
            return (geometry.drag_tone_crossover_width(
                drag.rect, drag.values[0], dx, drag.scale,
            ),)
        if drag.mode == "tone_crossover":
            return (geometry.drag_tone_crossover(
                drag.rect, tone_peak_j(self.callbacks.tone_settings(node)), drag.values[0], dy,
            ),)
        if drag.mode.startswith("balance_"):
            low, high = geometry.BALANCE_RANGE
            sign = geometry.BALANCE_SIGNS[drag.mode.removeprefix("balance_")]
            value = drag.values[0] + sign * dy / drag.rect[3] * (high - low)
            return (min(high, max(low, value)),)
        lo, hi = SLIDER_RANGES[drag.mode]
        vertical = (drag.mode == "fit"
                    or drag.mode == "exposure" and self.editors[drag.key].stage == "LINEAR")
        delta = dy / drag.rect[3] if vertical else dx / drag.rect[2]
        return (min(hi, max(lo, drag.values[0] + delta * (hi - lo))),)

    @staticmethod
    def _warp_shape(mode, fields):
        return (mode in {"warp_radial", "warp_perpendicular"} or
                (mode == "warp_field" and not fields[0].startswith("warp_exposure")))

    def _edit_drag(self, drag, node, values, *, handle_point=False, rebase=False):
        if drag.token is None:
            start = tuple(drag.chart_origin) if handle_point else drag.values
            if values == start:
                return True
            if drag.warp_origin is not None:
                unchanged = self.callbacks.warp_origin(node) == drag.warp_origin
            else:
                unchanged = self._control_values(drag.mode, node, drag.fields) == drag.values
            if unchanged:
                drag.token = self.callbacks.begin(drag.key[0], node, drag.fields)
            if drag.token is None:
                self._cancel_drag(drag.key[0])
                return False
        options = {}
        if handle_point:
            options = {"warp_point": values, "perpendicular_side": drag.perpendicular_side}
            values = ()
        elif rebase:
            options = {"rebase": True}
        if not self.callbacks.edit(drag.key[0], drag.token, node, values, **options):
            self._cancel_drag(drag.key[0])
            return False
        return True

    def _reset_drag(self, drag, node, mouse):
        if drag.mode == "header":
            self.editors[drag.key].position = drag.values = editor.HOME
        else:
            if drag.mode == "curve":
                tone = self.callbacks.tone_settings(node)
                if drag.fields[0] == "input_highlights":
                    values = (tone.peak_nits,)
                else:
                    index = TONE_EDITABLE_KNOTS[TONE_LEVEL_FIELDS.index(drag.fields[0])]
                    target = tone_anchor_levels(tone_model(tone))[1][index]
                    values = (_j_to_nits(float(target), tone.reference_nits),)
            elif drag.mode == "fit":
                values = (TONE_DEFAULTS[drag.mode],)
            elif drag.mode in OUTPUT_LIMITS:
                values = (getattr(OutputSettings(), drag.mode),)
            elif drag.mode == "warp_neutral_protection":
                values = (Warp6Settings.neutral_protection,)
            elif drag.white is not None:
                values = D65
            elif drag.mode == "linear_spreads":
                values = drag.values
            elif drag.mode in _APPEARANCE_CONTROLS:
                values = (getattr(AppearanceSettings(), drag.mode),)
            else:
                values = (0.,) * len(drag.fields)
            rebase = drag.warp_origin is not None
            if not self._edit_drag(drag, node, values, rebase=rebase):
                return
            drag.values = self._control_values(drag.mode, node, drag.fields)
            if drag.chart_origin is not None:
                index = int(drag.fields[0].rsplit("_", 1)[1])
                drag.chart_origin = self._chart_origin(node, drag.mode, index, drag.perpendicular_side)
            if drag.white is not None:
                drag.white = replace(drag.white, source_xy=drag.values)
        drag.origin = mouse
        drag.last = None

    def _release_button(self, drag, area, region, click, node):
        if drag.mode not in _BUTTONS and not drag.mode.startswith("warp_tone_"):
            return
        point = click[0] - region.x, click[1] - region.y
        if not geometry.contains(drag.rect, point):
            return
        if drag.mode.startswith("warp_tone_"):
            self.editors[drag.key].warp_tone = int(drag.mode.rsplit("_", 1)[1])
        elif drag.mode == "close":
            self.close_editor(drag.key)
        elif drag.mode == "peak":
            self.callbacks.peak_menu(bpy.context, node)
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
                self._cancel_drag(window_key)
                return True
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
                if drag.mode.startswith("balance_"):
                    distance = abs(mouse[1] - drag.origin[1])
                elif drag.mode in geometry.DISTRIBUTION_DRAG_FIELDS or drag.mode == "roll_off":
                    distance = abs(mouse[0] - drag.origin[0])
                else:
                    distance = math.dist(mouse, drag.origin)
                if drag.token is not None or distance >= 3 * drag.scale:
                    self._edit_drag(drag, node, self._drag_values(drag, node, mouse),
                                    handle_point=drag.mode in {"warp_radial", "warp_perpendicular"})
                    if drag.output_space is not None:
                        area.tag_redraw()
            if releasing and self.drags.pop(window_key, None) is drag:
                recording = _white_recording(drag)
                if recording is not None:
                    recording.emit("white_drag_release", gesture_token=drag.token, pointer=mouse)
                if drag.token is not None:
                    self.callbacks.finish(window_key, drag.token, node)
                else:
                    self._release_button(drag, area, region, mouse, node)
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
