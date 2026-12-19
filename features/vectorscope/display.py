"""GPU renderer for the Grade Gizmo."""

import math

import numpy as np

from ... import localization
from ...color_core import linear as color_linear
from ...kernel.settings import OutputSettings
from ...kernel.warp6 import ANCHOR_DEGREES, FIELD_RANGES
from . import appearance_scope, geometry, output_geometry, output_scope, warp_geometry
from .geometry import SLIDER_RANGES as _SLIDER_RANGES
from .geometry import curve_point as _curve_point
from .geometry import tone_anchor_levels as _tone_anchor_levels
from .geometry import tone_model as _tone_model
from .tone_scope import peak_j as _tone_peak_j


_TEXTURES = {}
_SHADERS = {}
_BATCHES = {}
_PALETTE = {
    name: tuple(int(rgb[index:index + 2], 16) / 255 for index in (0, 2, 4)) + (1.,)
    for name, rgb in {
        "panel": "3d3d3d", "header": "303030", "plot": "282828",
        "output_plot": "000000",
        "plot_highlight": "393939",
        "outline": "575757", "grid": "404040", "text": "e6e6e6",
        "muted": "aaaaaa", "blue": "265787", "orange": "e87d0d",
        "reference": "9b9b9b", "hdr": "87a3bd",
        "R": "ff3352", "C": "4bc9cc", "M": "d66bd1",
        "B": "2890ff", "Y": "f0cf5a",
    }.items()
}

def _shader(name):
    import gpu
    if name not in _SHADERS:
        _SHADERS[name] = gpu.shader.from_builtin(name)
    return _SHADERS[name]


def _quad(x, y, width, height):
    return (x, y), (x + width, y), (x + width, y + height), (x, y + height)


def _fill(rect, color):
    from gpu_extras.batch import batch_for_shader
    shader = _shader("UNIFORM_COLOR")
    shader.bind()
    shader.uniform_float("color", color)
    key = ("fill", tuple(rect))
    batch = _BATCHES.get(key)
    if batch is None:
        batch = batch_for_shader(shader, "TRI_FAN", {"pos": _quad(*rect)})
        _remember_batch(key, batch)
    batch.draw(shader)


def _remember_batch(key, batch):
    _BATCHES[key] = batch
    while len(_BATCHES) > 32:
        _BATCHES.pop(next(iter(_BATCHES)))


def _draw_trace(rect, data, key, *, color=None, additive=True):
    import gpu
    from gpu_extras.batch import batch_for_shader
    cached = _TEXTURES.get(key)
    if cached is None or cached[0] is not data:
        if color is None:
            rgba = data
        else:
            rgba = np.empty((*data.shape, 4), dtype=np.float32)
            rgba[..., :3] = color[:3]
            rgba[..., 3] = data
        height, width, _ = rgba.shape
        texture = gpu.types.GPUTexture(
            (width, height), format="RGBA16F",
            data=gpu.types.Buffer("FLOAT", rgba.shape, rgba),
        )
        texture.filter_mode(False)
        cached = data, texture
        _TEXTURES[key] = cached
    shader = _shader("IMAGE")
    shader.bind()
    shader.uniform_sampler("image", cached[1])
    batch_key = ("density", tuple(rect))
    batch = _BATCHES.get(batch_key)
    if batch is None:
        batch = batch_for_shader(shader, "TRI_FAN", {
            "pos": _quad(*rect), "texCoord": _quad(0, 0, 1, 1),
        })
        _remember_batch(batch_key, batch)
    blend = gpu.state.blend_get()
    try:
        # Additive blending applies the trace density once to measured RGB.
        gpu.state.blend_set("ADDITIVE" if additive and color is None else "ALPHA")
        batch.draw(shader)
    finally:
        gpu.state.blend_set(blend)


_CIRCLE = tuple((math.cos(i * math.tau / 96), math.sin(i * math.tau / 96))
                for i in range(97))
_SKIN_ANGLE = math.radians(123.0)
_PLOT_TITLE_SIZE = 10.


def _text(label, x, y, size, color, width, *, align=0.):
    import blf
    blf.size(0, max(1, round(size)))
    text_width = blf.dimensions(0, label)[0]
    if text_width > width:
        suffix = "..."
        label = label[:128]
        while label and blf.dimensions(0, label + suffix)[0] > width:
            label = label[:-1]
        label += suffix
        text_width = blf.dimensions(0, label)[0]
    blf.position(0, x - align * text_width, y, 0)
    blf.color(0, *color)
    blf.draw(0, label)
    return text_width


def _lines(points, color, width=1., *, cache=None):
    import gpu
    from gpu_extras.batch import batch_for_shader
    shader = _shader("POLYLINE_UNIFORM_COLOR")
    shader.bind()
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    shader.uniform_float("lineWidth", width)
    shader.uniform_float("color", color)
    batch = _BATCHES.get(cache) if cache is not None else None
    if batch is None:
        batch = batch_for_shader(shader, "LINES", {"pos": [(*point, 0.) for point in points]})
        if cache is not None:
            _remember_batch(cache, batch)
    batch.draw(shader)


def _circle(center, radius, color, width=1., *, cache=None):
    cx, cy = center
    step = 4 if radius <= 8 else 1
    points = [(cx + radius * dx, cy + radius * dy) for dx, dy in _CIRCLE[::step]]
    _lines([p for segment in zip(points, points[1:]) for p in segment], color, width, cache=cache)


def _target_corners(point, half, arm):
    x, y = point
    for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        corner = x + sx * half, y + sy * half
        yield from (corner, (corner[0] - sx * arm, corner[1]),
                    corner, (corner[0], corner[1] - sy * arm))


def _guides(rect, scale):
    x, y, side, _ = rect
    radius = side * .5
    center = x + radius, y + radius
    targets = geometry.scope_targets(rect)
    reference = _PALETTE["reference"][:3]
    orange = (*_PALETTE["orange"][:3], .5)
    _circle(center, radius, orange, scale, cache=("graticule", rect))
    skin = (center[0] + radius * math.cos(_SKIN_ANGLE),
            center[1] + radius * math.sin(_SKIN_ANGLE))
    _lines((center, skin), (*reference, .32), scale, cache=("skin", rect))
    for label, point in targets.items():
        px, py = point
        _lines(_target_corners(point, 7 * scale, 3 * scale), orange, scale,
               cache=("target", rect, scale, label))
        _text(label, px + 9 * scale, py + 5 * scale, 9 * scale, orange, 16 * scale)


def _balance_rail(rect, value, color, scale):
    low, high = geometry.BALANCE_RANGE
    x, y, width, height = rect
    center_x = x + width * .5
    middle = y + height * .5
    knob = y + (value - low) / (high - low) * height
    _lines(((center_x, y), (center_x, y + height)), _PALETTE["muted"], scale)
    _lines(((center_x - 3 * scale, middle), (center_x + 3 * scale, middle)),
           _PALETTE["muted"], .7 * scale)
    _lines(((center_x - 4 * scale, knob), (center_x + 4 * scale, knob)), color, 2 * scale)


def _slider(rect, field, value, scale, *, vertical=False, track=None):
    lo, hi = _SLIDER_RANGES[field]
    x, y, width, height = rect
    amounts = (value - lo) / (hi - lo)
    label = localization.tr("property." + field)
    if track is not None:
        start, end = track
        if vertical:
            _text(label, x + 5 * scale, y + height - 9 * scale, 8 * scale,
                  _PALETTE["text"], width - 5 * scale)
            _text(f"{value:+.2f}", x + 5 * scale, y, 8 * scale,
                  _PALETTE["orange"], width - 5 * scale)
        else:
            label_y = start[1] - 36 * scale
            _text(label, x, label_y, 9 * scale, _PALETTE["text"], width - 34 * scale)
            _text(f"{value:+.2f}", x + width, label_y, 9 * scale,
                  _PALETTE["orange"], 34 * scale, align=1.)
    else:
        _text(label, x + scale, y + height - 10 * scale, 9 * scale, _PALETTE["text"], width)
        _text(f"{value:+.2f}", x + scale, y + 4 * scale, 9 * scale, _PALETTE["orange"], width)
        start = x + width / 2, y + 21 * scale
        end = start[0], y + height - 20 * scale
    middle = tuple((a + b) / 2 for a, b in zip(start, end))
    knob = tuple(a + amounts * (b - a) for a, b in zip(start, end))
    _lines((start, end), _PALETTE["outline"], 3 * scale)
    tint = _PALETTE["orange"]
    _lines((middle, knob), tint, 3 * scale)
    _fill((knob[0] - 3 * scale, knob[1] - 3 * scale, 6 * scale, 6 * scale), tint)


def _draw_header(box, stage, *, output_only=False):
    x, y, _, _ = box["header"]
    scale = box["scale"]
    _fill(box["rect"], _PALETTE["panel"])
    _fill(box["header"], _PALETTE["header"])
    tabs = (["output"] if output_only else
            [name for name in ("linear", "warp", "tone", "output")
             if name + "_tab" in box])
    _text(localization.tr("gizmo.wordmark"), x + 12 * scale, y + 10 * scale,
          10 * scale, _PALETTE["text"], box[tabs[0] + "_tab"][0] - x - 16 * scale)
    for name in tabs:
        rect = box[name + "_tab"]
        active = stage == name.upper()
        if active:
            _fill(rect, _PALETTE["blue"])
        _text(localization.tr("panel." + name), rect[0] + 4 * scale, rect[1] + 6 * scale,
              9 * scale, _PALETTE["text" if active else "muted"], rect[2] - 8 * scale)
    x, y, _, _ = box["close"]
    _lines(((x + 7 * scale, y + 7 * scale), (x + 15 * scale, y + 15 * scale),
            (x + 15 * scale, y + 7 * scale), (x + 7 * scale, y + 15 * scale)),
           _PALETTE["muted"], scale)
    px, py, width, height = box["rect"]
    _lines(((px, py), (px + width, py),
            (px + width, py), (px + width, py + height),
            (px + width, py + height), (px, py + height),
            (px, py + height), (px, py)), _PALETTE["outline"], scale)
    grip = 7 * scale
    for cx, cy, sx, sy in ((px, py, 1, 1), (px + width, py, -1, 1),
                           (px, py + height, 1, -1), (px + width, py + height, -1, -1)):
        _lines(((cx + sx * grip, cy + sy * 2 * scale),
                (cx + sx * 2 * scale, cy + sy * grip)), _PALETTE["muted"], scale)


def _draw_linear(box, state, key, linear):
    rect, scale = box["scope"], box["scale"]
    _fill(rect, _PALETTE["plot"])
    if state is not None and state.rgba is not None:
        _draw_trace(rect, state.rgba, key)
    _guides(rect, scale)
    handles = geometry.handle_positions(rect, linear, scale)
    rails = geometry.balance_rails(rect, handles, scale)
    for label, point in handles.items():
        color = _PALETTE[label]
        _circle(point, 4.5 * scale, color, 1.6 * scale)
        _balance_rail(rails[label], geometry.handle_balance(linear, label), color, scale)
    _slider(box["exposure"], "exposure", linear.exposure, scale, vertical=True)


def _draw_tone_curve(rect, model, histogram, selected, scale, peak_j):
    from gpu_extras.batch import batch_for_shader

    x, y, width, height = rect
    _fill(rect, _PALETTE["plot"])
    if histogram is not None and (maximum := histogram.max()) > 0:
        bin_width = width / histogram.size
        points = []
        for index in np.flatnonzero(histogram):
            a, b, c, d = _quad(x + index * bin_width, y, bin_width,
                                height * .72 * histogram[index] / maximum)
            points.extend((a, b, c, a, c, d))
        shader = _shader("UNIFORM_COLOR")
        shader.bind()
        shader.uniform_float("color", (*_PALETTE["muted"][:3], .24))
        batch_for_shader(shader, "TRIS", {"pos": points}).draw(shader)

    grid = []
    last_x_label = -math.inf
    last_y_label = -math.inf
    for tick in range(math.ceil(peak_j)):
        px, py = _curve_point(rect, tick, tick, peak_j)
        grid.extend(((px, y), (px, y + height), (x, py), (x + width, py)))
        if px - last_x_label >= 23 * scale and x + width - px >= 23 * scale:
            _text(str(tick), px, y - 12 * scale, 8 * scale,
                  _PALETTE["muted"], 14 * scale, align=.5)
            last_x_label = px
        if py - last_y_label >= 10 * scale and y + height - py >= 10 * scale:
            _text(str(tick), x - 4 * scale, py - 3 * scale, 8 * scale,
                  _PALETTE["muted"], 14 * scale, align=1.)
            last_y_label = py
    _lines(grid, _PALETTE["grid"], scale, cache=("curve grid", rect, peak_j))
    right, top = x + width, y + height
    peak_label = f"{peak_j:.2f}"
    _text(peak_label, right, y - 12 * scale, 8 * scale, _PALETTE["muted"], 24 * scale, align=1.)
    _text(peak_label, x - 4 * scale, top - 3 * scale, 8 * scale, _PALETTE["muted"], 24 * scale, align=1.)
    _lines(((x, top), (right, top)), _PALETTE["outline"], scale,
           cache=("curve top", rect))
    identity = []
    for index in range(0, 36, 2):
        for tick in (index, index + 1):
            level = peak_j * tick / 36
            identity.append(_curve_point(rect, level, level, peak_j))
    _lines(identity, _PALETTE["reference"], scale, cache=("curve identity", rect))
    source = np.linspace(0., peak_j, 192)
    target = model.remap(source * 100.) / 100.
    visible = target <= peak_j
    curve = [_curve_point(rect, a, b, peak_j) for a, b in zip(source[visible], target[visible])]
    if curve and not visible.all():
        position = float(np.interp(peak_j, target, source))
        curve.append(_curve_point(rect, position, peak_j, peak_j))
    if len(curve) > 1:
        _lines([point for segment in zip(curve, curve[1:]) for point in segment],
               _PALETTE["orange"], 1.6 * scale)
    sources, targets = _tone_anchor_levels(model)
    actual = model.remap(sources * 100.) / 100.
    for index, source_j in enumerate(sources):
        color = _PALETTE["orange" if index == selected else "reference"]
        center = _curve_point(rect, source_j, targets[index], peak_j)
        if index == 2:
            # A square distinguishes fixed reference white from the draggable knots.
            radius = 3 * scale
            x0, y0 = center[0] - radius, center[1] - radius
            x1, y1 = center[0] + radius, center[1] + radius
            _lines(((x0, y0), (x1, y0), (x1, y0), (x1, y1),
                    (x1, y1), (x0, y1), (x0, y1), (x0, y0)), color, scale)
        else:
            _circle(center, 3 * scale, color, scale)
        if source_j <= peak_j and actual[index] <= peak_j:
            _circle(_curve_point(rect, source_j, actual[index], peak_j), 1.5 * scale, color, 2 * scale)
    sdr_width = width / peak_j
    _fill((x, top + 4 * scale, sdr_width, 3 * scale), _PALETTE["reference"])
    _fill((x + sdr_width, top + 4 * scale, width - sdr_width, 3 * scale), _PALETTE["hdr"])
    _text("SDR", x, top + 12 * scale, 7 * scale, _PALETTE["muted"], sdr_width)
    _text("HDR", x + sdr_width + 3 * scale, top + 12 * scale,
          7 * scale, _PALETTE["muted"], width - sdr_width - 3 * scale)
    _text(localization.tr("gizmo.output_lightness"), x, top + 21 * scale,
          8 * scale, _PALETTE["muted"], width)
    _text(localization.tr("gizmo.input_lightness"), x + width * .5, y - 24 * scale,
          8 * scale, _PALETTE["muted"], width, align=.5)


def _draw_appearance(box, state, key, peak_j, linear, appearance_settings, active_control):
    rect, scale = box["appearance"], box["scale"]
    x, y, width, height = rect
    top, right = y + height, x + width
    left = box["rect"][0] + 12 * scale
    column_width = box["curve_title"][0] - left - 8 * scale
    compact = height < 55 * scale
    distribution = None if state is None else state.appearance
    status = None if state is None else state.appearance_status
    saturation_handle = geometry.saturation_pivot_point(
        rect, appearance_settings.saturation_pivot,
    )
    saturation_guide_x = geometry.saturation_pivot_guide_x(rect, appearance_settings)
    tone_marker, above_peak = geometry.tone_crossover_point(
        rect, peak_j, appearance_settings.tone_crossover,
    )
    _fill(rect, _PALETTE["plot"])
    if active_control in geometry.DISTRIBUTION_DRAG_FIELDS:
        highlighted = geometry.appearance_gain_regions(
            rect, saturation_guide_x, tone_marker[1],
        )[active_control]
        if highlighted[2] > 0. and highlighted[3] > 0.:
            _fill(highlighted, _PALETTE["plot_highlight"])

    guide = []
    for value in (0., .25, .5, .75, 1.):
        px = x + value * width
        if 0. < value < 1.:
            guide.extend(((px, y), (px, top)))
        if not compact or value in (0., .5, 1.):
            alignment = 0. if value == 0. else 1. if value == 1. else .5
            _text(f"{value:g}", px, y - 13 * scale, 8 * scale, _PALETTE["muted"],
                  20 * scale, align=alignment)
    lightness_ticks = tuple(
        (tick, y + appearance_scope.lightness_position(
            tick * appearance_scope.LIGHTNESS_KNEE, peak_j) * height)
        for tick in range(math.ceil(peak_j))
    )
    for _, py in lightness_ticks[1:]:
        guide.extend(((x, py), (right, py)))
    _lines(guide, _PALETTE["grid"], scale, cache=("appearance grid", rect, peak_j))
    if distribution is not None:
        distribution = appearance_scope.rescale(distribution, peak_j)
        _draw_trace(rect, distribution.rgba, (key, "appearance"), additive=False)

    _lines(((x, y), (x, top), (x, y), (right, y), (x, top), (right, top),
            (right, top), (right, y)), _PALETTE["outline"], scale,
           cache=("appearance outline", rect))

    width_track = geometry.tone_crossover_width_track(rect, scale)
    _width_x, width_y, _width_length, width_height = width_track
    width_center_y = width_y + width_height * .5
    width_min, width_max = geometry.TONE_CROSSOVER_WIDTH_RANGE
    width_start = geometry.tone_crossover_width_point(rect, width_min, scale)[0]
    width_end = geometry.tone_crossover_width_point(rect, width_max, scale)[0]
    width_marker = geometry.tone_crossover_width_point(
        rect, appearance_settings.tone_crossover_width, scale,
    )
    width_color = (*_PALETTE["orange"][:3], .95 if active_control == "tone_crossover_width" else .65)
    width_stroke = (1.5 if active_control == "tone_crossover_width" else 1.) * scale
    _lines(((width_start, width_center_y), (width_end, width_center_y)),
           _PALETTE["outline"], 2 * scale)
    _circle(width_marker, 3.5 * scale, width_color, width_stroke)

    last_label = y
    for tick, py in lightness_ticks:
        _lines(((x - 2 * scale, py), (x, py)), _PALETTE["outline"], scale)
        if (tick <= 1 or (py - last_label >= 9 * scale and top - py >= 8 * scale
                          and peak_j - tick >= .25)):
            _text(str(tick), x - 4 * scale, py - 3 * scale, 8 * scale,
                  _PALETTE["muted"], 20 * scale, align=1.)
            last_label = py
    _text(f"{peak_j:.2f}",
          x - 4 * scale, top + 1 * scale,
          8 * scale, _PALETTE["muted"], 22 * scale, align=1.)
    _text(localization.tr("scope.appearance.axis_lightness"),
          left, top + 13 * scale, 8 * scale, _PALETTE["muted"], 58 * scale)
    _text(localization.tr("scope.appearance.axis_saturation"),
          x + width * .5, y - 24 * scale, 8 * scale, _PALETTE["muted"],
          width, align=.5)
    title_y = box["curve_title"][1] + 8 * scale
    _text(localization.tr("scope.appearance.title"), left, title_y, _PLOT_TITLE_SIZE * scale,
          _PALETTE["text"], column_width)
    if status == "preview":
        _text(localization.tr("scope.appearance.preview"), right - 4 * scale,
              y + 4 * scale, 8 * scale, _PALETTE["text"], width - 8 * scale, align=1.)
    elif status in {"updating", "bake", "unavailable", "error"}:
        status_id = status if status in {"bake", "unavailable"} else (
            "unavailable" if status == "error" else "updating")
        _text(localization.tr("scope.appearance." + status_id), x + width * .5,
              y + height * .5 - 3 * scale, 8 * scale,
              _PALETTE["orange" if status_id == "unavailable" else "text"],
              width - 4 * scale, align=.5)
        if status_id == "unavailable" and state is not None and state.appearance_error and not compact:
            _text(state.appearance_error.splitlines()[0], x + width * .5,
                  y + height * .5 - 15 * scale, 8 * scale,
                  _PALETTE["muted"], width - 4 * scale, align=.5)

    saturation_active = active_control == "saturation_pivot"
    saturation_color = (*_PALETTE["C"][:3], .92 if saturation_active else .46)
    saturation_stroke = (1.5 if saturation_active else 1.) * scale
    dash = 5 * scale
    segments = [point for start in np.arange(y, top, 2 * dash)
                for point in ((saturation_guide_x, start),
                              (saturation_guide_x, min(start + dash, top)))]
    _lines(segments, saturation_color, saturation_stroke)
    radius = geometry.CROSSOVER_HANDLE_RADIUS * scale
    marker_x, marker_y = saturation_handle
    handle = ((marker_x - radius, marker_y), (marker_x, marker_y + radius),
              (marker_x + radius, marker_y), (marker_x, marker_y - radius))
    _lines([point for edge in zip(handle, handle[1:] + handle[:1]) for point in edge],
           saturation_color, saturation_stroke)

    tone_active = active_control == "tone_crossover"
    tone_color = (*_PALETTE["orange"][:3], .9 if tone_active else .36)
    tone_stroke = (1.5 if tone_active else 1.) * scale
    segments = [point for start in np.arange(x, right, 2 * dash)
                for point in ((start, tone_marker[1]),
                              (min(start + dash, right), tone_marker[1]))]
    _lines(segments, tone_color, tone_stroke)
    _circle(tone_marker, geometry.CROSSOVER_HANDLE_RADIUS * scale,
            tone_color, tone_stroke)
    if above_peak:
        arrow_x = x + 10 * scale
        arrow_y = top + 7 * scale
        _lines(((arrow_x, top - 3 * scale), (arrow_x, arrow_y),
                (arrow_x, arrow_y), (arrow_x - 3 * scale, arrow_y - 3 * scale),
                (arrow_x, arrow_y), (arrow_x + 3 * scale, arrow_y - 3 * scale)),
               tone_color, tone_stroke)
    if active_control is not None:
        if tone_active:
            message = localization.tr(
                "gizmo.tone_crossover",
                value=f"{appearance_settings.tone_crossover:.2f}",
            )
        elif saturation_active:
            message = localization.tr(
                "gizmo.saturation_pivot",
                value=f"{appearance_settings.saturation_pivot:.2f}",
            )
        elif active_control == "tone_crossover_width":
            message = localization.tr(
                "gizmo.appearance_gain",
                name=localization.tr("property.tone_crossover_width"),
                value=f"×{appearance_settings.tone_crossover_width:.2f}",
            )
        elif active_control == "linear_spreads":
            cr, yb = linear.spread
            message = localization.tr("gizmo.linear_spreads", cr=f"{cr:+.1f}", yb=f"{yb:+.1f}")
        else:
            value = getattr(appearance_settings, active_control)
            name = localization.tr("property." + active_control)
            if active_control in {"shadow_chroma", "highlight_chroma"}:
                message = localization.tr(
                    "gizmo.appearance_stops", name=name, value=f"{value:+.2f}",
                )
            else:
                message = localization.tr(
                    "gizmo.appearance_gain", name=name, value=f"×{value:.2f}",
                )
        _, panel_y, panel_width, _ = box["rect"]
        _text(message, left, panel_y + 26 * scale, 9 * scale,
              _PALETTE["text"], panel_width - 24 * scale)


def _draw_tone(box, state, key, linear, tone, appearance, selected, active_control):
    scale = box["scale"]
    model = _tone_model(tone)
    peak_j = _tone_peak_j(tone)
    histogram = None if state is None else state.tone_histogram
    _draw_appearance(box, state, key, peak_j, linear, appearance, active_control)
    _draw_tone_curve(box["curve"], model, histogram, selected, scale, peak_j)
    _slider(box["exposure"], "exposure", linear.exposure, scale, track=box["exposure_track"])
    _slider(box["fit"], "fit", tone.fit, scale, vertical=True, track=box["fit_track"])
    tx, ty, tw, _ = box["curve_title"]
    _text(localization.tr("gizmo.tone_curve"), tx, ty + 8 * scale,
          _PLOT_TITLE_SIZE * scale, _PALETTE["text"], tw)
    peak = box["peak"]
    _fill(peak, _PALETTE["header"])
    px, py, pw, _ = peak
    peak_value = localization.tr(f"tone.peak.{int(tone.peak_nits)}")
    label = localization.tr("gizmo.peak", value=peak_value) if pw >= 100 * scale else peak_value
    _text(label, px + 6 * scale, py + 8 * scale, 9 * scale, _PALETTE["text"], pw - 23 * scale)
    _lines(((px + pw - 15 * scale, py + 15 * scale), (px + pw - 11 * scale, py + 11 * scale),
            (px + pw - 11 * scale, py + 11 * scale), (px + pw - 7 * scale, py + 15 * scale)),
           _PALETTE["muted"], scale)


def _warp_slider(rect, label, value, limits, scale):
    x, y, width, height = rect
    low, high = limits
    size = min(9 * scale, height * .48)
    _text(label, x, y + height * .45, size, _PALETTE["text"], width - 32 * scale)
    _text(f"{value:.2f}", x + width, y + height * .45, size, _PALETTE["muted"],
          32 * scale, align=1.)
    rail = y + height * .18
    knob = x + width * (value - low) / (high - low)
    _lines(((x, rail), (x + width, rail)), _PALETTE["outline"], 2 * scale)
    _lines(((knob, rail - 2 * scale), (knob, rail + 2 * scale)), _PALETTE["orange"], 2 * scale)


def _draw_warp(box, state, key, warp, adaptance, tone, selection, anchor, family):
    rect, scale = box["scope"], box["scale"]
    x, y, side, _ = rect
    radius = side * .5
    center = (x + radius, y + radius)
    tone_index = None if selection == 4 else selection
    view = warp_geometry.web(warp, adaptance, tone)

    def screen(point):
        return center[0] + radius * point[0], center[1] + radius * point[1]

    def segments(pairs):
        return [screen(point) for pair in pairs for point in pair]

    _fill(rect, _PALETTE["plot"])
    _circle(center, radius, _PALETTE["outline"], scale, cache=("warp rim", rect))
    _lines(((x, center[1]), (x + side, center[1]), (center[0], y), (center[0], y + side)),
           _PALETTE["grid"], scale, cache=("warp axes", rect))
    if state is not None and state.warp is not None:
        _draw_trace(rect, state.warp[selection], (key, "warp"))
    _lines(segments(view.spokes), (*_PALETTE["reference"][:3], .43), .8 * scale)
    _lines(segments(view.edges), _PALETTE["orange"], scale)
    for point in view.reference:
        _lines(_target_corners(screen(point), 6 * scale, 2.5 * scale),
               _PALETTE["reference"], scale)
    for index, pair in enumerate(view.perpendicular_segments):
        color = _PALETTE["text" if index == anchor and family == "perpendicular" else "orange"]
        endpoints = [screen(point) for point in pair]
        strokes = endpoints.copy()
        r = 3.5 * scale
        for px, py in endpoints:
            diamond = ((px, py + r), (px + r, py), (px, py - r), (px - r, py))
            for start, end in zip(diamond, diamond[1:] + diamond[:1]):
                strokes.extend((start, end))
        _lines(strokes, color, scale)
    for index, corner in enumerate(view.corners):
        radial_color = _PALETTE["text" if index == anchor and family == "radial" else "orange"]
        _circle(screen(corner), 4 * scale, radial_color, 2 * scale)
    if tone_index is not None:
        _circle(screen(view.centers[tone_index]), 5 * scale, _PALETTE["C"], 2 * scale)
    for label, px, py in (("+a", center[0] + 4 * scale, y + side - 11 * scale),
                          ("−a", center[0] + 4 * scale, y + 3 * scale),
                          ("+b", x + 3 * scale, center[1] + 4 * scale),
                          ("−b", x + side - 14 * scale, center[1] + 4 * scale)):
        _text(label, px, py, 8 * scale, _PALETTE["muted"], 16 * scale)
    _text(localization.tr("scope.warp.title"), x, y - 20 * scale, 10 * scale,
          _PALETTE["text"], side)
    filters = ("shadows", "midtones", "white", "highlights", "all")
    for index, (button, band) in enumerate(zip(box["warp_tones"], filters)):
        bx, by, bw, bh = button
        label = localization.tr("scope.warp.filter_" + band)
        _fill(button, _PALETTE["blue" if index == selection else "header"])
        _text(label, bx + bw * .5, by + bh * .3, 9 * scale, _PALETTE["text"], bw, align=.5)
    if anchor is not None:
        label = localization.tr("scope.warp.anchor", angle=f"{ANCHOR_DEGREES[anchor]:g}")
        title_x, title_y, width, _ = box["warp_anchor_title"]
        _text(label, title_x, title_y, 9 * scale, _PALETTE["text"], width)
        for field, rail in box["warp_sliders"].items():
            _warp_slider(rail, localization.tr("property.warp_" + field),
                         warp.field(field)[anchor], FIELD_RANGES[field], scale)
    _warp_slider(box["warp_neutral_protection"], localization.tr("property.warp_neutral_protection"),
                 warp.neutral_protection, (.05, 1.), scale)


def _dashed_line(start, end, color, width, scale):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length <= 0.:
        return
    ux, uy = dx / length, dy / length
    positions = []
    offset = 0.
    while offset < length:
        stop = min(length, offset + 5 * scale)
        positions.extend(((start[0] + ux * offset, start[1] + uy * offset),
                          (start[0] + ux * stop, start[1] + uy * stop)))
        offset = stop + 3 * scale
    _lines(positions, color, width * scale)


def _output_color(name, alpha=1.):
    return (*_PALETTE[name[0].upper()][:3], alpha)


def _draw_output_guides(rect, space, settings, scale, active_control):
    alpha = 1. if settings.limit_to_gamut else .32
    guides = output_geometry.guides(rect, space, settings, scale)
    for guide in guides:
        guide_active = active_control in (guide.threshold.field, guide.limit.field)
        guide_color = _output_color(guide.name, (.9 if guide_active else .5) * alpha)
        guide_width = 1.8 if guide_active else 1.
        _lines((guide.origin, guide.boundary), guide_color, guide_width * scale)
        _dashed_line(guide.boundary, guide.end, guide_color, guide_width, scale)
        for tick in (guide.threshold, guide.limit):
            if math.dist(tick.anchor, tick.center) > .5 * scale:
                _lines((tick.anchor, tick.center), _output_color(guide.name, .5 * alpha),
                       scale)
    # A fanned tick can lie directly over another hue's guide near white.
    for guide in guides:
        for tick in (guide.threshold, guide.limit):
            highlighted = tick.field == active_control
            color = _output_color(guide.name, (1. if highlighted else .9) * alpha)
            # The dark outer stroke separates each tick from the density.
            _lines((tick.start, tick.end), (0., 0., 0., .95 * alpha), 4.5 * scale)
            _lines((tick.start, tick.end), color, (3. if highlighted else 1.8) * scale)


def _draw_output_values(box, settings, active_control, scale):
    enabled = settings.limit_to_gamut
    foreground = _PALETTE["text"] if enabled else _PALETTE["muted"]
    alpha = 1. if enabled else .4
    for field, label in box["output_headers"].items():
        x, y, width, height = label
        _text(localization.tr("scope.output." + field), x, y + 2 * scale,
              8 * scale, (*foreground[:3], alpha), width)
    for name in output_geometry.HUES:
        label = box["output_labels"][name]
        x, y, width, height = label
        color = _output_color(name, alpha)
        _text(name[0].upper(), x + 1 * scale, y + 2 * scale,
              10 * scale, color, width)
        for suffix in ("threshold", "limit"):
            field = name + "_" + suffix
            x, y, width, _ = box["output_values"][field]
            highlighted = enabled and active_control == field
            value = getattr(settings, field)
            text_width = _text(f"{value:.3f}", x, y + 2 * scale, 9 * scale,
                               color if highlighted else (*foreground[:3], alpha), width)
            if highlighted:
                underline_y = y + .5 * scale
                _lines(((x, underline_y), (x + text_width, underline_y)), color, scale)


def _draw_roll_off(box, settings, active_control, scale):
    rect = box["roll_off"]
    x, y, width, height = rect
    enabled = settings.limit_to_gamut
    alpha = 1. if enabled else .4
    color = _PALETTE["C"] if active_control == "roll_off" else _PALETTE["orange"]
    title = box["roll_off_title"]
    tx, ty, tw, _ = title
    _text(localization.tr("property.roll_off"), tx, ty + 2 * scale,
          9 * scale, (*_PALETTE["text"][:3], alpha), tw * .68)
    _text(f"{settings.roll_off:.3f}", tx + tw, ty + 2 * scale,
          9 * scale, (*color[:3], alpha), tw * .32, align=1.)
    track_y = y + height * .5
    start, end = (x, track_y), (x + width, track_y)
    thumb_x = x + width * output_geometry.roll_off_position(settings.roll_off)
    default_x = x + width * output_geometry.roll_off_position(OutputSettings.roll_off)
    _lines((start, end), (*_PALETTE["outline"][:3], alpha), 3 * scale)
    _lines(((x, track_y), (thumb_x, track_y)), (*color[:3], .9 * alpha), 2. * scale)
    # The short white notch marks the default 1.2 roll-off value.
    _lines(((default_x, y + 1 * scale), (default_x, y + height - 1 * scale)),
           (*_PALETTE["text"][:3], .8 * alpha), 1. * scale)
    thumb = 4 * scale if active_control == "roll_off" else 3 * scale
    _circle((thumb_x, track_y), thumb, (0., 0., 0., alpha), 2. * scale)
    _circle((thumb_x, track_y), thumb - .9 * scale, (*color[:3], alpha), scale)


def _draw_output(box, state, key, controls, active_control):
    space, settings, inspecting = controls
    scale = box["scale"]
    rect = box["output"]
    x, y, width, height = rect
    unit = width / output_scope.X_MAX
    tx, ty, tw, _ = box["output_title"]
    _text(localization.tr("scope.output.title"), tx, ty + 4 * scale,
          11 * scale, _PALETTE["text"], tw * .45)
    _text(space, tx + tw, ty + 4 * scale, 11 * scale,
          _PALETTE["text"], tw * .52, align=1.)
    _fill(rect, _PALETTE["output_plot"])
    grid = []
    tick_step = 2 if unit < 200 * scale else 1
    for index in range(10):
        offset = index * .1 * unit
        grid.extend(((x, y + offset), (x + width, y + offset)))
        if index < 9:
            x_offset = index * .1 * unit
            grid.extend(((x + x_offset, y), (x + x_offset, y + height)))
        if index % tick_step == 0:
            label = f"{index * .1:.1f}"
            _text(label, x - 4 * scale, y + offset - 3 * scale, 8 * scale,
                  _PALETTE["muted"], 17 * scale, align=1.)
            if index < 9:
                _text(label, x + index * .1 * unit, y - 12 * scale,
                      8 * scale, _PALETTE["muted"],
                      17 * scale, align=.5)
    _lines(grid, _PALETTE["grid"], scale, cache=("xy grid", rect))

    def screen(point):
        return x + point[0] * unit, y + point[1] * unit

    def outline(points, tint, thickness, cache):
        path = [screen(point) for point in points]
        path.append(path[0])
        _lines([p for pair in zip(path, path[1:]) for p in pair], _PALETTE[tint],
               thickness * scale, cache=cache)

    # Close the spectral locus with the line of purples.
    outline(output_scope.SPECTRAL_LOCUS, "reference", 1., ("xy locus", rect))
    trace = None if state is None else state.output
    if trace is not None:
        _draw_trace(rect, trace.rgba, (key, "output"))
        if trace.outside and state.status == "current":
            sx, sy, sw, _ = box["status"]
            _text(localization.tr("scope.output.outside", count=trace.outside),
                  sx, sy + 3 * scale, 9 * scale, _PALETTE["orange"], sw)
    primaries, white = color_linear.SPACES[space]
    outline(primaries, "orange", 1.5, ("xy gamut", rect, space))
    _draw_output_guides(rect, space, settings, scale, active_control)
    marker = output_geometry.marker_scale(rect, scale)
    _circle(screen(white), 4 * marker, _PALETTE["text"], 1.5 * scale)
    _draw_output_values(box, settings, active_control, scale)
    _draw_roll_off(box, settings, active_control, scale)
    for name, active in (("limit_to_gamut", settings.limit_to_gamut), ("affected_only", inspecting)):
        bx, by, bw, bh = box[name]
        _fill(box[name], _PALETTE["blue" if active else "header"])
        _text(localization.tr("property." + name), bx + bw * .5, by + bh * .3,
              10 * scale, _PALETTE["text"], bw - 8 * scale, align=.5)


def _draw_status(box, state):
    if state is not None and state.status == "current":
        return
    failed = state is not None and state.status in {"error", "unavailable"}
    title = localization.tr("scope.vectorscope.unavailable" if failed
                            else "scope.vectorscope.updating")
    if failed and state.error:
        title += "  " + state.error.splitlines()[0]
    x, y, width, _ = box["status"]
    scale = box["scale"]
    _text(title, x, y + 3 * scale, 9 * scale,
          _PALETTE["orange" if failed else "muted"], width)


def draw(region, box, state, key, stage, linear, tone, appearance, selected, active_control,
         warp=None, adaptance=None, warp_tone=4, warp_anchor=None, warp_family="radial",
         output=None, output_only=False):
    """Draw only the supplied view, with GPU state restored on exit."""
    import gpu
    from mathutils import Matrix

    blend, depth = gpu.state.blend_get(), gpu.state.depth_test_get()
    try:
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_test_set("NONE")
        with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
            gpu.matrix.load_identity()
            gpu.matrix.load_projection_matrix(Matrix((
                (2 / region.width, 0, 0, -1),
                (0, 2 / region.height, 0, -1),
                (0, 0, -1, 0), (0, 0, 0, 1),
            )))
            _draw_header(box, stage, output_only=output_only)
            if stage == "LINEAR":
                _draw_linear(box, state, key, linear)
            elif stage == "WARP":
                _draw_warp(box, state, key, warp, adaptance, tone, warp_tone, warp_anchor,
                           warp_family)
            elif stage == "OUTPUT":
                _draw_output(box, state, key, output, active_control)
            else:
                _draw_tone(box, state, key, linear, tone, appearance, selected, active_control)
            _draw_status(box, state)
    finally:
        gpu.state.blend_set(blend)
        gpu.state.depth_test_set(depth)


def release(key, *, appearance_only=False):
    _TEXTURES.pop((key, "appearance"), None)
    if not appearance_only:
        _TEXTURES.pop(key, None)
        _TEXTURES.pop((key, "warp"), None)
        _TEXTURES.pop((key, "output"), None)


def reset():
    _TEXTURES.clear()
    _BATCHES.clear()
    _tone_model.cache_clear()
    appearance_scope.rescale.cache_clear()


def close():
    reset()
    _SHADERS.clear()

