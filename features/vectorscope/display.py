"""GPU renderer for the Grade Gizmo."""

import math

import numpy as np

from ... import localization
from ...color_core import linear as color_linear
from ...kernel.settings import OutputSettings
from ...kernel.pg014_spec import HUES, LIMITS, TONING_NAMES
from ...kernel.tone_ui import TONE_EDITABLE_KNOTS, TONE_LEVEL_FIELDS
from ...kernel.warp6 import FIELD_RANGES
from . import (appearance_scope, distribution_geometry, geometry, output_geometry,
               output_scope, tone_geometry, warp_geometry, warp_scope)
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
        "outline": "575757", "grid": "404040", "text": "e6e6e6",
        "ivory": "fff6e3", "ink": "101010",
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
    _fill_polygon(_quad(*rect), color)


def _fill_polygon(points, color):
    from gpu_extras.batch import batch_for_shader
    shader = _shader("UNIFORM_COLOR")
    shader.bind()
    shader.uniform_float("color", color)
    key = ("fill", points)
    batch = _BATCHES.get(key)
    if batch is None:
        batch = batch_for_shader(shader, "TRI_FAN", {"pos": points})
        _remember_batch(key, batch)
    batch.draw(shader)


def _remember_batch(key, batch):
    _BATCHES[key] = batch
    # Keep a full Tone draw, including the legend's small filled shapes.
    while len(_BATCHES) > 64:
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
        if isinstance(points, np.ndarray):
            # Keep sampled curves in packed arrays all the way to the GPU.
            positions = np.zeros((len(points), 3), dtype=np.float32)
            positions[:, :2] = points
        else:
            positions = [(*point, 0.) for point in points]
        batch = batch_for_shader(shader, "LINES", {"pos": positions})
        if cache is not None:
            _remember_batch(cache, batch)
    batch.draw(shader)


def _circle(center, radius, color, width=1., *, cache=None, clip=None):
    cx, cy = center
    step = 4 if radius <= 8 else 1
    points = [(cx + radius * dx, cy + radius * dy) for dx, dy in _CIRCLE[::step]]
    segments = zip(points, points[1:])
    if clip is not None:
        segments = ((a, b) for a, b in segments if geometry.contains(clip, a) and geometry.contains(clip, b))
    _lines([p for segment in segments for p in segment], color, width, cache=cache)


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


def _exposure_slider(rect, value, scale):
    lo, hi = geometry.EXPOSURE_RANGE
    x, y, width, height = rect
    amounts = (value - lo) / (hi - lo)
    label = localization.tr("property.exposure")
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


def _draw_header(box, stage, *, output_only=False, stale=False):
    x, y, _, _ = box["header"]
    scale = box["scale"]
    _fill(box["rect"], _PALETTE["panel"])
    _fill(box["header"], _PALETTE["header"])
    tabs = (["output"] if output_only else
            [name for name in ("linear", "warp", "tone", "output")
             if name + "_tab" in box])
    # Reserve the same space on every frame, including when the clock is hidden.
    tab_x = box[tabs[0] + "_tab"][0]
    _text(localization.tr("gizmo.wordmark"), x + 12 * scale, y + 10 * scale,
          10 * scale, _PALETTE["text"], tab_x - x - 32 * scale)
    if stale:
        cx, cy = tab_x - 12 * scale, y + 16 * scale
        _circle((cx, cy), 5.5 * scale, _PALETTE["muted"], 1.3 * scale)
        _lines(((cx, cy + 3.5 * scale), (cx, cy), (cx, cy), (cx + 2.5 * scale, cy - scale)),
               _PALETTE["muted"], 1.3 * scale)
    for name in tabs:
        rect = box[name + "_tab"]
        active = stage == name.upper()
        if active:
            _fill(rect, _PALETTE["blue"])
        _text(localization.tr("panel." + name), rect[0] + 4 * scale, rect[1] + 6 * scale,
              9 * scale, _PALETTE["text" if active else "muted"], rect[2] - 8 * scale)
    x, y, width, height = box["reset_page"]
    cx, cy = x + width * .5, y + height * .5
    arc = [(cx + 5 * scale * math.cos(i * math.pi / 16),
            cy + 5 * scale * math.sin(i * math.pi / 16)) for i in range(12, -15, -1)]
    ax, ay = arc[0]
    stroke = [p for pair in zip(arc, arc[1:]) for p in pair]
    stroke.extend(((ax, ay + 3.5 * scale), (ax, ay), (ax, ay), (ax + 3.5 * scale, ay)))
    _lines(stroke, _PALETTE["text"], 1.4 * scale, cache=("reset page", x, y, scale))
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
    _exposure_slider(box["exposure"], linear.exposure, scale)


def _contrast_caps(points, color, scale):
    left, (x, y), right = points
    _lines((left, right, (x, y - 3 * scale), (x, y + 3 * scale)), _PALETTE["muted"], 1.2 * scale)
    # Two vertical capsule grips. Keep the entire original hit area.
    for cx, cy in (left, right):
        for radius, tint in ((3.5, _PALETTE["ink"]), (2.5, color)):
            _fill_polygon(tuple(
                (cx + dx * radius * scale, cy + (sign * 4 + dy * radius) * scale)
                for sign, arc in ((1, _CIRCLE[:49:6]), (-1, _CIRCLE[48::6]))
                for dx, dy in arc
            ), tint)


def _regional_icon(center, color, scale):
    """A miniature contour with two independent grips."""
    x, y = center
    a, b = (x - 2 * scale, y - 4 * scale), (x + 2 * scale, y + 4 * scale)
    _lines((a, b), color, scale)
    for point in (a, b):
        _circle(point, 2. * scale, color, 1.5 * scale)


def _floor_marker(center, color, scale):
    _circle(center, 4.5 * scale, _PALETTE["ink"], 7. * scale)
    _circle(center, 5.5 * scale, color, 2. * scale)


def _draw_tone_curve(rect, model, histogram, selected, scale, peak_j, active_control):
    x, y, width, height = rect
    _fill(rect, _PALETTE["plot"])
    if histogram is not None and (maximum := histogram.max()) > 0:
        from gpu_extras.batch import batch_for_shader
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
    _lines(((x, top), (right, top), (right, top), (right, y),
            (right, y), (x, y), (x, y), (x, top)), _PALETTE["outline"], scale,
           cache=("curve outline", rect))
    identity = []
    for index in range(0, 36, 2):
        for tick in (index, index + 1):
            level = peak_j * tick / 36
            identity.append(_curve_point(rect, level, level, peak_j))
    _lines(identity, _PALETTE["reference"], scale, cache=("curve identity", rect))
    curves = tone_geometry.segments(rect, model.settings)
    strokes = np.stack((curves[:, :-1], curves[:, 1:]), axis=2)
    _lines(strokes.reshape(-1, 2), _PALETTE["orange"], 1.6 * scale)
    floor = tone_geometry.black_point(rect, model.settings.merged_black_level)
    if active_control == "toe_lift_ev":
        _lines(strokes[:2].reshape(-1, 2), _PALETTE["text"], 2.4 * scale)
    if active_control in {"toe_lift_ev", "merged_black_level"}:
        _lines(tone_geometry.tangent(rect, floor, tone_geometry.initial_slope(model), 2. * scale),
               _PALETTE["ivory"], 1.6 * scale)
    _floor_marker(floor, _PALETTE["orange" if active_control == "merged_black_level" else "ivory"], scale)
    sources, targets = _tone_anchor_levels(model)
    for index, (source_j, target_j) in enumerate(zip(sources, targets, strict=True)):
        hovered = tone_geometry.KNOT_FIELDS[index][0] == active_control
        color = _PALETTE["text" if hovered else ("orange" if index == selected else "ivory")]
        center = _curve_point(rect, source_j, target_j, peak_j)
        if index in (1, 2):
            tangent = tone_geometry.tangent(rect, center, model.slopes[index + 1], scale)
            _lines(tangent, _PALETTE["ink"], 4 * scale)
            _lines(tangent, color, (2. if hovered else 1.4) * scale)
        if index == 0:
            # A diamond on the arc is a grab cue rather than a movable knot.
            cx, cy = center
            for size, tint in ((6., _PALETTE["ink"]), (4., color)):
                r = size * scale
                _fill_polygon(((cx-r, cy), (cx, cy+r), (cx+r, cy), (cx, cy-r)), tint)
        elif index == 2:
            # A square distinguishes the slope-only reference white.
            r = 4 * scale
            x0, y0 = center[0] - r, center[1] - r
            x1, y1 = center[0] + r, center[1] + r
            _fill((x0, y0, 2 * r, 2 * r), _PALETTE["ink"])
            _lines(((x0, y0), (x1, y0), (x1, y0), (x1, y1),
                    (x1, y1), (x0, y1), (x0, y1), (x0, y0)), color, 1.6 * scale)
        else:
            _circle(center, 3 * scale, _PALETTE["ink"], 5 * scale)
            _circle(center, 4 * scale, color, 2 * scale)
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


def _draw_regional_contours(rect, scale, appearance, active_control):
    curves = distribution_geometry.regional_contours(rect, appearance)
    key = (rect, appearance)
    ivory = _PALETTE["ivory"][:3]
    if active_control in distribution_geometry.REGIONAL_HANDLES:
        # The dashed baselines include both global saturation controls.
        marks = distribution_geometry.contrast_samples(rect, appearance)
        _, bottom, _, height = rect
        count = max(1, round(height / (8 * scale)))
        dashes = ((x, bottom + height * i / (2 * count))
                  for x, _ in marks for i in range(2 * count))
        _lines(dashes, (*ivory, .40), scale, cache=("regional zero", rect, marks, count))
        sides = curves[::2]
        strokes = np.stack((sides[:, :-1], sides[:, 1:]), axis=2)
        _lines(strokes.reshape(-1, 2), (*ivory, .62), 1.2 * scale, cache=("regional sides", key))

    stroke = np.stack((curves[1, :-1], curves[1, 1:]), axis=1).reshape(-1, 2)
    _lines(stroke, (*_PALETTE["ink"][:3], .6), 3.5 * scale, cache=("regional center", key))
    _lines(stroke, (*ivory, .85), 1.4 * scale, cache=("regional center", key))
    for field, point in distribution_geometry.regional_handles(rect, appearance).items():
        active = active_control == field
        tint = _PALETTE["orange" if active else "ivory"]
        _circle(point, 3.5 * scale, _PALETTE["ink"], 5.5 * scale)
        _circle(point, (5. if active else 4.) * scale, tint, 2 * scale)
        if active:
            cx, cy = point
            for sign in (-1, 1):
                d = sign * scale
                tip = (cx + 12 * d, cy)
                if rect[0] <= tip[0] <= rect[0] + rect[2]:
                    _lines(((cx + 9 * d, cy + 3 * scale), tip, tip,
                            (cx + 9 * d, cy - 3 * scale)), tint, 2 * scale)


def _draw_appearance(box, state, key, tone, appearance_settings, active_control):
    import gpu

    rect, scale = box["appearance"], box["scale"]
    peak_j = _tone_peak_j(tone)
    x, y, width, height = rect
    top, right = y + height, x + width
    left = box["rect"][0] + 12 * scale
    column_width = box["curve_title"][0] - left - 8 * scale
    compact = width < 124 * scale
    distribution = None if state is None else state.appearance
    status = None if state is None else state.appearance_status
    _fill(rect, _PALETTE["plot"])

    guide = []
    for index, value in enumerate((0., *distribution_geometry.SAMPLES, math.inf)):
        px = x + index * .25 * width
        if 0 < index < 4:
            guide.extend(((px, y), (px, top)))
        if not compact or index % 2 == 0:
            alignment = 0. if index == 0 else 1. if index == 4 else .5
            label = "∞" if index == 4 else f"{value:.4g}"
            _text(label, px, y - 13 * scale, 8 * scale, _PALETTE["muted"],
                  width / (2 if compact else 4), align=alignment)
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

    # Drawing text can disable blending. Restore it for the faint guides.
    blend = gpu.state.blend_get()
    try:
        gpu.state.blend_set("ALPHA")
        _draw_regional_contours(rect, scale, appearance_settings, active_control)
    finally:
        gpu.state.blend_set(blend)
    _lines(((x, y), (x, top), (x, y), (right, y), (x, top), (right, top),
            (right, top), (right, y)), _PALETTE["outline"], scale,
           cache=("appearance outline", rect))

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
          left, top + 24 * scale, 8 * scale, _PALETTE["muted"], 58 * scale)
    _text(localization.tr("scope.appearance.axis_saturation"),
          x + width * .5, y - 24 * scale, 8 * scale, _PALETTE["muted"],
          width, align=.5)
    title_y = box["curve_title"][1] + 8 * scale
    _text(localization.tr("scope.appearance.title"), left, title_y, _PLOT_TITLE_SIZE * scale,
          _PALETTE["text"], column_width)
    if status in {"bake", "unavailable", "error"}:
        status_id = "bake" if status == "bake" else "unavailable"
        _text(localization.tr("scope.appearance." + status_id), x + width * .5,
              y + height * .5 - 3 * scale, 8 * scale,
              _PALETTE["orange" if status_id == "unavailable" else "text"],
              width - 4 * scale, align=.5)
        if status_id == "unavailable" and state is not None and state.appearance_error and not compact:
            _text(state.appearance_error.splitlines()[0], x + width * .5,
                  y + height * .5 - 15 * scale, 8 * scale,
                  _PALETTE["muted"], width - 4 * scale, align=.5)

    caps = distribution_geometry.contrast_handles(rect, appearance_settings, scale)
    active = active_control in distribution_geometry.CONTRAST_HANDLES
    tint = _PALETTE["orange" if active else "ivory"]
    _contrast_caps(caps, tint, scale)


def _tone_readout(mode, linear, tone, appearance, *, compact=False):
    tr = localization.tr
    if mode == "toe_lift_ev":
        value = tone.toe_lift_ev
        label = tr("gizmo.toe_lift_ev" if compact else "property.toe_lift_ev")
        limit = min(abs(value - v) for v in tone_geometry.toe_limits(tone)) < 1.e-5
        return f"↕ {label}  {value:+.2f}" + (" · " + tr("gizmo.limit") if limit else "")
    if mode in tone_geometry.KNOTS:
        fields = tone_geometry.KNOTS[mode]
        labels = []
        for field in fields:
            if field in TONE_LEVEL_FIELDS:
                value = tone.input_ev[TONE_LEVEL_FIELDS.index(field)]
                prefix = "gizmo." if compact and len(fields) == 2 else "property."
                labels.append(f"↔ {tr(prefix + field)}  {value:+.2f}")
            else:
                labels.append(f"↕ {tr('property.' + field)}  {getattr(tone, field):+.2f}")
        return "    ".join(labels)
    if mode in distribution_geometry.CONTRAST_HANDLES:
        return f"{tr('property.saturation_contrast')}  {appearance.saturation_contrast:.3f}×"
    if mode in distribution_geometry.REGIONAL_HANDLES or mode == "saturation_stops":
        return tr("gizmo.stops", name=tr("property." + mode), value=f"{getattr(appearance, mode):+.3f}")
    if mode == "exposure":
        return f"{tr('property.exposure')}  {linear.exposure:+.2f} EV"
    if mode == "merged_black_level":
        return f"{tr('property.merged_black_level')}  {tone.merged_black_level:.3f} J"
    return None


def _draw_tone_legend(rect, scale):
    """Fit the translated key to the readout row using Blender's font metrics."""
    import blf
    x, y, width, height = rect
    size = round(9 * scale)
    blf.size(0, size)
    tr = localization.tr
    icon_widths = (24 * scale, 10 * scale, 18 * scale)
    padding = 5 * scale
    gap = 13 * scale
    for contrast_key, regions_key in (("property.saturation_contrast", "gizmo.regional_saturation"),
                                      ("gizmo.saturation_contrast", "gizmo.regional")):
        labels = (tr(contrast_key), tr(regions_key), tr("property.merged_black_level"))
        widths = tuple(blf.dimensions(0, label)[0] for label in labels)
        total = sum(widths) + sum(icon_widths) + 3 * padding + 2 * gap
        if total <= width:
            break
    x += (width - total) / 2
    cy = y + height / 2
    centers = []
    for w, label, text_width in zip(icon_widths, labels, widths, strict=True):
        centers.append((x + w / 2, cy))
        x += w + padding
        _text(label, x, cy - 3.5 * scale, size, _PALETTE["text"], text_width)
        x += text_width + gap
    pivot, regional, black = centers
    tint = _PALETTE["ivory"]
    span = 8 * scale
    _contrast_caps(((pivot[0] - span, cy), pivot, (pivot[0] + span, cy)), tint, .6 * scale)
    _regional_icon(regional, tint, scale)
    _floor_marker(black, tint, .6 * scale)


def _draw_tone(box, state, key, linear, tone, appearance, selected, active_control):
    scale = box["scale"]
    model = _tone_model(tone)
    peak_j = _tone_peak_j(tone)
    histogram = None if state is None else state.tone_histogram
    _draw_appearance(box, state, key, tone, appearance, active_control)
    _draw_tone_curve(box["curve"], model, histogram, selected, scale, peak_j,
                     active_control)
    tx, ty, tw, _ = box["curve_title"]
    _text(localization.tr("gizmo.tone_curve"), tx, ty + 8 * scale,
          _PLOT_TITLE_SIZE * scale, _PALETTE["text"], tw - 44 * scale)
    if selected in TONE_EDITABLE_KNOTS:
        value = f"{tone.input_ev[TONE_EDITABLE_KNOTS.index(selected)]:+.2f} EV"
    else:
        value = f"{2.**tone.white_contrast:.2f}×"
    _text(value, tx + tw, ty + 8 * scale,
          9 * scale, _PALETTE["orange"], 58 * scale, align=1.)
    x, y, width, _ = box["tone_readout"]
    compact = width < 340 * scale
    label = _tone_readout(active_control, linear, tone, appearance, compact=compact)
    if label is None:
        _draw_tone_legend(box["tone_readout"], scale)
    else:
        size = (9 if compact else 10) * scale
        _text(label, x + .5 * width, y, size, _PALETTE["text"], width, align=.5)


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


_RING_COLORS = ("B", "B", "C", "ivory", "ivory")


def _draw_warp(box, state, key, warp, toning, anchor, family, *, active_ring=None, ring_held=False):
    rect, scale = box["scope"], box["scale"]
    x, y, side, _ = rect
    radius = side * .5
    center = (x + radius, y + radius)
    view = warp_geometry.web(warp, toning)

    def screen(point):
        return center[0] + radius * point[0], center[1] + radius * point[1]

    def segments(pairs):
        return [screen(point) for pair in pairs for point in pair]

    _fill(rect, _PALETTE["plot"])
    _circle(center, radius, _PALETTE["outline"], scale, cache=("warp rim", rect))
    _lines(((x, center[1]), (x + side, center[1]), (center[0], y), (center[0], y + side)),
           _PALETTE["grid"], scale, cache=("warp axes", rect))
    if state is not None and state.warp is not None:
        if isinstance(state.warp, warp_scope.Preview):
            trace = state.warp.ring if ring_held else state.warp.disk
        else:
            trace = state.warp[active_ring] if ring_held else state.warp[-1]
        _draw_trace(rect, trace, (key, "warp"))
    _lines(segments(view.spokes), (*_PALETTE["reference"][:3], .43), .8 * scale)
    _lines(segments(view.edges), _PALETTE["orange"], scale)
    for point in view.reference:
        _lines(_target_corners(screen(point), 6 * scale, 2.5 * scale),
               _PALETTE["reference"], scale)
    radii = warp_geometry.ring_radii(side, scale)
    for index, point in enumerate(view.centers):
        if index != active_ring:
            color = _PALETTE[_RING_COLORS[index]]
            if ring_held:
                color = (*color[:3], .3)
            _circle(screen(point), radii[index], color, 1.4 * scale, clip=rect)
    if active_ring is not None:
        point = screen(view.centers[active_ring])
        color = _PALETTE[_RING_COLORS[active_ring]]
        _circle(point, radii[active_ring], _PALETTE["ink"], 4 * scale, clip=rect)
        _circle(point, radii[active_ring], color, 2.4 * scale, clip=rect)
    for index, point in enumerate(view.midpoints):
        color = _PALETTE["text" if index == anchor and family == "midpoint" else "orange"]
        px, py = screen(point)
        r = 3.5 * scale
        diamond = ((px, py + r), (px + r, py), (px, py - r), (px - r, py))
        _lines([v for pair in zip(diamond, diamond[1:] + diamond[:1]) for v in pair],
               color, scale)
    for index, corner in enumerate(view.corners):
        radial_color = _PALETTE["text" if index == anchor and family == "radial" else "orange"]
        _circle(screen(corner), 4 * scale, radial_color, 2 * scale)
    for label, px, py in (("+a", center[0] + 4 * scale, y + side - 11 * scale),
                          ("−a", center[0] + 4 * scale, y + 3 * scale),
                          ("+b", x + 3 * scale, center[1] + 4 * scale),
                          ("−b", x + side - 14 * scale, center[1] + 4 * scale)):
        _text(label, px, py, 8 * scale, _PALETTE["muted"], 16 * scale)
    _text(localization.tr("scope.warp.title"), x, y - 20 * scale, 10 * scale,
          _PALETTE["text"], side)
    title_x, title_y, width, _ = box["warp_anchor_title"]
    if active_ring is not None:
        label = localization.tr("tone." + TONING_NAMES[active_ring])
        _text(label, title_x + width, title_y, 9 * scale, _PALETTE[_RING_COLORS[active_ring]],
              width * .5, align=1.)
        width = width * .5 - 3 * scale
    if anchor is not None:
        label = localization.tr("hue." + HUES[anchor])
        if family == "midpoint":
            label += "–" + localization.tr("hue." + HUES[(anchor + 1) % 6])
        _text(label, title_x, title_y, 9 * scale, _PALETTE["text"], width)
        for field, rail in box["warp_sliders"].items():
            _warp_slider(rail, localization.tr("property.warp_" + field),
                         warp.field(field)[anchor], FIELD_RANGES[field], scale)
    _warp_slider(box["warp_neutral_protection"], localization.tr("property.warp_neutral_protection"),
                 warp.neutral_protection, LIMITS["warp_neutral_protection"], scale)


def _draw_output_controls(box, settings, active_control, scale):
    for field, (x, y, width, height) in box["output_sliders"].items():
        active = settings.compression_enabled and active_control == field
        color = _PALETTE["C" if active else "orange" if settings.compression_enabled else "outline"]
        label_color = _PALETTE["text" if settings.compression_enabled else "muted"]
        value = getattr(settings, field)
        label = localization.tr(("gizmo." if width < 160 * scale else "property.") + field)
        _text(label, x, y + height * .52, 9 * scale, label_color, width - 44 * scale)
        _text(f"{value:.3f}", x + width, y + height * .52, 9 * scale, color,
              44 * scale, align=1.)
        rail_y = y + height * .25
        thumb = x + width * output_geometry.position(field, value)
        default = x + width * output_geometry.position(field, getattr(OutputSettings, field))
        _lines(((x, rail_y), (x + width, rail_y)), _PALETTE["outline"], 3 * scale)
        _lines(((default, rail_y), (thumb, rail_y)), color, 2 * scale)
        _lines(((default, rail_y - 4 * scale), (default, rail_y + 4 * scale)),
               label_color, scale)
        _circle((thumb, rail_y), (4. if active else 3.) * scale, color, 2 * scale)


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
    marker = min(scale, width / 128.)
    _circle(screen(white), 4 * marker, _PALETTE["text"], 1.5 * scale)
    _draw_output_controls(box, settings, active_control, scale)
    for name in output_geometry.BUTTONS:
        active = inspecting if name == "affected_only" else getattr(settings, name)
        bx, by, bw, bh = box[name]
        _fill(box[name], _PALETTE["blue" if active else "header"])
        label = "gizmo.compression_enabled" if name == "compression_enabled" else "property." + name
        _text(localization.tr(label), bx + bw * .5, by + bh * .3,
              10 * scale, _PALETTE["text"], bw - 8 * scale, align=.5)


def _stale_preview(state):
    if state is None:
        return False
    if state.appearance is not None and state.appearance_status in {"updating", "retained", "preview"}:
        return True
    plots = (state.rgba, state.tone_histogram, state.warp, state.output)
    return state.status in {"updating", "preview"} and any(plot is not None for plot in plots)


def _draw_status(box, state):
    if state is None or state.status not in {"error", "unavailable"}:
        return
    title = localization.tr("scope.vectorscope.unavailable")
    if state.error:
        title += "  " + state.error.splitlines()[0]
    x, y, width, _ = box["status"]
    scale = box["scale"]
    _text(title, x, y + 3 * scale, 9 * scale, _PALETTE["orange"], width)


def draw(region, box, state, key, stage, linear, tone, appearance, selected, active_control,
         warp=None, toning=None, warp_anchor=None, warp_family="radial", *,
         active_ring=None, ring_held=False, output=None, output_only=False):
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
            _draw_header(box, stage, output_only=output_only, stale=_stale_preview(state))
            if stage == "LINEAR":
                _draw_linear(box, state, key, linear)
            elif stage == "WARP":
                # Drawing the header text can disable blending for the Toning rings.
                gpu.state.blend_set("ALPHA")
                _draw_warp(box, state, key, warp, toning, warp_anchor, warp_family,
                           active_ring=active_ring, ring_held=ring_held)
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
    tone_geometry.segments.cache_clear()
    distribution_geometry.regional_contours.cache_clear()
    appearance_scope.rescale.cache_clear()


def close():
    reset()
    _SHADERS.clear()

