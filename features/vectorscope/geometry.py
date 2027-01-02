"""Pure layout and vectorscope handle geometry for the Grade Gizmo.

Drawing and pointer handling consume these values so the visual and input
domains cannot drift apart when the editor is resized or scaled.
"""

from functools import lru_cache
import math

from ...kernel.prepare import black_level, prepare_tone
from ...kernel.spec import LIMITS
from ...kernel.warp6 import FIELD_RANGES
from ...kernel.settings import OUTPUT_LIMITS
from . import output_scope
from .tone_scope import peak_j as tone_peak_j
from .analysis import CHROMA_LIMIT, color_bar_targets


_TARGETS = {label: (cb, cr) for label, cb, cr in color_bar_targets()}
HANDLE_AXES = {"R": "cr", "C": "cr", "B": "yb", "Y": "yb"}
# Each rail rises toward a brighter endpoint. Positive Balance darkens red or blue.
BALANCE_SIGNS = {"R": -1., "C": 1., "B": -1., "Y": 1.}
EXPOSURE_RANGE = LIMITS["exposure"]
BALANCE_RANGE = (-2., 2.)
DEFAULT_LINEAR_SIZE = 300.
DEFAULT_WARP_SIZE = 340.
DEFAULT_TONE_SIZE = (580., 388.)
DEFAULT_OUTPUT_SIZE = (560., 500.)
MIN_LINEAR_SIZE = 160.
MAX_LINEAR_SIZE = 900.
MIN_TONE_SIZE = (280., 232.)
MAX_TONE_SIZE = (1200., 900.)
_RESIZE_GRIP = 8.
_LINEAR_HANDLE_HIT_RADIUS = 7.
_BALANCE_RAIL_WIDTH = 12.
_BALANCE_RAIL_HEIGHT = 80.


def _rect(x, y, width, height):
    return (float(x), float(y), float(width), float(height))


def contains(rect, point):
    """Return whether a point is inside an inclusive rectangle."""
    x, y, width, height = rect
    return x <= point[0] <= x + width and y <= point[1] <= y + height


def _scope_point(rect, cb, cr):
    x, y, side, _ = rect
    radius = side * 0.5
    return (x + radius + cb / CHROMA_LIMIT * radius,
            y + radius + cr / CHROMA_LIMIT * radius)


def scope_targets(rect):
    """Return the six fixed 75% Rec.709 target positions in screen pixels."""
    return {label: _scope_point(rect, cb, cr)
            for label, (cb, cr) in _TARGETS.items()}


@lru_cache(maxsize=4)
def tone_model(tone):
    return prepare_tone(tone)


def curve_point(rect, source, target, peak_j):
    x, y, width, height = rect
    return (x + min(1., max(0., source / peak_j)) * width,
            y + min(1., max(0., target / peak_j)) * height)


def tone_anchor_levels(model):
    # The Toe cue sits on the editable arc. The low knot itself can be
    # indistinguishable from black at the default zoom.
    source = model.source[1:].copy()
    source[0] = .45 * source[1]
    target = black_level(model.remap(100. * source), model.settings.merged_black_level)
    return source, target / 100.


def layout(stage, width, height, scale=1.0, position=(24.0, 24.0), size=None):
    """Build the DPI-scaled Gizmo geometry for a Node Editor region.

    ``position`` is the lower-left logical panel position. The panel is
    clamped to the available region while keeping the caller's requested
    bottom-left origin whenever there is enough space.
    """
    if stage not in ("LINEAR", "WARP", "TONE", "OUTPUT"):
        raise ValueError("Unknown Gizmo stage")
    width, height, scale = float(width), float(height), float(scale)
    if width <= 0 or height <= 0 or scale <= 0:
        return None
    available_width = width - 24 * scale
    available_height = height - 24 * scale
    # All stages must fit before any can offer the stage switch.
    if available_width < 280 * scale or available_height < 232 * scale:
        return None
    if stage in {"LINEAR", "WARP"}:
        default_side = DEFAULT_LINEAR_SIZE if stage == "LINEAR" else DEFAULT_WARP_SIZE
        requested_side = default_side if size is None else float(size)
        width_reserve = 168. if stage == "LINEAR" else 184.
        max_side = min(MAX_LINEAR_SIZE * scale, available_width - width_reserve * scale,
                       available_height - 120 * scale)
        side = min(max_side, max(MIN_LINEAR_SIZE * scale, requested_side * scale))
        panel_width = side + width_reserve * scale
        panel_height = side + 120 * scale
    else:
        default_size = DEFAULT_TONE_SIZE if stage == "TONE" else DEFAULT_OUTPUT_SIZE
        requested_size = default_size if size is None else tuple(map(float, size))
        panel_width = min(max(MIN_TONE_SIZE[0], requested_size[0]) * scale,
                          MAX_TONE_SIZE[0] * scale, available_width)
        panel_height = min(max(MIN_TONE_SIZE[1], requested_size[1]) * scale,
                           MAX_TONE_SIZE[1] * scale, available_height)
    px, py = (float(value) * scale for value in position)
    px = max(12.0 * scale, min(px, width - panel_width - 12.0 * scale))
    py = max(12.0 * scale, min(py, height - panel_height - 12.0 * scale))
    header_height = 32.0 * scale
    inner_x = px + 12 * scale
    inner_width = panel_width - 24 * scale
    # Reserve the full wordmark and preview clock when they fit. On narrow panels keep all
    # four tabs clear of the close button and let the wordmark shorten.
    tab_x = px + min(148 * scale, panel_width - 235 * scale)
    result = {
        "rect": _rect(px, py, panel_width, panel_height),
        "bounds": _rect(12 * scale, 12 * scale, available_width, available_height),
        "size": (side / scale if stage in {"LINEAR", "WARP"}
                 else (panel_width / scale, panel_height / scale)),
        "header": _rect(px, py + panel_height - header_height,
                         panel_width, header_height),
        "reset_page": _rect(px + panel_width - 53.0 * scale,
                            py + panel_height - 27.0 * scale,
                            22.0 * scale, 22.0 * scale),
        "close": _rect(px + panel_width - 28.0 * scale,
                        py + panel_height - 27.0 * scale,
                        22.0 * scale, 22.0 * scale),
        "linear_tab": _rect(tab_x,
                            py + panel_height - 27.0 * scale,
                            42.0 * scale, 22.0 * scale),
        "warp_tab": _rect(tab_x + 45.0 * scale,
                          py + panel_height - 27.0 * scale,
                          38.0 * scale, 22.0 * scale),
        "tone_tab": _rect(tab_x + 86.0 * scale,
                          py + panel_height - 27.0 * scale,
                          42.0 * scale, 22.0 * scale),
        "output_tab": _rect(tab_x + 131.0 * scale,
                            py + panel_height - 27.0 * scale,
                            46.0 * scale, 22.0 * scale),
        "scale": scale,
        "status": _rect(inner_x, py + 5 * scale, inner_width, 20 * scale),
    }
    if stage in {"LINEAR", "WARP"}:
        scope_x = px + (84 if stage == "LINEAR" else 24) * scale
        scope_y = py + 72 * scale
        result.update({
            "scope": _rect(scope_x, scope_y, side, side),
        })
        if stage == "LINEAR":
            result["exposure"] = _rect(inner_x, scope_y, 62 * scale, side)
        else:
            controls_x = scope_x + side + 12 * scale
            controls_width = max(0., px + panel_width - 12 * scale - controls_x)
            row_top = scope_y + side - 18 * scale
            rows = len(FIELD_RANGES) + 1
            row_height = min(36 * scale, (row_top - py - 27 * scale) / rows)
            result.update({
                "warp_controls": _rect(controls_x, scope_y, controls_width, side),
                "warp_anchor_title": _rect(controls_x, row_top, controls_width, 14 * scale),
                "warp_sliders": {
                    field: _rect(controls_x, row_top - (index + 1) * row_height,
                                 controls_width, row_height)
                    for index, field in enumerate(FIELD_RANGES)
                },
                "warp_neutral_protection": _rect(controls_x, row_top - rows * row_height,
                                                 controls_width, row_height),
            })
    elif stage == "OUTPUT":
        # Reserve a permanent control column and keep the chromaticity axes
        # at one physical scale. The same layout contracts down to the panel
        # minimum without letting the table cover the diagram.
        column_width = min(320 * scale, max(122 * scale, inner_width * .38))
        column_gap = 12 * scale
        left_width = inner_width - column_width - column_gap
        chart_left = inner_x + 24 * scale
        chart_width = max(0., left_width - 26 * scale)
        chart_bottom = py + 43 * scale
        chart_top = py + panel_height - 68 * scale
        chart_height = max(0., chart_top - chart_bottom)
        unit = min(chart_width / output_scope.X_MAX,
                   chart_height / output_scope.Y_MAX)
        plot_width = unit * output_scope.X_MAX
        plot_height = unit * output_scope.Y_MAX
        column_x = inner_x + inner_width - column_width
        # Shrink the controls together on short panels. Reserve room below the
        # histogram for its tick labels and below both columns for the readout.
        stretch = min(1., (panel_height / scale - MIN_TONE_SIZE[1]) / 228.)
        gap = (2 + 6 * stretch) * scale
        button_height = (16 + 8 * stretch) * scale
        row_height = (20 + 24 * stretch) * scale
        sliders_height = len(OUTPUT_LIMITS) * row_height
        top = py + panel_height - 56 * scale
        controls_height = 3 * button_height + sliders_height + 4 * gap + 12 * scale
        histogram_height = min(1.25 * column_width, top - py - 26 * scale - controls_height)
        histogram_y = top - histogram_height
        compression_y = histogram_y - 12 * scale - gap - button_height
        row_top = compression_y - gap
        clip_y = row_top - sliders_height - gap - button_height
        result.update({
            "output": _rect(chart_left + (chart_width - plot_width) * .5,
                            chart_bottom + (chart_height - plot_height) * .5,
                            plot_width, plot_height),
            "output_title": _rect(inner_x, py + panel_height - 53 * scale,
                                  left_width, 18 * scale),
            "output_histogram": _rect(column_x, histogram_y, column_width, histogram_height),
            "compression_enabled": _rect(column_x, compression_y, column_width, button_height),
            "output_sliders": {
                field: _rect(column_x, row_top - (index + 1) * row_height,
                             column_width, row_height)
                for index, field in enumerate(OUTPUT_LIMITS)
            },
            "clip_negative": _rect(column_x, clip_y, column_width, button_height),
            "affected_only": _rect(column_x, clip_y - button_height - gap,
                                   column_width, button_height),
        })
    else:
        # Keep the outer Saturation Contrast cap clear of the curve's y-axis labels.
        appearance_x = inner_x + 26 * scale
        gap = 34 * scale
        inner_right = inner_x + inner_width
        curve_right = inner_right - 6 * scale
        plot_width = curve_right - appearance_x - gap
        plot_height = panel_height - 150 * scale
        side = min(.55 * plot_width, plot_height)
        curve_x = curve_right - side
        curve_y = py + 64 * scale + .5 * (plot_height - side)
        tone_x = curve_x - 22 * scale
        title_y = curve_y + side + 28 * scale
        result.update({
            "appearance": _rect(appearance_x, curve_y, plot_width - side, side),
            "curve": _rect(curve_x, curve_y, side, side),
            "curve_title": _rect(tone_x, title_y, inner_right - tone_x, 24 * scale),
            "tone_readout": _rect(inner_x, curve_y - 39 * scale, inner_width, 13 * scale),
        })
    grip = _RESIZE_GRIP * scale
    x, y, panel_width, panel_height = result["rect"]
    result["resize_grips"] = {
        "w": _rect(x, y + grip, grip, panel_height - 2 * grip),
        "e": _rect(x + panel_width - grip, y + grip, grip, panel_height - 2 * grip),
        "s": _rect(x + grip, y, panel_width - 2 * grip, grip),
        "n": _rect(x + grip, y + panel_height - grip, panel_width - 2 * grip, grip),
        "sw": _rect(x, y, grip, grip),
        "se": _rect(x + panel_width - grip, y, grip, grip),
        "nw": _rect(x, y + panel_height - grip, grip, grip),
        "ne": _rect(x + panel_width - grip, y + panel_height - grip, grip, grip),
    }
    return result


def _resize_axis(origin, extent, limit, delta, low, high):
    lo, hi = limit
    before, after = max(0., origin - lo), max(0., hi - origin - extent)
    if low:
        return -delta, before, 1.
    if high:
        return delta, after, 0.
    return None, before + after, .5


def resize(stage, rect, bounds, handle, dx, dy, scale):
    """Keep the opposite edge fixed and stay inside the editor region."""
    x, y, width, height = (value / scale for value in rect)
    bx, by, bw, bh = (value / scale for value in bounds)
    horizontal, room_x, anchor_x = _resize_axis(
        x, width, (bx, bx + bw), dx / scale, "w" in handle, "e" in handle)
    vertical, room_y, anchor_y = _resize_axis(
        y, height, (by, by + bh), dy / scale, "s" in handle, "n" in handle)
    if stage in {"LINEAR", "WARP"}:
        side = width - (168 if stage == "LINEAR" else 184)
        changes = [value for value in (horizontal, vertical) if value is not None]
        delta = min(sum(changes) / len(changes), room_x, room_y)
        size = min(MAX_LINEAR_SIZE, max(min(MIN_LINEAR_SIZE, side), side + delta))
        dw = dh = size - side
    elif stage in {"TONE", "OUTPUT"}:
        size = tuple(min(hi, max(lo, extent + min(delta or 0., room)))
                     for lo, hi, extent, delta, room in zip(
                         MIN_TONE_SIZE, MAX_TONE_SIZE, (width, height),
                         (horizontal, vertical), (room_x, room_y)))
        dw, dh = size[0] - width, size[1] - height
    else:
        raise ValueError("Unknown Gizmo stage")
    x = max(bx, min(x - dw * anchor_x, bx + bw - width - dw))
    y = max(by, min(y - dh * anchor_y, by + bh - height - dh))
    return (x, y), size


def _handle_polar(rect, label, spread, heading):
    cb, cr = _TARGETS[label]
    base_radius = math.hypot(cb, cr) / CHROMA_LIMIT * rect[2] * .5
    radius = base_radius * (1 + spread / 100)
    angle = math.atan2(cr, cb) + math.radians(heading)
    return base_radius, radius, angle


def _clip_to_circle(center, point, radius):
    dx, dy = point[0] - center[0], point[1] - center[1]
    distance = math.hypot(dx, dy)
    if distance <= radius or distance == 0:
        return point
    factor = radius / distance
    return center[0] + dx * factor, center[1] + dy * factor


def _separate_handles(rect, positions, scale):
    """Keep colliding color handles distinguishable without leaving the scope."""
    radius = rect[2] * .5
    center = (rect[0] + radius, rect[1] + radius)
    labels = tuple(HANDLE_AXES)
    adjusted = [positions[label] for label in labels]
    separation = 2 * _LINEAR_HANDLE_HIT_RADIUS * scale
    for _ in range(8):
        for first in range(len(adjusted)):
            for second in range(first + 1, len(adjusted)):
                dx = adjusted[second][0] - adjusted[first][0]
                dy = adjusted[second][1] - adjusted[first][1]
                distance = math.hypot(dx, dy)
                if distance >= separation:
                    continue
                if distance == 0.:
                    angle = math.tau * (first + second + 1) / len(adjusted)
                    dx, dy = math.cos(angle), math.sin(angle)
                else:
                    dx, dy = dx / distance, dy / distance
                offset = (separation - distance) * .5
                adjusted[first] = _clip_to_circle(
                    center, (adjusted[first][0] - dx * offset,
                             adjusted[first][1] - dy * offset), radius,
                )
                adjusted[second] = _clip_to_circle(
                    center, (adjusted[second][0] + dx * offset,
                             adjusted[second][1] + dy * offset), radius,
                )
    return dict(zip(labels, adjusted))


def handle_positions(rect, linear, scale=1.0):
    """Return clipped Red/Cyan/Blue/Yellow handles for Linear settings."""
    radius = rect[2] * .5
    center = (rect[0] + radius, rect[1] + radius)
    raw = {}
    for label, axis in HANDLE_AXES.items():
        index = int(axis == "yb")
        spread, heading = linear.spread[index], linear.heading[index]
        _, distance, angle = _handle_polar(rect, label, spread, heading)
        distance = min(distance, radius)
        raw[label] = (center[0] + distance * math.cos(angle),
                      center[1] + distance * math.sin(angle))
    return _separate_handles(rect, raw, scale)


def handle_balance(linear, label):
    """Return the user-facing balance value shown at one color endpoint."""
    axis = HANDLE_AXES[label]
    value = linear.balance[int(axis == "yb")]
    return value * BALANCE_SIGNS[label]


def balance_rails(rect, positions, scale=1.0):
    """Place a small vertical balance rail beside each live color handle."""
    x, y, width, height = rect
    margin = 2 * scale
    rail_width = _BALANCE_RAIL_WIDTH * scale
    rail_height = min(_BALANCE_RAIL_HEIGHT * scale, height * .24)
    placed = {}

    def overlap(left, right):
        return (max(0., min(left[0] + left[2], right[0] + right[2]) - max(left[0], right[0]))
                * max(0., min(left[1] + left[3], right[1] + right[3]) - max(left[1], right[1])))

    for label, point in positions.items():
        candidates = []
        for offset in (15., -15., 23., -23., 31., -31.):
            for shift in (0., -.4 * rail_height, .4 * rail_height,
                          -.8 * rail_height, .8 * rail_height):
                left = max(x + margin, min(point[0] + offset * scale - rail_width * .5,
                                           x + width - rail_width - margin))
                bottom = max(y + margin, min(point[1] - rail_height * .5 + shift,
                                             y + height - rail_height - margin))
                candidate = _rect(left, bottom, rail_width, rail_height)
                center = (left + rail_width * .5, bottom + rail_height * .5)
                score = math.dist(center, point)
                for other_label, other_point in positions.items():
                    if other_label == label:
                        continue
                    radius = _LINEAR_HANDLE_HIT_RADIUS * scale
                    hit = (other_point[0] - radius, other_point[1] - radius,
                           2 * radius, 2 * radius)
                    score += overlap(candidate, hit) * 100.
                for other in placed.values():
                    score += overlap(candidate, other) * 1000.
                candidates.append((score, candidate))
        placed[label] = min(candidates, key=lambda item: item[0])[1]
    return placed


def linear_handle_at(positions, rails, point, scale=1.0):
    """Resolve a balance rail before a nearby color handle."""
    for label, rail in rails.items():
        if contains(rail, point):
            return "balance_" + label
    distance, label = min((math.dist(point, position), label)
                          for label, position in positions.items())
    return label if distance <= _LINEAR_HANDLE_HIT_RADIUS * scale else None


def drag_handle(rect, label, spread, heading, dx, dy):
    """Apply a relative drag and return unclipped Spread/Heading values."""
    base_radius, radius, angle = _handle_polar(rect, label, spread, heading)
    cosine, sine = math.cos(angle), math.sin(angle)
    radial = dx * cosine + dy * sine
    tangential = -dx * sine + dy * cosine
    if abs(radial) > 1e-9:
        spread = max(-100.0, min(150.0, spread + 100 * radial / base_radius))
    if abs(tangential) > 1e-9:
        turn_radius = max(radius, base_radius / 4)
        heading += math.degrees(tangential / turn_radius)
        heading = (heading + 180) % 360 - 180
    return spread, heading


__all__ = ["contains", "drag_handle", "handle_positions", "balance_rails",
           "handle_balance", "linear_handle_at", "layout", "scope_targets"]
