"""Working-space xy guides for editing the three thresholds and Shared Limit."""

from dataclasses import dataclass, replace
from functools import lru_cache
import math

from ...color_core import linear
from ...kernel.settings import OUTPUT_LIMITS
from . import output_scope


HUES = ("cyan", "magenta", "yellow")
_Point = tuple[float, float]


@dataclass(frozen=True)
class Tick:
    field: str
    anchor: _Point
    center: _Point
    start: _Point
    end: _Point


@dataclass(frozen=True)
class Guide:
    name: str
    origin: _Point
    boundary: _Point
    end: _Point
    threshold: Tick
    limit: Tick


def _move(point, direction, distance):
    return point[0] + direction[0] * distance, point[1] + direction[1] * distance


def _tick(field, anchor, normal, offset, half):
    center = _move(anchor, normal, offset)
    return Tick(field, anchor, center, _move(center, normal, -half),
                _move(center, normal, half))


def marker_scale(rect, scale):
    """Shrink the white ring and ticks together when the chart is narrow."""
    return min(scale, rect[2] / 128.)


def _radius(deficit, share):
    # Project RGB = white - deficit * primary onto the native xy ray.
    # Radius one is the actual secondary. Share is the primary's fraction
    # of the tristimulus sum of white, not its relative luminance.
    return deficit * (1. - share) / (1. - share * deficit)


@lru_cache(maxsize=24)
def _ray(rect, space, name, scale):
    """Map 0, 1 and 2 to native white, the RGB secondary and the outer stop."""
    x, y, width, height = rect
    unit = width / output_scope.X_MAX
    rgb = tuple(float(i != HUES.index(name)) for i in range(3))
    matrix = linear.rgb_to_xyz(space)
    share = sum(row[HUES.index(name)] for row in matrix) / sum(map(sum, matrix))
    secondary = linear.xy(linear.mv(matrix, rgb))
    origin = _move((x, y), linear.SPACES[space][1], unit)
    boundary = _move((x, y), secondary, unit)
    length = math.dist(origin, boundary)
    direction = tuple((b - a) / length for a, b in zip(origin, boundary))
    # Shorten only the outer segment where a full second radius would
    # leave the chart. Keep room for both ends of the limit cross-tick.
    size = marker_scale(rect, scale)
    outer = length * (_radius(2., share) - 1.)
    for b, d, low, high in zip(boundary, direction, (x, y), (x + width, y + height)):
        if d:
            edge = high - 9 * size if d > 0 else low + 9 * size
            outer = min(outer, (edge - b) / d)
    return origin, boundary, direction, length, outer, size, share


def _guide(rect, space, name, settings, scale):
    origin, boundary, direction, inner, outer, size, share = _ray(rect, space, name, scale)
    normal = -direction[1], direction[0]
    threshold, limit = name + "_threshold", "shared_limit"
    inside = (1. - _radius(getattr(settings, threshold), share)) * inner
    outside = (_radius(getattr(settings, limit), share) - 1.) * outer / (_radius(2., share) - 1.)
    # Separate the strokes along their own normals while keeping the
    # authored points on the ray. At zero, fan around the white marker.
    split = max(0., 1. - (inside + outside) / (8 * size))
    # Keep the entire shorter stroke clear of the white ring as it turns
    # through the fan, including between zero and the first centered tick.
    fan = math.sqrt(max(0., (10 * size) ** 2 - (inner - inside) ** 2))
    threshold_offset = max(7. * size * split, fan)
    return Guide(
        name, origin, boundary, _move(boundary, direction, outer),
        _tick(threshold, _move(boundary, direction, -inside), normal,
              threshold_offset, 5 * size),
        _tick(limit, _move(boundary, direction, outside), normal,
              -9 * size * split, 7 * size),
    )


def _separate_threshold(guide, previous, size):
    # In C, M, Y order each fanned stroke points towards the next ray.
    # Slide the next stroke along its normal just far enough to leave
    # the previous stroke's center selectable. Its ratio stays fixed.
    tick = guide.threshold
    other = previous.threshold.center
    half = 5 * size
    clearance = half + 3 * size
    distance = math.dist(tick.center, other)
    if distance >= clearance:
        return guide
    normal = tuple((b - a) / half for a, b in zip(tick.center, tick.end))
    across = sum((c - p) * n for c, p, n in zip(tick.center, other, normal))
    shift = math.sqrt(clearance ** 2 - distance ** 2 + across ** 2) - across
    offset = math.dist(tick.anchor, tick.center) + shift
    return replace(guide, threshold=_tick(tick.field, tick.anchor, normal, offset, half))


def guides(rect, space, settings, scale):
    rays = tuple(_guide(rect, space, name, settings, scale) for name in HUES)
    size = marker_scale(rect, scale)
    return tuple(_separate_threshold(guide, rays[i - 1], size) for i, guide in enumerate(rays))


def _tick_hit(tick, point, scale):
    """Inside the colored stroke prefer the nearest center after pixel rounding."""
    length = math.dist(tick.start, tick.end)
    axis = tuple((b - a) / length for a, b in zip(tick.start, tick.end))
    along = sum((p - a) * d for p, a, d in zip(point, tick.start, axis))
    nearest = _move(tick.start, axis, min(length, max(0., along)))
    distance = math.dist(point, nearest)
    return max(scale, distance), math.dist(point, tick.center), tick.field


def control_at(box, space, settings, point):
    if not settings.limit_to_gamut:
        return None
    x, y, width, height = box["shared_limit"]
    scale = box["scale"]
    if x - 4 * scale <= point[0] <= x + width + 4 * scale and y <= point[1] <= y + height:
        return "shared_limit"
    hits = (_tick_hit(tick, point, scale)
            for guide in guides(box["output"], space, settings, scale)
            for tick in (guide.threshold, guide.limit))
    distance, _, field = min(hits)
    return field if distance <= 5 * scale else None


def shared_limit_position(value):
    low, high = OUTPUT_LIMITS["shared_limit"]
    return (value - low) / (high - low)


def drag_value(rect, space, field, value, dx, dy, scale, *, ray=None):
    """Apply press-relative motion, ignoring any movement across the rail."""
    low, high = OUTPUT_LIMITS[field]
    if field == "shared_limit" and ray is None:
        if dx == 0.:
            return value
        position = shared_limit_position(value) + dx / rect[2]
        return low + (high - low) * min(1., max(0., position))
    name, control = (ray, "limit") if ray is not None else field.split("_")
    _, _, direction, inner, outer, _, share = _ray(rect, space, name, scale)
    delta = dx * direction[0] + dy * direction[1]
    if delta == 0.:
        return value
    length = inner if control == "threshold" else outer / (_radius(2., share) - 1.)
    radius = _radius(value, share) + delta / length
    if radius <= _radius(low, share):
        return low
    if radius >= _radius(high, share):
        return high
    return radius / (1. - share + share * radius)
