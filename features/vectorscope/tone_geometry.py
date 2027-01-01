"""Shared screen geometry for the PG 0.1.4 Tone spline and Black Level."""

from functools import lru_cache
import math

import numpy as np

from ...kernel.pg014_spec import LIMITS, TONE_J, black_endpoint, neutral, nits
from ...kernel.prepare import black_level
from ...kernel.settings import TONE_DESTINATIONS
from ...kernel.tone_ui import TONE_CONTRAST_FIELDS, TONE_LEVEL_FIELDS, TONE_LIMITS, clamp_tone_anchor
from . import geometry


KNOT_FIELDS = (
    (TONE_LEVEL_FIELDS[0],),
    (TONE_LEVEL_FIELDS[1], TONE_CONTRAST_FIELDS[0]),
    (TONE_CONTRAST_FIELDS[1],),
    (TONE_LEVEL_FIELDS[2],),
)
KNOTS = {fields[0]: fields for fields in KNOT_FIELDS}
FIELDS = {*KNOTS, "merged_black_level", "exposure"}


def black_point(rect, value):
    x, y, _, height = rect
    return x, y + height * value / TONE_J[-1]


def initial_slope(model):
    lift = model.settings.merged_black_level
    return model.slopes[0] * (1. - lift / black_endpoint(lift))**2


def toe_limits(tone):
    return tuple(clamp_tone_anchor(tone.input_ev, 0, v) for v in TONE_LIMITS[0])


@lru_cache(maxsize=8)
def segments(rect, tone):
    """Sample each knot interval separately, including its exact endpoints."""
    x, y, width, height = rect
    model = geometry.tone_model(tone)
    peak = geometry.tone_peak_j(tone)
    # If input Highlights is off the graph, the spline ends at the right
    # border. Otherwise it reaches the top border at that knot.
    knots = np.minimum(model.source, peak)
    t = .5 - .5 * np.cos(np.linspace(0., np.pi, 97))
    source = knots[:-1, None] + np.diff(knots)[:, None] * t
    target = black_level(model.remap(source * 100.), tone.merged_black_level) / 100.
    points = np.stack((x + width * source / peak, y + height * target / peak), axis=-1)
    points.setflags(write=False)
    return points


def tangent(rect, center, slope, scale):
    """Draw a local tangent at the exact knot, clipped to the plot."""
    x, y, width, height = rect
    length = 15. * scale / math.hypot(1., slope)
    cx, cy = center
    low = max(-length, x - cx, (y - cy) / slope)
    high = min(length, x + width - cx, (y + height - cy) / slope)
    return (cx + low, cy + low * slope), (cx + high, cy + high * slope)


def control_at(box, tone, selected, point):
    scale = box["scale"]
    rect = box["curve"]
    x, y, width, height = rect
    bx, by = black_point(rect, tone.merged_black_level)
    floor_distance = math.dist(point, (bx, by))
    pad = 7 * scale
    if floor_distance > 8 * scale and not geometry.contains(
            (x - pad, y - pad, width + 2 * pad, height + 2 * pad), point):
        return None
    model = geometry.tone_model(tone)
    peak = geometry.tone_peak_j(tone)
    sources, targets = geometry.tone_anchor_levels(model)
    distance, _, index = min(
        (math.dist(point, geometry.curve_point(rect, source, target, peak)), i != selected, i)
        for i, (source, target) in enumerate(zip(sources, targets))
    )
    # A high floor and a dark Midtones input can put the toe diamond
    # inside the endpoint's hit radius. Keep both centers reachable.
    if floor_distance <= 8 * scale and (floor_distance <= distance or distance > pad):
        return "merged_black_level"
    if distance <= pad:
        return KNOT_FIELDS[index][0]
    j = (point[0] - x) / width * peak * 100.
    if 0. < j < model.source[2] * 100.:
        output = black_level(model.remap(j), tone.merged_black_level)
        if abs(point[1] - (y + height * output / (100. * peak))) <= 9. * scale:
            return "toe_lift_ev"
    return "exposure" if geometry.contains(rect, point) else None


def drag_value(field, value, dx, dy, rect, tone):
    """Move input landmarks along J and adjust Toe Lift and contrast vertically in stops."""
    if field == "toe_lift_ev":
        return clamp_tone_anchor(tone.input_ev, 0, value + 6. * dy / rect[3]) if dy else value
    if field in TONE_LEVEL_FIELDS:
        if dx == 0:
            return value
        index = TONE_LEVEL_FIELDS.index(field)
        dest = TONE_DESTINATIONS[index]
        low, high = TONE_LIMITS[index]
        level = neutral(dest * 2. ** value) + dx / rect[2] * 100. * geometry.tone_peak_j(tone)
        level = min(neutral(dest * 2. ** high), max(neutral(dest * 2. ** low), level))
        return min(high, max(low, math.log2(nits(level) / dest)))
    low, high = LIMITS[field]
    if field == "merged_black_level":
        return min(high, max(low, value + dy * TONE_J[-1] / rect[3]))
    elif field in TONE_CONTRAST_FIELDS:
        fraction = dy / rect[3]
    elif field == "exposure":
        fraction = dx / rect[2]
    else:
        raise ValueError("Unknown Tone Curve control")
    return min(high, max(low, value + fraction * (high - low)))
