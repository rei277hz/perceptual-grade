"""Shared screen geometry for the PG 0.1 Tone spline and Black Level."""

from functools import lru_cache
import math

import numpy as np

from ...kernel.pg01_spec import LIMITS, neutral, nits
from ...kernel.settings import TONE_DESTINATIONS
from ...kernel.tone_ui import TONE_CONTRAST_FIELDS, TONE_LEVEL_FIELDS, TONE_LIMITS
from . import geometry


# Each knot is exactly one gesture. The first two edit both coordinates,
# White only edits slope and Highlights only edits the source landmark.
KNOT_FIELDS = (
    (TONE_LEVEL_FIELDS[0], TONE_CONTRAST_FIELDS[0]),
    (TONE_LEVEL_FIELDS[1], TONE_CONTRAST_FIELDS[1]),
    (TONE_CONTRAST_FIELDS[2],),
    (TONE_LEVEL_FIELDS[2],),
)
KNOTS = {fields[0]: fields for fields in KNOT_FIELDS}
FIELDS = {*KNOTS, "merged_black_level", "exposure"}
_BLACK_TRAVEL = .25


def black_point(rect, value):
    x, y, width, height = rect
    fraction = value / LIMITS["merged_black_level"][1]
    return x + width * _BLACK_TRAVEL * fraction, y + .75 * height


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
    target = model.remap(source * 100.) / 100.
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
    if abs(point[0] - bx) <= 15 * scale and abs(point[1] - by) <= 10 * scale:
        return "merged_black_level"
    pad = 7 * scale
    if not geometry.contains((x - pad, y - pad, width + 2 * pad, height + 2 * pad), point):
        return None
    model = geometry.tone_model(tone)
    peak = geometry.tone_peak_j(tone)
    sources, targets = geometry.tone_anchor_levels(model)
    distance, _, index = min(
        (math.dist(point, geometry.curve_point(rect, source, target, peak)), i != selected, i)
        for i, (source, target) in enumerate(zip(sources, targets))
    )
    if distance <= pad:
        return KNOT_FIELDS[index][0]
    return "exposure" if geometry.contains(rect, point) else None


def drag_value(field, value, dx, dy, rect, tone):
    """Use the drawn J axis for source levels and independent vertical slope travel."""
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
        fraction = dx / (rect[2] * _BLACK_TRAVEL)
    elif field in TONE_CONTRAST_FIELDS:
        fraction = dy / rect[3]
    elif field == "exposure":
        fraction = dx / rect[2]
    else:
        raise ValueError("Unknown Tone Curve control")
    return min(high, max(low, value + fraction * (high - low)))
