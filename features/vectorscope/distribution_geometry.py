"""Appearance Distribution controls for raw JMh saturation."""

from functools import lru_cache
import math

import numpy as np

from ...kernel.pg014_spec import SATURATION, SATURATION_PIVOT
from ...kernel.prepare import _saturate, regional_fade, regional_gain
from ...kernel.settings import APPEARANCE_LIMITS, AppearanceSettings
from ...kernel.tables import readonly
from .appearance_scope import saturation_position, saturation_value


CONTRAST_HANDLES = ("contrast_left", "contrast_right")
# Keep both grips away from the plot border. Their vertical coordinates
# are in the same 1000-nit J chart used by PG 0.1.4 regional saturation.
REGIONAL_HANDLES = {"shadow_saturation": .15, "highlight_saturation": .85}
CAP_OFFSET = 9.
FIELDS = {
    **dict.fromkeys(CONTRAST_HANDLES, ("saturation_contrast",)),
    "saturation_stops": ("saturation_stops",),
    **{name: (name,) for name in REGIONAL_HANDLES},
}
SAMPLES = (.5 * SATURATION_PIVOT, SATURATION_PIVOT, 2. * SATURATION_PIVOT)
_SAMPLES = readonly(np.array([(1., s, 0.) for s in SAMPLES]))
_ROWS = readonly(np.unique(np.r_[np.linspace(0., 1., 1025), SATURATION, list(REGIONAL_HANDLES.values())]))


@lru_cache(maxsize=8)
def _contrast_positions(contrast, stops):
    """Map both quarter marks and the pivot through global saturation."""
    settings = AppearanceSettings(saturation_contrast=contrast, saturation_stops=stops)
    result = _saturate(_SAMPLES, settings, inverse=False)
    return tuple(map(float, saturation_position(result[:, 1])))


def contrast_samples(rect, appearance):
    """Exact mapped quarter points on the top edge of the plot."""
    x, y, width, height = rect
    positions = _contrast_positions(appearance.saturation_contrast, appearance.saturation_stops)
    return tuple((x + width * position, y + height) for position in positions)


def contrast_handles(rect, appearance, scale):
    """Keep the caps apart while preserving each sample's exact drag distance."""
    (left, top), (pivot, _), (right, _) = contrast_samples(rect, appearance)
    y = top + 15. * scale
    offset = CAP_OFFSET * scale
    return (left - offset, y), (pivot, y), (right + offset, y)


@lru_cache(maxsize=8)
def regional_contours(rect, appearance):
    """Show regional gain followed by global contrast and gain at each post-Tone brightness."""
    x, y, width, height = rect
    samples = np.broadcast_to(_SAMPLES[:, None], (len(_SAMPLES), len(_ROWS), 3)).copy()
    samples[..., 1] *= regional_gain(_ROWS, appearance)
    columns = saturation_position(_saturate(samples, appearance, inverse=False)[..., 1])
    points = np.empty(columns.shape + (2,))
    points[..., 0] = x + width * columns
    points[..., 1] = y + height * _ROWS
    return readonly(points)


def regional_handles(rect, appearance):
    center = regional_contours(rect, appearance)[1]
    return {name: tuple(center[np.searchsorted(_ROWS, row)])
            for name, row in REGIONAL_HANDLES.items()}


def _drag_regional(mode, value, contrast, stops, delta):
    """Undo the plot projection and both global controls before measuring regional stops."""
    if delta == 0.:
        return value
    row = REGIONAL_HANDLES[mode]
    settings = AppearanceSettings(saturation_contrast=contrast, saturation_stops=stops, **{mode: value})
    sample = np.array((1., SATURATION_PIVOT * regional_gain(row, settings), 0.))
    target = float(saturation_position(_saturate(sample, settings, inverse=False)[1])) + delta
    low, high = APPEARANCE_LIMITS[mode]
    if target <= 0.:
        return low
    if target >= 1.:
        return high
    sample[1] = saturation_value(target)
    raw = _saturate(sample, settings, inverse=True)[1]
    amount = math.log2(raw / SATURATION_PIVOT) / float(regional_fade(row))
    return min(high, max(low, amount))


def control_at(rect, appearance, point, scale):
    x, y, width, height = rect
    px, py = point
    top = y + height
    if py >= top:
        left, center, right = contrast_handles(rect, appearance, scale)
        radius = 9. * scale
        if not center[1] - radius <= py < center[1] + radius:
            return None
        # Keep the reference tick inert even with pixel rounding on a crowded plot.
        if max(abs(px - center[0]), abs(py - center[1])) <= 3. * scale + .5:
            return None
        for cap, mode in zip((left, right), CONTRAST_HANDLES, strict=True):
            if abs(px - cap[0]) <= radius:
                return mode
        return None
    for mode, handle in regional_handles(rect, appearance).items():
        if math.dist(point, handle) <= 8. * scale:
            return mode
    return "saturation_stops" if x <= px <= x + width and y <= py else None


def _drag_contrast(contrast, stops, left, delta):
    """Invert the held sample's response at its press-relative destination."""
    if delta == 0.:
        return contrast
    index = 0 if left else 2
    target = _contrast_positions(contrast, stops)[index] + delta
    low, high = APPEARANCE_LIMITS["saturation_contrast"]
    first, last = (high, low) if left else (low, high)
    if target <= _contrast_positions(first, stops)[index]:
        return first
    if target >= _contrast_positions(last, stops)[index]:
        return last
    raw = float(saturation_value(target)) / 2.**stops
    # Half and double the pivot move to p/(1+contrast) and p*(1+contrast).
    ratio = SATURATION_PIVOT / raw if left else raw / SATURATION_PIVOT
    return min(high, max(low, ratio - 1.))


def drag_values(mode, values, dx, dy, rect, *, saturation_stops=0., saturation_contrast=1.):
    """Use the exact press-relative response of each held handle."""
    dx /= rect[2]
    if mode in CONTRAST_HANDLES:
        return (_drag_contrast(values[0], saturation_stops, mode == "contrast_left", dx),)
    if mode in REGIONAL_HANDLES:
        return (_drag_regional(mode, values[0], saturation_contrast, saturation_stops, dx),)
    low, high = APPEARANCE_LIMITS[mode]
    return (min(high, max(low, values[0] + dx * (high - low))),)
