"""Gamut capacity readout and compression controls beside the xy chart."""

import math

from ...kernel.settings import OUTPUT_LIMITS
from .output_scope import BIN_EPSILON, CAPACITY_BINS


BUTTONS = ("compression_enabled", "clip_negative", "affected_only")


def histogram_bin(rect, point):
    """Match the right-closed histogram intervals, including the 100% split."""
    x, y, width, height = rect
    if point is None or not (x <= point[0] <= x + width and y <= point[1] <= y + height):
        return None
    edge = (point[0] - x) * CAPACITY_BINS / width
    return max(0, math.ceil(edge - BIN_EPSILON) - 1)


def control_at(box, point):
    margin = 3 * box["scale"]
    for field, (x, y, width, height) in box["output_sliders"].items():
        if x - margin <= point[0] <= x + width + margin and y <= point[1] < y + height:
            return field
    return None


def position(field, value):
    low, high = OUTPUT_LIMITS[field]
    return (value - low) / (high - low)


def drag_value(rect, field, value, dx):
    """Use press-relative horizontal motion across the full rail."""
    low, high = OUTPUT_LIMITS[field]
    return min(high, max(low, value + (high - low) * dx / rect[2]))
