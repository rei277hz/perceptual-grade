"""PG 0.1.4 gamut compression controls beside the xy chart."""

from ...kernel.settings import OUTPUT_LIMITS


BUTTONS = ("compression_enabled", "clip_negative", "affected_only")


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
