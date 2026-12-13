"""Tone control limits and edited-anchor projection in normalized lightness."""

import math

from .prepare import GAMMA, nits_to_j, viewing
from .settings import TONE_INPUT_LIMITS as TONE_LIMITS, TONE_PEAKS, ToneSettings


TONE_LEVEL_FIELDS = (
    "input_shadows", "input_midtones", "input_highlights",
)
TONE_EDITABLE_KNOTS = (0, 1, 3)  # Indices on the four-knot curve.
TONE_FIELDS = (*TONE_LEVEL_FIELDS, "black_compression_nits", "fit", "peak_nits")
_DEFAULTS = ToneSettings()
TONE_DEFAULTS = dict(zip(TONE_LEVEL_FIELDS, _DEFAULTS.input_nits))
TONE_DEFAULTS["black_compression_nits"] = _DEFAULTS.black_compression_nits
TONE_DEFAULTS.update(fit=_DEFAULTS.fit, peak_nits=str(int(_DEFAULTS.peak_nits)))
BLACK_COMPRESSION_LIMITS = (0., 10.)


def _j_to_nits(value, reference):
    fl, aw = viewing(reference)
    response = aw * max(0., value) ** (1 / GAMMA) / 3.05
    return (27.13 * response / (400 - response)) ** (1 / .42) / fl * reference


def clamp_tone_anchor(input_nits, index, value):
    """Clamp only the edited anchor; never change either neighboring control."""
    if len(input_nits) != len(TONE_LEVEL_FIELDS):
        raise ValueError("Tone controls require three editable input landmarks")
    if type(index) is not int or not 0 <= index < len(TONE_LEVEL_FIELDS):
        raise ValueError("Tone anchor index must be between zero and two")
    if not math.isfinite(value):
        raise ValueError("Tone anchor must be finite")
    lo, hi = TONE_LIMITS[index]
    reference = _DEFAULTS.reference_nits
    current = float(nits_to_j(min(hi, max(lo, value)), reference))
    low = float(nits_to_j(lo, reference))
    high = float(nits_to_j(hi, reference))
    if index == 1:
        low = max(low, float(nits_to_j(input_nits[index - 1], reference)) + .001)
    if index == 0:
        high = min(high, float(nits_to_j(input_nits[index + 1], reference)) - .001)
    projected = _j_to_nits(max(low, min(high, current)), reference)
    return min(hi, max(lo, projected))
