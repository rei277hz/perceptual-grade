"""Tone source offsets relative to the three fixed destinations."""

import math

from .settings import TONE_INPUT_LIMITS as TONE_LIMITS, TONE_LIMITS as TONE_SHAPE_LIMITS, ToneSettings


TONE_LEVEL_FIELDS = ("input_shadows_ev", "input_midtones_ev", "input_highlights_ev")
TONE_EDITABLE_KNOTS = (0, 1, 3)  # The plot omits black.
TONE_FIELDS = (*TONE_LEVEL_FIELDS, *TONE_SHAPE_LIMITS)
_DEFAULTS = ToneSettings()
TONE_DEFAULTS = dict(zip(TONE_LEVEL_FIELDS, _DEFAULTS.input_ev))
TONE_DEFAULTS.update({name: getattr(_DEFAULTS, name) for name in TONE_SHAPE_LIMITS})


def clamp_tone_anchor(input_ev, index, value):
    """Only move the edited input. Leave enough space for binary32 RNA."""
    if len(input_ev) != len(TONE_LEVEL_FIELDS):
        raise ValueError("Tone controls require three editable input landmarks")
    if type(index) is not int or not 0 <= index < len(TONE_LEVEL_FIELDS):
        raise ValueError("Tone anchor index must be between zero and two")
    if not math.isfinite(value):
        raise ValueError("Tone anchor must be finite")
    lo, hi = TONE_LIMITS[index]
    if index == 1:
        lo = max(lo, input_ev[0] - 8. + 1.e-6)
    if index == 0:
        hi = min(hi, input_ev[1] + 8. - 1.e-6)
    return min(hi, max(lo, value))
