"""Tone source offsets relative to the three fixed destinations."""

import math

from . import pg01_spec as spec
from .settings import TONE_MIN_GAP, TONE_INPUT_LIMITS as TONE_LIMITS, TONE_LIMITS as TONE_SHAPE_LIMITS, ToneSettings


TONE_LEVEL_FIELDS = ("input_low_midtones_ev", "input_midtones_ev", "input_highlights_ev")
TONE_EDITABLE_KNOTS = (0, 1, 3)  # The plot omits black.
TONE_CONTRAST_FIELDS = ("shadow_contrast", "midtone_contrast", "white_contrast")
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
    # A binary32 EV edit must preserve the minimum distance in raw J_A.
    gap = TONE_MIN_GAP + 1.e-4
    if index == 1:
        lower = spec.neutral(spec.TONE_NITS[0] * 2.**input_ev[0])
        lo = max(lo, math.log2(spec.nits(lower + gap) / spec.TONE_NITS[1]))
    if index == 0:
        upper = spec.neutral(spec.TONE_NITS[1] * 2.**input_ev[1])
        hi = min(hi, math.log2(spec.nits(upper - gap) / spec.TONE_NITS[0]))
    return min(hi, max(lo, value))
