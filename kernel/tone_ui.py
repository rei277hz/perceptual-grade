"""Toe Lift and tone source offsets relative to the fixed destinations."""

import math

from . import pg014_spec as spec
from .settings import (TONE_LEVEL_FIELDS, TONE_MIN_GAP, TONE_INPUT_LIMITS as TONE_LIMITS,
                       TONE_LIMITS as TONE_SHAPE_LIMITS, ToneSettings)


TONE_EDITABLE_KNOTS = (0, 1, 3)
TONE_CONTRAST_FIELDS = ("midtone_contrast", "white_contrast")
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
    # A binary32 EV edit must preserve the minimum distance in J.
    gap = TONE_MIN_GAP + 1.e-4
    if index == 1:
        lower = spec.neutral(spec.TONE_NITS[0] * 2.**-input_ev[0])
        lo = max(lo, math.log2(spec.nits(lower + gap) / spec.TONE_NITS[1]))
    if index == 0:
        upper = spec.neutral(spec.TONE_NITS[1] * 2.**input_ev[1])
        lo = max(lo, -math.log2(spec.nits(upper - gap) / spec.TONE_NITS[0]))
    return min(hi, max(lo, value))
