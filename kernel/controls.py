"""Shared Grade field inventories for UI, animation, capture and bake state."""

import math

from . import spec
from .settings import (TONE_LEVEL_FIELDS, TONE_MIN_GAP, TONE_INPUT_LIMITS as TONE_LIMITS,
                       TONE_LIMITS as TONE_SHAPE_LIMITS, ToneSettings)
from .settings import APPEARANCE_LIMITS, OUTPUT_LIMITS
from .settings import AppearanceSettings, OutputSettings
from .warp6 import FIELD_RANGES, Warp6Settings


WARP_ANCHOR_FIELDS = tuple(
    f"warp_{field}_{anchor}"
    for field in FIELD_RANGES
    for anchor in range(6)
)
TONING_FIELDS = tuple(
    f"toning_{axis}_{tone}"
    for tone in range(5)
    for axis in ("a", "b")
)
WARP_TONING_FIELDS = TONING_FIELDS + ("warp_neutral_protection",) + WARP_ANCHOR_FIELDS
APPEARANCE_FIELDS = tuple(APPEARANCE_LIMITS)
OUTPUT_FIELDS = ("compression_enabled", *OUTPUT_LIMITS, "clip_negative")
GRADE_FIELDS = WARP_TONING_FIELDS + APPEARANCE_FIELDS
WARP_TONING_DEFAULTS = {
    **{f"warp_{field}_{anchor}": value
       for field in FIELD_RANGES
       for anchor, value in enumerate(getattr(Warp6Settings(), field))},
    "warp_neutral_protection": Warp6Settings.neutral_protection,
    **{name: 0.0 for name in TONING_FIELDS},
}
GRADE_DEFAULTS = {
    **WARP_TONING_DEFAULTS,
    **{name: getattr(AppearanceSettings(), name) for name in APPEARANCE_FIELDS},
}
OUTPUT_DEFAULTS = {name: getattr(OutputSettings(), name) for name in OUTPUT_FIELDS}
# The private graph receives the coefficient derived from the switch and both sliders.
OUTPUT_INPUTS = {
    "protection": "Output Protection",
    "compression_coefficient": "Output Compression Coefficient",
    "compression_density": "Output Compression Density",
    "clip_negative": "Output Clip Negative",
}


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
