"""Physical control contract for PG 0.1.5."""
from . import jmh_open_grade
from .jmh_open_grade import (
    AB_TO_RESPONSE, BLACK_ENDPOINT, BLACK_START, CB_SCALE, CONES_TO_XYZ_D65, CR_SCALE,
    DENSITY_MAX, DENSITY_MIN, DESTINATIONS, FL, GAMMA, GRADE_NAMES, HUES, HUE_ANGLES,
    MAX_BLACK, MIN_HUE_GAP, MIN_SLOPE, MIN_TONE_GAP, OPPONENT_GAIN, ORDER, POSITIONS,
    REC709_LUMA, REFERENCE, REGIONAL_PEAK, REGIONAL_PEAK_NITS, SATURATION, SATURATION_PIVOT,
    SOURCE_LIMITS, TONE_J, TONE_NITS, TONE_SLIDER_ORDER, TONING_J, TONING_NAMES, TONING_NITS,
    TO_AP1, TO_CONES, WARP_FIELDS, WARP_HK, WHITE_RESPONSE, XYZ_D65_TO_CONES, black_endpoint,
    linear_axes, neutral, nits, warp_name,
)


MODEL = "PG 0.1.5"
COMPRESSION_POWER = 1.2
REACH_SCALE = .2
PROTECTION_MAX = .99
DENSITY_EXPOSURE = 4. / (.42 * GAMMA)


def controls():
    return jmh_open_grade.controls() + [
        dict(stage="Output", name="protection", default=.85, min=0., max=PROTECTION_MAX, step=.001),
        dict(stage="Output", name="compression_reach", default=1., min=0., max=1., step=.001),
        dict(stage="Output", name="compression_density", default=0., min=DENSITY_MIN, max=DENSITY_MAX, step=.001),
    ]


DEFAULTS = {c["name"]: c["default"] for c in controls()}
CONTROL_NAMES = tuple(DEFAULTS)
LIMITS = {c["name"]: (c["min"], c["max"]) for c in controls()}
OUTPUT_NAMES = tuple(c["name"] for c in controls() if c["stage"] == "Output")
