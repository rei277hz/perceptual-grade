"""Shared JMh open Grade landmarks and controls."""
import math

from . import jmh_contract
from .jmh_contract import (
    AB_TO_RESPONSE, CB_SCALE, CONES_TO_XYZ_D65, CR_SCALE, DENSITY_MAX, DENSITY_MIN, FL,
    GAMMA, HUES, HUE_ANGLES, MIN_HUE_GAP, MIN_SLOPE, MIN_TONE_GAP, OPPONENT_GAIN,
    ORDER, REC709_LUMA, REFERENCE, SOURCE_LIMITS, TONING_NAMES, TO_AP1, TO_CONES,
    WARP_FIELDS, WHITE_RESPONSE, XYZ_D65_TO_CONES, linear_axes, neutral, nits, warp_name,
)


WARP_HK = 50.
TONE_NITS = (REFERENCE * 2.**-12.5, REFERENCE * .18, 1000.)
# Presentation order only. The fitted vector keeps the three input EVs together.
TONE_SLIDER_ORDER = (
    "merged_black_level", "toe_lift_ev", "input_midtones_ev",
    "midtone_contrast", "white_contrast", "input_highlights_ev",
)
DESTINATIONS = dict(zip(SOURCE_LIMITS, TONE_NITS, strict=True))
TONING_NITS = (REFERENCE * 2.**-9.5, REFERENCE * 2.**-5.25, REFERENCE * 2.**-2, REFERENCE, 1000.)
BLACK_START = 35.
BLACK_ENDPOINT = 45.
MAX_BLACK = BLACK_ENDPOINT * (1. - math.sqrt(MIN_SLOPE))
# Contrast crosses identity at this native JMh saturation M/|J|.
SATURATION_PIVOT = .54
SATURATION = (.075, .15, .375, .5, 1.)
REGIONAL_PEAK_NITS = 1000.


def black_endpoint(level):
    return BLACK_START + (BLACK_ENDPOINT - BLACK_START) * level / MAX_BLACK


TONE_J = tuple(map(neutral, TONE_NITS))
TONING_J = tuple(map(neutral, TONING_NITS))
REGIONAL_PEAK = neutral(REGIONAL_PEAK_NITS)


def controls():
    return jmh_contract.grade_controls(DESTINATIONS, MAX_BLACK)


GRADE_NAMES = tuple(c["name"] for c in controls())
POSITIONS = (*TONE_J, *TONING_J[:3], TONING_J[-1], BLACK_ENDPOINT,
             SATURATION_PIVOT, *SATURATION[:4], REGIONAL_PEAK, BLACK_START)
