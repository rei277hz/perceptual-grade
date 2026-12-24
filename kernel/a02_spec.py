"""A02_1000 physical control contract shared by the evaluator and product builds.

Only the Python standard library is needed. A Blender build includes this file
inside its kernel, and DCTL and web builds translate it to native constants.
"""
import math


MODEL = "A02_1000"
REFERENCE = 203.
HK = 66.
GAMMA = .525 * (1.48 + math.sqrt(.1))
_k = 1. / (1. + .5 * REFERENCE)
FL = .2 * _k**4 * (.5 * REFERENCE) + .1 * (1. - _k**4)**2 * (.5 * REFERENCE)**(1. / 3.)
_WHITE_RESPONSE = FL**.42 / (27.13 + FL**.42)
AW = 3.05 * 400. * _WHITE_RESPONSE
MIN_SLOPE = .1
TRANSITION = 80.
PIVOT = .5
MIN_HUE_GAP = .0001
MAX_STRENGTH = math.sqrt(8.)
MAX_SLOPE_KNEE = .90
HUES = ("red", "yellow", "green", "cyan", "blue", "magenta")
HUE_ANGLES = tuple(30. + 60. * i for i in range(6))
DESTINATIONS = {"shadows": REFERENCE / 1024., "midtones": REFERENCE / 4., "highlights": 1000.}
SOURCE_LIMITS = {"shadows": (.01, 50.), "midtones": (.1, 202.4), "highlights": (203.6, 10000.)}
TONING_NAMES = ("shadows", "low_midtones", "midtones", "white", "highlights")
TONING_NITS = (REFERENCE / 128., REFERENCE * 2.**-3.5, DESTINATIONS["midtones"],
               REFERENCE, DESTINATIONS["highlights"])
ORDER = ("linear", "hue_density", "tone", "black", "toning", "saturation", "compression", "exposure")


def neutral(nits):
    p = (FL * nits / REFERENCE)**.42
    return 100. * (p / (27.13 + p) / _WHITE_RESPONSE)**GAMMA


TONE_J = tuple(map(neutral, DESTINATIONS.values()))
TONING_J = tuple(map(neutral, TONING_NITS))
MAX_BLACK = TONE_J[1] * (1. - math.sqrt(MIN_SLOPE))
LOCATIONS = (*TONE_J[:2], *TONING_J[:3], TRANSITION, TONE_J[1], TONE_J[2], TONING_J[4], 0., PIVOT)
WARP_FIELDS = {
    "radial_hue_offset": (-180., 180., .1),
    "radial_density": (-95., 150., .1),
    "exposure_stops": (-1., 1., .01),
    "midpoint_hue": (-90., 90., .1),
    "midpoint_density": (-1., 1., .01),
}


def warp_name(field, index):
    name = HUES[index]
    if field.startswith("midpoint_"):
        name += "_" + HUES[(index + 1) % 6]
    return f"warp_{field}_{name}"


def controls():
    """Return a fresh ordered list. Source EV is relative to its own destination."""
    result = []

    def add(stage, name, default, low, high, step=.01):
        result.append(dict(stage=stage, name=name, default=default, min=low, max=high, step=step))

    add("Linear", "exposure", 0., -6., 6.)
    add("Linear", "source_x", .3127, 0., .9, .0001)
    add("Linear", "source_y", .329, 0., .9, .0001)
    for field, low, high, step in (("balance", -2., 2., .01), ("spread", -100., 150., .1),
                                  ("heading", -180., 180., .1)):
        for axis in ("cr", "yb"):
            add("Linear", axis + "_" + field, 0., low, high, step)
    for name, dest in DESTINATIONS.items():
        add("Tone", "input_" + name + "_ev", 0., *(math.log2(x / dest) for x in SOURCE_LIMITS[name]))
    add("Tone", "tone_tangent_stops", 0., -4., 4.)
    add("Tone", "shadow_contrast", 0., -2., 2.)
    add("Tone", "color_follows_contrast", 0., -1., 1.)
    add("Black Level", "merged_black_level", 0., 0., MAX_BLACK)
    for tone in TONING_NAMES:
        for axis in "ab":
            add("Toning", f"toning_{tone}_{axis}", 0., -100., 100.)
    add("Appearance", "saturation_contrast", 1., .1, 4.)
    add("Appearance", "saturation_stops", 0., -2., 2.)
    add("Appearance", "sqrt_chroma_compression_strength", 0., 0., MAX_STRENGTH, .001)
    add("Appearance", "saturation_knee", .65, 0., .95, .001)
    add("Appearance", "compression_slope", 0., -1., 1., .001)
    for i in range(len(HUES)):
        for field, bounds in WARP_FIELDS.items():
            add("Warp", warp_name(field, i), 0., *bounds)
    add("Warp", "warp_neutral_protection", .25, .05, 1.)
    for color in ("cyan", "magenta", "yellow"):
        add("Output", f"output_{color}_threshold", .8, 0., 1., .001)
    add("Output", "output_shared_limit", 1., 1., 2., .001)
    return result


DEFAULTS = {c["name"]: c["default"] for c in controls()}
CONTROL_NAMES = tuple(DEFAULTS)
LIMITS = {c["name"]: (c["min"], c["max"]) for c in controls()}
