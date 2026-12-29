"""Physical contract for the PG 0.1 grading model.

This file also ships inside Blender. Keep it self-contained and independent
of the optimizer and its historical studies.
"""
import math


MODEL = "PG 0.1"
REFERENCE = 203.
REC709_LUMA = (.2126, .7152, .0722)
CB_SCALE = 1.8556
CR_SCALE = 1.5748
HK = 66.
GAMMA = .525 * (1.48 + math.sqrt(.1))
_k = 1. / (1. + .5 * REFERENCE)
FL = .2 * _k**4 * (.5 * REFERENCE) + .1 * (1. - _k**4)**2 * (.5 * REFERENCE)**(1. / 3.)
_WHITE_RESPONSE = FL**.42 / (27.13 + FL**.42)
AW = 3.05 * 400. * _WHITE_RESPONSE
MIN_SLOPE = .1
MIN_HUE_GAP = .0001
MIN_TONE_GAP = .1
HUES = ("red", "yellow", "green", "cyan", "blue", "magenta")
HUE_ANGLES = tuple(30. + 60. * i for i in range(6))
SOURCE_LIMITS = {"low_midtones": (.00125, 50.), "midtones": (.1, 202.4), "highlights": (203.6, 10000.)}
TONE_NITS = (REFERENCE * 2.**-8.5, REFERENCE / 4., 1000.)
DESTINATIONS = dict(zip(SOURCE_LIMITS, TONE_NITS, strict=True))
TONING_NAMES = ("shadows", "low_midtones", "midtones", "white", "highlights")
TONING_NITS = (REFERENCE * 2.**-9.5, REFERENCE * 2.**-4.25, REFERENCE / 2., REFERENCE, 1000.)
BLACK_ENDPOINT = 55.
MAX_BLACK = BLACK_ENDPOINT * (1. - math.sqrt(MIN_SLOPE))
# Contrast crosses identity at this raw modCAM16 saturation C/|J_A|.
SATURATION_PIVOT = .36
# The five regional landmarks are positions in H–K lightness.
SATURATION = (.075, .325, .525, .7, 1.)
REGIONAL_PEAK_NITS = 1000.
KNEE_MAX = .99999
# Keep absolute chroma nonincreasing with Strength across the three cone tables.
DENSITY_MIN = -.6
DENSITY_MAX = 1.
ORDER = ("linear", "hue_density", "tone", "regional_saturation", "black", "toning", "saturation", "exposure")


def linear_axes(color):
    """Unit-Y XYZ references and their +90° offsets for the two Linear axes.

    Decoding a 75% red or blue bar changes only its magnitude. Normalizing
    to unit Y gives the primary. Rotate in linear Rec.709 Cb/Cr and recover
    the orthogonal offset at exactly zero XYZ luminance. The rounded luma
    coefficients define only the two chroma rows.
    """
    kr, kg, kb = REC709_LUMA
    chroma = ((-kr / CB_SCALE, -kg / CB_SCALE, .5),
              (.5, -kg / CR_SCALE, -kb / CR_SCALE))
    to_plane = ((0., 1., 0.), *color.mm(chroma, color.xyz_to_rgb("Linear Rec.709")))
    from_plane = color.inverse(to_plane)

    def axis(xy):
        anchor = color.xyz(xy)
        _, cb, cr = color.mv(to_plane, anchor)
        return anchor, color.mv(from_plane, (0., -cr, cb))

    red, _, blue = color.REC709
    return axis(red), axis(blue)


def neutral(nits):
    p = (FL * nits / REFERENCE)**.42
    return 100. * (p / (27.13 + p) / _WHITE_RESPONSE)**GAMMA


def nits(j):
    response = (j / 100.)**(1. / GAMMA) * _WHITE_RESPONSE
    return REFERENCE / FL * (27.13 * response / (1. - response))**(1. / .42)


TONE_J = tuple(map(neutral, TONE_NITS))
TONING_J = tuple(map(neutral, TONING_NITS))
REGIONAL_PEAK = neutral(REGIONAL_PEAK_NITS)
WARP_FIELDS = {
    "radial_hue_offset": (-180., 180., .1),
    "radial_density": (-95., 150., .1),
    "exposure_stops": (-2., 2., .01),
    "midpoint_hue": (-90., 90., .1),
    "midpoint_density": (-1., 1., .01),
}


def warp_name(field, index):
    name = HUES[index]
    if field.startswith("midpoint_"):
        name += "_" + HUES[(index + 1) % 6]
    return f"warp_{field}_{name}"


def controls():
    """The 61 open Grade sliders followed by three forward-only Output sliders."""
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
    for level in ("midtone", "shadow", "white"):
        add("Tone", level + "_contrast", 0., -3., 3.)
    add("Black Level", "merged_black_level", 0., 0., MAX_BLACK)
    for tone in TONING_NAMES:
        for axis in "ab":
            add("Toning", f"toning_{tone}_{axis}", 0., -100., 100.)
    add("Appearance", "saturation_contrast", 1., .1, 4.)
    add("Appearance", "saturation_stops", 0., -3., 3.)
    add("Appearance", "shadow_saturation", 0., -2., 2.)
    add("Appearance", "highlight_saturation", 0., -2., 2.)
    for i in range(len(HUES)):
        for field, bounds in WARP_FIELDS.items():
            add("Warp", warp_name(field, i), 0., *bounds)
    add("Warp", "warp_neutral_protection", .25, .008, 1.5, .001)
    add("Output", "compression_strength", 0., 0., 1., .001)
    add("Output", "compression_knee", .65, 0., KNEE_MAX, .00001)
    add("Output", "compression_density", 0., DENSITY_MIN, DENSITY_MAX, .001)
    return result


DEFAULTS = {c["name"]: c["default"] for c in controls()}
CONTROL_NAMES = tuple(DEFAULTS)
LIMITS = {c["name"]: (c["min"], c["max"]) for c in controls()}
GRADE_NAMES = tuple(c["name"] for c in controls() if c["stage"] != "Output")
OUTPUT_NAMES = tuple(c["name"] for c in controls() if c["stage"] == "Output")
