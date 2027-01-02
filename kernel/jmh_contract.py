"""ACES 2 JMh coordinates with a signed response and shared Perceptual Grade controls."""
import math


REFERENCE = 203.
REC709_LUMA = (.2126, .7152, .0722)
CB_SCALE = 1.8556
CR_SCALE = 1.5748
# ACES 2 JMh input conditions, with an open signed response for grading.
GAMMA = .59 * (1.48 + math.sqrt(.2))
_K4 = (1. / 501.)**4
FL = .2 * _K4 * 500. + .1 * (1. - _K4)**2 * 500.**(1. / 3.)
WHITE_RESPONSE = FL**.42 / (27.13 + FL**.42)
OPPONENT_GAIN = 400. * 43. * .9
AB_TO_RESPONSE = tuple(tuple(v / 1403. / OPPONENT_GAIN for v in row)
                       for row in ((451., 288.), (-891., -261.), (-220., -6300.)))
# The adapted ACES matrices are reproduced by :capacity[report].
TO_CONES = (
    (0.4098154748132447, 0.4576112646765544, 0.13257326051020085),
    (0.14265812159495467, 0.6868650570117645, 0.17047682139328077),
    (0.006586978453501123, 0.0362905869026075, 0.9571224346438915),
)
TO_AP1 = (
    (3.1767093273669738, -2.113061573979416, -0.06364775338755752),
    (-0.6605755071960118, 1.9091181572214035, -0.2485426500253918),
    (0.003184291629693688, -0.05784456129049425, 1.0546602696608005),
)
XYZ_D65_TO_CONES = (
    (0.37973746360243726, 0.6063321820838375, 0.030066444950977548),
    (-0.21484944024364022, 1.0591603562367495, 0.13318354106138866),
    (-0.00439430348968051, 0.05287868791926145, 0.8735054713251071),
)
CONES_TO_XYZ_D65 = (
    (1.9878007054434277, -1.143232699847901, 0.1058879214561452),
    (0.4050488813207829, 0.7184326378667617, -0.12348151918754414),
    (-0.014520176721328866, -0.04924237809979064, 1.1528203055809985),
)
MIN_SLOPE = .1
MIN_HUE_GAP = .0001
MIN_TONE_GAP = .1
HUES = ("red", "yellow", "green", "cyan", "blue", "magenta")
HUE_ANGLES = tuple(30. + 60. * i for i in range(6))
SOURCE_LIMITS = {"low_midtones": (.00125, 50.), "midtones": (.1, 202.4), "highlights": (203.6, 10000.)}
TONING_NAMES = ("shadows", "low_midtones", "midtones", "white", "highlights")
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
    t = (FL * abs(nits) / REFERENCE)**.42 / 27.13
    response = t / (1. + t) if t <= 1. else .25 * (1. + t)
    return math.copysign(100. * (response / WHITE_RESPONSE)**GAMMA, nits)


def nits(j):
    response = (abs(j) / 100.)**(1. / GAMMA) * WHITE_RESPONSE
    t = response / (1. - response) if response <= .5 else 4. * response - 1.
    return math.copysign(REFERENCE / FL * (27.13 * t)**(1. / .42), j)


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


def grade_controls(destinations, max_black):
    """Physical sliders for the 60 open Grade controls."""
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
    for name, dest in destinations.items():
        lo, hi = (math.log2(x / dest) for x in SOURCE_LIMITS[name])
        if name == "low_midtones":
            add("Tone", "toe_lift_ev", 0., -hi, -lo)
        else:
            add("Tone", "input_" + name + "_ev", 0., lo, hi)
    for level in ("midtone", "white"):
        add("Tone", level + "_contrast", 0., -3., 3.)
    add("Black Level", "merged_black_level", 0., 0., max_black)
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
    return result
