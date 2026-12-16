"""Offline capacity atlas generation for the Output gamut mapper.

The generated DCTL must not search for a cube intersection for every pixel.
This module computes the intersection offline, quantizes log saturation to
uint16, and emits compact C literals plus interpolation constants.
"""

import numpy as np

from .modcam16 import GAMMA


J_COUNT = 1024
HUE_COUNT = 256
LOG_SATURATION_MIN = -16.0
LOG_SATURATION_MAX = 16.0
# A two-code inset absorbs quantization and bilinear interpolation error at
# curved gamut boundaries while keeping the table-backed hard limit on the
# selected cube surface to within 0.07% in saturation.
CAPACITY_INSET_CODES = 2.0
# The one-step cube-face repair already reserves BOUNDARY_MARGIN at the active
# face.  Keep its scale neutral so the correction removes interpolation error
# without introducing a second broad chroma reduction that the inverse cannot
# undo.
LOOKUP_SAFETY_SCALE = 1.0
# Reserve a small code-value margin at every cube face.  The atlas and the
# closed-form ray repair run in float32 in the DCTL, so a mathematically exact
# face can round outside the host gamut after the XYZ matrix.  A one-thousandth
# code reserve is below one part per million of the 1024-code range.
BOUNDARY_MARGIN = 1.e-3
# ACES 2.0 uses a cubic smooth minimum where neighboring gamut limits meet.
# This relative width is applied only to a sampled local valley.
CREASE_SMOOTHING = 0.12

_CAT = np.array(((.401288, .650173, -.051461),
                 (-.250268, 1.204414, .045854),
                 (-.002079, .048952, .953127)), dtype=np.float64)
_ICAT = np.array(((1.862067855087, -1.011254630532, .149186775444),
                  (.387526543236, .621447441931, -.008973985167),
                  (-.015841498849, -.034122938029, 1.049964436878)), dtype=np.float64)
_OPPONENT = np.array(((451., 288.), (-891., -261.), (-220., -6300.)), dtype=np.float64)
# D65 in XYZ with Y = 1. The DCTL's color_xyz helper accepts xyY, while this
# offline inverse needs the resulting XYZ triple.
_WHITE = np.array((.3127 / .329, 1., (1. - .3127 - .329) / .329), dtype=np.float64)


def _eccentricity(cos_hue, sin_hue):
    c2 = cos_hue * cos_hue - sin_hue * sin_hue
    s2 = 2. * cos_hue * sin_hue
    c3 = c2 * cos_hue - s2 * sin_hue
    s3 = s2 * cos_hue + c2 * sin_hue
    c4 = c2 * c2 - s2 * s2
    s4 = 2. * c2 * s2
    return (1. - .0582 * cos_hue - .0258 * c2 - .1347 * c3 + .0289 * c4
            - .1475 * sin_hue - .0308 * s2 + .0385 * s3 + .0096 * s4)


def _response(ja, chroma, hue, fl, aw):
    cos_hue, sin_hue = np.cos(hue), np.sin(hue)
    eccentricity = _eccentricity(cos_hue, sin_hue)
    a = chroma * cos_hue
    b = chroma * sin_hue
    opponent = np.stack((451. * a + 288. * b,
                         -891. * a - 261. * b,
                         -220. * a - 6300. * b), axis=-1)
    scale = aw / (1204. * 1403. * eccentricity)
    # J_A uses the appearance response exponent. The .42 cone exponent is
    # used only when decoding CAT16 responses back to cone magnitudes.
    neutral = (aw / 3.05) * np.sign(ja) * (np.abs(ja) / 100.) ** (1. / GAMMA)
    return opponent * scale[..., None] + neutral[..., None]


def _xyz_from_response(response, fl):
    magnitude = np.abs(response)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        cones = np.sign(response) * (27.13 * magnitude / (400. - magnitude)) ** (1. / .42) / fl
    white_cones = _CAT @ _WHITE
    deviation = cones - cones[..., 1, None]
    return cones[..., 1, None] * _WHITE + deviation @ (_ICAT * white_cones[None, :]).T


def _legal(ja, chroma, hue, fl, aw, to_rgb):
    response = _response(ja, chroma, hue, fl, aw)
    xyz = _xyz_from_response(response, fl)
    rgb = xyz @ to_rgb.T
    return (np.isfinite(response).all(axis=-1) & (np.abs(response) < 400.).all(axis=-1)
            & np.isfinite(rgb).all(axis=-1) & (rgb >= 0.).all(axis=-1)
            & (rgb <= 1024.).all(axis=-1))




def capacity_table(fl, aw, to_rgb, white_j, *, j_count=J_COUNT, hue_count=HUE_COUNT,
                   iterations=48):
    """Return uint16 log2(C / |J_A|) values in J-major, hue-minor order."""
    white_j = float(white_j)
    if not np.isfinite(white_j) or white_j <= 0.:
        raise ValueError("white_j must be a finite positive runtime J_A boundary")
    ja = white_j * (np.arange(j_count, dtype=np.float64) + .5) / j_count
    hue = 2. * np.pi * np.arange(hue_count, dtype=np.float64) / hue_count
    ja_grid, hue_grid = np.meshgrid(ja, hue, indexing="ij")
    ja_flat, hue_flat = ja_grid.ravel(), hue_grid.ravel()
    low = np.zeros_like(ja_flat)
    high = np.maximum(ja_flat * 4., 1.)
    # Establish a finite outer bracket without any runtime work. The fallback
    # upper bound is intentionally generous for the low-J high-saturation tail.
    for _ in range(20):
        good = _legal(ja_flat, high, hue_flat, fl, aw, to_rgb)
        if not np.any(good):
            break
        high = np.where(good, high * 2., high)
    if np.any(_legal(ja_flat, high, hue_flat, fl, aw, to_rgb)):
        raise ArithmeticError("Could not bracket every appearance-ray gamut boundary")
    for _ in range(iterations):
        middle = low + (high - low) * .5
        good = _legal(ja_flat, middle, hue_flat, fl, aw, to_rgb)
        low = np.where(good, middle, low)
        high = np.where(good, high, middle)
    saturation = np.maximum(low / np.maximum(ja_flat, 1.e-12), 2. ** LOG_SATURATION_MIN)
    encoded = np.clip((np.log2(saturation) - LOG_SATURATION_MIN)
                      / (LOG_SATURATION_MAX - LOG_SATURATION_MIN), 0., 1.)
    return np.rint(encoded * 65535.).astype(np.uint16).reshape(j_count, hue_count)


def decode_capacity(codes, *, log_min=LOG_SATURATION_MIN,
                    log_max=LOG_SATURATION_MAX):
    """Decode quantized capacity codes to saturation values."""
    values = np.asarray(codes, dtype=np.float64) / 65535.
    return np.exp2(log_min + values * (log_max - log_min))


def lookup_capacity(table, ja, hue, white_j, *, log_min=LOG_SATURATION_MIN,
                    log_max=LOG_SATURATION_MAX):
    """Bilinearly interpolate a capacity atlas at J_A and hue."""
    values = np.asarray(table, dtype=np.uint16)
    if values.shape != (J_COUNT, HUE_COUNT):
        raise ValueError(f"Expected {(J_COUNT, HUE_COUNT)} capacity table")
    ja, hue = np.broadcast_arrays(np.asarray(ja, dtype=np.float64),
                                  np.asarray(hue, dtype=np.float64))
    position_j = np.clip(ja / float(white_j) * J_COUNT - .5, 0., J_COUNT - 1.)
    lower_j = np.floor(position_j).astype(np.int64)
    upper_j = np.minimum(lower_j + 1, J_COUNT - 1)
    fraction_j = position_j - lower_j
    position_h = np.mod(hue, 2. * np.pi) / (2. * np.pi) * HUE_COUNT
    lower_h = np.floor(position_h).astype(np.int64) % HUE_COUNT
    upper_h = (lower_h + 1) % HUE_COUNT
    fraction_h = position_h - np.floor(position_h)
    sample = values.astype(np.float64)
    c00 = sample[lower_j, lower_h]
    c01 = sample[lower_j, upper_h]
    c10 = sample[upper_j, lower_h]
    c11 = sample[upper_j, upper_h]
    c0 = (1. - fraction_h) * c00 + fraction_h * c01
    c1 = (1. - fraction_h) * c10 + fraction_h * c11
    code = c0 + fraction_j * (c1 - c0)
    code = np.maximum(code - CAPACITY_INSET_CODES, 0.)
    saturation = np.exp2(log_min + code / 65535. * (log_max - log_min))

    # Approximate the two neighboring face branches with the adjacent atlas
    # knots. The correction is active only when the current hue cell forms a
    # local valley and its two branch values are close enough to be a crease.
    previous_h = (lower_h - 1) % HUE_COUNT
    following_h = (upper_h + 1) % HUE_COUNT
    left = (1. - fraction_j) * c00 + fraction_j * c10
    right = (1. - fraction_j) * c01 + fraction_j * c11
    previous = ((1. - fraction_j) * sample[lower_j, previous_h]
                + fraction_j * sample[upper_j, previous_h])
    following = ((1. - fraction_j) * sample[lower_j, following_h]
                 + fraction_j * sample[upper_j, following_h])
    left_value = np.exp2(log_min + np.maximum(left - CAPACITY_INSET_CODES, 0.)
                          / 65535. * (log_max - log_min))
    right_value = np.exp2(log_min + np.maximum(right - CAPACITY_INSET_CODES, 0.)
                           / 65535. * (log_max - log_min))
    local_valley = (left <= previous) & (right <= following)
    minimum = np.minimum(left_value, right_value)
    width = CREASE_SMOOTHING * np.maximum(minimum, 1.e-12)
    difference = np.abs(left_value - right_value)
    blend = np.clip((width - difference) / width, 0., 1.)
    smooth = minimum - blend ** 3 * width / 6.
    active = local_valley & (difference < width)
    return np.where(active, np.minimum(saturation, smooth), saturation)


def emit_table_source(tables, *, prefix="PG_OUTPUT_CAPACITY"):
    """Emit uint16 literals and constants for generated DCTL source."""
    tables = tuple(np.asarray(table, dtype=np.uint16) for table in tables)
    if len(tables) != 3 or any(table.shape != (J_COUNT, HUE_COUNT) for table in tables):
        raise ValueError(f"Expected three {(J_COUNT, HUE_COUNT)} uint16 capacity tables")

    def float_literal(value):
        text = format(float(value), ".9g")
        if "." not in text and "e" not in text and "E" not in text:
            text += ".0"
        return text + "f"

    lines = [
        f"#define {prefix}_J_COUNT {J_COUNT}",
        f"#define {prefix}_HUE_COUNT {HUE_COUNT}",
        f"#define {prefix}_LOG_MIN {float_literal(LOG_SATURATION_MIN)}",
        f"#define {prefix}_LOG_MAX {float_literal(LOG_SATURATION_MAX)}",
        f"#define {prefix}_INSET_CODES {float_literal(CAPACITY_INSET_CODES)}",
        f"#define {prefix}_LOOKUP_SAFETY {float_literal(LOOKUP_SAFETY_SCALE)}",
        f"#define {prefix}_CREASE_SMOOTHING {float_literal(CREASE_SMOOTHING)}",
        f"#define {prefix}_INV_J {float_literal(J_COUNT / 1.0)}",
        f"#define {prefix}_INV_HUE {float_literal(HUE_COUNT / (2.0 * np.pi))}",
    ]
    for gamut, table in enumerate(tables):
        values = ",".join(str(int(value)) for value in np.asarray(table).ravel())
        lines.append(f"__CONSTANT__ unsigned short {prefix}_{gamut}[{J_COUNT * HUE_COUNT}] = {{{values}}};")
    return "\n".join(lines) + "\n"

