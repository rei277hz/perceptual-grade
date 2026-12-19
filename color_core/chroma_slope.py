"""Hue-preserving rational shoulder in the open signed Appearance chart."""
import math

import numpy as np


# HDR Color Picker RADIUS_K / 75, shared with Appearance Distribution.
SATURATION_AXIS_SCALE = 34.09902169100728 / 75.
# F(j) = 2A - A²/j below A, then F(j) = j without an upper endpoint.
SHADOW_J = 60.
LIMITS = {
    "chroma_compression_strength": (0., 4.),
    "saturation_knee": (0., .95),
    "compression_slope": (-1., 1.),
}


def raw_saturation(position):
    return SATURATION_AXIS_SCALE * position / math.sqrt((1. - position) * (1. + position))


def slope_limit(position):
    return .9 / max(.9, raw_saturation(position))


def validate_path(settings):
    """Check coupled controls after validating their individual ranges."""
    if abs(settings.compression_slope) > slope_limit(settings.saturation_knee) + 1.e-12:
        raise ValueError("Compression Slope magnitude times the decoded Saturation Knee exceeds 0.90")


def _intersection(position, rate):
    """Solve F(j) - rate*j = position with the stable root below the join."""
    gain = 1. - rate
    low = position < gain * SHADOW_J
    b = 2. - np.where(low, position, 0.) / SHADOW_J
    shadow = (2. * SHADOW_J / b) / (1. + np.sqrt(1. - 4. * rate / b / b))
    return np.where(low, shadow, position / gain)


def map_chroma(ja, chroma, settings, *, inverse=False, strict=True):
    """Map signed J_A and chroma. Stack baking can reject unreachable rows individually."""
    strength = settings.chroma_compression_strength
    if not strength:
        return ja, chroma
    knee = raw_saturation(settings.saturation_knee)
    height = np.abs(ja)
    active = chroma > knee * height
    if not np.any(active):
        return ja, chroma

    slope = settings.compression_slope
    steer = active & (height > 0.) & (slope != 0.)
    level = np.where(steer, height, SHADOW_J)
    axis = np.where(level < SHADOW_J, 2. * SHADOW_J - SHADOW_J**2 / level, level)
    # F(j) - slope*C is invariant, so both directions find the same knee.
    intersection = _intersection(axis - slope * chroma, slope * knee)
    start = knee * np.where(steer, intersection, height)
    excess = np.where(active, chroma - start, 0.)
    denominator = 1. + (-strength if inverse else strength) * (excess / 100.)
    if inverse and strict and np.any(denominator <= 0.):
        raise ValueError("Chroma lies outside the inverse rational shoulder")
    radius = np.where(active, start + excess / np.where(denominator > 0., denominator, np.nan), chroma)
    shifted = axis + slope * (radius - chroma)
    mapped = np.where(shifted < SHADOW_J,
                      SHADOW_J**2 / (SHADOW_J + np.maximum(SHADOW_J - shifted, 0.)), shifted)
    return np.where(steer & (radius != chroma), np.copysign(mapped, ja), ja), radius
