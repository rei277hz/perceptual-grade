"""Density and hue analysis for final Grade appearance coordinates."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ...color_core.linear import rgb_to_xyz
from ...color_core.modcam16 import encode_cones, signed_hk
from ...kernel.pg01_spec import SATURATION_PIVOT
from ...kernel.prepare import prepare_linear
from .analysis import normalize_histogram, splat_components


LIGHTNESS_KNEE = 100.
_KNEE_POSITION = .8
_KNEE_SOFTNESS = .15
_WIDTH = 288
_HEIGHT = 144
_LUMINANCE = .6
_REC709_LUMINANCE = np.asarray(rgb_to_xyz("Linear Rec.709"))[1]
_FULL_HUE_CHROMA = 4.
_FULL_HUE_SATURATION = .04


@dataclass(frozen=True, eq=False)
class AppearanceScope:
    rgba: np.ndarray
    peak_j: float


@dataclass(frozen=True, eq=False)
class AppearanceFeatures:
    """Shared finite appearance samples for Tone histogram and distribution."""
    shape: tuple[int, int]
    ja: np.ndarray
    a: np.ndarray
    b: np.ndarray
    alpha: np.ndarray
    chroma: np.ndarray
    lightness: np.ndarray


def features(rgba):
    """Compute common finite, alpha-positive appearance features once."""
    pixels = np.asarray(rgba, dtype=np.float64)
    if pixels.ndim != 3 or pixels.shape[-1] != 4 or min(pixels.shape[:2]) < 1:
        raise ValueError("Appearance scope input must be a nonempty RGBA image")
    finite = np.isfinite(pixels).all(axis=-1) & (pixels[..., 3] > 0.)
    samples = pixels[finite]
    ja, a, b, alpha = samples.T
    with np.errstate(over="ignore", invalid="ignore"):
        chroma = np.hypot(a, b)
        lightness = signed_hk(ja, chroma)
    valid = np.isfinite(lightness)
    return AppearanceFeatures(
        pixels.shape[:2], ja[valid], a[valid], b[valid], alpha[valid],
        chroma[valid], lightness[valid],
    )


def _smooth_positive(value):
    return .5 * (value + np.hypot(value, _KNEE_SOFTNESS))


_BLACK_OFFSET = _smooth_positive(-1.)
_KNEE_OFFSET = _smooth_positive(0.) - _BLACK_OFFSET


def lightness_max(peak_j):
    peak_j = float(peak_j)
    if not np.isfinite(peak_j) or peak_j <= 0.:
        raise ValueError("Appearance peak J must be finite and positive")
    return LIGHTNESS_KNEE * peak_j


def lightness_position(j, peak_j):
    """Return the unclipped plot position of raw J_HK for this peak."""
    maximum = lightness_max(peak_j) / LIGHTNESS_KNEE
    max_offset = _smooth_positive(maximum - 1.) - _BLACK_OFFSET
    slope_change = ((1. - _KNEE_POSITION * maximum)
                    / (max_offset - maximum * _KNEE_OFFSET))
    low_slope = _KNEE_POSITION - slope_change * _KNEE_OFFSET
    value = np.asarray(j, dtype=np.float64) / LIGHTNESS_KNEE
    highlight = _smooth_positive(value - 1.) - _BLACK_OFFSET
    return low_slope * value + slope_change * highlight


def saturation_position(saturation):
    """Project raw C/|J_A| onto the Appearance axis and Warp radius for display."""
    s = np.asarray(saturation, dtype=np.float64)
    # With x = min(s/p, p/s), each end is half of
    # 1 - (1-x)/hypot(1-x, sqrt(1.5*x)). Rationalize near zero.
    x = np.minimum(s, SATURATION_PIVOT) / np.maximum(s, SATURATION_PIVOT)
    gap = 1. - x
    length = np.sqrt(gap * gap + 1.5 * x)
    distance = .75 * x / (length * (length + gap))
    return np.where(s == SATURATION_PIVOT, .5, np.where(s < SATURATION_PIVOT, distance, 1. - distance))


def saturation_value(position):
    """Recover raw saturation from a pointer on either plot, including the rim."""
    u = np.clip(np.asarray(position, dtype=np.float64), 0., 1.)
    # Solve for sqrt(min(s/p, p/s)) on the nearer half. Use the reciprocal
    # root to avoid subtracting nearly equal terms at the center of the disk.
    with np.errstate(divide="ignore"):
        t = np.sqrt(1.5) * np.abs(2. * u - 1.) / (2. * np.sqrt(u * (1. - u)))
        ratio = (2. / (np.hypot(t, 2.) + t))**2
        return np.where(u < .5, SATURATION_PIVOT * ratio, SATURATION_PIVOT / ratio)


def saturation_coordinates(ja, ab):
    """Project modCAM16 samples onto the Warp unit disk (+a up, +b left)."""
    ab = np.asarray(ab, dtype=np.float64)
    a, b = ab[..., 0], ab[..., 1]
    chroma = np.hypot(a, b)
    saturation = np.where(chroma > 0., np.inf, 0.)
    with np.errstate(over="ignore"):
        np.divide(chroma, np.abs(ja), out=saturation, where=np.asarray(ja) != 0.)
    xy = np.stack((-b, a), axis=-1)
    direction = np.divide(xy, chroma[..., None], out=np.zeros_like(xy),
                          where=chroma[..., None] > 0.)
    return direction * saturation_position(saturation)[..., None]


def _palette_anchors():
    space = "Linear Rec.709"
    swatches = np.array(((1., 0., 0.), (1., 1., 0.), (0., 1., 0.),
                         (0., 1., 1.), (0., 0., 1.), (1., 0., 1.)))
    opponent = encode_cones(swatches @ prepare_linear(space=space).to_cones.T).q[:, 1:]
    hue = np.arctan2(opponent[:, 1], opponent[:, 0])
    luminance = swatches @ _REC709_LUMINANCE
    # Preserve each swatch's RGB direction from gray at fixed linear luminance.
    scale = np.minimum(_LUMINANCE / luminance, (1. - _LUMINANCE) / (1. - luminance))
    rgb = _LUMINANCE + scale[:, None] * (swatches - luminance[:, None])
    return hue, rgb


_HUE_ANCHORS, _RGB_ANCHORS = _palette_anchors()


def _trace(mass, hue_vector):
    rgba = np.zeros((*mass.shape, 4), dtype=np.float32)
    occupied = mass > 0.
    x, y = hue_vector[occupied].T
    hue = np.arctan2(y, x)
    coherence = np.minimum(np.hypot(x, y) / mass[occupied], 1.)
    rgb = np.column_stack([np.interp(hue, _HUE_ANCHORS, channel, period=2. * np.pi)
                           for channel in _RGB_ANCHORS.T])
    rgba[occupied, :3] = _LUMINANCE + coherence[:, None] * (rgb - _LUMINANCE)
    rgba[..., 3] = normalize_histogram(mass)
    rgba.setflags(write=False)
    return rgba


def analyze(rgba, peak_j, *, shared=None):
    """Plot final (J_A, a, b, alpha) samples using the selected peak range."""
    shared = features(rgba) if shared is None else shared
    if not isinstance(shared, AppearanceFeatures):
        raise TypeError("Appearance features must be a shared AppearanceFeatures value")
    ja, a, b, alpha = shared.ja, shared.a, shared.b, shared.alpha
    chroma, lightness = shared.chroma, shared.lightness
    weights = np.minimum(alpha, 1.)
    maximum = lightness_max(peak_j)
    # Captures store the neutral endpoint at float32 precision.
    visible = lightness <= max(maximum, float(np.float32(maximum)))
    ja, a, b, chroma, lightness, weights = (
        channel[visible] for channel in (ja, a, b, chroma, lightness, weights))
    saturation = np.where(chroma > 0., np.inf, 0.)
    with np.errstate(over="ignore"):
        np.divide(chroma, np.abs(ja), out=saturation, where=ja != 0.)
    positions = np.clip(lightness_position(lightness, peak_j), 0., 1.)
    rows = np.minimum((_HEIGHT * positions).astype(int), _HEIGHT - 1)
    cols = np.minimum((_WIDTH * saturation_position(saturation)).astype(int), _WIDTH - 1)
    bins = rows * _WIDTH + cols

    hue = np.arctan2(b, a)
    reliability = np.minimum(np.minimum(chroma, _FULL_HUE_CHROMA) / _FULL_HUE_CHROMA,
                             np.minimum(saturation, _FULL_HUE_SATURATION) / _FULL_HUE_SATURATION)
    hue_weight = weights * reliability
    grid = np.stack([np.bincount(bins, weights=component, minlength=_WIDTH * _HEIGHT)
                     for component in (weights, hue_weight * np.cos(hue), hue_weight * np.sin(hue))])
    grid = grid.reshape(3, _HEIGHT, _WIDTH)
    mass, hue_vector = splat_components(grid[0], np.moveaxis(grid[1:], 0, -1))
    return AppearanceScope(_trace(mass, hue_vector), float(peak_j))


@lru_cache(maxsize=4)
def rescale(scope, peak_j):
    """Rescale a retained raster to a new peak range."""
    if scope.peak_j == peak_j:
        return scope
    new_maximum = lightness_max(peak_j)
    old_maximum = lightness_max(scope.peak_j)
    samples = np.linspace(0., new_maximum, 4097)
    new_positions = lightness_position(samples, peak_j)
    target_positions = (np.arange(_HEIGHT, dtype=np.float64) + .5) / _HEIGHT
    sample_j = np.interp(target_positions, new_positions, samples)
    source_positions = lightness_position(sample_j, scope.peak_j)
    # Match the scope texture's nearest-neighbor sampling.
    rows = np.clip((source_positions * _HEIGHT).astype(int), 0, _HEIGHT - 1)
    rgba = scope.rgba[rows]
    rgba[sample_j > old_maximum] = 0.
    rgba.setflags(write=False)
    return AppearanceScope(rgba, peak_j)
