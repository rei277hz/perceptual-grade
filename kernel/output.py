"""PG 0.1.4 forward-only Output in the consuming node's scene gamut."""
from functools import lru_cache

import numpy as np

from . import pg014_spec as spec
from .pg012_capacity import TABLE
from .settings import OutputSettings, Settings


GAMUTS = ("ACEScg", "Linear Rec.2020", "Linear Rec.709")


@lru_cache(maxsize=3)
def _chart(space):
    from .prepare import prepare
    return prepare(Settings(space=space))


@lru_cache(maxsize=3)
def capacity_pixels(space):
    """One immutable scene basis and cone table for Grade and Stack templates.

    Each coefficient texel contains the four corners of a cell, including
    cyclic hue wrap. Sampling explicitly avoids mipmaps and filtering across
    unrelated coefficients. The six final columns store the scene matrices.
    """
    from .lut import basis_pixels
    table = TABLE[GAMUTS.index(space)]
    pixels = np.ones((33, 103, 4), dtype=np.float32)
    pixels[:, 0, :3] = table[:, :3]
    pixels[:, 1:97, 0] = table[:, 3:]
    pixels[:, 1:97, 1] = np.roll(table[:, 3:], -1, axis=1)
    pixels[:-1, 1:97, 2:] = pixels[1:, 1:97, :2]
    basis = _chart(space).linear
    pixels[0, 97:] = basis_pixels(basis.to_cones, basis.from_cones)[0]
    pixels.flags.writeable = False
    return pixels


def _capacity(table, hue, height):
    r = spec.WHITE_RESPONSE * (.01 * height)**(1. / spec.GAMMA)
    return _capacity_at_response(table, hue, r)


def _capacity_at_response(table, hue, r):
    d = r / (r + .5) - .5
    a = abs(d)
    y = 16. + np.sign(d) * np.minimum(96.*a, np.minimum(4. + 32.*a, 8. + 16.*a))
    j = np.minimum(y.astype(np.int32), 31)
    w = y - j

    def sample(column):
        lo, hi = table[j, column], table[j + 1, column]
        return lo + w * (hi - lo)

    red, green, blue = (sample(k) for k in range(3))
    h = (hue - red) % 360. + red
    sector = (h >= green).astype(np.int32) + (h >= blue)
    start = np.where(h < green, red, np.where(h < blue, green, blue))
    end = np.where(h < green, green, np.where(h < blue, blue, red + 360.))
    x = 32. * (h - start) / (end - start)
    i = np.minimum(x.astype(np.int32), 31)
    index = 32 * sector + i
    left, right = sample(3 + index), sample(3 + (index + 1) % 96)
    return r / (left + (x - i) * (right - left))


def _compress_chart(q, settings, space):
    """Map chart points in place and return the mask that needs RGB decoding."""
    coefficient = settings.compression_coefficient
    if not coefficient:
        return np.zeros(len(q), dtype=bool)
    table = TABLE[GAMUTS.index(space)].astype(np.float64)
    ja, a, b = q.T
    c = np.hypot(a, b)
    r = spec.WHITE_RESPONSE * (.01 * abs(ja))**(1. / spec.GAMMA)
    # The reciprocal radius interpolates four positive table values. Even
    # the largest entry gives a lower bound on capacity at every hue.
    # Leave a roundoff margin and run the full shoulder near the bound.
    upper = table[:, 3:].max() * (1. + 1.e-12)
    candidates = np.flatnonzero(c > settings.protection * (r / upper))
    active = np.zeros(len(q), dtype=bool)
    if not candidates.size:
        return active
    hue = np.degrees(np.arctan2(b[candidates], a[candidates]))
    base = _capacity_at_response(table, hue, r[candidates])
    c = c[candidates]
    start = settings.protection * base
    excess, width = np.maximum(0., c - start), (1. - settings.protection) * base
    # Invert the ratio outside capacity so neither fractional power sees a large argument.
    small, large = np.minimum(excess, width), np.maximum(excess, width)
    t = np.divide(small, large, out=np.zeros_like(c), where=large > 0.)**spec.COMPRESSION_POWER
    divisor = np.where(excess <= width, 1. + coefficient * t, t + coefficient)
    out = start + small / divisor**(1. / spec.COMPRESSION_POWER)
    if coefficient == 1.:
        np.minimum(out, base, out=out)
    changed = (c > start) & (out < c)
    indices = candidates[changed]
    if not indices.size:
        return active
    active[indices] = True
    # Zero capacity maps to black for every positive travel.
    x, y = c[changed], out[changed]
    gain = y / x
    if settings.compression_density:
        limit = base[changed]
        moved = limit > 0.
        x, y, limit = x[moved], y[moved], limit[moved]
        # Stable difference y/(y+limit) - x/(x+limit).
        delta = ((y - x) / (x + limit)) * (limit / (y + limit))
        rows = indices[moved]
        q[rows, 0] *= np.exp2(4. * settings.compression_density * delta)
        gain[moved] *= _capacity(table, hue[changed][moved], abs(q[rows, 0])) / limit
    q[indices, 1:] *= gain[:, None]
    return active


def output_rgb(rgba, settings=OutputSettings(), space="Linear Rec.709"):
    """Apply the shoulder once, then optionally clip negative scene channels."""
    opened = np.asarray(rgba, dtype=np.float64)
    if opened.shape[-1:] != (4,) or not np.isfinite(opened).all():
        raise ValueError("Output requires finite RGBA pixels")
    if space not in GAMUTS:
        raise ValueError(f"Unsupported scene RGB space: {space}")
    compress = settings.compression_enabled and settings.compression_reach > 0.
    if not compress and not settings.clip_negative:
        return opened
    result = opened.copy()
    rgb = result.reshape(-1, 4)[:, :3]
    if compress:
        chart = _chart(space)
        q = chart._encode(rgb)
        active = _compress_chart(q, settings, space)
        if active.any():
            rgb[active] = chart._decode(q[active])
    if settings.clip_negative:
        np.maximum(rgb, 0., out=rgb)
    return result


def inspect_output_rgb(rgba, settings=OutputSettings(), space="Linear Rec.709"):
    opened = np.asarray(rgba, dtype=np.float64)
    mapped = output_rgb(opened, settings, space)
    return opened, mapped, np.any(mapped[..., :3] != opened[..., :3], axis=-1)
