"""Analytic, forward-only compression in the consuming node's scene gamut."""
from functools import lru_cache

import numpy as np

from . import spec
from .settings import OutputSettings


GAMUTS = ("ACEScg", "Linear Rec.2020", "Linear Rec.709")


@lru_cache(maxsize=3)
def _basis(space):
    # Output uses the scene basis alone, independent of the Grade's Linear edits.
    from .prepare import prepare_linear
    basis = prepare_linear(space=space)
    if not np.all(basis.to_cones > 0.):
        raise ValueError("Output requires strictly positive RGB-to-LMS coefficients")
    return basis


@lru_cache(maxsize=3)
def output_basis_pixels(space):
    """Six immutable RGB vectors encode the two neutral-preserving transforms."""
    from .lut import basis_pixels
    basis = _basis(space)
    pixels = basis_pixels(basis.to_cones, basis.from_cones)
    pixels.flags.writeable = False
    return pixels


def _transform(x, matrix):
    gray = x[:, 1:2]
    return gray + (x - gray) @ matrix.T


def _distance(direction, matrix):
    """Find the first channel to reach zero, in reciprocal ray coordinates."""
    linear = matrix @ direction
    quadratic = matrix @ (direction * direction)
    disc = linear * linear - quadratic
    roots = np.where(disc >= 0., np.sqrt(np.maximum(disc, 0.)) - linear, 0.)
    return np.maximum(0., roots.max(axis=0))


def _ray(cones, matrix):
    """Keep channels contiguous through both products and the per-pixel maximum."""
    direction = np.empty((3, len(cones)), dtype=np.float64)
    np.abs(cones.T, out=direction)
    np.sqrt(direction, out=direction)
    np.copysign(direction, cones.T, out=direction)
    r, g, blue = direction
    neutral = g + (2. * (r - g) + .05 * (blue - g)) / 3.05
    direction -= neutral
    return direction, neutral, _distance(direction, matrix)


def _usage(neutral, radius):
    """Consume the scratch radius. Nonpositive neutrals have no physical capacity."""
    positive = neutral > 0.
    radius[~positive] = np.inf
    with np.errstate(over="ignore"):
        return np.divide(radius, neutral, out=radius, where=positive)


def gamut_usage(rgb, space):
    """Measure final scene RGB samples when the compressor's ray is unavailable."""
    basis = _basis(space)
    _, neutral, radius = _ray(_transform(rgb, basis.to_cones), basis.from_cones)
    return _usage(neutral, radius)


def _compress_ray(direction, neutral, radius, settings):
    """Return changed indices, final LMS and the corresponding shoulder radii."""
    capacity = np.abs(neutral)
    rows = np.flatnonzero(radius > settings.protection * capacity)
    if not rows.size:
        return rows, direction.T[:0], radius[:0]
    c, b = radius[rows], capacity[rows]
    start, width = settings.protection * b, (1. - settings.protection) * b
    excess = c - start
    # Only the smaller / larger ratio is raised to a fractional power.
    small = np.minimum(excess, width)
    t = (small / np.maximum(excess, width))**spec.COMPRESSION_POWER
    coefficient = settings.compression_coefficient
    divisor = np.where(excess <= width, 1. + coefficient * t, t + coefficient)
    u = start + small / divisor**(1. / spec.COMPRESSION_POWER)
    if coefficient == 1.:
        np.minimum(u, b, out=u)
    changed = u < c
    rows = rows[changed]
    c, b, u = c[changed], b[changed], u[changed]
    q = neutral[rows, None] + (u / c)[:, None] * direction.T[rows]
    mapped = q * np.abs(q)
    if settings.compression_density:
        # At zero capacity q is black and needs no exposure change.
        delta = ((u - c) / (c + b)) * np.divide(b, u + b, out=np.zeros_like(b), where=b > 0.)
        mapped *= np.exp2(spec.DENSITY_EXPOSURE * settings.compression_density * delta)[:, None]
    return rows, mapped, u


def output_chart(chart, grade, settings, *, tint):
    """Compute Tone and Warp directly from the Grade's adapted LMS.

    Without clipping, the scene RGB conversion and its inverse cancel.
    Only Warp needs RGB for the disk tint. Leave cached coordinates intact.
    """
    from .prepare import encode_cones
    if settings.clip_negative:
        raise ValueError("Clip Negative requires scene RGB")
    if not settings.compression_coefficient:
        return (grade._decode(chart) if tint else None), chart
    cones = grade._decode_cones(chart).reshape(-1, 3)
    rows, mapped, _ = _compress_ray(*_ray(cones, grade.from_cones), settings)
    if rows.size:
        cones[rows] = mapped
        chart = chart.copy()
        chart.reshape(-1, 3)[rows] = encode_cones(mapped)
    rgb = _transform(cones, grade.from_cones).reshape(chart.shape) if tint else None
    return rgb, chart


def _output_rgb(rgba, settings, space, *, measure):
    opened = np.asarray(rgba, dtype=np.float64)
    if opened.shape[-1:] != (4,) or not np.isfinite(opened).all():
        raise ValueError("Output requires finite RGBA pixels")
    if space not in GAMUTS:
        raise ValueError(f"Unsupported scene RGB space: {space}")
    compress = settings.compression_coefficient
    if not compress and not settings.clip_negative:
        return opened, None
    result = opened.copy()
    rgb = result.reshape(-1, 4)[:, :3]
    usage = None
    if compress:
        basis = _basis(space)
        direction, neutral, radius = _ray(_transform(rgb, basis.to_cones), basis.from_cones)
        rows, mapped, u = _compress_ray(direction, neutral, radius, settings)
        if rows.size:
            rgb[rows] = _transform(mapped, basis.from_cones)
        if measure:
            # Density scales both radius and capacity by the same factor.
            radius[rows] = u
            usage = _usage(neutral, radius)
    if settings.clip_negative:
        if usage is not None:
            clipped = np.flatnonzero(np.any(rgb < 0., axis=1))
        np.maximum(rgb, 0., out=rgb)
        if usage is not None and clipped.size:
            usage[clipped] = gamut_usage(rgb[clipped], space)
    if not np.isfinite(rgb).all():
        raise ValueError("Output produced nonfinite RGB")
    return result, usage


def output_rgb(rgba, settings=OutputSettings(), space="Linear Rec.709"):
    """Apply the shoulder once, then optionally clip negative scene channels."""
    return _output_rgb(rgba, settings, space, measure=False)[0]


def scope_output_rgb(rgba, settings, space):
    """Return final RGBA and any reusable usage measurements for the Output scope."""
    result, usage = _output_rgb(rgba, settings, space, measure=True)
    return result, None if usage is None else usage.reshape(result.shape[:-1])


def inspect_output_rgb(rgba, settings=OutputSettings(), space="Linear Rec.709"):
    opened = np.asarray(rgba, dtype=np.float64)
    mapped = output_rgb(opened, settings, space)
    return opened, mapped, np.any(mapped[..., :3] != opened[..., :3], axis=-1)
