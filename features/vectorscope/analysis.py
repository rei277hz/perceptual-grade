"""Rec.709 Cb/Cr density analysis for the Linear Gizmo scope."""

from dataclasses import dataclass
from math import prod

import numpy as np

from ...kernel import linear as color_linear
from ...kernel import spec
from . import white_target


SIZE = 144
CHROMA_LIMIT = 0.65
_DISPLAY_GAIN = 65535.0
_Y = np.asarray(spec.REC709_LUMA, dtype=np.float64)
_COLOR_BARS = (("R", (1, 0, 0)), ("Y", (1, 1, 0)), ("G", (0, 1, 0)),
               ("C", (0, 1, 1)), ("B", (0, 0, 1)), ("M", (1, 0, 1)))
_GAUSSIAN_SIGMA = 1.0
_GAUSSIAN_RADIUS = 3
_GAUSSIAN_OFFSETS = np.arange(-_GAUSSIAN_RADIUS, _GAUSSIAN_RADIUS + 1)
_GAUSSIAN_KERNEL = np.exp(-0.5 * np.square(_GAUSSIAN_OFFSETS / _GAUSSIAN_SIGMA))


def linear_to_rec709(space):
    if space not in color_linear.SPACES:
        raise ValueError("Unsupported vectorscope working space: " + str(space))
    return (np.asarray(color_linear.xyz_to_rgb("Linear Rec.709"))
            @ np.asarray(color_linear.bradford(
                color_linear.SPACES[space][1],
                color_linear.SPACES["Linear Rec.709"][1],
            ))
            @ np.asarray(color_linear.rgb_to_xyz(space)))


def chroma(code):
    """Return Cb and Cr from Rec.709 code RGB."""
    code = np.asarray(code, dtype=np.float64)
    luma = code @ _Y
    cb = (code[..., 2] - luma) / spec.CB_SCALE
    cr = (code[..., 0] - luma) / spec.CR_SCALE
    return cb, cr


def color_bar_targets():
    """Return labeled Cb/Cr positions of the 75% Rec.709 code-space bars."""
    labels, code = zip(*_COLOR_BARS)
    cb, cr = chroma(0.75 * np.asarray(code))
    return tuple(zip(labels, cb.tolist(), cr.tolist()))


def _project_linear_rgb(rgb, matrix, to_rec709):
    with np.errstate(over="ignore", invalid="ignore"):
        return (rgb @ matrix.T) @ to_rec709.T


def rec709_code(rgb):
    """Convert signed linear Rec.709 to the code RGB used to tint density bins."""
    with np.errstate(over="ignore", invalid="ignore"):
        magnitude = np.abs(rgb)
        return np.sign(rgb) * np.where(
            magnitude < 0.018,
            4.5 * magnitude,
            1.099 * np.power(magnitude, 0.45) - 0.099,
        )


def _code_chroma(rgb):
    code = rec709_code(rgb)
    with np.errstate(over="ignore", invalid="ignore"):
        cb, cr = chroma(code)
        return code, cb, cr


def _project_rgb(rgb, matrix, to_rec709):
    return _code_chroma(_project_linear_rgb(rgb, matrix, to_rec709))


def _project(rgb, matrix, to_rec709):
    _code, cb, cr = _project_rgb(rgb, matrix, to_rec709)
    return cb, cr


@dataclass(frozen=True, eq=False)
class _PlotSamples:
    rgba: np.ndarray
    transform: np.ndarray
    linear: np.ndarray
    code: np.ndarray
    inside: np.ndarray
    cr: np.ndarray
    cb: np.ndarray
    edges: np.ndarray

    def bins(self):
        size = len(self.edges) - 1
        rows = np.minimum(np.searchsorted(self.edges, self.cr, side="right") - 1, size - 1)
        columns = np.minimum(np.searchsorted(self.edges, self.cb, side="right") - 1, size - 1)
        return rows * size + columns

    def weights(self):
        return np.clip(self.rgba[self.inside, 3], 0.0, 1.0)

    def histogram(self, bins):
        size = len(self.edges) - 1
        return bin_colors(bins, (size, size), self.weights(), self.code[self.inside])


def bin_colors(bins, shape, weights, code):
    """Sum alpha mass and alpha-weighted Rec.709 display RGB into the same bins."""
    count = prod(shape)
    rgb_energy = weights[:, None] * np.clip(code, 0., 1.)
    mass = np.bincount(bins, weights=weights, minlength=count).reshape(shape)
    energy = np.stack([
        np.bincount(bins, weights=channel, minlength=count).reshape(shape)
        for channel in rgb_energy.T
    ], axis=-1)
    return mass, energy


def _plot_samples(rgba, linear_matrix, space, size):
    rgba = np.asarray(rgba, dtype=np.float64)
    matrix = np.asarray(linear_matrix, dtype=np.float64)
    if rgba.ndim != 3 or rgba.shape[-1] != 4 or min(rgba.shape[:2]) < 1:
        raise ValueError("Vectorscope input must be a nonempty RGBA image")
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Vectorscope Linear matrix must be finite and 3 by 3")
    if type(size) is not int or size < 1:
        raise ValueError("Vectorscope size must be a positive integer")

    to_rec709 = linear_to_rec709(space)
    linear = _project_linear_rgb(rgba[..., :3], matrix, to_rec709)
    code, cb, cr = _code_chroma(linear)
    alpha = rgba[..., 3]
    valid = (np.isfinite(cb) & np.isfinite(cr) & np.isfinite(alpha)
             & (alpha > 0.0))
    inside = (valid & (np.abs(cb) <= CHROMA_LIMIT)
              & (np.abs(cr) <= CHROMA_LIMIT))
    edges = np.linspace(-CHROMA_LIMIT, CHROMA_LIMIT, size + 1)
    return _PlotSamples(rgba, to_rec709 @ matrix, linear, code, inside, cr[inside], cb[inside], edges)


def normalize_histogram(histogram):
    """Convert raw histogram weights to immutable display density."""
    total = float(histogram.sum())
    if total > 0.0:
        normalized = histogram / total
        log_density = np.log1p(_DISPLAY_GAIN * normalized) / np.log1p(_DISPLAY_GAIN)
        brightness = np.expm1(-log_density) / np.expm1(-1.0)
    else:
        brightness = np.zeros_like(histogram, dtype=np.float64)
    result = np.asarray(brightness, dtype=np.float32)
    result.setflags(write=False)
    return result


def color_histogram(rgba, linear_matrix, space, *, size=SIZE):
    """Sum sample alpha and alpha-weighted display RGB in matching bins."""
    plot = _plot_samples(rgba, linear_matrix, space, size)
    return plot.histogram(plot.bins())


def _gaussian_normalization(size):
    start = _GAUSSIAN_RADIUS
    return np.convolve(np.ones(size), _GAUSSIAN_KERNEL, mode="full")[start:start + size]


def _splat_axis(grid, normalization):
    # Normalize each source bin by the part of its kernel inside the plot.
    size = grid.shape[0]
    radius = _GAUSSIAN_RADIUS
    grid = np.asarray(grid, dtype=np.float64)
    padded = np.pad(grid / normalization[:, None, None], ((radius, radius), (0, 0), (0, 0)))
    splatted = np.zeros_like(grid, dtype=np.float64)
    for index, weight in enumerate(_GAUSSIAN_KERNEL):
        splatted += weight * padded[index:index + size]
    return splatted


def splat_components(mass, energy):
    """Spread each bin's mass and associated components over a one-bin Gaussian."""
    height, width = mass.shape
    return _splat_components(mass, energy, _gaussian_normalization(height),
                             _gaussian_normalization(width))


def _splat_components(mass, energy, row_weights, column_weights):
    grid = np.concatenate((mass[..., None], energy), axis=-1)
    rows = _splat_axis(grid, row_weights)
    splatted = _splat_axis(rows.swapaxes(0, 1), column_weights).swapaxes(0, 1)
    return splatted[..., 0], splatted[..., 1:]


def trace_components(rgba, linear_matrix, space, *, size=SIZE):
    """Return Gaussian-splatted density mass and measured Rec.709 RGB energy."""
    return splat_components(*color_histogram(rgba, linear_matrix, space, size=size))


def trace_rgba(mass, energy):
    """Encode peak-normalized tint and display density as straight-alpha RGBA."""
    rgba = np.zeros((*mass.shape, 4), dtype=np.float32)
    color = rgba[..., :3]
    # The shared mass divisor cancels when normalizing the mean by its peak.
    bounded = np.clip(energy, 0.0, mass[..., None])
    peak = bounded.max(axis=-1)
    np.divide(bounded, peak[..., None], out=color, where=peak[..., None] > 0.0)
    color[(mass > 0.0) & (peak == 0.0)] = 1.0
    rgba[..., 3] = normalize_histogram(mass)
    rgba.setflags(write=False)
    return rgba


def analyze(rgba, linear_matrix, space, *, size=SIZE):
    """Produce the display trace from a captured Grade input."""
    return trace_rgba(*trace_components(rgba, linear_matrix, space, size=size))


@dataclass(frozen=True, eq=False)
class WhiteInputs:
    """Only the immutable arrays the selector needs from one Linear plot."""

    rgba: np.ndarray
    linear: np.ndarray
    inside: np.ndarray
    bins: np.ndarray
    mass: np.ndarray
    transform: np.ndarray
    sources: np.ndarray | None

    def select(self, cancel=None):
        try:
            return white_target.select(
                self.rgba, self.linear, self.inside, self.bins, self.mass, _GAUSSIAN_KERNEL,
                _gaussian_normalization(len(self.mass)), self.transform, sources=self.sources,
                cancel=cancel,
            )
        except (FloatingPointError, np.linalg.LinAlgError):
            return None


def linear_trace(rgba, linear_matrix, space, *, sources=None, size=SIZE):
    """Make the plot once, leaving target selection to a separate worker."""
    plot = _plot_samples(rgba, linear_matrix, space, size)
    bins = plot.bins()
    mass, energy = plot.histogram(bins)
    normalization = _gaussian_normalization(size)
    mass, energy = _splat_components(mass, energy, normalization, normalization)
    arrays = (plot.rgba.view(), plot.linear, plot.inside, bins, mass, plot.transform,
              None if sources is None else sources.view())
    for array in arrays:
        if array is not None:
            array.setflags(write=False)
    return trace_rgba(mass, energy), WhiteInputs(*arrays)


def analyze_with_white_target(rgba, linear_matrix, space, *, sources=None, size=SIZE):
    """Analyze the Linear trace and freeze a cohort from the same capture."""
    trace, inputs = linear_trace(rgba, linear_matrix, space, sources=sources, size=size)
    return trace, inputs.select()


__all__ = ("CHROMA_LIMIT", "SIZE", "analyze", "analyze_with_white_target", "bin_colors",
           "chroma", "color_bar_targets", "color_histogram",
           "linear_to_rec709", "normalize_histogram", "rec709_code", "splat_components", "trace_components",
           "trace_rgba")
