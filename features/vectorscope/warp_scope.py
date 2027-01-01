"""Final-result density analysis for the Warp Gizmo."""

from dataclasses import dataclass

import numpy as np

from ...kernel.pg014_spec import TONING_J
from . import analysis, appearance_scope


@dataclass(frozen=True)
class Drag:
    """A warmed edit always needs the disk, and optionally the pressed ring."""

    band: int | None = None


@dataclass(frozen=True, eq=False)
class Preview:
    drag: Drag
    disk: np.ndarray
    ring: np.ndarray | None

    def covers(self, drag):
        return (drag == self.drag and self.disk is not None
                and (self.drag.band is None or self.ring is not None))


def analyze(final_rgb, appearance, space, *, size=analysis.SIZE, drag=None):
    """Return all six immutable traces, or only the requested drag view."""
    rgb = np.asarray(final_rgb, dtype=np.float64)
    cam = np.asarray(appearance, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("Warp scope RGB input must be a nonempty image")
    if cam.shape != (*rgb.shape[:2], 4):
        raise ValueError("Warp scope appearance must match RGB input")
    if type(size) is not int or size < 1:
        raise ValueError("Warp scope size must be a positive integer")

    if drag is not None and drag.band is not None and not 0 <= drag.band < len(TONING_J):
        raise ValueError("Unknown Toning band")

    anchors = np.asarray(TONING_J)
    boundaries = (anchors[:-1] + anchors[1:]) * .5

    ja, a, b, alpha = cam.reshape(-1, 4).T
    rgb = rgb.reshape(-1, 3)
    valid = (np.isfinite(rgb).all(axis=-1) & np.isfinite(cam.reshape(-1, 4)).all(axis=-1)
             & (alpha > 0.))
    if not np.any(valid):
        return _empty_traces(size, drag)

    ja, a, b, alpha, rgb = (value[valid] for value in (ja, a, b, alpha, rgb))
    coordinates = appearance_scope.saturation_coordinates(ja, np.column_stack((a, b)))
    matrix = analysis.linear_to_rec709(space)
    with np.errstate(over="ignore", invalid="ignore"):
        code = analysis.rec709_code(rgb @ matrix.T)
    finite = np.isfinite(coordinates).all(axis=-1) & np.isfinite(code).all(axis=-1)
    if not np.any(finite):
        return _empty_traces(size, drag)
    coordinates, alpha, code, ja = (
        value[finite] for value in (coordinates, alpha, code, ja))
    columns = np.minimum(((coordinates[:, 0] + 1.) * .5 * size).astype(int), size - 1)
    rows = np.minimum(((coordinates[:, 1] + 1.) * .5 * size).astype(int), size - 1)
    bins = rows * size + columns
    bands = np.searchsorted(boundaries, np.abs(ja), side="right")
    weights = np.minimum(alpha, 1.)

    # Keep the sum in band order for identical floating-point results.
    traces = []
    all_mass = np.zeros((size, size), dtype=np.float64)
    all_energy = np.zeros((size, size, 3), dtype=np.float64)
    for band in range(len(TONING_J)):
        selected = bands == band
        mass, energy = analysis.bin_colors(
            bins[selected], (size, size), weights[selected], code[selected],
        )
        all_mass += mass
        all_energy += energy
        if drag is None or drag.band == band:
            traces.append(_trace(mass, energy))
    disk = _trace(all_mass, all_energy)
    if drag is not None:
        return Preview(drag, disk, traces[0] if traces else None)
    return (*traces, disk)


def _trace(mass, energy):
    return analysis.trace_rgba(*analysis.splat_components(mass, energy))


def _empty_traces(size, drag):
    empty = np.zeros((size, size, 4), dtype=np.float32)
    empty.setflags(write=False)
    if drag is not None:
        return Preview(drag, empty, empty if drag.band is not None else None)
    return (empty,) * (len(TONING_J) + 1)


__all__ = ("Drag", "Preview", "analyze")
