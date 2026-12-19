"""Chunked CPU Stack baking in the canonical ACEScg LUT basis."""

import math

import numpy as np

from ....kernel import lut
from ....kernel.prepare import _appearance_radius, prepare_linear
from ....kernel.settings import stack_directions
from ....kernel.warp6 import apply_state as apply_warp
from ....color_core.chroma_slope import map_chroma
from .lut_gpu import PreparedStack, _signature


DISPATCH_SAMPLES = 4096


class StackCPUBackend:
    """Bake ordered complete Grades with NumPy in a private helper process."""

    def create_prepared(self, prepared, working_space, progressive, *, settings=(), directions=None):
        prepared = tuple(prepared)
        if any(item.space != working_space for item in prepared):
            raise ValueError("Stack preparation belongs to another working space")
        if len(settings) != len(prepared):
            raise ValueError("Each prepared Grade requires its settings snapshot")
        directions = stack_directions(len(prepared), directions)
        to_lut, from_lut = lut.basis(working_space)
        return StackLUTBaker(
            prepared, working_space, bool(progressive), tuple(settings),
            directions, to_lut, from_lut,
        )

    def close(self):
        return None


class StackLUTBaker:
    """Evaluate complete Grade snapshots over a bounded number of LUT samples."""

    def __init__(self, prepared, space, progressive, settings, directions,
                 to_lut, from_lut):
        self.prepared = prepared
        self.space = space
        self.progressive = progressive
        self.settings = settings
        self.directions = directions
        self.to_lut = to_lut
        self.from_lut = from_lut
        self.signature = _signature(settings, space, directions)
        self.size = lut.PREVIEW_SIZE if progressive else lut.SIZE
        self._grade = 0
        self._cursor = 0
        self._empty_complete = False
        self._values = None
        self._closed = False
        self._readback_pending = False
        self._inverse_max_residual = 0.0
        self._inverse_approximate = np.zeros(0, dtype=bool)
        self.readback_seconds = {"preview": 0.0, "full": 0.0}
        self.texture_allocation_seconds = {"preview": 0.0, "full": 0.0}
        self._inverse_matrices = self._prepare_inverse_matrices()
        self._target_cones = prepare_linear(space="ACEScg").to_cones
        self._begin_phase()

    @property
    def sample_count(self):
        return self.size ** 3

    def _prepare_inverse_matrices(self):
        matrices = []
        _, from_lut = lut.basis(self.space)
        for index, (grade, direction) in enumerate(zip(self.prepared, self.directions)):
            if direction != "INVERSE":
                matrices.append(None)
                continue
            matrix = grade.linear_to_cones @ from_lut
            packed = np.asarray((
                matrix[:, 0],
                tuple(math.fsum(float(value) for value in row) for row in matrix),
                matrix[:, 2],
            ), dtype=np.float32).astype(np.float64)
            red, neutral, blue = packed
            recovered = np.column_stack((red, neutral - red - blue, blue))
            if np.linalg.matrix_rank(matrix) != 3 or np.linalg.matrix_rank(recovered) != 3:
                raise ValueError(f"Inverse Grade {index + 1} has a singular Linear transform")
            inverse = np.linalg.inv(recovered)
            if not np.isfinite(inverse).all():
                raise ValueError(f"Inverse Grade {index + 1} has a singular Linear transform")
            matrices.append(inverse)
        return tuple(matrices)

    def _begin_phase(self):
        coordinates = lut.axis(lut.SIZE)
        if self.size == lut.PREVIEW_SIZE:
            coordinates = coordinates[::2]
        self._coordinates = np.asarray(coordinates, dtype=np.float32).astype(np.float64)
        self._values = np.empty((self.sample_count, 3), dtype=np.float32)
        self._grade = 0
        self._cursor = 0
        self._empty_complete = False
        self._inverse_max_residual = 0.0
        self._inverse_approximate = np.zeros(self.sample_count, dtype=bool)

    def _points(self, start, count):
        indices = np.arange(start, start + count, dtype=np.int64)
        red = indices // (self.size * self.size)
        green = (indices // self.size) % self.size
        blue = indices % self.size
        return np.column_stack((self._coordinates[red], self._coordinates[green],
                                self._coordinates[blue]))

    def _forward(self, points, grade):
        working = points @ self.from_lut.T
        rgba = np.empty((len(points), 4), dtype=np.float64)
        rgba[:, :3] = working
        rgba[:, 3] = 1.0
        try:
            result = grade.forward_rgb(rgba)
        except (ArithmeticError, FloatingPointError, OverflowError, ValueError) as error:
            raise ArithmeticError(
                "An intermediate Grade could not decode to finite RGB"
            ) from error
        output = result[:, :3] @ self.to_lut.T
        if not np.isfinite(output).all():
            raise ArithmeticError("CPU Stack baking produced nonfinite values")
        return output

    def _forward_rows(self, points, grade):
        """Evaluate inverse candidates independently when one row is out of domain."""
        output = np.full((len(points), 3), np.nan, dtype=np.float64)
        finite = np.isfinite(points).all(axis=1)
        if not np.any(finite):
            return output
        valid_points = points[finite]
        try:
            output[finite] = self._forward(valid_points, grade)
            return output
        except ArithmeticError:
            if len(valid_points) == 1:
                return output
        valid_indices = np.flatnonzero(finite)
        middle = len(valid_indices) // 2
        left = self._forward_rows(points[valid_indices[:middle]], grade)
        right = self._forward_rows(points[valid_indices[middle:]], grade)
        output[valid_indices[:middle]] = left
        output[valid_indices[middle:]] = right
        return output

    @staticmethod
    def _inverse_appearance(chart, grade):
        output = chart.copy()
        chroma = np.hypot(chart[:, 1], chart[:, 2])
        original = chroma
        # Undo the shoulder before solving the radial controls at restored lightness.
        # An unreachable row falls through to the residual-checked prior in _inverse.
        output[:, 0], chroma = map_chroma(chart[:, 0], chroma, grade.appearance, inverse=True, strict=False)
        active = chroma > 0.
        low = np.zeros_like(chroma)
        high = chroma * 160.
        height = np.abs(output[:, 0])
        for _ in range(32):
            middle = .5 * (low + high)
            mapped = _appearance_radius(middle, height, grade.appearance)
            below = mapped < chroma
            low = np.where(active & below, middle, low)
            high = np.where(active & ~below, middle, high)
        source = .5 * (low + high)
        gain = np.divide(source, original, out=np.ones_like(original), where=original > 0.)
        output[:, 1:] *= gain[:, None]
        return output

    def _inverse(self, targets, grade_index):
        grade = self.prepared[grade_index]
        inverse_linear = self._inverse_matrices[grade_index]
        target_cones = targets @ self._target_cones.T
        chart = grade._encode_open_cones(target_cones)
        valid = np.isfinite(chart).all(axis=1)

        expanded = np.full_like(chart, np.nan)
        if np.any(valid):
            expanded[valid] = self._inverse_appearance(chart[valid], grade)
        valid &= np.isfinite(expanded).all(axis=1)
        chart = expanded

        adapted = np.full_like(chart, np.nan)
        if np.any(valid):
            adapted[valid] = grade._adaptance(chart[valid], inverse=True)
        valid &= np.isfinite(adapted).all(axis=1)
        chart = adapted

        toned = np.full_like(chart, np.nan)
        if np.any(valid):
            toned[valid] = grade.tone.inverse_appearance(chart[valid])
        valid &= np.isfinite(toned).all(axis=1)
        chart = toned

        warped = np.full_like(chart, np.nan)
        if np.any(valid):
            warped[valid] = apply_warp(chart[valid], grade.warp, invert=True)
        valid &= np.isfinite(warped).all(axis=1)
        chart = warped

        cones = np.full_like(chart, np.nan)
        if np.any(valid):
            cones[valid] = grade._decode_cones(chart[valid], strict=False)
        valid &= np.isfinite(cones).all(axis=1)
        candidate = np.full_like(targets, np.nan)
        candidate[valid] = cones[valid] @ inverse_linear.T
        prior = target_cones @ inverse_linear.T

        candidate_result = self._forward_rows(candidate, grade)
        prior_result = self._forward_rows(prior, grade)
        candidate_error = np.max(np.abs(candidate_result - targets), axis=1)
        prior_error = np.max(np.abs(prior_result - targets), axis=1)
        candidate_error[~np.isfinite(candidate_error)] = np.inf
        prior_error[~np.isfinite(prior_error)] = np.inf
        tolerance = np.maximum(3e-5, 1e-4 * np.max(np.abs(targets), axis=1))
        use_prior = (~np.isfinite(candidate_error) | (candidate_error > tolerance))
        use_prior &= (~np.isfinite(candidate_error) | (prior_error < candidate_error))
        result = candidate.copy()
        result[use_prior] = prior[use_prior]
        error = np.where(use_prior, prior_error, candidate_error)
        residual = error / tolerance
        if not np.isfinite(residual).all():
            raise ArithmeticError(f"Could not solve a finite inverse for Grade {grade_index + 1}")
        self._inverse_max_residual = max(self._inverse_max_residual, float(np.max(residual)))
        return result, residual

    def _complete_cube(self):
        values = self._values.reshape(self.size, self.size, self.size, 3)
        edges = np.zeros((3, self.size, self.size, self.size, 3), dtype=np.float32)
        edges[0, :-1] = values[1:] - values[:-1]
        edges[1, :, :-1] = values[:, 1:] - values[:, :-1]
        edges[2, :, :, :-1] = values[:, :, 1:] - values[:, :, :-1]
        for array in (values, edges, self.to_lut, self.from_lut):
            array.flags.writeable = False
        cube = lut.LinearCube(
            values, edges, self.signature, self.space, self.to_lut, self.from_lut,
            self.size,
        )
        diagnostics = None
        if "INVERSE" in self.directions:
            diagnostics = {
                "inverse_approximate_vertices": int(np.count_nonzero(self._inverse_approximate)),
                "inverse_max_residual": self._inverse_max_residual,
            }
        return PreparedStack(self.settings, self.space, cube, diagnostics,
                             self.directions, backend="CPU")

    def advance(self):
        if self._closed:
            raise RuntimeError("Grade Stack CPU baker is closed")
        if not self.prepared and not self._empty_complete:
            count = min(DISPATCH_SAMPLES, self.sample_count - self._cursor)
            self._values[self._cursor:self._cursor + count] = self._points(
                self._cursor, count,
            ).astype(np.float32)
            self._cursor += count
            if self._cursor == self.sample_count:
                self._cursor = 0
                self._empty_complete = True
            return None
        if self._grade == len(self.prepared):
            result = self._complete_cube()
            if self.progressive:
                self.progressive = False
                self.size = lut.SIZE
                self._begin_phase()
                return "preview", result
            return "full", result

        count = min(DISPATCH_SAMPLES, self.sample_count - self._cursor)
        start = self._cursor
        end = start + count
        points = (self._points(start, count) if self._grade == 0
                  else self._values[start:end].astype(np.float64))
        if not self.directions or self.directions[self._grade] == "FORWARD":
            result = self._forward(points, self.prepared[self._grade])
        else:
            result, residual = self._inverse(points, self._grade)
            self._inverse_approximate[start:end] |= residual > 1.
        self._values[start:end] = result.astype(np.float32)
        self._cursor += count
        if self._cursor == self.sample_count:
            self._cursor = 0
            self._grade += 1
        return None

    def close(self):
        self._values = None
        self._closed = True


__all__ = ("DISPATCH_SAMPLES", "StackCPUBackend", "StackLUTBaker")
