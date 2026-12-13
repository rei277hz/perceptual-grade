"""LUT metadata, host-side packaging, and tetrahedral Stack lookup."""
from dataclasses import dataclass
import hashlib
import math

import numpy as np

from ..color_core import linear as color_linear


# Version the Stack math in generated LUTs, installed kernels, and image Bakes.
STACK_COMPOSITION_SCHEMA = 10
STACK_INVERSE_SCHEMA = 7
SIZE = 65
PREVIEW_SIZE = 33
CELLS = SIZE - 1
MINIMUM = 0.0
MAXIMUM = 1024.0
KAPPA = 0.01
LOG_RANGE = math.log1p(MAXIMUM / KAPPA)
ATLAS_WIDTH = 1024
ATLAS_HEIGHT = (4 * SIZE**3 + ATLAS_WIDTH - 1) // ATLAS_WIDTH
_SPACE = "ACEScg"


def basis(space="Linear Rec.709"):
    """Return matrices converting between scene RGB and the fixed ACEScg LUT."""
    if space not in color_linear.SPACES:
        raise ValueError(f"Unsupported scene RGB space: {space}")
    source_white = color_linear.SPACES[space][1]
    destination_white = color_linear.SPACES[_SPACE][1]
    to_lut = (np.asarray(color_linear.xyz_to_rgb(_SPACE), dtype=np.float64)
              @ np.asarray(color_linear.bradford(source_white, destination_white),
                            dtype=np.float64)
              @ np.asarray(color_linear.rgb_to_xyz(space), dtype=np.float64))
    return to_lut, np.linalg.inv(to_lut)


def basis_pixels(to_lut, from_lut):
    """Pack neutral-preserving matrix terms for the runtime Stack basis image."""
    matrices = tuple(np.asarray(matrix, dtype=np.float64)
                     for matrix in (to_lut, from_lut))
    if any(matrix.shape != (3, 3) or not np.isfinite(matrix).all()
           for matrix in matrices):
        raise ValueError("Stack basis requires two finite 3 by 3 matrices")
    vectors = []
    for matrix in matrices:
        vectors.extend((
            matrix[:, 0],
            matrix[:, 2],
            tuple(math.fsum(float(value) for value in row) for row in matrix),
        ))
    pixels = np.zeros((1, 6, 4), dtype=np.float32)
    pixels[0, :, :3] = np.asarray(vectors, dtype=np.float32)
    pixels[0, :, 3] = 1.0
    if not np.isfinite(pixels).all():
        raise ValueError("Stack basis is not representable as float32")
    return pixels


def axis(size=SIZE):
    """Nonnegative log1p-spaced ACEScg coordinates, including endpoints."""
    if not isinstance(size, int) or size < 2:
        raise ValueError("A LUT axis must contain at least two samples")
    values = KAPPA * np.expm1(np.linspace(0.0, LOG_RANGE, size, dtype=np.float64))
    values[0], values[-1] = MINIMUM, MAXIMUM
    values.flags.writeable = False
    return values


def atlas_height(size=SIZE):
    """Height of the four-plane atlas for one cube resolution."""
    if not isinstance(size, int) or size < 2:
        raise ValueError("A LUT atlas requires at least two samples per axis")
    return (4 * size**3 + ATLAS_WIDTH - 1) // ATLAS_WIDTH


def stack_config_pixels(size):
    """Pack resolution-dependent Stack lookup values into one RGBA32F texel."""
    if type(size) is not int or size not in (PREVIEW_SIZE, SIZE):
        raise ValueError("Stack lookup configuration requires a supported cube size")
    pixels = np.empty((1, 1, 4), dtype=np.float32)
    pixels[0, 0] = size, size**2, size**3, 1.0 / atlas_height(size)
    if not np.isfinite(pixels).all():
        raise ValueError("Stack lookup configuration is not representable as float32")
    return pixels


def pack_rgbe(rgb):
    """Encode signed RGB coefficients with a shared exact binary exponent."""
    rgb = np.asarray(rgb, dtype=np.float32)
    magnitude = np.max(np.abs(rgb), axis=-1)
    _, exponent = np.frexp(magnitude)
    packed = np.zeros((*rgb.shape[:-1], 4), dtype=np.float32)
    np.ldexp(rgb, -exponent[..., None], out=packed[..., :3])
    packed[..., 3] = exponent
    return packed


def unpack_rgbe(rgba):
    rgba = np.asarray(rgba, dtype=np.float32)
    return np.ldexp(rgba[..., :3], rgba[..., 3].astype(np.int32)[..., None])


def _cell_coordinates(rgb, size=SIZE):
    rgb = np.asarray(rgb, dtype=np.float64)
    if rgb.shape[-1] != 3 or not np.isfinite(rgb).all():
        raise ValueError("LUT input must be finite RGB")
    bounded = np.clip(rgb, MINIMUM, MAXIMUM)
    cells = size - 1
    position = cells * np.log1p(bounded / KAPPA) / LOG_RANGE
    index = np.clip(np.floor(position).astype(np.int64), 0, cells - 1)
    grid = axis(size)
    low, high = grid[index], grid[index + 1]
    fraction = (rgb - low) / (high - low)
    return index, fraction


def _tetrahedral(cube, rgb):
    rgb = np.asarray(rgb, dtype=np.float64)
    shape = rgb.shape
    flat = rgb.reshape(-1, 3)
    index, fraction = _cell_coordinates(flat, cube.size)
    # Stable descending sort makes ties prefer R, then G, then B.
    order = np.argsort(-fraction, axis=-1, kind="stable")
    result = np.empty_like(flat)
    for row, (point, fractions, axes) in enumerate(zip(flat, fraction, order)):
        current = index[row].copy()
        value = cube.values[tuple(current)].astype(np.float64)
        for axis_index in axes:
            edge = cube.edge_values[axis_index][tuple(current)].astype(np.float64)
            value = value + edge * fractions[axis_index]
            current[axis_index] += 1
        result[row] = value
    return result.reshape(shape)


@dataclass(frozen=True)
class LinearCube:
    """Baked stack in fixed ACEScg coordinates with independent edge payloads."""
    values: np.ndarray
    edge_values: np.ndarray
    signature: str
    space: str
    to_lut: np.ndarray
    from_lut: np.ndarray
    size: int = SIZE

    def apply_lut(self, rgb):
        return _tetrahedral(self, rgb)

    def apply(self, rgb):
        rgb = np.asarray(rgb, dtype=np.float64)
        return self.apply_lut(rgb @ self.to_lut.T) @ self.from_lut.T

    def pixels(self, *, encoded=False):
        """Return a four-plane atlas: base then forward R, G, and B edges.

        The GPU baker derives each edge from its actual adjacent grid values,
        after the complete ordered grading operation has finished.
        """
        count = self.size**3
        fields = np.concatenate((self.values[None, ...], self.edge_values), axis=0)
        if encoded:
            fields = np.stack([pack_rgbe(field.reshape(-1, 3)) for field in fields])
        else:
            packed = np.zeros((4, count, 4), dtype=np.float32)
            packed[..., :3] = fields.reshape(4, count, 3)
            packed[..., 3] = 1.0
            fields = packed
        height = atlas_height(self.size)
        atlas = np.zeros((height * ATLAS_WIDTH, 4), dtype=np.float32)
        atlas[:fields.shape[0] * count] = fields.reshape(-1, 4)
        return atlas.reshape(height, ATLAS_WIDTH, 4)

    def shader_pixels(self):
        return self.pixels(encoded=False)

    def compositor_pixels(self):
        return self.pixels(encoded=True)

    def packed_values(self):
        """Return the four independently RGBE-encoded payload planes."""
        fields = np.concatenate((self.values[None, ...], self.edge_values), axis=0)
        return np.stack([pack_rgbe(field.reshape(-1, 3)) for field in fields])


def _stack_matrix(matrices, space):
    stages = []
    for matrix in matrices:
        value = np.asarray(matrix, dtype=np.float64)
        if value.shape != (3, 3) or not np.isfinite(value).all():
            raise ValueError("Each Stage 1 matrix must be finite 3x3")
        stages.append(value)
    composed = np.eye(3, dtype=np.float64)
    for matrix in stages:
        composed = matrix @ composed
    to_lut, from_lut = basis(space)
    lut_matrix = to_lut @ composed @ from_lut

    digest = hashlib.sha256()
    digest.update(space.encode("utf8"))
    digest.update(np.asarray(composed, dtype="<f8").tobytes())
    return lut_matrix, to_lut, from_lut, digest.hexdigest()


__all__ = ("STACK_COMPOSITION_SCHEMA", "STACK_INVERSE_SCHEMA", "SIZE", "PREVIEW_SIZE", "CELLS", "MINIMUM", "MAXIMUM", "KAPPA",
           "LOG_RANGE", "ATLAS_WIDTH", "ATLAS_HEIGHT", "LinearCube", "axis",
           "atlas_height", "basis", "basis_pixels", "stack_config_pixels",
           "pack_rgbe", "unpack_rgbe")
