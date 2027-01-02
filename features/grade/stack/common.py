"""Shared preparation and numerical contracts for both Stack backends."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Optional

import numpy as np

from ....kernel import lut, spec
from ....kernel.prepare import inverse_linear


@dataclass(frozen=True)
class PreparedStack:
    settings: tuple
    space: str
    cube: object
    diagnostics: Optional[object] = None
    directions: tuple = ()
    backend: str = "GPU"


def _signature(settings, space, directions):
    payload = (spec.MODEL, lut.STACK_COMPOSITION_SCHEMA, space,
               tuple(asdict(item) for item in settings))
    if "INVERSE" in directions:
        payload += (lut.STACK_INVERSE_SCHEMA, directions)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf8")).hexdigest()


def _neutral_columns(matrix):
    """Packed coefficients for (red - green), green, and (blue - green)."""
    with np.errstate(over="ignore"):
        packed = np.asarray((matrix[:, 0], tuple(math.fsum(row) for row in matrix),
                             matrix[:, 2]), dtype=np.float32)
    if not np.isfinite(packed).all():
        raise ValueError("Stack Linear transform must be finite float32")
    return packed


def _inverse_matrix(grade, from_lut, index):
    """Invert the same packed neutral-axis coefficients in both Stack backends."""
    red, neutral, blue = _neutral_columns(grade.linear_to_cones @ from_lut).astype(np.float64)
    matrix = np.column_stack((red, neutral - red - blue, blue))
    return inverse_linear(grade.linear, matrix, f"Inverse Grade {index + 1}")
