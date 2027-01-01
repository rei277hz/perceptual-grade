"""Immutable RGBA32F parameters for one complete Grade."""

from dataclasses import dataclass
import hashlib
import json
import math
from time import perf_counter_ns
from types import MappingProxyType
from typing import Optional

import numpy as np

from . import pg014_spec as spec
from .prepare import PreparedGrade, regional_gain, regional_position
from .warp6 import sectors
from .grade_bindings import PARAMETER_IMAGE, PARAMETER_ROLE
from .tables import TEXTURE_WIDTH, readonly


PARAMETER_SCHEMA = 31
PARAMETER_SHAPE = (1, TEXTURE_WIDTH, 4)
PARAMETER_CONTENT_SIGNATURE = "_perceptual_grade_parameter_content_signature"
PARAMETER_BUNDLE_SIGNATURE = "_perceptual_grade_parameter_bundle_signature"
MATRIX_RED_SLOT = 0
MATRIX_BLUE_SLOT = MATRIX_RED_SLOT + 1
MATRIX_NEUTRAL_SLOT = MATRIX_BLUE_SLOT + 1
TONE_SCALARS_SLOT = MATRIX_NEUTRAL_SLOT + 1
TONE_DOMAIN_SLOT = TONE_SCALARS_SLOT + 1
TONE_SEGMENT_SLOTS = tuple(range(TONE_DOMAIN_SLOT + 1, TONE_DOMAIN_SLOT + 5))
TONE_BOUNDS_SLOTS = tuple(range(TONE_SEGMENT_SLOTS[-1] + 1, TONE_SEGMENT_SLOTS[-1] + 5))
OUTPUT_MATRIX_ROW_0_SLOT = TONE_BOUNDS_SLOTS[-1] + 1
OUTPUT_MATRIX_ROW_SLOTS = tuple(range(OUTPUT_MATRIX_ROW_0_SLOT,
                                       OUTPUT_MATRIX_ROW_0_SLOT + 3))
GRADE_FLAGS_SLOT = OUTPUT_MATRIX_ROW_SLOTS[-1] + 1
TONING_ORIGIN_SLOT = GRADE_FLAGS_SLOT + 1
TONING_TARGET_SLOTS = tuple(range(TONING_ORIGIN_SLOT + 1, TONING_ORIGIN_SLOT + 6))
APPEARANCE_SCALARS_SLOT = TONING_TARGET_SLOTS[-1] + 1
WARP_ANCHOR_SLOTS = tuple(range(APPEARANCE_SCALARS_SLOT + 1,
                                APPEARANCE_SCALARS_SLOT + 19))
WARP_SEGMENT_SLOTS = tuple(range(WARP_ANCHOR_SLOTS[-1] + 1, WARP_ANCHOR_SLOTS[-1] + 13))
WARP_EXPOSURE_SLOTS = tuple(range(WARP_SEGMENT_SLOTS[-1] + 1, WARP_SEGMENT_SLOTS[-1] + 7))
REGIONAL_SLOT = WARP_EXPOSURE_SLOTS[-1] + 1
REGIONAL_CELLS = 384
LAST_PARAMETER_SLOT = REGIONAL_SLOT + REGIONAL_CELLS - 1
_REGIONAL_GRID = regional_position(np.linspace(0., spec.REGIONAL_PEAK, 3 * REGIONAL_CELLS + 1))
PARAMETER_ROLES = ("parameter",)
PARAMETER_ROLE_SHAPES = MappingProxyType({"parameter": PARAMETER_SHAPE})


def _check_image(image):
    height, width, _channels = PARAMETER_SHAPE
    return (image.as_pointer() != 0
            and image.get(PARAMETER_IMAGE) == PARAMETER_SCHEMA
            and image.get(PARAMETER_ROLE) == "parameter"
            and tuple(image.size) == (width, height))


@dataclass(frozen=True)
class PreparedParameters:
    """An owned parameter image whose float32 storage cannot be made writable."""

    pixels: np.ndarray
    schema: int = PARAMETER_SCHEMA

    def __post_init__(self):
        if type(self.schema) is not int or self.schema != PARAMETER_SCHEMA:
            raise ValueError("Unsupported Grade parameter schema")
        data = np.asarray(self.pixels)
        if data.shape != PARAMETER_SHAPE or data.dtype != np.float32:
            raise ValueError("Grade parameters require a 1 by 512 RGBA32F image")
        data = readonly(data, np.float32)
        if not np.isfinite(data).all():
            raise ValueError("Grade parameters contain nonfinite values")
        if (not np.all(data[0, :TONE_SCALARS_SLOT, 3] == 1.)
                or not np.all(data[0, LAST_PARAMETER_SLOT + 1:, 3] == 1.)
                or np.any(data[0, LAST_PARAMETER_SLOT + 1:, :3] != 0.)):
            raise ValueError("Grade parameter reserved lanes are invalid")
        tone_anchors = data[0, TONE_DOMAIN_SLOT]
        flags = data[0, GRADE_FLAGS_SLOT]
        lift, endpoint, slope, reserved = data[0, TONE_SCALARS_SLOT]
        if (not 0. <= lift <= np.float32(spec.MAX_BLACK)
                or not math.isclose(endpoint, spec.black_endpoint(float(lift)), rel_tol=2.e-7)
                or slope != data[0, TONE_SEGMENT_SLOTS[0], 1] or reserved != 1.
                or np.any(tone_anchors <= 0.) or np.any(np.diff(tone_anchors) <= 0.)
                or np.any(data[0, TONE_SEGMENT_SLOTS, :3] <= 0.)
                or np.any(data[0, TONE_SEGMENT_SLOTS, 3] != 1.)
                or np.any(data[0, TONE_BOUNDS_SLOTS, 2:] <= 0.)
                or np.any(data[0, TONING_ORIGIN_SLOT:TONING_TARGET_SLOTS[-1], 3] <= 0.)
                or np.any((flags != 0.) & (flags != 1.))):
            raise ValueError("Grade Tone parameters are outside their valid domain")
        wheel = data[0, WARP_ANCHOR_SLOTS].reshape(6, 3, 4)
        if (np.any(wheel[:, 0, 1] <= 0.) or abs(wheel[:, 0, 1].sum() - 360.) > .001
                or np.any(wheel[:, 0, 2] <= 0.) or np.any(wheel[:, 0, 2] >= 1.)
                or np.any(wheel[:, 1:, :3] <= 0.) or np.any(wheel[:, 2, 3] != 1.)):
            raise ValueError("Invalid Grade Warp sectors")
        segment = data[0, WARP_SEGMENT_SLOTS]
        if (np.any(segment[:, 1:3] <= 0.) or np.any(segment[:, 3] <= -2.)
                or np.any(data[0, WARP_EXPOSURE_SLOTS, 2:] != (0., 1.))):
            raise ValueError("Invalid Grade Warp coefficients")
        contrast, gain, pivot, protection = data[0, APPEARANCE_SCALARS_SLOT]
        cells = data[0, REGIONAL_SLOT:LAST_PARAMETER_SLOT + 1]
        # The constant must dominate the other terms over [0, 1]. This
        # guarantees a strictly positive gain, also for the reverse Stack.
        if (not np.float32(spec.LIMITS["warp_neutral_protection"][0]) <= protection
                <= np.float32(spec.LIMITS["warp_neutral_protection"][1])
                or contrast <= 0. or gain <= 0. or pivot <= 0.
                or np.any(cells[:, 0] <= np.abs(cells[:, 1:]).sum(axis=1))):
            raise ValueError("Grade Appearance parameters are outside their valid domain")
        output_rows = data[0, OUTPUT_MATRIX_ROW_SLOTS, :3].astype(np.float64)
        neutral_gain = data[0, OUTPUT_MATRIX_ROW_SLOTS, 3].astype(np.float64)
        row_sum = np.sum(output_rows, axis=1)
        row_scale = np.maximum(1., np.sum(np.abs(output_rows), axis=1))
        if (not np.all(neutral_gain == neutral_gain[0])
                or np.any(np.abs(neutral_gain - row_sum)
                          > 4 * np.finfo(np.float32).eps * row_scale)):
            raise ValueError("Grade output matrix neutral gains disagree with their rows")
        object.__setattr__(self, "pixels", data)

    @property
    def roles(self):
        return MappingProxyType({"parameter": self.pixels})


def parameter_content_signature(pixels) -> str:
    """Identify the exact RGBA32F bytes stored in the parameter image."""
    data = np.ascontiguousarray(pixels, dtype=np.float32)
    if data.shape != PARAMETER_SHAPE:
        raise ValueError("Grade content signatures require a parameter image")
    return hashlib.sha256(memoryview(data).cast("B")).hexdigest()


def parameter_bundle_signature(role_signatures) -> str:
    """Identify the one-image parameter bank."""
    signatures = dict(role_signatures)
    value = signatures.get("parameter")
    if (set(signatures) != {"parameter"} or not isinstance(value, str)
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)):
        raise ValueError("Grade parameter receipt requires its content signature")
    return hashlib.sha256(json.dumps(
        (("parameter", value),), separators=(",", ":")
    ).encode("ascii")).hexdigest()


def parameter_bank_images(image):
    """Return the sole parameter image in a bank."""
    return {"parameter": image}


def set_parameter_bundle_signature(primary, signatures):
    """Stamp a parameter bank after validating its image and content receipt."""
    signatures = dict(signatures)
    receipt = parameter_bundle_signature(signatures)
    if (not _check_image(primary)
            or primary.get(PARAMETER_CONTENT_SIGNATURE) != signatures["parameter"]):
        raise ValueError("Grade parameter image does not match its content receipt")
    primary[PARAMETER_BUNDLE_SIGNATURE] = receipt
    return receipt


def _validated_parameter_bundles(primaries) -> Optional[tuple[dict[str, object], ...]]:
    try:
        images = []
        signatures = []
        for primary in primaries:
            if not _check_image(primary):
                return None
            content = primary.get(PARAMETER_CONTENT_SIGNATURE)
            signature = parameter_bundle_signature({"parameter": content})
            if primary.get(PARAMETER_BUNDLE_SIGNATURE) != signature:
                return None
            images.append({"parameter": primary})
            signatures.append(primary.as_pointer())
        if len(set(signatures)) != len(signatures):
            return None
        return tuple(images)
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return None


def parameter_bundle_receipt_matches(primary) -> bool:
    """Check one parameter bank's metadata receipt."""
    return _validated_parameter_bundles((primary,)) is not None


def parameter_bank_pair_images(banks) -> Optional[tuple[dict[str, object], ...]]:
    """Resolve two banks only when their receipts match and images are distinct."""
    try:
        if len(banks) != 2:
            return None
        return _validated_parameter_bundles(banks)
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return None


def bind_parameter_bank(images, signatures=None):
    """Bind schema and receipt metadata to one freshly staged parameter image."""
    images = dict(images)
    if set(images) != {"parameter"} or images["parameter"] is None:
        raise ValueError("Grade parameter banks contain one parameter image")
    primary = images["parameter"]
    if signatures is None:
        signature = primary.get(PARAMETER_CONTENT_SIGNATURE)
    else:
        signatures = dict(signatures)
        signature = signatures.get("parameter")
    parameter_bundle_signature({"parameter": signature})
    primary[PARAMETER_IMAGE] = PARAMETER_SCHEMA
    primary[PARAMETER_ROLE] = "parameter"
    primary[PARAMETER_CONTENT_SIGNATURE] = signature
    set_parameter_bundle_signature(primary, {"parameter": signature})
    return primary


def parameter_image_matches(image, content_signature=None, *, bundle=True, on_readback=None) -> bool:
    """Check a packed parameter image against its exact stored content receipt."""
    try:
        if (image.as_pointer() == 0 or image.is_dirty or image.packed_file is None
                or not _check_image(image)):
            return False
        expected = (image.get(PARAMETER_CONTENT_SIGNATURE)
                    if content_signature is None else content_signature)
        if not isinstance(expected, str):
            return False
        started = perf_counter_ns() if on_readback is not None else None
        try:
            pixels = np.empty(PARAMETER_SHAPE, dtype=np.float32)
            image.pixels.foreach_get(pixels.ravel())
            actual = parameter_content_signature(pixels)
        finally:
            if started is not None:
                on_readback("parameter", pixels.nbytes, started, perf_counter_ns())
        if actual != expected:
            return False
        return (not bundle or parameter_bundle_receipt_matches(image))
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return False


def _regional_coefficients(appearance):
    """Fit one cubic per cell through samples at 0, 1/3, 2/3 and 1."""
    gain = regional_gain(_REGIONAL_GRID, appearance)
    p, q, r = gain[:-1].reshape(-1, 3).T
    s = gain[3::3]
    return np.column_stack((
        p,
        .5 * (-11.*p + 18.*q - 9.*r + 2.*s),
        4.5 * (2.*p - 5.*q + 4.*r - s),
        4.5 * (-p + 3.*q - 3.*r + s),
    ))


def prepare_parameters(prepared: PreparedGrade) -> PreparedParameters:
    """Pack the complete Grade snapshot into the single parameter image."""
    if not isinstance(prepared, PreparedGrade):
        raise TypeError("Grade parameters require a PreparedGrade")
    pixels = np.zeros(PARAMETER_SHAPE, dtype=np.float32)
    pixels[..., 3] = 1.
    try:
        with np.errstate(over="raise", invalid="raise"):
            matrix = np.asarray(prepared.linear_to_cones)
            pixels[0, MATRIX_RED_SLOT, :3] = matrix[:, 0]
            pixels[0, MATRIX_BLUE_SLOT, :3] = matrix[:, 2]
            pixels[0, MATRIX_NEUTRAL_SLOT, :3] = tuple(
                math.fsum(float(value) for value in row) for row in matrix
            )
            tone = prepared.tone
            lift = tone.settings.merged_black_level
            pixels[0, TONE_SCALARS_SLOT] = (lift, spec.black_endpoint(lift), tone.slopes[0], 1.)
            pixels[0, TONE_DOMAIN_SLOT] = tone.source[1:] * 100.
            for i, slot in enumerate(TONE_SEGMENT_SLOTS):
                pixels[0, slot, :3] = tone.rates[i], tone.slopes[i], tone.slopes[i + 1]
            src, dst = tone.source * 100., tone.target * 100.
            pixels[0, TONE_BOUNDS_SLOTS] = np.column_stack((
                src[:-1], dst[:-1], np.diff(src), np.diff(dst),
            ))
            pixels[0, GRADE_FLAGS_SLOT] = (
                float(tone.active), float(prepared.warp.rotates),
                float(prepared.identity_grade), float(prepared.warp.scales),
            )
            output_matrix = np.asarray(prepared.from_cones)
            if output_matrix.shape != (3, 3) or not np.isfinite(output_matrix).all():
                raise ValueError("Grade output matrix must be finite and 3 by 3")
            pixels[0, OUTPUT_MATRIX_ROW_SLOTS, :3] = output_matrix
            neutral_gain = math.fsum(
                math.fsum(float(value) for value in row) for row in output_matrix
            ) / 3.
            pixels[0, OUTPUT_MATRIX_ROW_SLOTS, 3] = neutral_gain
            # One texel holds each native M opponent target, its J and
            # the reciprocal width of the interval departing this knot.
            pixels[0, TONING_TARGET_SLOTS, :2] = prepared.toning.targets
            pixels[0, TONING_TARGET_SLOTS, 2] = spec.TONING_J
            pixels[0, TONING_ORIGIN_SLOT:TONING_TARGET_SLOTS[-1], 3] = 1./np.diff((0., *spec.TONING_J))
            appearance = prepared.appearance
            pixels[0, APPEARANCE_SCALARS_SLOT] = (
                appearance.saturation_contrast, 2.**appearance.saturation_stops,
                spec.SATURATION_PIVOT, prepared.warp.neutral_protection,
            )
            pixels[0, REGIONAL_SLOT:LAST_PARAMETER_SLOT + 1] = _regional_coefficients(appearance)
            wheel = sectors(prepared.warp)
            pixels[0, WARP_ANCHOR_SLOTS] = wheel.reshape(-1, 4)
            # The inverse uses destination-sector boundaries. In the forward
            # direction all twelve source intervals have equal width, so we
            # can address their exact polynomial coefficients directly.
            offset, gap, split, ev = wheel[:, 0].T
            widths = gap[:, None] * np.column_stack((split, 1. - split))
            origins = np.column_stack((offset, offset + widths[:, 0] - 30.))
            rates = widths / 30.
            left = wheel[:, 1, :2] / rates
            curvature = left + wheel[:, 1, 1:3] / rates - 2.
            pixels[0, WARP_SEGMENT_SLOTS] = np.stack((
                np.deg2rad(origins), np.deg2rad(widths), left, curvature,
            ), axis=-1).reshape(-1, 4)
            pixels[0, WARP_EXPOSURE_SLOTS, :2] = np.column_stack((ev, wheel[:, 1, 3] - ev))
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("Grade parameters are not representable as float32") from error
    return PreparedParameters(pixels)
