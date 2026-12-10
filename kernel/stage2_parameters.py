"""Immutable RGBA32F parameters for one complete Grade."""

from dataclasses import dataclass
import hashlib
import json
import math
from time import perf_counter_ns
from types import MappingProxyType
from typing import Optional

import numpy as np

from .lut import basis
from .prepare import PreparedGrade
from .stage2_bindings import PARAMETER_IMAGE, PARAMETER_ROLE
from .tables import TEXTURE_WIDTH, readonly


PARAMETER_SCHEMA = 17
PARAMETER_SHAPE = (1, TEXTURE_WIDTH, 4)
PARAMETER_CONTENT_SIGNATURE = "_perceptual_grade_parameter_content_signature"
PARAMETER_BUNDLE_SIGNATURE = "_perceptual_grade_parameter_bundle_signature"
TONE_JET_COUNT = 257
MATRIX_RED_SLOT = TONE_JET_COUNT
MATRIX_BLUE_SLOT = MATRIX_RED_SLOT + 1
MATRIX_NEUTRAL_SLOT = MATRIX_BLUE_SLOT + 1
TONE_SCALARS_SLOT = MATRIX_NEUTRAL_SLOT + 1
TONE_DOMAIN_SLOT = TONE_SCALARS_SLOT + 1
OUTPUT_MATRIX_ROW_0_SLOT = TONE_DOMAIN_SLOT + 1
OUTPUT_MATRIX_ROW_SLOTS = tuple(range(OUTPUT_MATRIX_ROW_0_SLOT,
                                       OUTPUT_MATRIX_ROW_0_SLOT + 3))
GRADE_FLAGS_SLOT = OUTPUT_MATRIX_ROW_SLOTS[-1] + 1
ADAPTANCE_SCALARS_SLOT = GRADE_FLAGS_SLOT + 1
ADAPTANCE_TARGET_SLOTS = tuple(range(ADAPTANCE_SCALARS_SLOT + 1,
                                     ADAPTANCE_SCALARS_SLOT + 5))
APPEARANCE_GAIN_SLOT = ADAPTANCE_TARGET_SLOTS[-1] + 1
APPEARANCE_TONE_SLOT = APPEARANCE_GAIN_SLOT + 1
OUTPUT_SCALARS_SLOT = APPEARANCE_TONE_SLOT + 1
OUTPUT_FLAGS_SLOT = OUTPUT_SCALARS_SLOT + 1
WARP_ANCHOR_SLOTS = tuple(range(OUTPUT_FLAGS_SLOT + 1,
                                OUTPUT_FLAGS_SLOT + 1 + 12))
# Green in the first anchor's second texel carries the common exposure pivot.
WARP_HALF_INFLUENCE_SATURATION_SLOT = WARP_ANCHOR_SLOTS[1]
AP1_OUTPUT_RED_SLOT = WARP_ANCHOR_SLOTS[-1] + 1
AP1_OUTPUT_BLUE_SLOT = AP1_OUTPUT_RED_SLOT + 1
LAST_PARAMETER_SLOT = AP1_OUTPUT_BLUE_SLOT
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
                or not np.all(data[0, AP1_OUTPUT_RED_SLOT:, 3] == 1.)
                or np.any(data[0, LAST_PARAMETER_SLOT + 1:, :3] != 0.)):
            raise ValueError("Grade parameter reserved lanes are invalid")
        tone_anchors = data[0, TONE_DOMAIN_SLOT]
        flags = data[0, GRADE_FLAGS_SLOT]
        if (data[0, TONE_SCALARS_SLOT, 0] < 0.
                or np.any(data[0, TONE_SCALARS_SLOT, 1:] <= 0.)
                or np.any(tone_anchors <= 0.)
                or np.any(np.diff(tone_anchors) <= 0.)
                or flags[0] not in (0., 1.) or flags[1] <= 0.
                or flags[2] not in (0., 1.) or flags[3] not in (0., 1.)):
            raise ValueError("Grade Tone parameters are outside their valid domain")
        if (data[0, ADAPTANCE_SCALARS_SLOT, 1] not in (0., 1.)
                or data[0, APPEARANCE_TONE_SLOT, 3] not in (0., 1.)
                or data[0, OUTPUT_FLAGS_SLOT, 0] not in (0., 1.)):
            raise ValueError("Grade parameter flags are invalid")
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


def prepare_parameters(prepared: PreparedGrade) -> PreparedParameters:
    """Pack the complete Grade snapshot into the single parameter image."""
    if not isinstance(prepared, PreparedGrade):
        raise TypeError("Grade parameters require a PreparedGrade")
    table = prepared.table
    if (table is None or table.cells != TONE_JET_COUNT - 1
            or table.pixels.shape != PARAMETER_SHAPE
            or table.jets.shape != (TONE_JET_COUNT, 3)
            or table.jets.dtype != np.float32):
        raise ValueError("Grade parameters require the complete 256-cell Tone table")
    if (not np.isfinite(table.jets).all()
            or not np.array_equal(table.pixels[0, :TONE_JET_COUNT, :3], table.jets)):
        raise ValueError("Grade Tone pixels and endpoint jets disagree")

    pixels = np.zeros(PARAMETER_SHAPE, dtype=np.float32)
    pixels[..., 3] = 1.
    settings = prepared
    try:
        with np.errstate(over="raise", invalid="raise"):
            pixels[0, :TONE_JET_COUNT, :3] = table.jets
            matrix = np.asarray(prepared.linear_to_cones)
            pixels[0, MATRIX_RED_SLOT, :3] = matrix[:, 0]
            pixels[0, MATRIX_BLUE_SLOT, :3] = matrix[:, 2]
            pixels[0, MATRIX_NEUTRAL_SLOT, :3] = tuple(
                math.fsum(float(value) for value in row) for row in matrix
            )
            tone = prepared.tone
            pixels[0, TONE_SCALARS_SLOT] = (
                tone.black, tone.span, tone.slope, tone.high
            )
            pixels[0, TONE_DOMAIN_SLOT] = tuple(
                prepared.tone.target[index] for index in (1, 2, 3, 4)
            )
            pixels[0, GRADE_FLAGS_SLOT] = (
                float(tone.active), table.domain,
                float(prepared.identity_grade), float(prepared.space == "ACEScg"),
            )
            output_matrix = np.asarray(prepared.from_cones)
            if output_matrix.shape != (3, 3) or not np.isfinite(output_matrix).all():
                raise ValueError("Grade output matrix must be finite and 3 by 3")
            pixels[0, OUTPUT_MATRIX_ROW_SLOTS, :3] = output_matrix
            neutral_gain = math.fsum(
                math.fsum(float(value) for value in row) for row in output_matrix
            ) / 3.
            pixels[0, OUTPUT_MATRIX_ROW_SLOTS, 3] = neutral_gain
            ap1_to_scene = np.eye(3) if prepared.space == "ACEScg" else basis(prepared.space)[1]
            pixels[0, AP1_OUTPUT_RED_SLOT, :3] = ap1_to_scene[:, 0]
            pixels[0, AP1_OUTPUT_BLUE_SLOT, :3] = ap1_to_scene[:, 2]

            adaptance = settings.adaptance
            targets = np.asarray(adaptance.targets, dtype=np.float64)
            pixels[0, ADAPTANCE_SCALARS_SLOT] = (
                adaptance.half_influence_saturation, float(np.any(targets)), 0., 0.
            )
            target_pixels = np.zeros((4, 4), dtype=np.float64)
            target_pixels[:, :2] = targets
            target_pixels[:, 3] = 1.
            pixels[0, ADAPTANCE_TARGET_SLOTS] = target_pixels

            appearance = settings.appearance
            pixels[0, APPEARANCE_GAIN_SLOT] = (
                appearance.saturation_gain, appearance.saturation_contrast,
                appearance.saturation_pivot, appearance.tone_crossover,
            )
            appearance_active = any((
                appearance.saturation_gain != 1.,
                appearance.saturation_contrast != 1.,
                appearance.shadow_chroma != 0.,
                appearance.highlight_chroma != 0.,
            ))
            pixels[0, APPEARANCE_TONE_SLOT] = (
                appearance.shadow_chroma, appearance.highlight_chroma,
                appearance.tone_crossover_width, float(appearance_active),
            )

            output = settings.output
            pixels[0, OUTPUT_SCALARS_SLOT] = (
                output.density, output.density_pivot,
                output.saturation_knee, output.saturation_ceiling,
            )
            pixels[0, OUTPUT_FLAGS_SLOT, 0] = float(output.saturation_compression)

            warp = settings.warp
            for index, slot in enumerate(WARP_ANCHOR_SLOTS[::2]):
                next_slot = WARP_ANCHOR_SLOTS[2 * index + 1]
                pixels[0, slot] = (
                    warp.exposure_stops[index], warp.radial_spread[index],
                    warp.radial_hue_offset[index], warp.perpendicular_spread[index],
                )
                pixels[0, next_slot] = (
                    warp.perpendicular_hue_offset[index], 0., 0., 1.
                )
            pixels[0, WARP_HALF_INFLUENCE_SATURATION_SLOT, 1] = warp.half_influence_saturation
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("Grade parameters are not representable as float32") from error
    return PreparedParameters(pixels)
