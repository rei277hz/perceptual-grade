"""Immutable data for one complete Grade parameter bundle.

The fixed layout includes Tone endpoint jets, changing scalar parameters,
and three Warp field roles. Preparing it never touches Blender or grants
permission to publish it to a native reader.
"""

from dataclasses import dataclass, field
import hashlib
import json
import math
from functools import lru_cache
from time import perf_counter_ns
from types import MappingProxyType
from typing import Optional

import numpy as np

from .layouts import (SCALE_INTEGRAL_LOOKUP_CELLS, TONE_CELLS,
                      WEB_PARAMETER_ROWS, packed_shape)
from .prepare import PreparedGrade
from .settings import TONE_CHROMA_LIMITS
from .stage2_bindings import PARAMETER_IMAGE, PARAMETER_ROLE
from .tables import TEXTURE_WIDTH, readonly


PARAMETER_SCHEMA = 13
PARAMETER_SHAPE = (1, TEXTURE_WIDTH, 4)
PARAMETER_CONTENT_SIGNATURE = "_perceptual_grade_parameter_content_signature"
PARAMETER_BUNDLE_SIGNATURE = "_perceptual_grade_parameter_bundle_signature"
TONE_JET_COUNT = TONE_CELLS + 1
MATRIX_RED_SLOT = TONE_JET_COUNT
MATRIX_BLUE_SLOT = MATRIX_RED_SLOT + 1
MATRIX_NEUTRAL_SLOT = MATRIX_BLUE_SLOT + 1
TONE_SCALARS_SLOT = MATRIX_NEUTRAL_SLOT + 1
TONE_DOMAIN_SLOT = TONE_SCALARS_SLOT + 1
OUTPUT_MATRIX_ROW_0_SLOT = TONE_DOMAIN_SLOT + 1
OUTPUT_MATRIX_ROW_SLOTS = tuple(range(OUTPUT_MATRIX_ROW_0_SLOT,
                                       OUTPUT_MATRIX_ROW_0_SLOT + 3))
COLOR_FLAGS_SLOT = OUTPUT_MATRIX_ROW_SLOTS[-1] + 1
WEB_FLAGS_SLOT = COLOR_FLAGS_SLOT + 1
COLOR_SCALARS_SLOT = WEB_FLAGS_SLOT + 1
COLOR_BOUNDS_SLOT = COLOR_SCALARS_SLOT + 1
ADAPTANCE_BOUNDS_SLOT = COLOR_BOUNDS_SLOT + 1
ADAPTANCE_ANCHORS_SLOT = ADAPTANCE_BOUNDS_SLOT + 1
ADAPTANCE_SUPPORT_SLOT = ADAPTANCE_ANCHORS_SLOT + 1
TONE_CHROMA_GAIN_SLOT = ADAPTANCE_SUPPORT_SLOT + 1
TONE_CHROMA_TONE_SLOT = TONE_CHROMA_GAIN_SLOT + 1
_MUTED_GAIN_MIN, _MUTED_GAIN_MAX = map(math.exp2, TONE_CHROMA_LIMITS['muted_gain'])
_VIVID_GAIN_MIN, _VIVID_GAIN_MAX = map(math.exp2, TONE_CHROMA_LIMITS['vivid_gain'])
_SHADOW_MIN, _SHADOW_MAX = TONE_CHROMA_LIMITS['shadow_chroma']
_HIGHLIGHT_MIN, _HIGHLIGHT_MAX = TONE_CHROMA_LIMITS['highlight_chroma']
_CROSSOVER_MIN, _CROSSOVER_MAX = (100. * value for value in TONE_CHROMA_LIMITS['tone_crossover'])
LAST_PARAMETER_SLOT = TONE_CHROMA_TONE_SLOT
PARAMETER_ROLES = ('parameter', 'web', 'web_toe', 'adaptance')
COLOR_ROLE_FIELDS = MappingProxyType({
    'web': 'web_table', 'web_toe': 'web_toe_table', 'adaptance': 'adaptance_table',
})
PARAMETER_ROLE_SHAPES = MappingProxyType({
    'parameter': PARAMETER_SHAPE,
    'web': packed_shape('Web parameters', WEB_PARAMETER_ROWS),
    'web_toe': packed_shape('Web toes', 1),
    'adaptance': packed_shape('Adaptance parameters', 1),
})


@lru_cache(maxsize=32)
def _scale_integral_lookup_cached(anchors):
    """Fit a rectangular 256 by 256 Scale integral weight field."""
    anchors = np.asarray(anchors, dtype=np.float64)
    if (anchors.shape != (4,) or not np.isfinite(anchors).all()
            or np.any(anchors <= 0.) or np.any(np.diff(anchors) <= 0.)):
        raise ValueError("Stage 3 Scale lookup requires four increasing positive anchors")

    cells = SCALE_INTEGRAL_LOOKUP_CELLS
    chroma_coordinate = np.linspace(0., 1., cells + 1, dtype=np.float64)
    chroma_fraction = (1. - (1. - chroma_coordinate) ** 2)[None, :]
    lightness_fraction = np.sqrt(np.maximum(0., 1. - chroma_fraction**2))
    denominator = np.hypot(66. * chroma_fraction[..., None],
                           2. * anchors[None, :] * lightness_fraction[..., None])
    denominator += 66. * chroma_fraction[..., None]
    knots = 2. * anchors[None, :]**2 / np.maximum(denominator, 1.e-30)

    radius_fraction = np.linspace(0., 1., cells + 1, dtype=np.float64)[:, None]
    finite_radius_fraction = radius_fraction[:-1]
    radius_ratio_root = finite_radius_fraction / (1. - finite_radius_fraction)
    radius = anchors[-1] * radius_ratio_root**2
    radius = np.broadcast_to(radius, (cells, cells + 1))

    first = np.minimum(radius, knots[:, :, 0])
    coefficients = [first]
    for index in range(1, 4):
        width = knots[:, :, index] - knots[:, :, index - 1]
        safe_width = np.maximum(width, 1.e-30)
        position = np.clip((radius - knots[:, :, index - 1]) / safe_width, 0., 1.)
        area = position**3 * (1. - .5 * position)
        left = width * (position - area)
        right = width * area
        if index == 1:
            coefficients[0] = coefficients[0] + left
            coefficients.append(right)
        elif index < 3:
            coefficients[-1] = coefficients[-1] + left
            coefficients.append(right)
        else:
            coefficients[-1] = coefficients[-1] + left
            coefficients.append(right + np.maximum(radius - knots[:, :, 3], 0.))

    values = np.stack(coefficients, axis=-1)
    totals = np.sum(values, axis=-1, keepdims=True)
    normalized = np.divide(values, totals, out=np.zeros_like(values), where=totals > 0.)
    normalized[0, :, :] = (1., 0., 0., 0.)
    result = np.empty((cells + 1, cells + 1, 4), dtype=np.float32)
    result[:cells] = normalized
    result[cells] = (0., 0., 0., 1.)
    result.setflags(write=False)
    return result


def scale_integral_lookup(anchors):
    """Return the cached 256 by 256 fitted grid for four Tone anchors."""
    return _scale_integral_lookup_cached(tuple(float(value) for value in anchors))


@dataclass(frozen=True)
class PreparedParameters:
    """An owned snapshot whose float32 storage cannot be made writable."""

    pixels: np.ndarray
    schema: int = PARAMETER_SCHEMA
    fields: object = field(default_factory=dict)

    def __post_init__(self):
        if type(self.schema) is not int or self.schema != PARAMETER_SCHEMA:
            raise ValueError("Unsupported Stage 2 parameter schema")
        data = np.asarray(self.pixels)
        if data.shape != PARAMETER_SHAPE or data.dtype != np.float32:
            raise ValueError("Stage 2 parameters require a 1 by 512 RGBA32F image")
        data = readonly(data, np.float32)
        if not np.isfinite(data).all():
            raise ValueError("Stage 2 parameters contain nonfinite values")
        if (not np.all(data[0, :TONE_SCALARS_SLOT, 3] == 1.)
                or not np.all(data[0, TONE_SCALARS_SLOT + 1:OUTPUT_MATRIX_ROW_0_SLOT, 3] == 1.)
                or not np.all(data[0, LAST_PARAMETER_SLOT + 1:, 3] == 1.)):
            raise ValueError("Stage 2 reserved alpha lanes must be one")
        if (data[0, TONE_SCALARS_SLOT, 0] < 0
                or data[0, TONE_SCALARS_SLOT, 1] <= 0
                or data[0, TONE_SCALARS_SLOT, 2] <= 0
                or data[0, TONE_SCALARS_SLOT, 3] <= 0
                or data[0, TONE_DOMAIN_SLOT, 0] <= 0):
            raise ValueError("Stage 2 Tone parameters are outside their valid domain")
        low, high, knee, chroma_active = data[0, TONE_CHROMA_GAIN_SLOT]
        shadow, highlight, crossover, curve_active = data[0, TONE_CHROMA_TONE_SLOT]
        if (not _MUTED_GAIN_MIN <= low <= _MUTED_GAIN_MAX
                or not _VIVID_GAIN_MIN <= high <= _VIVID_GAIN_MAX or knee < 0.
                or not _SHADOW_MIN <= shadow <= _SHADOW_MAX
                or not _HIGHLIGHT_MIN <= highlight <= _HIGHLIGHT_MAX
                or not _CROSSOVER_MIN <= crossover <= _CROSSOVER_MAX
                or chroma_active not in (0., 1.) or curve_active not in (0., 1.)):
            raise ValueError("Stage 2 chroma parameters are outside their valid domain")
        if (np.any(data[0, TONE_DOMAIN_SLOT, 1:3] != 0.)
                or np.any(data[0, LAST_PARAMETER_SLOT + 1:, :3] != 0.)):
            raise ValueError("Stage 2 parameter reserved channels must be zero")
        output_rows = data[0, OUTPUT_MATRIX_ROW_SLOTS, :3].astype(np.float64)
        neutral_gain = data[0, OUTPUT_MATRIX_ROW_SLOTS, 3].astype(np.float64)
        row_sum = np.sum(output_rows, axis=1)
        row_scale = np.maximum(1., np.sum(np.abs(output_rows), axis=1))
        if (not np.all(neutral_gain == neutral_gain[0])
                or np.any(np.abs(neutral_gain-row_sum) > 4*np.finfo(np.float32).eps*row_scale)):
            raise ValueError("Stage 2 output matrix neutral gains disagree with their rows")
        object.__setattr__(self, "pixels", data)
        fields = dict(self.fields)
        if set(fields) != set(COLOR_ROLE_FIELDS):
            raise ValueError('Grade parameter bundle must contain every Color role')
        for role, values in fields.items():
            values = np.asarray(values)
            if values.dtype != np.float32 or values.shape != PARAMETER_ROLE_SHAPES[role]:
                raise ValueError('Invalid Grade parameter field: ' + role)
            values = readonly(values, np.float32)
            if not np.isfinite(values).all():
                raise ValueError('Invalid Grade parameter field: ' + role)
            fields[role] = values
        object.__setattr__(self, 'fields', MappingProxyType(fields))

    @property
    def roles(self):
        return MappingProxyType({'parameter': self.pixels, **self.fields})


def parameter_content_signature(pixels) -> str:
    """Identify the exact RGBA32F bytes stored in a parameter bank."""
    data = np.ascontiguousarray(pixels, dtype=np.float32)
    if data.shape not in PARAMETER_ROLE_SHAPES.values():
        raise ValueError("Grade content signatures require a declared role image")
    return hashlib.sha256(memoryview(data).cast("B")).hexdigest()


def parameter_bundle_signature(role_signatures) -> str:
    """Correlate every role's content receipt in the fixed bundle order."""
    signatures = dict(role_signatures)
    if (set(signatures) != set(PARAMETER_ROLES)
            or any(not isinstance(value, str) or len(value) != 64
                   or any(character not in '0123456789abcdef' for character in value)
                   for value in signatures.values())):
        raise ValueError('Grade bundle receipts require every role content signature')
    payload = tuple((role, signatures[role]) for role in PARAMETER_ROLES)
    return hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode('ascii')).hexdigest()


def parameter_bank_images(image):
    """Resolve a persistent bank's four fixed Image identities."""
    from .stage2_bindings import PARAMETER_ROLE_BINDING
    return {'parameter': image, **{
        role: image.get(PARAMETER_ROLE_BINDING + role) for role in COLOR_ROLE_FIELDS
    }}


def set_parameter_bundle_signature(primary, signatures):
    """Stamp a staged bundle without changing its persistent Image bindings."""
    signatures = dict(signatures)
    receipt = parameter_bundle_signature(signatures)
    images = parameter_bank_images(primary)
    if (any(image is None for image in images.values())
            or len({image.as_pointer() for image in images.values()}) != len(PARAMETER_ROLES)
            or any(image.get(PARAMETER_IMAGE) != PARAMETER_SCHEMA
                   or image.get(PARAMETER_ROLE) != role
                   or tuple(image.size) != (PARAMETER_ROLE_SHAPES[role][1],
                                            PARAMETER_ROLE_SHAPES[role][0])
                   or image.get(PARAMETER_CONTENT_SIGNATURE) != signatures[role]
                   for role, image in images.items())):
        raise ValueError('Grade bundle contents do not match their role receipts')
    for image in images.values():
        image[PARAMETER_BUNDLE_SIGNATURE] = receipt
    return receipt


def _validated_parameter_bundles(primaries) -> Optional[tuple[dict[str, object], ...]]:
    try:
        pointers = set()
        bundles = []
        for primary in primaries:
            images = parameter_bank_images(primary)
            signatures = {}
            for role, image in images.items():
                pointer = image.as_pointer()
                height, width, _channels = PARAMETER_ROLE_SHAPES[role]
                if (not pointer or pointer in pointers
                        or image.get(PARAMETER_IMAGE) != PARAMETER_SCHEMA
                        or image.get(PARAMETER_ROLE) != role
                        or tuple(image.size) != (width, height)):
                    return None
                pointers.add(pointer)
                signatures[role] = image.get(PARAMETER_CONTENT_SIGNATURE)
            receipt = parameter_bundle_signature(signatures)
            if any(image.get(PARAMETER_BUNDLE_SIGNATURE) != receipt
                   for image in images.values()):
                return None
            bundles.append(images)
        return tuple(bundles)
    except (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError):
        return None


def parameter_bundle_receipt_matches(primary) -> bool:
    """Check correlated role receipts using metadata only, without pixel reads."""
    return _validated_parameter_bundles((primary,)) is not None


def parameter_bank_pair_images(banks) -> Optional[tuple[dict[str, object], ...]]:
    """Resolve two banks only when their receipts match and all role images are distinct."""
    try:
        if len(banks) != 2:
            return None
        return _validated_parameter_bundles(banks)
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return None


def bind_parameter_bank(images, signatures=None):
    """Attach immutable role identities and schema markers to a complete bank."""
    from .stage2_bindings import PARAMETER_IMAGE, PARAMETER_ROLE, PARAMETER_ROLE_BINDING
    images = dict(images)
    if set(images) != set(PARAMETER_ROLES) or any(value is None for value in images.values()):
        raise ValueError('Grade parameter banks require every role image')
    if signatures is not None:
        signatures = dict(signatures)
        parameter_bundle_signature(signatures)
    if len({value.as_pointer() for value in images.values()}) != len(PARAMETER_ROLES):
        raise ValueError('Grade parameter bank roles require distinct Image identities')
    primary = images['parameter']
    for role, image in images.items():
        image[PARAMETER_IMAGE] = PARAMETER_SCHEMA
        image[PARAMETER_ROLE] = role
        if signatures is not None:
            image[PARAMETER_CONTENT_SIGNATURE] = signatures[role]
        if role != 'parameter':
            primary[PARAMETER_ROLE_BINDING + role] = image
    if signatures is None:
        signatures = {role: image.get(PARAMETER_CONTENT_SIGNATURE)
                      for role, image in images.items()}
    set_parameter_bundle_signature(primary, signatures)
    return primary


def parameter_image_matches(image, content_signature=None, *, bundle=True, on_readback=None) -> bool:
    """Check a packed helper against its exact stored RGBA32F content receipt."""
    try:
        if (image.as_pointer() == 0 or image.is_dirty or image.packed_file is None
                or (content_signature is None
                    and image.get(PARAMETER_CONTENT_SIGNATURE) is None)):
            return False
        from .stage2_bindings import PARAMETER_IMAGE, PARAMETER_ROLE
        role = image.get(PARAMETER_ROLE, 'parameter')
        shape = PARAMETER_ROLE_SHAPES.get(role)
        if (shape is None or image.get(PARAMETER_IMAGE) != PARAMETER_SCHEMA
                or tuple(image.size) != (shape[1], shape[0])):
            return False
        started = perf_counter_ns() if on_readback is not None else None
        try:
            pixels = np.empty(shape, dtype=np.float32)
            image.pixels.foreach_get(pixels.ravel())
            actual = parameter_content_signature(pixels)
        finally:
            if started is not None:
                on_readback(role, math.prod(shape) * np.dtype(np.float32).itemsize,
                            started, perf_counter_ns())
        expected = (image.get(PARAMETER_CONTENT_SIGNATURE)
                    if content_signature is None else content_signature)
        if actual != expected:
            return False
        if bundle and role == 'parameter':
            images = parameter_bank_images(image)
            return (parameter_bundle_receipt_matches(image)
                    and all(parameter_image_matches(value, bundle=False, on_readback=on_readback)
                            for value in images.values()))
        return True
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return False


def prepare_parameters(prepared: PreparedGrade) -> PreparedParameters:
    """Pack the complete snapshot without changing its numerical semantics."""
    if not isinstance(prepared, PreparedGrade):
        raise TypeError("Stage 2 parameters require a PreparedGrade")
    table = prepared.table
    if (table is None or table.cells != TONE_CELLS
            or table.pixels.shape != PARAMETER_SHAPE
            or table.jets.shape != (TONE_JET_COUNT, 3)
            or table.jets.dtype != np.float32):
        raise ValueError("Stage 2 parameters require the complete 256-cell Tone table")
    if (not np.isfinite(table.jets).all()
            or not np.array_equal(table.pixels[0, :TONE_JET_COUNT, :3], table.jets)):
        raise ValueError("Stage 2 Tone pixels and endpoint jets disagree")
    matrix = np.asarray(prepared.linear_to_cones)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Stage 2 parameters require a finite 3 by 3 cone matrix")
    boundary = prepared.boundary
    if boundary is None:
        from .boundary import prepare_boundary
        boundary = prepare_boundary(prepared.fl, prepared.aw, prepared.gamma)
    output_matrix = np.asarray(prepared.from_cones) @ np.asarray(boundary.inverse)
    if output_matrix.shape != (3, 3) or not np.isfinite(output_matrix).all():
        raise ValueError("Stage 2 parameters require a finite output conversion matrix")

    pixels = np.zeros(PARAMETER_SHAPE, dtype=np.float32)
    pixels[..., 3] = 1.
    try:
        with np.errstate(over="raise", invalid="raise"):
            pixels[0, :TONE_JET_COUNT, :3] = table.jets
            pixels[0, MATRIX_RED_SLOT, :3] = matrix[:, 0]
            pixels[0, MATRIX_BLUE_SLOT, :3] = matrix[:, 2]
            # Match Graph.matrix's neutral-preserving arithmetic exactly.
            pixels[0, MATRIX_NEUTRAL_SLOT, :3] = tuple(
                math.fsum(float(value) for value in row) for row in matrix
            )
            tone = prepared.tone
            pixels[0, TONE_SCALARS_SLOT] = tone.black, tone.span, tone.slope, tone.high
            pixels[0, TONE_DOMAIN_SLOT, 0] = table.domain
            pixels[0, TONE_CHROMA_GAIN_SLOT] = (*tone.chroma_parameters, tone.chroma_active)
            pixels[0, TONE_CHROMA_TONE_SLOT] = (*tone.chroma_tone, tone.active)
            pixels[0, OUTPUT_MATRIX_ROW_SLOTS, :3] = output_matrix
            # The alpha lane carries the high-precision neutral gain used by
            # the green-anchored output evaluation.
            neutral_gain = math.fsum(
                math.fsum(float(value) for value in row) for row in output_matrix
            ) / 3.
            pixels[0, OUTPUT_MATRIX_ROW_SLOTS, 3] = neutral_gain
            color = prepared.color
            if not color.full_fields:
                from .color_prepare import prepare_color
                color = prepare_color(color.settings, prepared.tone, full_fields=True,
                                      previous=color)
            settings = color.settings
            pixels[0, COLOR_FLAGS_SLOT] = (prepared.identity_grade, prepared.space == 'ACEScg',
                                           color.adaptance_active, color.web_active)
            pixels[0, WEB_FLAGS_SLOT] = tuple(
                any(value != 0 for row in getattr(settings.web, name) for value in row)
                for name in ('hue_degrees', 'log_chroma', 'log_scale')
            ) + (color.active,)
            pixels[0, COLOR_SCALARS_SLOT] = (0., settings.adaptance_half_saturation, color.high, 0.)
            semantic_rows = color.adaptance_table.semantic_rows * color.adaptance_table.segments
            semantic_pixels = color.adaptance_table.pixels[:semantic_rows]
            pixels[0, COLOR_BOUNDS_SLOT] = (
                0.,
                max(0., math.log(2.) * max(value for row in settings.web.log_chroma for value in row) - math.log(.9)),
                max(0., math.log(2.) * max(value for row in settings.web.log_scale for value in row) - math.log(.9)),
                float(abs(semantic_pixels[..., :3]).max(initial=0.)),
            )
            pixels[0, ADAPTANCE_BOUNDS_SLOT] = (
                max(0., float(semantic_pixels[..., :3].max(initial=0.))),
                max(0., float(semantic_pixels[..., 3].max(initial=0.))), 0., 0.,
            )
            pixels[0, ADAPTANCE_ANCHORS_SLOT] = color.anchors
            pixels[0, ADAPTANCE_SUPPORT_SLOT] = tuple(
                any(value != 0. for value in row) for row in settings.adaptance)
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("Stage 2 parameters are not representable as float32") from error
    fields = {role: getattr(color, name).pixels for role, name in COLOR_ROLE_FIELDS.items()}
    if color.adaptance_table is not None:
        shape = PARAMETER_ROLE_SHAPES['adaptance']
        width = shape[1]
        semantic_rows = color.adaptance_table.semantic_rows * color.adaptance_table.segments
        scale_start = semantic_rows
        if (color.adaptance_table.pixels.shape[1] != width
                or scale_start + SCALE_INTEGRAL_LOOKUP_CELLS + 1 > shape[0]):
            raise ValueError('Adaptance Scale lookup exceeds its parameter rows')
        scale_weights = scale_integral_lookup(color.anchors)
        scale_end = scale_start + len(scale_weights)
        if scale_weights.shape[1] > shape[1]:
            raise ValueError('Stage 3 Scale lookup exceeds the Adaptance row width')
        adaptance = np.zeros(shape, dtype=np.float32)
        adaptance[:scale_start] = color.adaptance_table.pixels[:scale_start]
        adaptance[scale_start:scale_end, :scale_weights.shape[1]] = scale_weights
        fields['adaptance'] = adaptance
    return PreparedParameters(pixels, fields=fields)
