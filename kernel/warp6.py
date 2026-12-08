"""The six-anchor cone Warp shared by the native and CPU grade paths.

The implementation mirrors ``products/perceptual-grade-dctl/src/warp6.dctlh``.
Warp6 is deliberately kept independent of Blender objects so settings can be
validated before a grade kernel is published.
"""

# pg-book: technical-report/en#grade-policy.warp-projection

from dataclasses import dataclass, replace
from functools import lru_cache
import math
import struct

import numpy as np


ANCHOR_DEGREES = (30., 90., 150., 210., 270., 330.)
FIELD_RANGES = {
    "exposure_stops": (-1., 1.),
    "radial_spread": (-100., 150.),
    "radial_hue_offset": (-180., 180.),
    "perpendicular_spread": (-90., 90.),
    "perpendicular_hue_offset": (-90., 90.),
}
_DEG = math.pi / 180.
_SECTOR = 60. * _DEG
_ORIGIN = 30. * _DEG
_EPSILON = 2.e-6
_FLOAT32_EPSILON = float(np.finfo(np.float32).eps)
_RNA_ROW = struct.Struct("=6f")


def _array(values, name):
    values = tuple(values)
    if len(values) != 6:
        raise ValueError(f"{name} must contain six values")
    low, high = FIELD_RANGES[name]
    if not all(math.isfinite(value) and low <= value <= high for value in values):
        raise ValueError(f"{name} must contain finite values between {low} and {high}")
    # Project the exact values read back from Blender RNA and packed in the
    # parameter texture. Rounding a boundary solution after the check can fold it.
    return _RNA_ROW.unpack(_RNA_ROW.pack(*values))


@dataclass(frozen=True)
class Warp6Settings:
    """Six fixed hue anchors with DCTL-compatible control bounds."""

    exposure_stops: tuple = (0.,) * 6
    radial_spread: tuple = (0.,) * 6
    radial_hue_offset: tuple = (0.,) * 6
    perpendicular_spread: tuple = (0.,) * 6
    perpendicular_hue_offset: tuple = (0.,) * 6

    def __post_init__(self):
        for name in FIELD_RANGES:
            object.__setattr__(self, name, _array(getattr(self, name), name))

    @property
    def active(self):
        return any(value != 0. for name in FIELD_RANGES
                   for value in getattr(self, name))

    def field(self, name):
        if name not in FIELD_RANGES:
            raise ValueError(f"Unknown Warp6 field {name}")
        return getattr(self, name)

    def replace_field(self, name, values):
        if name not in FIELD_RANGES:
            raise ValueError(f"Unknown Warp6 field {name}")
        return replace(self, **{name: tuple(values)})


def _direction(angle):
    return np.array((math.cos(angle), math.sin(angle)), dtype=np.float64)


def anchor_matrix(settings, index):
    """Return the 2x2 matrix at one fixed hue anchor."""
    radial_offset = settings.radial_hue_offset[index] * _DEG
    tangent_offset = settings.perpendicular_hue_offset[index] * _DEG
    radial_gain = 1. + .01 * settings.radial_spread[index]
    tangent_gain = 1. + .01 * settings.perpendicular_spread[index]
    axis = _direction(_ORIGIN + index * _SECTOR)
    radial = _direction(_ORIGIN + index * _SECTOR + radial_offset) * radial_gain
    turned = _direction(_ORIGIN + index * _SECTOR + tangent_offset) * tangent_gain
    tangent = np.array((-turned[1], turned[0]))
    return np.array((radial * axis[0] - tangent * axis[1],
                     radial * axis[1] + tangent * axis[0])).T


def _matrix_at(left, right, fraction):
    return left + (right - left) * fraction


def _cross(left, right):
    return left[0] * right[1] - left[1] * right[0]


def _determinant(matrix):
    return float(np.linalg.det(matrix))


def _minimum_quadratic(coefficients, low, high):
    c0, c1, c2 = coefficients
    values = [c0 + low * (c1 + low * c2),
              c0 + high * (c1 + high * c2)]
    if c2 > 0.:
        extremum = -.5 * c1 / c2
        if low < extremum < high:
            values.append(c0 + extremum * (c1 + extremum * c2))
    return min(values)


def sector_certificate(left, right, sector):
    """Conservatively certify one interpolated sector.

    The determinant minimum is solved analytically. The angular-derivative
    lower bound uses the eight DCTL intervals and a Lipschitz bound for the
    sinusoidal term, so narrow folds cannot pass between samples.
    """
    dx = right[:, 0] - left[:, 0]
    dy = right[:, 1] - left[:, 1]
    determinant = (_cross(left[:, 0], left[:, 1]),
                   _cross(dx, left[:, 1]) + _cross(left[:, 0], dy),
                   _cross(dx, dy))
    scale = max(1., float(np.abs(left).max()), float(np.abs(right).max()))
    # Anchor matrices and interval arithmetic are eventually evaluated by
    # float32 shader instructions. Reserve a 128-ulp product envelope for
    # trigonometry, products, and the determinant/q polynomial evaluation.
    epsilon = math.nextafter(
        (_EPSILON + 128. * _FLOAT32_EPSILON) * scale * scale,
        math.inf,
    )
    if _minimum_quadratic(determinant, 0., 1.) <= epsilon:
        return False

    xx = _cross(left[:, 0], dx)
    yy = _cross(left[:, 1], dy)
    q0 = .5 * (xx + yy)
    qc = .5 * (xx - yy)
    qs = .5 * (_cross(left[:, 0], dy) + _cross(left[:, 1], dx))
    amplitude = math.hypot(qc, qs)
    if _SECTOR * _minimum_quadratic(determinant, 0., 1.) + q0 - amplitude > epsilon:
        return True

    for interval in range(8):
        low = interval / 8.
        high = (interval + 1) / 8.
        det_minimum = _minimum_quadratic(determinant, low, high)
        middle = low + .0625
        angle_twice = 2. * (_ORIGIN + (sector + middle) * _SECTOR)
        q = q0 + qc * math.cos(angle_twice) + qs * math.sin(angle_twice)
        lower_bound = _SECTOR * det_minimum + q - .125 * _SECTOR * amplitude
        if lower_bound <= epsilon:
            return False
    return True


def _radial_gaps(settings):
    gaps = []
    winding = 1
    for index in range(6):
        delta = (60. + settings.radial_hue_offset[(index + 1) % 6]
                 - settings.radial_hue_offset[index])
        turns = math.floor(delta / 360.)
        gap = delta - 360. * turns
        if gap <= 0.:
            return None
        gaps.append(gap)
        winding -= turns
    return tuple(gaps) if winding == 1 else None


@lru_cache(maxsize=256)
def certificate(settings):
    """Return whether all sectors and the cyclic radial winding are valid."""
    if _radial_gaps(settings) is None:
        return False
    matrices = tuple(anchor_matrix(settings, index) for index in range(6))
    for index, matrix in enumerate(matrices):
        next_matrix = matrices[(index + 1) % 6]
        if not sector_certificate(matrix, next_matrix, index):
            return False
    return True


def _wrap_degrees(value):
    return value - 360. * math.floor(value / 360.)


def _sector_for_output(angle, settings):
    gaps = _radial_gaps(settings)
    if gaps is None:
        raise ValueError("Warp6 radial hue settings have no certified winding")
    position = _wrap_degrees(angle / _DEG - 30. - settings.radial_hue_offset[0])
    sector = 0
    while sector < 5 and position >= gaps[sector]:
        position -= gaps[sector]
        sector += 1
    return sector, position, gaps[sector]


def _inverse_fraction(left, right, sector, destination, wanted, gap):
    if wanted == 0.:
        return 0.
    low, high = 0., 1.
    for _ in range(25):
        middle = .5 * (low + high)
        matrix = _matrix_at(left, right, middle)
        unit = _direction(_ORIGIN + (sector + middle) * _SECTOR)
        output = matrix @ unit
        angle = math.atan2(output[1], output[0]) / _DEG - destination
        offset = _wrap_degrees(angle - .5 * gap + 180.) + .5 * gap - 180.
        if offset == wanted:
            return middle
        if offset < wanted:
            low = middle
        else:
            high = middle
    return .5 * (low + high)


def _first_certified(build):
    """Search from a rejected endpoint, then refine a certified bracket.

    Coarse probes can find an interior solution even if both endpoints fail.
    Thirteen refinements keep the endpoint close to the first certified value
    across the full control range.
    """
    steps = 16
    for index in range(1, steps + 1):
        high = index / steps
        best = build(high)
        if not certificate(best):
            continue
        low = (index - 1) / steps
        for _ in range(13):
            middle = (low + high) / 2.
            trial = build(middle)
            if certificate(trial):
                high, best = middle, trial
            else:
                low = middle
        return best
    return None


def _mix(start, end, amount):
    if amount == 1.:
        return end
    return tuple(a + amount * (b - a) for a, b in zip(start, end))


def _smooth_hue_profile(active_index, requested):
    """Bound neighboring hue-offset changes to preserve a smooth rotation."""
    direction = math.copysign(1., requested) if requested else 0.
    magnitude = abs(requested)
    return tuple(
        requested if index == active_index else
        direction * max(0., magnitude - 50. * min(
            (index - active_index) % 6,
            (active_index - index) % 6,
        ))
        for index in range(6)
    )


def _forward_state(values, matrices, stops, mean):
    opponent = values[..., 1:]
    angle = np.arctan2(opponent[..., 1], opponent[..., 0])
    position = np.remainder(np.rad2deg(angle) - 30., 360.) / 60.
    sector = np.minimum(position.astype(np.intp), 5)
    fraction = position - sector
    following = (sector + 1) % 6

    output = values.copy()
    # Gathering each row avoids allocating an image of per-pixel matrices.
    for axis in range(2):
        x, y = matrices[:, axis, 0], matrices[:, axis, 1]
        left = x[sector] * opponent[..., 0] + y[sector] * opponent[..., 1]
        right = x[following] * opponent[..., 0] + y[following] * opponent[..., 1]
        output[..., axis + 1] = left + fraction * (right - left)
    if np.any(stops):
        radius = np.hypot(opponent[..., 0], opponent[..., 1])
        magnitude = np.hypot(values[..., 0], radius)
        ratio = np.divide(radius, magnitude, out=np.zeros_like(radius), where=magnitude > 0.)
        weight = np.minimum(1., 10. * ratio)
        weight = weight * weight * (3. - 2. * weight)
        hue_stops = stops[sector] + fraction * (stops[following] - stops[sector])
        output *= np.exp2(mean + weight * (hue_stops - mean))[..., None]
    return output


def _inverse_state_batch(values, settings, matrices, stops, mean):
    """Invert a batch of Warp samples without a Python loop per pixel."""
    shape = values.shape
    flat = values.reshape(-1, 3)
    opponent = flat[:, 1:]
    radius = np.hypot(opponent[:, 0], opponent[:, 1])
    neutral = radius == 0.
    gaps = np.asarray(_radial_gaps(settings), dtype=np.float64)
    boundaries = np.cumsum(gaps)
    position = np.remainder(
        np.rad2deg(np.arctan2(opponent[:, 1], opponent[:, 0]))
        - 30. - settings.radial_hue_offset[0],
        360.,
    )
    sector = np.minimum(np.searchsorted(boundaries, position, side="right"), 5)
    prior_boundary = np.where(sector == 0, 0., boundaries[np.maximum(sector - 1, 0)])
    wanted = position - prior_boundary
    following = (sector + 1) % 6
    low = np.zeros(len(flat), dtype=np.float64)
    high = np.ones(len(flat), dtype=np.float64)
    origin = 30. + 60. * sector
    destination = origin + np.asarray(settings.radial_hue_offset)[sector]
    gap = gaps[sector]
    left = matrices[sector]
    delta = matrices[following] - left

    for _ in range(25):
        fraction = .5 * (low + high)
        angle = np.deg2rad(origin + 60. * fraction)
        unit = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
        matrix = left + fraction[:, None, None] * delta
        ray = np.einsum("nij,nj->ni", matrix, unit)
        relative = np.rad2deg(np.arctan2(ray[:, 1], ray[:, 0])) - destination
        relative = (np.remainder(relative - .5 * gap + 180., 360.)
                    + .5 * gap - 180.)
        below = relative < wanted
        low = np.where(below, fraction, low)
        high = np.where(below, high, fraction)

    fraction = .5 * (low + high)
    matrix = left + fraction[:, None, None] * delta
    determinant = (matrix[:, 0, 0] * matrix[:, 1, 1]
                   - matrix[:, 0, 1] * matrix[:, 1, 0])
    adjusted = np.empty_like(opponent)
    adjusted[:, 0] = (matrix[:, 1, 1] * opponent[:, 0]
                      - matrix[:, 0, 1] * opponent[:, 1]) / determinant
    adjusted[:, 1] = (-matrix[:, 1, 0] * opponent[:, 0]
                      + matrix[:, 0, 0] * opponent[:, 1]) / determinant
    adjusted_radius = np.hypot(adjusted[:, 0], adjusted[:, 1])
    magnitude = np.hypot(flat[:, 0], adjusted_radius)
    weight = np.minimum(1., 10. * np.divide(
        adjusted_radius, magnitude, out=np.zeros_like(magnitude), where=magnitude > 0.
    ))
    weight = weight * weight * (3. - 2. * weight)
    hue_stops = stops[sector] + fraction * (stops[following] - stops[sector])
    gain = np.exp2(-(mean + weight * (hue_stops - mean)))
    output = np.empty_like(flat)
    output[:, 0] = flat[:, 0] * gain
    output[:, 1:] = adjusted * gain[:, None]
    output[neutral] = flat[neutral] * (2. ** -mean)
    return output.reshape(shape)


def apply_state(state, settings, *, invert=False):
    """Apply the DCTL Warp to a J/a/b triple or an array of triples."""
    if not isinstance(settings, Warp6Settings):
        raise TypeError("settings must be Warp6Settings")
    values = np.asarray(state, dtype=np.float64)
    if values.shape[-1:] != (3,) or not np.isfinite(values).all():
        raise ValueError("Warp6 state must contain finite J/a/b triples")
    if not settings.active:
        return values.copy()
    if not certificate(settings):
        raise ValueError("Warp6 settings must define a certified invertible transform")
    matrices = np.stack([anchor_matrix(settings, index) for index in range(6)])
    stops = np.asarray(settings.exposure_stops)
    mean = sum(settings.exposure_stops) / 6.
    if not invert:
        return _forward_state(values, matrices, stops, mean)

    return _inverse_state_batch(values, settings, matrices, stops, mean)


def project(settings, *, active_field=None, active_index=None, requested=None):
    """Certify evaluated frames and project interactive handles in RNA precision."""
    if not isinstance(settings, Warp6Settings):
        raise TypeError("settings must be Warp6Settings")
    if active_field is None and active_index is None and requested is None:
        if certificate(settings):
            return settings

        def toward_identity(amount):
            return replace(settings, **{
                name: _mix(settings.field(name), (0.,) * 6, amount)
                for name in FIELD_RANGES if name != "exposure_stops"
            })

        # Identity shape and any allowed exposure row always pass.
        return _first_certified(toward_identity)
    if active_field not in FIELD_RANGES or active_index not in range(6) or requested is None:
        raise ValueError("Unknown active Warp6 control")
    low, high = FIELD_RANGES[active_field]
    if not math.isfinite(requested):
        raise ValueError("Requested Warp6 value must be finite")
    requested = float(np.float32(min(high, max(low, requested))))
    # RNA update callbacks see the edited scalar after Blender has stored it.
    # Preserve the surrounding authored controls while trying to retain that edit.
    row = settings.field(active_field)
    candidate_row = tuple(requested if index == active_index else value
                          for index, value in enumerate(row))
    candidate = settings.replace_field(active_field, candidate_row)
    if certificate(candidate):
        return candidate

    matrix = anchor_matrix(candidate, active_index)
    scale = max(1., float(np.abs(matrix).max()))
    margin = (_EPSILON + 128. * _FLOAT32_EPSILON) * scale * scale
    best = None
    best_cost = math.inf
    if _determinant(matrix) > margin:
        for radius in range(1, 4):
            target = tuple(requested if min((i - active_index) % 6, (active_index - i) % 6)
                           <= radius else value for i, value in enumerate(candidate_row))
            adjusted = _first_certified(lambda amount: candidate.replace_field(
                active_field, _mix(candidate_row, target, amount)))
            if adjusted is not None:
                cost = sum(abs(a - b) for a, b in zip(row, adjusted.field(active_field)))
                if cost < best_cost:
                    best, best_cost = adjusted, cost
        if best is not None:
            return best

    # A skewed radial/tangent frame can fold even when the radial destinations
    # are ordered. Try a smooth rotation with the other hue family only after
    # moving neighboring handles in the edited family failed.
    other = {"radial_hue_offset": "perpendicular_hue_offset",
             "perpendicular_hue_offset": "radial_hue_offset"}.get(active_field)
    targets = {active_field: (requested,) * 6}
    if other is not None:
        target = _smooth_hue_profile(active_index, requested)
        other_low, other_high = FIELD_RANGES[other]
        targets = {active_field: target,
                   other: tuple(min(other_high, max(other_low, value)) for value in target)}
        paired = _first_certified(lambda amount: replace(candidate, **{
            name: _mix(candidate.field(name), end, amount) for name, end in targets.items()
        }))
        if paired is not None:
            return paired

    # The local neighborhood can be exhausted by a previous edit. A uniform
    # rotation or scaling of the whole wheel gives the active handle another
    # feasible destination. Preserve exposure and move the other shape controls
    # only as far toward that configuration as the certificate requires.
    uniform = {name: (0.,) * 6 for name in FIELD_RANGES if name != "exposure_stops"}
    uniform[active_field] = (requested,) * 6
    if other is not None:
        other_low, other_high = FIELD_RANGES[other]
        uniform[other] = (min(other_high, max(other_low, requested)),) * 6
    expanded = _first_certified(lambda amount: replace(candidate, **{
        name: _mix(candidate.field(name), end, amount) for name, end in uniform.items()
    }))
    if expanded is not None:
        return expanded

    # A control endpoint can itself be singular. Compare the direct and
    # compensated paths back to the original grade, preferring the least
    # collateral movement when both reach the same active value.
    settings = project(settings)
    partial = []
    for destination in ({active_field: candidate_row}, targets, uniform):
        trial = _first_certified(lambda amount: replace(settings, **{
            name: _mix(end, settings.field(name), amount) for name, end in destination.items()
        }))
        distance = abs(requested - trial.field(active_field)[active_index])
        cost = sum(abs(a - b) for name in destination
                   for a, b in zip(trial.field(name), settings.field(name)))
        partial.append((distance, cost, trial))
    return min(partial, key=lambda result: result[:2])[2]


def project_pair(settings, *, active_fields, active_index, requested):
    """Project one two-axis anchor edit, preserving it while rebalancing neighbors."""
    if not isinstance(settings, Warp6Settings):
        raise TypeError("settings must be Warp6Settings")
    fields = tuple(active_fields)
    values = tuple(requested)
    if (len(fields) != 2 or len(set(fields)) != 2 or len(values) != 2
            or any(field not in FIELD_RANGES for field in fields)
            or type(active_index) is not int or active_index not in range(6)
            or not all(math.isfinite(value) for value in values)):
        raise ValueError("Warp6 pair edits require two finite fields and one anchor")
    values = tuple(float(np.float32(min(FIELD_RANGES[field][1],
                                       max(FIELD_RANGES[field][0], value))))
                   for field, value in zip(fields, values, strict=True))
    base = project(settings)
    candidate = replace(base, **{
        field: tuple(value if index == active_index else current
                     for index, current in enumerate(base.field(field)))
        for field, value in zip(fields, values, strict=True)
    })
    if certificate(candidate):
        return candidate

    # Keep both requested coordinates fixed while bringing nearby anchors
    # toward them. The third cyclic neighborhood covers the whole wheel.
    def rebalance(destination):
        return _first_certified(lambda amount: replace(candidate, **{
            field: _mix(candidate.field(field), row, amount)
            for field, row in destination.items()
        }))

    distances = tuple(min((index - active_index) % 6, (active_index - index) % 6)
                      for index in range(6))
    for radius in range(1, 4):
        neighborhood = {}
        for field, value in zip(fields, values):
            low, high = FIELD_RANGES[field]
            change = value - base.field(field)[active_index]
            target = list(candidate.field(field))
            for index, distance in enumerate(distances):
                if distance == 0 or distance > radius:
                    continue
                weight = 1. - distance / (radius + 1.)
                target[index] = min(
                    high, max(low, target[index] + weight * change),
                )
            neighborhood[field] = tuple(target)
        adjusted = rebalance(neighborhood)
        if adjusted is not None:
            return adjusted

    # A large rotation can require the other hue family to follow. Try the
    # scalar projector's smooth rotation profile, then a uniform frame.
    smooth = dict(neighborhood)
    uniform = {name: (0.,) * 6 for name in FIELD_RANGES if name != "exposure_stops"}
    uniform.update({field: (value,) * 6 for field, value in zip(fields, values)})
    for field, other in (("radial_hue_offset", "perpendicular_hue_offset"),
                         ("perpendicular_hue_offset", "radial_hue_offset")):
        if field in fields and other not in fields:
            angle = candidate.field(field)[active_index]
            low, high = FIELD_RANGES[other]
            smooth[field] = _smooth_hue_profile(active_index, angle)
            smooth[other] = tuple(min(high, max(low, value))
                                  for value in smooth[field])
            uniform[other] = (min(high, max(low, angle)),) * 6
    for destination in (smooth, uniform):
        adjusted = rebalance(destination)
        if adjusted is not None:
            return adjusted

    # A singular endpoint still allows part of the drag. Compare the direct
    # and compensated paths back to the certified starting grade. Both axes
    # of the selected handle travel together on every path.
    direct = {field: candidate.field(field) for field in fields}
    partial = []
    for destination in (direct, neighborhood, smooth, uniform):
        trial = _first_certified(lambda amount: replace(base, **{
            field: _mix(row, base.field(field), amount)
            for field, row in destination.items()
        }))
        remaining = sum(abs(value - trial.field(field)[active_index])
                        for field, value in zip(fields, values))
        cost = sum(abs(a - b) for field in destination
                   for a, b in zip(trial.field(field), base.field(field)))
        partial.append((remaining, cost, trial))
    return min(partial, key=lambda result: result[:2])[2]
