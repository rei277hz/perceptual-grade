"""The six-anchor cone Warp shared by the native and CPU grade paths.

The implementation mirrors ``products/perceptual-grade-dctl/src/warp6.dctlh``.
Warp6 is deliberately kept independent of Blender objects so settings can be
validated before a grade kernel is published.
"""

# pg-book: technical-report/en#grade-policy.warp-projection

import cmath
from dataclasses import dataclass, replace
from functools import lru_cache
import math
import struct

import numpy as np


ANCHOR_DEGREES = (30., 90., 150., 210., 270., 330.)
FIELD_RANGES = {
    "exposure_stops": (-.5, .5),
    "radial_spread": (-100., 150.),
    "radial_hue_offset": (-180., 180.),
    "perpendicular_spread": (-95., 150.),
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
    half_influence_saturation: float = .25

    def __post_init__(self):
        for name in FIELD_RANGES:
            object.__setattr__(self, name, _array(getattr(self, name), name))
        if not .05 <= self.half_influence_saturation <= 1.:
            raise ValueError("half_influence_saturation must be between 0.05 and 1")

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
    return np.array(_columns_at(settings, index)).T


def _columns_at(settings, index):
    return _anchor_columns(
        index, settings.radial_spread[index], settings.radial_hue_offset[index],
        settings.perpendicular_spread[index], settings.perpendicular_hue_offset[index],
    )


@lru_cache(maxsize=2048)
def _anchor_columns(index, radial_spread, radial_hue, tangent_spread, tangent_hue):
    radial_offset = radial_hue * _DEG
    tangent_offset = tangent_hue * _DEG
    radial_gain = 1. + .01 * radial_spread
    tangent_gain = 1. + .01 * tangent_spread
    axis = _direction(_ORIGIN + index * _SECTOR)
    radial = _direction(_ORIGIN + index * _SECTOR + radial_offset) * radial_gain
    turned = _direction(_ORIGIN + index * _SECTOR + tangent_offset) * tangent_gain
    tangent = np.array((-turned[1], turned[0]))
    return (tuple(radial * axis[0] - tangent * axis[1]),
            tuple(radial * axis[1] + tangent * axis[0]))


def _matrix_at(left, right, fraction):
    return left + (right - left) * fraction


def _cross(left, right):
    return left[0] * right[1] - left[1] * right[0]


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
    return _sector_margin(left, right, sector, sign_only=True) > 0.


def _sector_margin(left, right, sector, *, sign_only=False):
    """Signed slack of the existing determinant and angular-derivative tests."""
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
    minimum = _minimum_quadratic(determinant, 0., 1.)
    determinant_margin = minimum - epsilon
    if sign_only and determinant_margin <= 0.:
        return determinant_margin

    xx = _cross(left[:, 0], dx)
    yy = _cross(left[:, 1], dy)
    q0 = .5 * (xx + yy)
    qc = .5 * (xx - yy)
    qs = .5 * (_cross(left[:, 0], dy) + _cross(left[:, 1], dx))
    amplitude = math.hypot(qc, qs)
    global_margin = _SECTOR * minimum + q0 - amplitude - epsilon
    if sign_only and global_margin > 0.:
        return global_margin

    interval_margin = math.inf
    for interval in range(8):
        low = interval / 8.
        high = (interval + 1) / 8.
        det_minimum = _minimum_quadratic(determinant, low, high)
        middle = low + .0625
        angle_twice = 2. * (_ORIGIN + (sector + middle) * _SECTOR)
        q = q0 + qc * math.cos(angle_twice) + qs * math.sin(angle_twice)
        lower_bound = _SECTOR * det_minimum + q - .125 * _SECTOR * amplitude
        interval_margin = min(interval_margin, lower_bound - epsilon)
        if sign_only and interval_margin <= 0.:
            return interval_margin
    return min(determinant_margin, max(global_margin, interval_margin))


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
    return all(_certified_sector(settings, i) for i in range(6))


def _certified_sector(settings, index):
    return _certified_edge(index, _columns_at(settings, index),
                           _columns_at(settings, (index + 1) % 6))


@lru_cache(maxsize=4096)
def _certified_edge(sector, left, right):
    # Editing one spoke changes at most two sectors. A cascade reuses the
    # earlier edge checks as it opens the next sector around the wheel.
    return sector_certificate(np.array(left).T, np.array(right).T, sector)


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


def _exposure_weight(ja, opponent, half_influence_saturation):
    # Scale before taking the norm so the weight is independent of chart units
    # even when the unscaled chroma would overflow.
    a, b = opponent[..., 0], opponent[..., 1]
    scale = np.maximum(np.abs(ja), np.maximum(np.abs(a), np.abs(b)))
    scale = np.where(scale > 0., scale, 1.)
    chroma_squared = np.square(a / scale) + np.square(b / scale)
    half_squared = np.square(half_influence_saturation * (ja / scale))
    total = chroma_squared + half_squared
    return np.divide(chroma_squared, total, out=np.zeros_like(total), where=total > 0.)


def _forward_state(values, matrices, stops, half_influence_saturation):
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
        weight = _exposure_weight(values[..., 0], opponent, half_influence_saturation)
        hue_stops = stops[sector] + fraction * (stops[following] - stops[sector])
        output *= np.exp2(weight * hue_stops)[..., None]
    neutral = (opponent[..., 0] == 0.) & (opponent[..., 1] == 0.)
    return np.where(neutral[..., None], values, output)


def _inverse_state_batch(values, settings, matrices, stops):
    """Invert a batch of Warp samples without a Python loop per pixel."""
    shape = values.shape
    flat = values.reshape(-1, 3)
    opponent = flat[:, 1:]
    neutral = (opponent[:, 0] == 0.) & (opponent[:, 1] == 0.)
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
    # Undoing the matrix recovers source a/b up to the same gain as J_A.
    weight = _exposure_weight(flat[:, 0], adjusted, settings.half_influence_saturation)
    hue_stops = stops[sector] + fraction * (stops[following] - stops[sector])
    gain = np.exp2(-weight * hue_stops)
    output = np.empty_like(flat)
    output[:, 0] = flat[:, 0] * gain
    output[:, 1:] = adjusted * gain[:, None]
    output[neutral] = flat[neutral]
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
    if not invert:
        return _forward_state(values, matrices, stops, settings.half_influence_saturation)

    return _inverse_state_batch(values, settings, matrices, stops)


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
    if active_field not in FIELD_RANGES or requested is None:
        raise ValueError("Unknown active Warp6 control")
    return _author_edit(settings, active_index, (active_field,), (requested,))


def project_pair(settings, *, active_fields, active_index, requested, target_for_spoke=None):
    """Project a two-axis gesture from its original geometry.

    For a dragged diamond, target_for_spoke(spread, hue) returns the raw
    perpendicular values needed at that trial spoke to reach the same pointer.
    Scalar entry and numeric pairs specify control values directly.
    """
    fields = tuple(active_fields)
    if (len(fields) != 2 or len(set(fields)) != 2
            or any(field not in FIELD_RANGES for field in fields)):
        raise ValueError("Warp6 pair edits require two distinct Warp fields")
    return _author_edit(settings, active_index, fields, tuple(requested), target_for_spoke)


def _set_anchor(settings, index, edits):
    return replace(settings, **{
        name: settings.field(name)[:index] + (value,) + settings.field(name)[index + 1:]
        for name, value in edits.items()
    })


def _edge_valid(settings, sector, initial_gaps):
    left, right = sector, (sector + 1) % 6
    # Continue on the original winding branch. Reducing a negative gap modulo
    # 360 would mistake an overtaken neighbor for one almost a full turn away.
    gap = initial_gaps[sector] + settings.radial_hue_offset[right] - settings.radial_hue_offset[left]
    return 0. < gap < 360. and _certified_sector(settings, sector)


def _first_feasible(probe, *, samples=12):
    """Find the first sampled feasible bracket on a bounded assistance ray."""
    for step in range(1, samples + 1):
        high = step / samples
        found = probe(high)
        if found is not None:
            low = (step - 1) / samples
            for _ in range(10):
                middle = .5 * (low + high)
                trial = probe(middle)
                if trial is None:
                    low = middle
                else:
                    high, found = middle, trial
            return found
    return None


def _push_hues(candidate, index, direction, gap_origins, max_push):
    """Push one immediate radial neighbor within its damped hue budget."""
    if direction == 0:
        return None
    neighbor = (index + direction) % 6
    edge = index if direction > 0 else neighbor
    if _edge_valid(candidate, edge, gap_origins):
        return candidate if certificate(candidate) else None
    hue = candidate.radial_hue_offset[neighbor]
    bound = 180. if direction > 0 else -180.
    # Beyond a quarter turn from its own tangent, the neighbor would itself
    # fold. Lift its tangent onto the same angular branch as hue.
    tangent = candidate.perpendicular_hue_offset[neighbor]
    tangent = hue + (tangent - hue + 180.) % 360. - 180.
    travel = max(0., min(direction * (bound - hue),
                         90. + direction * (tangent - hue), max_push))
    if travel == 0.:
        return None

    def open_edge(amount):
        moved = _set_anchor(candidate, neighbor, {
            "radial_hue_offset": hue + direction * travel * amount,
        })
        return moved if _edge_valid(moved, edge, gap_origins) else None

    moved = _first_feasible(open_edge)
    return moved if moved is not None and certificate(moved) else None


def _perpendicular_numeric(base, index, fields, start, wanted):
    """Walk the authored coordinates to their first certification limit."""
    def at(fraction):
        return _set_anchor(base, index, dict(zip(fields, _mix(start, wanted, fraction))))

    previous = base
    for step in range(1, 25):
        high = step / 24.
        trial = at(high)
        if certificate(trial):
            previous = trial
            continue
        low = (step - 1) / 24.
        for _ in range(18):
            middle = .5 * (low + high)
            trial = at(middle)
            if certificate(trial):
                low, previous = middle, trial
            else:
                high = middle
        break
    return previous


def _diamond_target(point, press_hue):
    """Route a Cartesian pointer continuously through the legal half-annulus."""
    inner, outer = (1. + .01 * value for value in FIELD_RANGES["perpendicular_spread"])
    low, high = FIELD_RANGES["perpendicular_hue_offset"]
    # Behind the midpoint, the nearest point in the legal half-plane lies
    # on its vertical diameter. Keep its height to follow either hue limit.
    front = complex(max(0., point.real), point.imag)
    radius = abs(front)
    hue = math.degrees(cmath.phase(front))
    if radius < inner:
        # At zero the pointer supplies no direction. Crossing straight
        # through it spends further pointer travel on the inner arc. Turn
        # toward the limit with more room (positive for a centered press).
        behind = max(0., -point.real)
        turn = math.degrees(behind / inner)
        center = min(high, press_hue + turn) if press_hue <= 0. else max(low, press_hue - turn)
        hue = center + (hue - center) * (radius / inner)
    return cmath.rect(max(inner, min(outer, radius)), hue * _DEG)


def _project_diamond(base, index, spread, hue):
    """Continue from the press-time tangent, in units of neutral handle length."""
    press_hue = base.perpendicular_hue_offset[index]
    start = cmath.rect(1. + .01 * base.perpendicular_spread[index], press_hue * _DEG)
    pointer = cmath.rect(max(0., 1. + .01 * spread), hue * _DEG)
    left = (index - 1) % 6
    previous_matrix = anchor_matrix(base, left)
    following_matrix = anchor_matrix(base, (index + 1) % 6)

    def controls(point):
        angle = math.degrees(cmath.phase(point))
        if abs(angle - press_hue) <= 8. * math.ulp(360.):
            angle = press_hue
        spread_min, spread_max = FIELD_RANGES["perpendicular_spread"]
        angle_min, angle_max = FIELD_RANGES["perpendicular_hue_offset"]
        return {"perpendicular_spread": min(spread_max, max(spread_min, (abs(point) - 1.) * 100.)),
                "perpendicular_hue_offset": min(angle_max, max(angle_min, angle))}

    def margin(point):
        columns = _anchor_columns(index, base.radial_spread[index], base.radial_hue_offset[index],
                                  (abs(point) - 1.) * 100., math.degrees(cmath.phase(point)))
        matrix = np.array(columns).T
        return min(_sector_margin(previous_matrix, matrix, left),
                   _sector_margin(matrix, following_matrix, index))

    def advance(current, destination, previous, travel):
        # A single move is local even if a pointer event crosses the entire
        # chart. Correct the attempted step along the inward certificate
        # normal so the remaining motion follows the boundary.
        delta = destination - current
        trial = current + delta / max(1., abs(delta) / travel)
        for _ in range(8):
            trial = _diamond_target(trial, press_hue)
            candidate = _set_anchor(base, index, controls(trial))
            if certificate(candidate):
                return candidate
            slack = margin(trial)
            epsilon = 1.e-5
            normal = complex(margin(trial + epsilon) - margin(trial - epsilon),
                             margin(trial + epsilon * 1j) - margin(trial - epsilon * 1j))
            normal /= 2. * epsilon
            if abs(normal) < 1.e-12:
                break
            # Leave enough interior slack for the final binary32 controls.
            correction = max(0., -slack) / abs(normal) + 2. * _FLOAT32_EPSILON
            corrected = trial + normal / abs(normal) * correction
            if abs(corrected - current) > 1.01 * travel:
                break
            trial = corrected

        # At a corner the limiting normal can change within the correction.
        # Keep the certified portion of this local step.
        low, high = 0., 1.
        for _ in range(16):
            middle = .5 * (low + high)
            point = _diamond_target(current + middle * (trial - current), press_hue)
            candidate = _set_anchor(base, index, controls(point))
            if certificate(candidate):
                low, previous = middle, candidate
            else:
                high = middle
        return previous

    step_length = .08
    current = start
    accepted = base
    distance = abs(pointer - start)
    direction = (pointer - start) / distance if distance else 0j
    full_steps = min(64, int(distance / step_length))
    for step in range(1, full_steps + 1):
        destination = _diamond_target(start + direction * (step * step_length), press_hue)
        accepted = advance(current, destination, accepted, step_length)
        current = cmath.rect(1. + .01 * accepted.perpendicular_spread[index],
                             accepted.perpendicular_hue_offset[index] * _DEG)
    remaining = distance - full_steps * step_length
    if remaining > 0.:
        destination = _diamond_target(pointer, press_hue)
        accepted = advance(current, destination, accepted, min(remaining, step_length))
    return accepted


def _author_edit(settings, index, fields, values, target_for_spoke=None):
    if (not isinstance(settings, Warp6Settings) or type(index) is not int or index not in range(6)
            or len(fields) != len(values) or not all(math.isfinite(value) for value in values)):
        raise ValueError("Warp6 authoring requires finite values and a valid anchor")
    base = project(settings)
    start = tuple(base.field(field)[index] for field in fields)
    limits = tuple(FIELD_RANGES[field] for field in fields)

    def bounded(values):
        return tuple(min(high, max(low, value)) for value, (low, high) in zip(values, limits))

    wanted = bounded(values)
    if all(field.startswith("perpendicular_") for field in fields):
        if target_for_spoke is not None:
            return _project_diamond(base, index, *target_for_spoke(
                base.radial_spread[index], base.radial_hue_offset[index]))
        return _perpendicular_numeric(base, index, fields, start, wanted)
    direct = _set_anchor(base, index, dict(zip(fields, wanted)))
    if certificate(direct):
        return direct
    radial_hue = base.radial_hue_offset[index]
    gaps = _radial_gaps(base)
    gap_origins = tuple(gap - base.radial_hue_offset[(i + 1) % 6] + base.radial_hue_offset[i]
                        for i, gap in enumerate(gaps))

    def distance(candidate):
        return sum(((candidate.field(field)[index] - value) / (high - low)) ** 2
                   for field, value, (low, high) in zip(fields, wanted, limits))

    closest = base
    smallest_error = distance(base)

    def remember(candidate):
        nonlocal closest, smallest_error
        error = distance(candidate)
        if error < smallest_error:
            closest, smallest_error = candidate, error

    def solve(target):
        candidate = _set_anchor(base, index, dict(zip(fields, target)))
        if certificate(candidate):
            return candidate
        radial_delta = candidate.radial_hue_offset[index] - radial_hue
        if not all(field.startswith("radial_") for field in fields):
            return None
        direction = (radial_delta > 0.) - (radial_delta < 0.)
        damping = min(1., max(0., 1. + .01 * candidate.radial_spread[index]))
        max_push = abs(radial_delta) * damping
        return _push_hues(candidate, index, direction, gap_origins, max_push)

    accepted = solve(wanted)
    if accepted is not None:
        return accepted

    # Follow safe motion at a hard limit. Try the full spread first so a
    # blocked hue cannot freeze the size of a dragged handle (and vice versa).
    paths = [start]
    if len(fields) == 2:
        paths.extend(((wanted[0], start[1]), (start[0], wanted[1])))
    for end in paths:
        final = solve(end)
        if final is None:
            continue
        if end == wanted:
            remember(final)
            continue
        low, high = 0., 1.
        for _ in range(11):
            fraction = (low + high) * .5
            target = tuple(a + fraction * (b - a) for a, b in zip(end, wanted))
            trial = solve(target)
            if trial is None:
                high = fraction
            else:
                low, final = fraction, trial
        remember(final)
    return closest
