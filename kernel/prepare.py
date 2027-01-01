"""Host-independent preparation of static matrices and tone coefficients."""
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING
import math
import numpy as np

from ..color_core import linear as color_linear
from . import pg014_spec as spec
from .settings import D65, SPACES
from .settings import (LinearSettings, ToneSettings, Settings,
                       ToningSettings, AppearanceSettings,
                       Warp6Settings)
from .warp6 import apply_state as apply_warp, expose, inverse_rational, rational
from .tables import readonly

if TYPE_CHECKING:
    from .grade_parameters import PreparedParameters

CAT16 = np.asarray(color_linear.CAT16, dtype=np.float64)
WHITE_XYZ = np.asarray(color_linear.xyz(D65), dtype=np.float64)
_TO_CONES = readonly(spec.XYZ_D65_TO_CONES)
_FROM_CONES = readonly(spec.CONES_TO_XYZ_D65)
_AB_TO_RESPONSE = readonly(spec.AB_TO_RESPONSE)
# Columns of the fixed unit-Y basis are white, Rec.709 red and Rec.709 blue.
# Only the two colored columns can change under a directional edit.
_AXES, _QUARTER_TURNS = readonly(spec.linear_axes(color_linear)).transpose(1, 0, 2)
_DIRECTIONS = readonly(_AXES - WHITE_XYZ)
_AXIS_ROWS = readonly(np.linalg.inv(np.column_stack((WHITE_XYZ, _AXES.T)))[1:])


def _finite(value, shape, description):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'{description} must have shape {shape} and finite values')
    return array


def _native_array(value, description):
    array = np.asarray(value, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        native = array.astype(np.float32)
    if not np.isfinite(array).all() or not np.isfinite(native).all():
        raise ValueError(f'{description} is not representable as float32')
    if np.any((array != 0) & (native == 0)):
        raise ValueError(f'{description} underflows float32')
    return readonly(array)


def project_source_white(point):
    """Nearest point in the CAT16-positive xy polygon used by the reference."""
    point = np.clip(_finite(point, (2,), 'Source xy'), 0., .9)
    normals = CAT16[:, :2]-CAT16[:, 2, None]
    offsets = CAT16[:, 2]-.002*np.linalg.norm(normals, axis=1)
    planes = np.vstack((np.column_stack((normals, offsets)), (0., 1., -.002)))
    polygon = np.array(((0., 0.), (.9, 0.), (.9, .9), (0., .9)))
    for a, b, c in planes:
        output = []
        for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
            p, q = a*start[0]+b*start[1]+c, a*end[0]+b*end[1]+c
            if p >= 0:
                output.append(start)
            if (p >= 0) != (q >= 0):
                output.append(start+p/(p-q)*(end-start))
        polygon = np.asarray(output)
    if np.all(planes[:, :2] @ point+planes[:, 2] >= 0):
        return tuple(map(float, point))
    edges = np.roll(polygon, -1, axis=0)-polygon
    t = np.clip(np.sum((point-polygon)*edges, axis=1)/np.sum(edges*edges, axis=1), 0., 1.)
    candidates = polygon+t[:, None]*edges
    return tuple(map(float, candidates[np.argmin(np.sum((candidates-point)**2, axis=1))]))


def project_source_white_component(point, axis):
    """Clamp one xy coordinate while keeping the other coordinate fixed."""
    if axis not in (0, 1):
        raise ValueError('Source xy axis must be 0 or 1')
    point = np.clip(_finite(point, (2,), 'Source xy'), 0., .9)
    normals = CAT16[:, :2]-CAT16[:, 2, None]
    offsets = CAT16[:, 2]-.002*np.linalg.norm(normals, axis=1)
    planes = np.vstack((np.column_stack((normals, offsets)), (0., 1., -.002)))
    other = 1-axis
    fixed = point[other]
    lower, upper = 0., .9
    for plane in planes:
        coefficient = plane[axis]
        offset = plane[other]*fixed+plane[2]
        if coefficient > 0:
            lower = max(lower, -offset/coefficient)
        elif coefficient < 0:
            upper = min(upper, -offset/coefficient)
        elif offset < 0:
            return project_source_white(point)[axis]
    result = point.copy()
    result[axis] = np.clip(point[axis], lower, upper)
    return float(result[axis])


def linear_matrix(settings=LinearSettings()):
    """Construct the complete XYZ matrix in the fixed D65 grading frame."""
    if not isinstance(settings, LinearSettings):
        raise TypeError('linear must be LinearSettings')
    exposure = _finite(settings.exposure, (), 'Exposure').item()
    balance = _finite(settings.balance, (2,), 'Balance')
    spread = _finite(settings.spread, (2,), 'Spread')
    heading = _finite(settings.heading, (2,), 'Heading')
    source = project_source_white(settings.source_xy)
    if settings.matrix is not None:
        return _native_array(_finite(settings.matrix, (3, 3), 'XYZ matrix'), 'XYZ matrix')
    cat = np.asarray(color_linear.cat16(source, D65))
    directional = np.eye(3)
    try:
        if np.any(balance != 0) or np.any(spread != 0) or np.any(heading != 0):
            # Rotate and scale linear Cb/Cr at fixed Y. Balance then scales the whole ray.
            angle = np.deg2rad(heading[:, None])
            direction = np.cos(angle) * _DIRECTIONS + np.sin(angle) * _QUARTER_TURNS
            targets = WHITE_XYZ + (1. + spread[:, None] / 100.) * direction
            targets *= np.exp2(-balance[:, None])
            directional += (targets - _AXES).T @ _AXIS_ROWS
        result = 2.**exposure*(directional @ cat)
    except (OverflowError, FloatingPointError) as exc:
        raise ValueError('Linear controls exceed the practical float32 domain') from exc
    return _native_array(result, 'Prepared linear matrix')


@dataclass(frozen=True)
class PreparedLinear:
    settings: LinearSettings
    space: str
    xyz_matrix: np.ndarray
    rgb_matrix: np.ndarray
    rgb_to_xyz: np.ndarray
    xyz_to_rgb: np.ndarray
    to_cones: np.ndarray
    from_cones: np.ndarray
    linear_to_cones: np.ndarray


def prepare_linear(settings=LinearSettings(), space='Linear Rec.709'):
    if space not in SPACES:
        raise ValueError(f'Unsupported scene RGB space: {space}')
    matrix = linear_matrix(settings)
    raw = np.asarray(color_linear.rgb_to_xyz(space))
    rgb_white = color_linear.SPACES[space][1]
    before = np.asarray(color_linear.bradford(rgb_white, D65)) @ raw
    after = np.linalg.inv(before)
    # CAT16 is used for white balance only. The appearance basis is the
    # sharpened ACES JMh cone matrix, adapted to the scene working white.
    to_cones = _TO_CONES @ before
    from_cones = after @ _FROM_CONES
    rgb = after @ matrix @ before
    # Preserve exact neutral/reset and scalar-exposure transforms.
    scalar = matrix[0, 0]
    if np.array_equal(matrix, scalar*np.eye(3)):
        rgb = scalar*np.eye(3)
    return PreparedLinear(settings, space, matrix, _native_array(rgb, 'RGB matrix'),
                          readonly(before), readonly(after), readonly(to_cones),
                          readonly(from_cones),
                          _native_array(_TO_CONES @ matrix @ before, 'Linear cone matrix'))


def inverse_linear(linear, matrix, description='Inverse Grade'):
    """Direct 3×3 inverse, guarding the authored transform and packed coefficients."""
    error = f'{description} has a singular Linear transform'
    if linear.settings.matrix is None and -100. in linear.settings.spread:
        raise ValueError(error)

    def adjugate(rows):
        a, b, c = rows
        cofactors = np.stack((np.cross(b, c), np.cross(c, a), np.cross(a, b)))
        det = a @ cofactors[0]
        scale = np.prod(np.max(np.abs(rows), axis=1))
        if not np.isfinite(det) or abs(det) <= 1e-6 * scale:
            raise ValueError(error)
        return cofactors.T / det

    adjugate(linear.xyz_matrix)
    return adjugate(matrix)


def _response(cones):
    t = (spec.FL * np.abs(cones))**.42 / 27.13
    return np.sign(cones) * np.where(t <= 1., t / (1. + t), .25 * (1. + t))


def _height(response):
    return np.sign(response) * (np.abs(response) / spec.WHITE_RESPONSE)**spec.GAMMA


def nits_to_j(nits):
    """Signed neutral J/100 in the 203 nit reference convention."""
    return _height(_response(np.asarray(nits, dtype=np.float64) / spec.REFERENCE))


def encode_cones(cones):
    """Convert signed adapted cones to (J, M cos h, M sin h)."""
    r, g, b = np.moveaxis(_response(np.asarray(cones, dtype=np.float64)), -1, 0)
    x, z = r - g, b - g
    j = 100. * _height(g + (2. * x + .05 * z) / 3.05)
    a = spec.OPPONENT_GAIN * (x + z / 11.)
    b = (spec.OPPONENT_GAIN / 9.) * (x - 2. * z)
    return np.stack((j, a, b), axis=-1)


def _saturate(points, settings, inverse):
    """Contrast at a fixed M/|J| pivot, followed by saturation in stops."""
    if settings.saturation_contrast == 1. and settings.saturation_stops == 0.:
        return points
    gain = 2.**settings.saturation_stops
    contrast = settings.saturation_contrast
    c = np.hypot(points[..., 1], points[..., 2])
    if inverse:
        gain, contrast = 1./gain, 1./contrast
        c = c * gain
    pivot = np.abs(points[..., 0]) * spec.SATURATION_PIVOT
    ratio = np.minimum(c, pivot) / np.where(c > 0., np.maximum(c, pivot), 1.)
    blend = contrast*(1.-ratio) + ratio
    result = points.copy()
    result[..., 1:] *= (gain * np.where(c < pivot, 1./blend, blend))[..., None]
    return result


# Smooth lightness coordinate with fixed white at .8 and the regional peak at 1.
_REGION_OFFSET = .5 * (math.hypot(1., .15) - 1.)
_REGION_KNEE = .075 - _REGION_OFFSET
_REGION_PEAK = spec.REGIONAL_PEAK / 100.
_REGION_LIMIT = .5 * (_REGION_PEAK - 1. + math.hypot(_REGION_PEAK - 1., .15)) - _REGION_OFFSET
_REGION_SLOPE = (1. - .8 * _REGION_PEAK) / (_REGION_LIMIT - _REGION_PEAK * _REGION_KNEE)


def regional_position(h):
    """Map unsigned J to the regional lightness coordinate."""
    t = np.minimum(h, spec.REGIONAL_PEAK) / 100.
    shoulder = .5 * (t - 1. + np.hypot(t - 1., .15)) - _REGION_OFFSET
    return .8 * t + _REGION_SLOPE * (shoulder - t * _REGION_KNEE)


def regional_fade(position):
    """Integrated smoothstep, mirrored about the neutral regional landmark."""
    v = np.asarray(position, dtype=np.float64)
    low, left, center, right, high = spec.SATURATION
    shadow = v < center
    end = np.where(shadow, low, high)
    bend = np.where(shadow, left, right)
    origin = np.where(np.abs(v - center) < np.abs(bend - center), center, end)
    t = np.clip((v - origin) / (bend - origin), 0., 1.)
    area = np.abs((bend - origin) / (end - center)) * t**3 * (2. - t)
    return np.where(origin == center, area, 1. - area)


def regional_gain(position, settings, *, inverse=False):
    """Gain of M at the post-Tone lightness coordinate."""
    position = np.asarray(position)
    stops = np.where(position < spec.SATURATION[2], settings.shadow_saturation, settings.highlight_saturation)
    return np.exp2(regional_fade(position) * (-stops if inverse else stops))


def _regional(points, settings, *, inverse=False):
    """Adjust M at fixed J, including the chromatic J = 0 plane."""
    if settings.shadow_saturation == settings.highlight_saturation == 0.:
        return points
    gain = regional_gain(regional_position(np.abs(points[..., 0])), settings, inverse=inverse)
    moved = points.copy()
    moved[..., 1:] *= gain[..., None]
    return moved


def black_level(j, lift, *, inverse=False):
    """Rational positive branch and tangent-matched cubic for negative values."""
    if lift == 0.:
        return j
    endpoint = spec.black_endpoint(lift)
    b = lift / endpoint
    k = 2.-b
    t = np.clip(j / endpoint, -1., 1.)
    if inverse:
        delta = b - t
        a, d, c = b*(2.+k), b*(3.+2.*k), 1.-b*k
        m = (3.+2.*k) / (3.*(2.+k))
        h = c + d*m
        v = (np.maximum(delta, 0.) - m*(c + m*(d-a*m))) / h
        w = 2.*np.sin(np.arcsin(np.clip(1.5*np.sqrt(3.*a/h)*v, -1., 1.))/3.)
        x = m + v/(1. - w*w/3.)
        negative = -endpoint*delta/(c + x*(d-a*x))
        positive = (j-lift)/((1.-b)**2 + b*np.maximum(-delta, 0.))
        value = np.where(delta > 0., negative, positive)
    else:
        weight = np.where(t < 0., (1.+t)**2*(1.-(2.+k)*t), (1.-t)**2/(1.-b*t))
        value = j + lift*weight
    return np.where(np.abs(j) < endpoint, value, j)


@dataclass(frozen=True)
class PreparedTone:
    """Immutable exact spline with neutral landmarks normalized to 203-nit white."""
    settings: ToneSettings
    source: np.ndarray
    target: np.ndarray
    rates: np.ndarray
    slopes: np.ndarray

    reference = spec.REFERENCE
    peak = spec.DESTINATIONS['highlights']

    @property
    def active(self):
        return (any(self.settings.input_ev)
                or self.settings.midtone_contrast != 0. or self.settings.white_contrast != 0.)

    def _curve(self, h, inverse):
        h = np.asarray(h, dtype=np.float64)
        if not np.isfinite(h).all() or np.any(h < 0.):
            raise ValueError('Tone requires finite nonnegative brightness')
        if not self.active:
            return h
        src, dst = self.source*100., self.target*100.
        knots = dst if inverse else src
        i = np.searchsorted(knots[1:-1], h, side='right')
        d, l, r = self.rates[i], self.slopes[i], self.slopes[i+1]
        t = np.minimum((h-knots[i]) / (knots[i+1]-knots[i]), 1.)
        tail = h > knots[-1]
        if inverse:
            t = inverse_rational(t, d, l, r)
            return np.where(tail, src[-1] + (h-dst[-1])/d, src[i] + t*(src[i+1]-src[i]))
        return np.where(tail, dst[-1] + (h-src[-1])*d,
                        dst[i] + rational(t, d, l, r)*(dst[i+1]-dst[i]))

    def remap(self, h):
        return self._curve(h, False)

    def inverse(self, h):
        return self._curve(h, True)

    def apply(self, points, *, inverse=False):
        if not self.active:
            return points
        h = np.abs(np.asarray(points[..., 0], dtype=np.float64))
        # The limiting slope also acts on M when J is exactly zero.
        limit = 1. / self.slopes[0] if inverse else self.slopes[0]
        gain = np.divide(self._curve(h, inverse), h, out=np.full_like(h, limit), where=h > 0.)
        return points * gain[..., None]


def toe_tangent(x, m):
    """Slope at the low input x for Midtones input m, both in native J."""
    y, middle = spec.TONE_J[:2]
    u, u0 = np.asarray(x) / m, y / middle
    f = (1. / (1. - u0) - .875 * u0) * (.125 + u0) / (.125 + u)
    boost = np.maximum(0., (u0 - u) / (u0 + u))
    return (middle - y) / m * (f * (1. + boost**2) + .875 * u)


def prepare_tone(settings=ToneSettings()):
    if not isinstance(settings, ToneSettings):
        raise TypeError('tone must be ToneSettings')
    a, b, c = spec.TONE_J
    target = np.array((0., a, b, 100., c))
    source = target.copy()
    for index, nits, ev in zip((1, 2, 4), settings.input_nits, settings.input_ev):
        if ev:
            source[index] = spec.neutral(nits)
    widths = np.diff(source)
    rates = np.diff(target)/widths
    x, m = source[1:3]
    # Use the proportional neutral chord here so Toe never moves the
    # Midtones tangent or the upper intervals.
    left, right = (1. - a / b) * m, 100. - m
    mid = 3. * (left + right) / ((left + 2. * right) / (b / m) + (2. * left + right) / rates[2])
    white = math.sqrt(rates[2] * rates[3]) * 2.**settings.white_contrast
    slopes = np.r_[rates[0], toe_tangent(x, m), mid * 2.**settings.midtone_contrast, white, rates[-1]]
    return PreparedTone(settings, readonly(source/100.), readonly(target/100.),
                        readonly(rates), readonly(slopes))


@dataclass(frozen=True)
class PreparedGrade:
    linear: PreparedLinear
    tone: PreparedTone
    space: str
    warp: Warp6Settings
    toning: ToningSettings
    appearance: AppearanceSettings
    parameters: Optional['PreparedParameters'] = None

    @property
    def linear_rgb(self): return self.linear.rgb_matrix

    @property
    def identity_grade(self):
        return (np.array_equal(self.linear.xyz_matrix, np.eye(3))
                and not (self.tone.active or self.tone.settings.merged_black_level or self.warp.active
                         or any(any(row) for row in self.toning.targets)
                         or self.appearance.active))

    @property
    def to_cones(self): return self.linear.to_cones
    @property
    def from_cones(self): return self.linear.from_cones
    @property
    def linear_to_cones(self): return self.linear.linear_to_cones

    fl = spec.FL
    _encode_open_cones = staticmethod(encode_cones)

    @staticmethod
    def _validate_rgba(rgba):
        pixels = np.asarray(rgba, dtype=np.float64)
        if pixels.shape[-1:] != (4,) or not np.isfinite(pixels).all():
            raise ValueError('RGBA input must contain finite four-channel pixels')
        return pixels

    def _encode(self, rgb):
        return encode_cones(np.asarray(rgb, dtype=np.float64) @ self.linear.linear_to_cones.T)

    @staticmethod
    def _decode_cones(q):
        """Expand signed JMh responses, continuing linearly above one half."""
        j = q[..., :1]
        achromatic = spec.WHITE_RESPONSE * np.sign(j) * (np.abs(j) / 100.)**(1. / spec.GAMMA)
        response = achromatic + q[..., 1:] @ _AB_TO_RESPONSE.T
        r = np.abs(response)
        t = np.where(r <= .5, r / np.maximum(1. - r, .5), 4. * r - 1.)
        cones = np.sign(response) * (27.13 * t)**(1. / .42) / spec.FL
        if not np.isfinite(cones).all():
            raise ValueError('Grade produced nonfinite cones')
        return cones

    def _decode(self, q):
        cones = self._decode_cones(q)
        gray = cones[..., 1:2]
        return gray + (cones - gray) @ self.linear.from_cones.T

    def _toning(self, q, *, inverse=False):
        if not any(any(row) for row in self.toning.targets):
            return q
        heights = np.r_[0., spec.TONING_J]
        pairs = np.vstack((np.zeros(2), self.toning.targets))
        h = np.abs(q[..., 0])
        i = np.searchsorted(heights[1:-1], h, side='right')
        u = (h-heights[i])/(heights[i+1]-heights[i])
        u = np.where(i == 0, u*u*(3.-2.*u), u)
        offset = pairs[i] + (pairs[i+1]-pairs[i])*u[..., None]
        out = q.copy()
        out[..., 1:] += (-offset if inverse else offset)
        return out

    def _black(self, q, *, inverse=False):
        lift = self.tone.settings.merged_black_level
        if lift == 0.:
            return q
        out = q.copy()
        out[..., 0] = black_level(q[..., 0], lift, inverse=inverse)
        return out

    def forward_chart(self, q):
        q = apply_warp(q, self.warp)
        q = self.tone.apply(q)
        q = _regional(q, self.appearance)
        q = self._black(q)
        q = self._toning(q)
        q = _saturate(q, self.appearance, False)
        return expose(q, self.warp)

    def inverse_chart(self, q):
        """Undo each open stage exactly once, in reverse order."""
        q = expose(q, self.warp, inverse=True)
        q = _saturate(q, self.appearance, True)
        q = self._toning(q, inverse=True)
        q = self._black(q, inverse=True)
        q = _regional(q, self.appearance, inverse=True)
        q = self.tone.apply(q, inverse=True)
        return apply_warp(q, self.warp, invert=True)

    def inverse_rgb(self, rgba):
        """Exact open inverse on reachable pixels, without a gamut limiter."""
        pixels = self._validate_rgba(rgba)
        if self.identity_grade:
            return pixels.copy()
        inverse = inverse_linear(self.linear, self.linear_to_cones)
        q = self._encode_open_cones(pixels[..., :3] @ self.to_cones.T)
        cones = self._decode_cones(self.inverse_chart(q))
        return np.concatenate((cones @ inverse.T, pixels[..., 3:]), axis=-1)

    def appearance_rgb(self, rgba):
        _rgb, appearance = self.analyze_rgb(rgba)
        return appearance

    def appearance_from_rgb(self, rgba):
        """Encode already-final working RGB in the appearance chart."""
        pixels = self._validate_rgba(rgba)
        gray = pixels[..., 1:2]
        cones = gray + (pixels[..., :3] - gray) @ self.linear.to_cones.T
        return np.concatenate((encode_cones(cones), pixels[..., 3:]), axis=-1)

    def analyze_rgb(self, rgba):
        """Evaluate the final RGB and appearance state in one pipeline pass."""
        output = self.forward_rgb(rgba)
        return output, self.appearance_from_rgb(output)

    def forward_rgb(self, rgba):
        """Decode signed working RGB. Output belongs to the consuming node."""
        if self.identity_grade:
            return self._validate_rgba(rgba).copy()
        pixels = self._validate_rgba(rgba)
        q = self.forward_chart(self._encode(pixels[..., :3]))
        return np.concatenate((self._decode(q), pixels[..., 3:]), axis=-1)


def prepare(settings: Settings = Settings(), *, previous=None):
    """Prepare one immutable complete Grade snapshot without Blender access."""
    if not isinstance(settings, Settings):
        raise TypeError('settings must be Settings')
    if previous is not None and not isinstance(previous, PreparedGrade):
        raise TypeError('previous must be PreparedGrade')
    first = (previous.linear if previous is not None
             and previous.linear.settings == settings.linear
             and previous.space == settings.space
             else prepare_linear(settings.linear, settings.space))
    second = (previous.tone if previous is not None
              and previous.tone.settings == settings.tone
              else prepare_tone(settings.tone))
    return PreparedGrade(first, second, settings.space, settings.warp,
                         settings.toning, settings.appearance)


def prepare_update(settings, previous):
    """Prepare a value snapshot, reusing unchanged immutable field payloads.

    The caller owns native update admission and revision identity. Reuse here
    transfers no publication authority and never mutates the prior snapshot.
    """
    if not isinstance(settings, Settings):
        raise TypeError('settings must be Settings')
    if not isinstance(previous, PreparedGrade):
        raise TypeError('previous must be PreparedGrade')
    return prepare(settings, previous=previous)
