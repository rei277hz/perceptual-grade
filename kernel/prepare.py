"""Host-independent preparation of static matrices and tone coefficients."""
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING
import math
import numpy as np

from ..color_core import chroma_slope, linear as color_linear
from . import a02_spec as spec
from .settings import D65, SATURATION_AXIS_SCALE, SPACES
from .settings import (LinearSettings, ToneSettings, Settings,
                       ToningSettings, AppearanceSettings,
                       Warp6Settings)
from ..color_core.modcam16 import (encode_cones, eccentricity, INVERSE,
                                   signed_power)
from .warp6 import (apply_state as apply_warp, brightness, expose, harmonic,
                    inverse_rational, rational, ray)
from .tables import readonly

if TYPE_CHECKING:
    from .grade_parameters import PreparedParameters

GAMMA = spec.GAMMA
CAT16 = np.asarray(color_linear.CAT16, dtype=np.float64)
WHITE_XYZ = np.asarray(color_linear.xyz(D65), dtype=np.float64)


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
            anchors = np.asarray(D65)+.3*(np.array(((.64, .33), (.15, .06)))-D65)
            targets = []
            for anchor, gain, dilation, angle in zip(anchors, balance, spread, heading):
                radians = math.radians(float(angle % 360))
                c, s = math.cos(radians), math.sin(radians)
                direction = np.array(((c, -s), (s, c))) @ (anchor-D65)
                point = np.asarray(D65)+(1+dilation/100)*direction
                point[1] = max(.01, point[1])
                targets.append(np.asarray(color_linear.xyz(point))*2.**(-float(gain)))
            basis = np.column_stack((WHITE_XYZ, *(color_linear.xyz(p) for p in anchors)))
            target = np.column_stack((WHITE_XYZ, *targets))
            directional += (target-basis) @ np.linalg.inv(basis)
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
    normalized = CAT16/(CAT16 @ WHITE_XYZ)[:, None]
    to_cones = normalized @ before
    rgb = after @ matrix @ before
    # Preserve exact neutral/reset and scalar-exposure transforms.
    scalar = matrix[0, 0]
    if np.array_equal(matrix, scalar*np.eye(3)):
        rgb = scalar*np.eye(3)
    return PreparedLinear(settings, space, matrix, _native_array(rgb, 'RGB matrix'),
                          readonly(before), readonly(after), readonly(to_cones),
                          readonly(np.linalg.inv(to_cones)),
                          _native_array(normalized @ matrix @ before, 'Linear cone matrix'))


def viewing(reference=203.):
    la = .1*reference
    k = 1/(5*la+1)
    fl = .2*k**4*5*la+.1*(1-k**4)**2*(5*la)**(1/3)
    p = fl**.42
    return fl, 3.05*400*p/(27.13+p)


def nits_to_j(nits, reference=203.):
    """Normalized (J/100) neutral lightness, without response offsets."""
    fl, _ = viewing(reference)
    p = fl**.42
    white = p/(27.13+p)
    p = (fl*np.maximum(0., np.asarray(nits, dtype=np.float64))/reference)**.42
    return ((p/(27.13+p))/white)**GAMMA


def saturation_position(s):
    """Compress raw C/|J_A| into picker coordinates, including infinity."""
    saturation = np.clip(np.asarray(s, dtype=np.float64), 0., np.finfo(np.float64).max)
    return saturation / np.hypot(SATURATION_AXIS_SCALE, saturation)


def saturation_value(position):
    """Expand picker coordinates to raw C/|J_A|, including the unit rim."""
    position = np.clip(np.asarray(position, dtype=np.float64), 0., 1.)
    denominator = np.sqrt((1. - position) * (1. + position))
    return np.divide(SATURATION_AXIS_SCALE * position, denominator,
                     out=np.full_like(position, np.inf), where=denominator > 0.)


def _opponent_gain(ab):
    return (1204. / spec.AW) * eccentricity(np.arctan2(ab[..., 1], ab[..., 0]))


def raw_opponents(ab):
    ab = np.asarray(ab, dtype=np.float64)
    return ab / _opponent_gain(ab)[..., None]


def _saturate(points, settings, inverse):
    """Contrast below and above the fixed compressed saturation pivot."""
    if settings.saturation_contrast == 1. and settings.saturation_stops == 0.:
        return points
    gain = 2.**settings.saturation_stops
    contrast = settings.saturation_contrast
    c = np.hypot(points[..., 1], points[..., 2])
    if inverse:
        gain, contrast = 1./gain, 1./contrast
        c = c * gain
    pivot = np.abs(points[..., 0]) * chroma_slope.raw_saturation(spec.PIVOT)
    ratio = np.minimum(c, pivot) / np.where(c > 0., np.maximum(c, pivot), 1.)
    blend = contrast*(1.-ratio) + ratio
    result = points.copy()
    result[..., 1:] *= (gain * np.where(c < pivot, 1./blend, blend))[..., None]
    return result


def _compression(points, settings, *, inverse=False, strict=True):
    """Walk F(j) - slope*C at constant hue. Mark unreachable inverse rows."""
    strength = settings.sqrt_chroma_compression_strength
    if strength == 0.:
        return points
    knee = chroma_slope.raw_saturation(settings.saturation_knee)
    j = points[..., 0]
    h = np.abs(j)
    c = np.hypot(points[..., 1], points[..., 2])
    active = c > knee*h
    slope = settings.compression_slope
    steer = active & (h > 0.) & (slope != 0.)
    shadow = spec.TRANSITION
    level = np.where(steer, h, shadow)
    axis = np.where(level < shadow, 2.*shadow - shadow**2/level, level)
    position = axis - slope*c
    rate = slope*knee
    low = position < (1.-rate)*shadow
    b = 2. - np.where(low, position, 0.) / shadow
    root = (2.*shadow/b) / (1. + np.sqrt(1. - 4.*rate/b/b))
    join = np.where(low, root, position / (1.-rate))
    start = knee * np.where(steer, join, h)
    excess = np.maximum(c-start, 0.)
    denominator = 1. + (-strength if inverse else strength)*np.sqrt(.01*excess)
    if strict and np.any(denominator <= 0.):
        raise ValueError('Chroma lies outside the inverse shoulder')
    radius = np.where(active, start + excess/np.where(denominator > 0., denominator**2, np.nan), c)
    shifted = axis + slope*(radius-c)
    mapped = np.where(shifted < shadow, shadow**2/(shadow + np.maximum(shadow-shifted, 0.)), shifted)
    result = points.copy()
    result[..., 0] = np.where(steer & (radius != c), np.copysign(mapped, j), j)
    result[..., 1:] *= np.divide(radius, c, out=np.ones_like(c), where=c > 0.)[..., None]
    return result


def black_level(j, lift, *, inverse=False):
    """Rational positive branch and tangent-matched cubic for negative values."""
    if lift == 0.:
        return j
    endpoint = spec.TONE_J[1]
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
    fl = spec.FL
    aw = spec.AW
    gamma = spec.GAMMA

    @property
    def active(self):
        return any(self.settings.input_ev) or self.settings.shadow_contrast != 0.

    def _curve(self, h, inverse):
        h = np.asarray(h, dtype=np.float64)
        if not np.isfinite(h).all() or np.any(h < 0.):
            raise ValueError('Tone requires finite nonnegative brightness')
        if not self.active:
            return h, h, np.ones_like(h)
        src, dst = self.source*100., self.target*100.
        knots = dst if inverse else src
        i = np.searchsorted(knots[1:-1], h, side='right')
        d, l, r = self.rates[i], self.slopes[i], self.slopes[i+1]
        t = np.minimum((h-knots[i]) / (knots[i+1]-knots[i]), 1.)
        tail = h > knots[-1]
        if inverse:
            t = inverse_rational(t, d, l, r)
            x = np.where(tail, src[-1] + (h-dst[-1])/d, src[i] + t*(src[i+1]-src[i]))
            y = h
        else:
            x = h
            y = np.where(tail, dst[-1] + (h-src[-1])*d,
                         dst[i] + rational(t, d, l, r)*(dst[i+1]-dst[i]))
        u = 1.-t
        denominator = d*(t*t + u*u) + (l+r)*t*u
        slope = d*d*(l*u*u + 2.*d*t*u + r*t*t) / denominator**2
        response = np.where(tail, d, slope)*x / np.where(y > 0., y, 1.)
        return x, y, np.where(y > 0., response, 1.)

    def remap(self, h):
        return self._curve(h, False)[1]

    def inverse(self, h):
        return self._curve(h, True)[0]

    def apply(self, points, *, inverse=False):
        if not self.active:
            return points
        x, y, response = self._curve(brightness(points), inverse)
        follow = self.settings.color_follows_contrast
        moved = points if inverse else ray(points, y)
        if follow:
            moved = moved.copy()
            amount = (response**2-1.)/(response**2+1.)
            moved[..., 1:] *= np.exp2((-follow if inverse else follow)*amount)[..., None]
            moved = ray(moved, y)
        return ray(moved, x) if inverse else moved


def prepare_tone(settings=ToneSettings()):
    if not isinstance(settings, ToneSettings):
        raise TypeError('tone must be ToneSettings')
    a, b, c = spec.TONE_J
    target = np.array((0., a, b, 100., c))
    source = target.copy()
    for index, nits, ev in zip((1, 2, 4), settings.input_nits, settings.input_ev):
        if ev:
            source[index] = spec.neutral(nits)
    source[2] = max(source[2], source[1]+.1)
    rates = np.diff(target)/np.diff(source)
    left, right = rates[:-1], rates[1:]
    tangents = harmonic(left, right) * np.exp2(
        settings.tone_tangent_stops*np.abs((left-right)/(left+right)))
    tangents[0] *= 2.**settings.shadow_contrast
    slopes = np.r_[rates[0], tangents, rates[-1]]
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
    @property
    def fl(self): return self.tone.fl
    @property
    def aw(self): return self.tone.aw
    @property
    def gamma(self): return self.tone.gamma

    @staticmethod
    def _validate_rgba(rgba):
        pixels = np.asarray(rgba, dtype=np.float64)
        if pixels.shape[-1:] != (4,) or not np.isfinite(pixels).all():
            raise ValueError('RGBA input must contain finite four-channel pixels')
        return pixels

    def _chart_from_response(self, response):
        red, green, blue = np.moveaxis(response, -1, 0)
        ca = (red - green) + (blue - green) / 11.
        cb = ((red - blue) + (green - blue)) / 9.
        factor = (1204. / self.aw) * eccentricity(np.arctan2(cb, ca))
        ja = 100. * signed_power((2. * red + green + .05 * blue) / self.aw, self.gamma)
        return np.stack((ja, ca * factor, cb * factor), axis=-1)

    def _encode(self, rgb):
        cones = np.asarray(rgb, dtype=np.float64) @ self.linear.linear_to_cones.T
        return self._encode_open_cones(cones)

    def _encode_open_cones(self, cones):
        power = self.fl ** .42 * np.abs(cones) ** .42
        denominator = power + 27.13
        # The DCTL opens a response above 200 as 40000 / (400 - response).
        # In terms of cone power the same branch is linear and has no pole.
        magnitude = np.where(power <= 27.13, 400. * power / denominator,
                             (40000. / 10852.) * denominator)
        return self._chart_from_response(np.sign(cones) * magnitude)

    def _responses(self, q):
        ja, a, b = np.moveaxis(q, -1, 0)
        achromatic = self.aw * signed_power(ja / 100., 1. / self.gamma)
        scale = self.aw / (1204. * eccentricity(np.arctan2(b, a)))
        return np.stack((achromatic, a * scale, b * scale), axis=-1) @ INVERSE.T

    def _decode_cones(self, q, *, strict=True):
        """Expand opened responses directly, avoiding cancellation against 400."""
        response = self._responses(q)
        r = np.abs(response)
        p = np.where(r <= 200., 27.13*r/(400.-np.minimum(r, 200.)), 27.13*(.01*r-1.))
        cones = np.sign(response) * p**(1./.42) / self.fl
        if strict and not np.isfinite(cones).all():
            raise ValueError('Grade produced nonfinite cones')
        return cones

    def _decode(self, q):
        return self._decode_cones(q) @ self.linear.from_cones.T

    def _toning(self, q, *, inverse=False):
        if not any(any(row) for row in self.toning.targets):
            return q
        heights = np.r_[0., spec.TONING_J]
        pairs = np.vstack((np.zeros(2), raw_opponents(self.toning.targets)))
        h = np.abs(q[..., 0])
        i = np.searchsorted(heights[1:-1], h, side='right')
        u = (h-heights[i])/(heights[i+1]-heights[i])
        u = np.where(i == 0, u*u*(3.-2.*u), u)
        offset = pairs[i] + (pairs[i+1]-pairs[i])*u[..., None]
        opponents = raw_opponents(q[..., 1:]) + (-offset if inverse else offset)
        out = q.copy()
        out[..., 1:] = opponents * _opponent_gain(opponents)[..., None]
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
        q = self._black(q)
        q = self._toning(q)
        q = _saturate(q, self.appearance, False)
        q = _compression(q, self.appearance)
        return expose(q, self.warp)

    def inverse_chart(self, q, *, strict=True):
        """Undo the open chart. Only Stack may isolate unreachable inverse vertices."""
        q = expose(q, self.warp, inverse=True)
        q = _compression(q, self.appearance, inverse=True, strict=strict)
        valid = np.isfinite(q).all(axis=-1)
        if not np.all(valid):
            if strict:
                raise ValueError('Grade inverse produced a nonfinite chart')
            q = np.where(valid[..., None], q, 0.)
        q = _saturate(q, self.appearance, True)
        q = self._toning(q, inverse=True)
        q = self._black(q, inverse=True)
        q = self.tone.apply(q, inverse=True)
        q = apply_warp(q, self.warp, invert=True)
        return np.where(valid[..., None], q, np.nan)

    def inverse_rgb(self, rgba):
        """Exact open inverse on reachable pixels, without a gamut limiter."""
        pixels = self._validate_rgba(rgba)
        if self.identity_grade:
            return pixels.copy()
        if np.linalg.matrix_rank(self.linear_to_cones) != 3:
            raise ValueError('Inverse Grade has a singular Linear transform')
        q = self._encode_open_cones(pixels[..., :3] @ self.to_cones.T)
        cones = self._decode_cones(self.inverse_chart(q))
        return np.concatenate((cones @ np.linalg.inv(self.linear_to_cones).T, pixels[..., 3:]), axis=-1)

    def appearance_rgb(self, rgba):
        _rgb, appearance = self.analyze_rgb(rgba)
        return appearance

    def appearance_from_rgb(self, rgba):
        """Encode already-final working RGB in the appearance chart."""
        pixels = self._validate_rgba(rgba)
        cones = pixels[..., :3] @ self.linear.to_cones.T
        encoded = encode_cones(cones, constants=(self.tone.fl, self.tone.aw))
        result = np.concatenate((encoded.ja[..., None], encoded.q[..., 1:],
                                 pixels[..., 3, None]), axis=-1)
        return result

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
