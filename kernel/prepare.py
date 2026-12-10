"""Host-independent preparation of static matrices and tone coefficients."""
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Optional, TYPE_CHECKING
import math
import numpy as np

from ..color_core import linear as color_linear
from .settings import D65, LOW_Y, SATURATION_AXIS_SCALE, SPACES
from .settings import (LinearSettings, ToneSettings, Settings,
                       AdaptanceSettings, AppearanceSettings, OutputSettings,
                       Warp6Settings)
from ..color_core.modcam16 import (encode_cones, eccentricity, INVERSE,
                                   signed_hk, signed_power, HK)
from .warp6 import apply_state as apply_warp
from .tables import TEXTURE_WIDTH, kernel, readonly, build_runtime_table
from .layouts import TONE_CELLS
from .boundary import (MAXIMUM as BOUNDARY_MAXIMUM, P as BOUNDARY_POWER,
                       PreparedBoundary, prepare_boundary)

if TYPE_CHECKING:
    from .stage2_parameters import PreparedParameters

GAMMA = .525*(1.48+math.sqrt(.1))
CAT16 = np.asarray(color_linear.CAT16, dtype=np.float64)
WHITE_XYZ = np.asarray(color_linear.xyz(D65), dtype=np.float64)


@lru_cache(maxsize=1)
def _prepared_grade_boundary(fl, aw, gamma):
    """Share the immutable packaged boundary across temporary Grade snapshots."""
    return prepare_boundary(fl, aw, gamma)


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


def _boundary_rgb(cones, matrix):
    """Apply the guard's neutral-preserving three-channel matrix form."""
    red, green, blue = np.moveaxis(cones, -1, 0)
    return (green[..., None]
            + (red - green)[..., None] * matrix[:, 0]
            + (blue - green)[..., None] * matrix[:, 2])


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


def _smooth_floor(value, lower):
    d = value-lower
    return lower if d <= 0 else value if d >= 1 else lower+d**3*(6+d*(-8+3*d))


def _smooth_cap(value, upper):
    d = upper-value
    return upper if d <= 0 else value if d >= 1 else upper-d**3*(6+d*(-8+3*d))


def _adaptance_targets_at(anchors, targets, height):
    height = np.asarray(height, dtype=np.float64)
    result = np.empty(height.shape + (2,), dtype=np.float64)
    assigned = height < anchors[0]
    result[assigned] = targets[0] * (height[assigned] / anchors[0])[..., None]
    for index in range(3):
        left, right = anchors[index:index + 2]
        active = (~assigned) & (height < right)
        fraction = np.divide(height - left, right - left,
                             out=np.zeros_like(height), where=right > left)
        result[active] = (targets[index] + (targets[index + 1] - targets[index])
                          * fraction[active, None])
        assigned |= active
    result[~assigned] = targets[-1]
    return result


def adaptance_displacement(ab, targets, reach, *, inverse=False):
    """Translate along the tonal tint, with an explicit rational forward weight."""
    normalizer = np.maximum(np.maximum(np.max(np.abs(ab), axis=-1),
                                       np.max(np.abs(targets), axis=-1)), reach)
    normalizer = np.where(normalizer > 0., normalizer, 1.)
    opponent = ab / normalizer[..., None]
    tint = targets / normalizer[..., None]
    tint_squared = np.sum(tint * tint, axis=-1)
    base = (reach / normalizer) ** 2 + tint_squared
    numerator = base + .25 * tint_squared

    def weight(midpoint):
        denominator = base + np.sum(midpoint * midpoint, axis=-1)
        return np.divide(numerator, denominator, out=np.zeros_like(denominator),
                         where=denominator > 0.)

    if inverse:
        # Recover p = q - m*T from the monotone residual m - W(q - m*T).
        low = np.zeros_like(base)
        high = np.full_like(base, 1.25)
        for _ in range(50):
            middle = low + .5 * (high - low)
            below = middle < weight(opponent + (.5 - middle)[..., None] * tint)
            low = np.where(below, middle, low)
            high = np.where(below, high, middle)
        multiplier = .5 * (low + high)
        # Evaluate the final weight directly to recover shifts below a bisection step.
        shift = weight(opponent + (.5 - multiplier)[..., None] * tint)
        source = np.where(np.all(ab == 0., axis=-1)[..., None], -targets,
                          ab - shift[..., None] * targets)
        return np.where(np.all(ab == targets, axis=-1)[..., None], 0., source)

    return ab + weight(opponent + .5 * tint)[..., None] * targets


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


def _appearance_radius(chroma, height, settings):
    pivot = height * saturation_value(settings.saturation_pivot)
    crossover = 100. * settings.tone_crossover
    offset = (height / crossover - 1.) / settings.tone_crossover_width
    weight = np.clip(np.abs(offset), 0., 1.)
    weight = weight * weight * (3. - 2. * weight)
    amount = np.where(offset < 0., settings.shadow_chroma,
                      settings.highlight_chroma) * weight
    largest = np.maximum(chroma, pivot)
    ratio = np.divide(np.minimum(chroma, pivot), largest,
                      out=np.zeros_like(chroma), where=largest > 0.)
    blend = settings.saturation_contrast * (1. - ratio) + ratio
    contrast = np.where(chroma < pivot, 1. / blend, blend)
    total_gain = contrast * settings.saturation_gain
    knee = (35. / (75. * 9.)) * height
    after_gain = chroma * total_gain
    denominator = after_gain + knee
    weight = np.divide(after_gain, denominator, out=np.zeros_like(chroma), where=denominator > 0.)
    return after_gain * np.exp2(amount * weight)


def _radial_gain(chroma, knee, low, high, *, invert=False):
    chroma, knee = np.broadcast_arrays(chroma, knee)
    if not invert:
        total = chroma+knee
        weight = np.divide(chroma, total, out=np.ones_like(chroma), where=total > 0.)
        return low+(high-low)*weight

    # Use either form of the positive quadratic root to avoid cancellation.
    scale = np.maximum(chroma, knee)
    y = np.divide(chroma, scale, out=np.zeros_like(chroma), where=scale > 0.)
    k = np.divide(knee, scale, out=np.zeros_like(knee), where=scale > 0.)
    d = low*k-y
    root = np.hypot(d, 2*np.sqrt(high*k)*np.sqrt(y))
    positive = (knee > 0.) & (d >= 0.)
    result = np.empty_like(chroma)
    result[...] = 1./high
    np.divide(2*k, root+d, out=result, where=positive)
    np.divide(root-d, 2*high*y, out=result, where=(knee > 0.) & ~positive)
    return np.where(low == high, 1./high, result)


def _black_compress(x, black, *, invert=False):
    return x*_radial_gain(x, 2*black, .5, 1., invert=invert)


@dataclass(frozen=True)
class PreparedTone:
    settings: ToneSettings
    reference: float
    peak: float
    fl: float
    aw: float
    gamma: float
    source: np.ndarray
    target: np.ndarray
    black: float
    span: float
    knots: np.ndarray
    width: float
    slope: float
    residual: np.ndarray
    norms: np.ndarray
    active: bool
    high: float
    table: object = None

    def remap_normalized(self, t):
        """Normalized target J at normalized source position t (always active math)."""
        t = np.maximum(0., np.asarray(t, dtype=np.float64))
        out = self.slope*t
        for left, right, weight, normal in zip(self.knots[:-1], self.knots[1:],
                                               self.residual, self.norms):
            if weight:
                out = out+(weight/normal)*kernel(t, left, right, self.width)
        return np.where(t == 1., self.high, out)

    def remap(self, h):
        """Full-precision scalar curve; H and result use J units, white = 100."""
        h = np.asarray(h, dtype=np.float64)
        if not self.active:
            return h.copy()
        compressed = _black_compress(h/100., self.black)
        return 100*self.remap_normalized(compressed/self.span)

    def remap_table(self, h, dtype=np.float32):
        h = np.asarray(h, dtype=dtype)
        if not self.active:
            return h.copy()
        compressed = _black_compress(h/dtype(100), dtype(self.black))
        t = np.maximum(dtype(0), compressed/dtype(self.span))
        z = np.minimum(t/dtype(self.table.domain), dtype(1))
        result = dtype(100)*(dtype(self.slope)*t+self.table.evaluate(z, dtype))
        return np.where(t == dtype(1), dtype(100*self.high), result)

    def inverse(self, h):
        """Undo the scalar H-K curve and Black Compression."""
        h = np.asarray(h, dtype=float)
        if not np.isfinite(h).all() or np.any(h < 0.):
            raise ValueError('Tone inverse requires finite nonnegative lightness')
        if not self.active:
            return h.copy()
        target = h/100.
        upper_slope = self.slope + np.sum(self.residual/self.norms)
        low, high = target/upper_slope, target/self.slope
        for _ in range(60):
            middle = low+.5*(high-low)
            below = self.remap_normalized(middle) < target
            low, high = np.where(below, middle, low), np.where(below, high, middle)
        t = np.where(h == 100*self.high, 1., low+.5*(high-low))
        return 100*_black_compress(t*self.span, self.black, invert=True)

    def _map_appearance(self, points, invert):
        points = np.asarray(points, dtype=float)
        if points.shape[-1:] != (3,) or not np.isfinite(points).all():
            raise ValueError('Tone input must contain finite (J_A, a, b) triples')
        if not self.active:
            return points.copy()
        ja, ab = points[..., 0], points[..., 1:]
        chroma = np.hypot(ab[..., 0], ab[..., 1])
        if self.active:
            root_chroma = math.sqrt(HK)*np.sqrt(chroma)
            height = np.hypot(ja, root_chroma)
            mapped = self.inverse(height) if invert else self.remap(height)
            ratio = np.divide(mapped, height, out=np.ones_like(height), where=height > 0.)
            j_fraction = np.divide(ja, height, out=np.zeros_like(ja), where=height > 0.)
            c_fraction = np.divide(root_chroma, height, out=np.zeros_like(height), where=height > 0.)**2
            denominator = np.hypot(c_fraction, 2*j_fraction*ratio)+c_fraction
            gain = np.divide(2*ratio**2, denominator, out=np.ones_like(height), where=height > 0.)
            ja, chroma, ab = ja*gain, chroma*gain, ab*gain[..., None]
        return np.concatenate((ja[..., None], ab), axis=-1)

    def forward(self, points):
        """Apply the Tone curve to signed appearance triples."""
        return self._map_appearance(points, False)

    def inverse_appearance(self, points):
        """Undo 3A on signed appearance triples before Warp."""
        return self._map_appearance(points, True)


def prepare_tone(settings=ToneSettings(), *, full_fields=False):
    if not isinstance(settings, ToneSettings):
        raise TypeError('tone must be ToneSettings')
    nits = _finite(settings.input_nits, (4,), 'Tone input anchors')
    fit = _finite(settings.fit, (), 'Tone fit').item()
    reference = _finite(settings.reference_nits, (), 'Viewing reference').item()
    peak = _finite(settings.peak_nits, (), 'Tone peak').item()
    if reference != 203.:
        raise ValueError('This experiment supports the reference Model at D65 / 203 nits')
    if not -2. <= fit <= 2.:
        raise ValueError('The evaluated Tone fit domain is [-2, 2]')
    peak = _smooth_cap(_smooth_floor(peak, 2.*reference), 10000.)
    target = nits_to_j((0., LOW_Y*reference, .18*reference, reference, peak), reference)
    target[0], target[3] = 0., 1.
    source = nits_to_j(np.r_[0., nits], reference)
    for i in range(1, 5):
        source[i] = max(source[i], source[i-1]+.001)
    black = float(nits_to_j(settings.black_compression_nits, reference))
    compressed = _black_compress(source, black)
    span = float(compressed[-1])
    knots = compressed/span
    width = .05*2.**(-fit)
    slope = float(np.min(np.diff(target)/np.diff(knots)))
    residual = np.maximum(0., np.diff(target)-slope*np.diff(knots))
    norms = np.array([kernel(1., left, right, width) for left, right in zip(knots[:-1], knots[1:])])
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError('Tone kernel normalization is outside the practical domain')
    fl, aw = viewing(reference)
    prepared = PreparedTone(settings, reference, peak, fl, aw, GAMMA,
                            readonly(source), readonly(target), black, span, readonly(knots),
                            width, slope, readonly(residual), readonly(norms),
                            black != 0. or not np.array_equal(source, target), float(target[-1]))
    # An exact reset has an exact native bypass and needs no image resource.
    return replace(prepared, table=build_runtime_table(prepared, TONE_CELLS) if prepared.active or full_fields else None)


@dataclass(frozen=True)
class PreparedGrade:
    linear: PreparedLinear
    tone: PreparedTone
    space: str
    warp: Warp6Settings
    adaptance: AdaptanceSettings
    appearance: AppearanceSettings
    output: OutputSettings
    full_fields: bool = False
    parameters: Optional['PreparedParameters'] = None

    @property
    def linear_rgb(self): return self.linear.rgb_matrix

    @property
    def identity_grade(self):
        return (np.array_equal(self.linear.xyz_matrix, np.eye(3))
                and not (self.tone.active or self.warp.active
                         or any(any(row) for row in self.adaptance.targets)
                         or self.appearance != AppearanceSettings()
                         or self.output.density != 0.
                         or self.output.saturation_compression))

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
    @property
    def table(self): return self.tone.table

    @property
    def boundary(self) -> PreparedBoundary:
        """Packaged AP1 cube geometry shared with the native Grade guard."""
        return _prepared_grade_boundary(self.fl, self.aw, self.gamma)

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

    def _physical_chart(self, q):
        response = self._responses(q)
        magnitude = np.abs(response)
        extended = magnitude > 200.
        if not np.any(extended):
            return q
        response[extended] = np.sign(response[extended]) * (400. - 40000. / magnitude[extended])
        closed = self._chart_from_response(response)
        return np.where(np.any(extended, axis=-1, keepdims=True), closed, q)

    def _decode_cones(self, q):
        response = self._responses(q)
        if np.any(np.abs(response) >= 400.) or not np.isfinite(response).all():
            raise ValueError('Appearance output is outside the response decoder domain')
        cone = (np.sign(response)
                * (27.13 * np.abs(response) / (400. - np.abs(response))) ** (1. / .42)
                / self.tone.fl)
        return cone

    def _decode(self, q):
        return self._decode_cones(q) @ self.linear.from_cones.T

    def _boundary_export(self, q, energy, source_rgb):
        """Apply the native AP1 cube projection and return scene RGB."""
        if not np.isfinite(q).all() or not np.isfinite(energy).all():
            raise ValueError('Appearance output is nonfinite before boundary mapping')
        data = self.boundary
        endpoint = np.asarray(energy, dtype=np.float64).reshape(-1)
        chart = np.asarray(q, dtype=np.float64).reshape(-1, 3)
        source = np.asarray(source_rgb, dtype=np.float64).reshape(-1, 3)
        output = np.empty_like(source)
        white_energy = data.white * data.white
        black = endpoint <= 0.
        white = endpoint >= white_energy
        output[black] = 0.
        output[white] = 1024.

        active = ~(black | white)
        if np.any(active):
            active_chart = chart[active]
            active_energy = endpoint[active]
            with np.errstate(over='ignore', invalid='ignore'):
                responses = self._responses(active_chart)
            response_max = np.max(np.abs(responses), axis=-1)
            directly_decodable = response_max < 400.
            ap1_direct = np.zeros((len(active_chart), 3), dtype=np.float64)
            if np.any(directly_decodable):
                cones = self._decode_cones(active_chart[directly_decodable])
                ap1_direct[directly_decodable] = _boundary_rgb(cones, data.matrix)
            legal = (directly_decodable
                     & np.all((ap1_direct >= 0.) & (ap1_direct <= BOUNDARY_MAXIMUM), axis=-1))
            mapped = np.empty_like(ap1_direct)
            mapped[legal] = ap1_direct[legal]

            project = ~legal
            if np.any(project):
                height = active_energy[project]
                exponent = 1. / (2. * self.gamma)
                t = np.power(height / white_energy, exponent)
                deficit = np.clip((white_energy - height) / white_energy, 0., 1.)
                near_white = deficit < .1
                stable_deficit = np.minimum(deficit, 1. - np.finfo(np.float64).eps)
                stable_delta = -np.expm1(np.log1p(-stable_deficit) * exponent)
                physical_delta = np.where(near_white, stable_delta, 1. - t)
                t = np.where(near_white, 1. - stable_delta, t)
                requested = active_chart[project]
                a, b = requested[:, 1], requested[:, 2]
                chroma = np.hypot(a, b)
                hue = np.arctan2(b, a)
                direction = data.direction(hue)
                neutral = data.response_white * t
                response_low = np.asarray(data.response_low)
                response_high = np.asarray(data.response_high)
                response_bounds = np.full_like(direction, np.inf)
                positive = direction > 0.
                negative = direction < 0.
                np.divide(response_high - neutral[:, None], direction,
                          out=response_bounds, where=positive)
                np.divide(response_low - neutral[:, None], direction,
                          out=response_bounds, where=negative)
                upper = np.minimum(chroma, np.maximum(0., np.min(response_bounds, axis=-1)))

                def decode_candidate(radius):
                    candidate_response = neutral[:, None] + radius[:, None] * direction
                    finite = np.all(np.isfinite(candidate_response), axis=-1)
                    sub_pole = np.all(np.abs(candidate_response) < 400., axis=-1)
                    decodable = finite & sub_pole
                    safe_response = np.where(decodable[:, None], candidate_response, 0.)
                    response_power = (27.13 * np.abs(safe_response)
                                      / (400. - np.abs(safe_response)))
                    candidate_cones = (np.sign(safe_response) * response_power ** BOUNDARY_POWER
                                       / self.tone.fl)
                    candidate_native = _boundary_rgb(candidate_cones, data.matrix)
                    candidate_legal = (decodable
                                       & np.all(np.isfinite(candidate_native), axis=-1)
                                       & np.all((candidate_native >= 0.)
                                                & (candidate_native <= BOUNDARY_MAXIMUM), axis=-1))
                    return candidate_native, candidate_legal

                # Decode relative to white so rounding near the tip keeps the
                # neutral fallback inside the cube.
                fraction = t * (400. - data.response_white) / (400. - neutral)
                neutral_native = np.minimum(BOUNDARY_MAXIMUM,
                                            BOUNDARY_MAXIMUM * fraction ** BOUNDARY_POWER)
                saved_native = np.broadcast_to(neutral_native[:, None], direction.shape)

                seed_radius = np.minimum(
                    upper, data.seed(t, hue) * data.response_white * t * physical_delta)
                seed_native, seed_legal = decode_candidate(seed_radius)
                lower = np.where(seed_legal, seed_radius, 0.)
                upper = np.where(seed_legal, upper, seed_radius)
                saved_native = np.where(seed_legal[:, None], seed_native, saved_native)

                upper_native, upper_legal = decode_candidate(upper)
                lower = np.where(upper_legal, upper, lower)
                saved_native = np.where(upper_legal[:, None], upper_native, saved_native)

                for _ in range(np.finfo(lower.dtype).nmant + 1):
                    middle = lower + (upper - lower) * .5
                    if not np.any((middle > lower) & (middle < upper)):
                        break
                    middle_native, middle_legal = decode_candidate(middle)
                    lower = np.where(middle_legal, middle, lower)
                    upper = np.where(middle_legal, upper, middle)
                    saved_native = np.where(middle_legal[:, None], middle_native,
                                            saved_native)

                mapped[project] = saved_native

            if self.space == 'ACEScg':
                output[active] = mapped
            else:
                from .lut import basis
                output[active] = _boundary_rgb(mapped, basis(self.space)[1])

        if self.identity_grade:
            source_ap1 = source
            if self.space != 'ACEScg':
                source_cones = source @ self.linear.linear_to_cones.T
                source_ap1 = _boundary_rgb(source_cones, data.matrix)
            preserve = np.all((source_ap1 >= 0.) & (source_ap1 <= BOUNDARY_MAXIMUM), axis=-1)
            output[preserve] = source[preserve]

        return output.reshape((*np.asarray(energy).shape, 3))

    @staticmethod
    def _export(q, energy, settings):
        ja = np.sign(energy) * np.sqrt(np.abs(energy))
        chroma = np.hypot(q[..., 1], q[..., 2])
        height = signed_hk(ja, chroma)

        base = np.sqrt(66. * chroma)
        denominator = np.hypot(ja, base) + base
        u = np.divide(energy, denominator, out=np.zeros_like(energy), where=denominator > 0.)
        deficit = np.where(energy < 0., energy + 2. * u * u, energy)
        square = height * height
        reference = np.maximum(0., energy)
        low = np.minimum(square, reference)
        high = np.maximum(square, reference)
        knee = np.divide(low, 1. + np.divide(low, high, out=np.zeros_like(low), where=high > 0.))
        repair = (height >= 0.) & (deficit < knee)
        v = np.divide(knee, 2. * knee - deficit,
                      out=np.ones_like(knee), where=(2. * knee - deficit) > 0.)
        w = 1. - v
        repaired = np.divide(knee * np.sqrt(np.maximum(v, 0.)),
                             np.sqrt(np.sqrt(v * v + 4. * v * w + 10. * w * w)),
                             out=np.zeros_like(knee), where=(v >= 0.))
        missing = np.maximum(0., repaired - deficit)
        allocation = .44 * square
        lift = np.divide(allocation * missing, np.hypot(2. * allocation, missing),
                         out=np.zeros_like(allocation),
                         where=np.hypot(2. * allocation, missing) > 0.)
        repaired_chroma = np.minimum(chroma, np.maximum(0., (square + lift - repaired) / 66.))
        chroma_scale = np.divide(repaired_chroma, chroma, out=np.ones_like(chroma), where=chroma > 0.)
        ab = np.where(repair[..., None], q[..., 1:] * chroma_scale[..., None], q[..., 1:])
        energy = np.where(repair, repaired, energy)
        ja = np.sign(energy) * np.sqrt(np.abs(energy))

        if settings.density:
            chroma = np.hypot(ab[..., 0], ab[..., 1])
            threshold = settings.density_pivot * np.abs(ja)
            scale = np.maximum(chroma, threshold)
            c = np.divide(chroma, scale, out=np.zeros_like(chroma), where=scale > 0.)
            t = np.divide(threshold, scale, out=np.zeros_like(threshold), where=scale > 0.)
            weight = np.divide(c * c, c * c + t * t,
                               out=np.zeros_like(c), where=(c * c + t * t) > 0.)
            gain = np.power(10., -settings.density * weight)
            energy = energy * gain * gain
            ja = np.sign(energy) * np.sqrt(np.abs(energy))

        if settings.saturation_compression:
            chroma = np.hypot(ab[..., 0], ab[..., 1])
            start = np.abs(ja) * settings.saturation_knee
            width = np.abs(ja) * (settings.saturation_ceiling - settings.saturation_knee)
            active = chroma > start
            if np.any(active):
                excess = chroma[active] - start[active]
                span = width[active]
                mapped = start[active] + np.divide(
                    span * excess, span + excess,
                    out=np.zeros_like(excess), where=(span + excess) > 0.,
                )
                gain = mapped / chroma[active]
                ab = ab.copy()
                ab[active] *= gain[..., None]

        return np.concatenate((ja[..., None], ab), axis=-1), energy

    def _adaptance(self, q, *, inverse=False):
        settings = self.adaptance
        targets = np.asarray(settings.targets, dtype=np.float64)
        if not np.any(targets):
            return q.copy()
        height = np.abs(q[..., 0])
        anchors = 100. * np.asarray(self.tone.target[1:], dtype=np.float64)
        target = _adaptance_targets_at(anchors, targets, height)
        reach = settings.half_influence_saturation * height
        ab = adaptance_displacement(q[..., 1:], target, reach, inverse=inverse)
        return np.concatenate((q[..., :1], ab), axis=-1)

    @staticmethod
    def _appearance_gain(q, settings):
        q = np.asarray(q, dtype=np.float64)
        chroma = np.hypot(q[..., 1], q[..., 2])
        height = np.abs(q[..., 0])
        if not np.any(chroma):
            return q.copy()
        mapped = _appearance_radius(chroma, height, settings)
        gain = np.divide(mapped, chroma, out=np.ones_like(mapped), where=chroma > 0.)
        return np.concatenate((q[..., :1], q[..., 1:] * gain[..., None]), axis=-1)

    def _process(self, rgba):
        pixels = self._validate_rgba(rgba)
        q = apply_warp(self._encode(pixels[..., :3]), self.warp)
        q = self.tone.forward(q)
        q = self._adaptance(q)
        q = self._appearance_gain(q, self.appearance)
        q = self._physical_chart(q)
        q, energy = self._export(q, q[..., 0] * np.abs(q[..., 0]), self.output)
        return q, energy, pixels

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
        q, energy, pixels = self._process(rgba)
        rgb = self._boundary_export(q, energy, pixels[..., :3])
        return np.concatenate((rgb, pixels[..., 3:]), axis=-1)

    def forward_rgb_open(self, rgba):
        """Decode the signed open-range Grade used by CPU Stack baking."""
        q, _energy, pixels = self._process(rgba)
        rgb = self._decode(q)
        return np.concatenate((rgb, pixels[..., 3:]), axis=-1)


def prepare(settings: Settings = Settings(), *, full_fields=False, previous=None):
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
              and (previous.tone.table is None or (
                  previous.tone.table.cells == TONE_CELLS
                  and previous.tone.table.pixels.shape == (
                      (TONE_CELLS+TEXTURE_WIDTH)//TEXTURE_WIDTH, TEXTURE_WIDTH, 4)))
              and (not full_fields or previous.tone.table is not None)
              else prepare_tone(settings.tone, full_fields=full_fields))
    return PreparedGrade(first, second, settings.space, settings.warp,
                         settings.adaptance, settings.appearance,
                         settings.output, full_fields)


def prepare_update(settings, previous):
    """Prepare a value snapshot, reusing unchanged immutable field payloads.

    The caller owns native update admission and revision identity. Reuse here
    transfers no publication authority and never mutates the prior snapshot.
    """
    if not isinstance(settings, Settings):
        raise TypeError('settings must be Settings')
    if not isinstance(previous, PreparedGrade):
        raise TypeError('previous must be PreparedGrade')
    return prepare(settings, full_fields=previous.full_fields, previous=previous)
