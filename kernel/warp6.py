"""PG 0.1.4 hue spline, twelve density knots and independent final-hue exposure."""

from dataclasses import dataclass, replace
from functools import lru_cache
import math
import numpy as np

from . import pg014_spec as spec


ANCHOR_DEGREES = spec.HUE_ANGLES
FIELD_RANGES = {field: bounds[:2] for field, bounds in spec.WARP_FIELDS.items()}


@dataclass(frozen=True)
class Warp6Settings:
    exposure_stops: tuple = (0.,) * 6
    radial_density: tuple = (0.,) * 6
    radial_hue_offset: tuple = (0.,) * 6
    midpoint_density: tuple = (0.,) * 6
    midpoint_hue: tuple = (0.,) * 6
    neutral_protection: float = spec.DEFAULTS['warp_neutral_protection']

    def __post_init__(self):
        for name, (low, high) in FIELD_RANGES.items():
            row = tuple(map(float, getattr(self, name)))
            if len(row) != 6 or not all(low <= value <= high for value in row):
                raise ValueError(f'{name} must contain six finite values between {low} and {high}')
            object.__setattr__(self, name, row)
        low, high = spec.LIMITS['warp_neutral_protection']
        if not low <= self.neutral_protection <= high:
            raise ValueError(f'neutral_protection must be between {low} and {high}')

    @property
    def active(self):
        return self.rotates or self.scales or any(self.exposure_stops)

    @property
    def rotates(self):
        return any(self.radial_hue_offset) or any(self.midpoint_hue)

    @property
    def scales(self):
        return any(self.radial_density) or any(self.midpoint_density)

    def field(self, name):
        if name not in FIELD_RANGES:
            raise ValueError(f'Unknown Warp6 field {name}')
        return getattr(self, name)

    def replace_field(self, name, values):
        self.field(name)
        return replace(self, **{name: tuple(values)})


def _gaps(offsets):
    angles = np.asarray(offsets)
    return np.mod(60. + (np.roll(angles, -1) - angles), 360.)


# pg-book: technical-report/en#grade-policy.warp-projection
@lru_cache(maxsize=256)
def certificate(settings):
    """All sector rates are positive iff the six destinations wind once.

    Midpoint splits are in [.05, .95] and gains are positive by construction.
    Check both authored values and their RNA representation.
    """
    for dtype in (np.float64, np.float32):
        gaps = _gaps(np.asarray(settings.radial_hue_offset, dtype=dtype))
        if np.any(gaps < spec.MIN_HUE_GAP) or abs(np.sum(gaps) - 360.) > .001:
            return False
    return True


def harmonic(a, b):
    return 2. * a * b / (a + b)


def rational(t, rate, left, right):
    u = 1. - t
    return t * (rate*t + left*u) / (rate*(t*t + u*u) + (left+right)*t*u)


def inverse_rational(y, rate, left, right):
    """Solve the quadratic in t/(1-t) with a cancellation-free root."""
    y = np.clip(y, 0., 1.)
    v = 1. - y
    b = left*v - right*y
    root = np.sqrt(b*b + 4.*rate*rate*y*v)
    numerator = np.where(b >= 0., 2.*rate*y, root-b)
    return numerator / (numerator + np.where(b >= 0., root+b, 2.*rate*v))


def sectors(settings):
    """Return each sector's spline, density and exposure data for both kernels."""
    if not certificate(settings):
        raise ValueError('Warp destinations must define one positive winding')
    gap = _gaps(settings.radial_hue_offset)
    split = .5 + .005*np.asarray(settings.midpoint_hue)
    rate = gap / 60.
    tangent = harmonic(rate, np.roll(rate, 1))
    middle = harmonic(2.*rate*split, 2.*rate*(1.-split))
    left = 1. + .01*np.asarray(settings.radial_density)
    right = np.roll(left, -1)
    density = np.sqrt(left*right) * np.exp2(settings.midpoint_density)
    return np.stack((
        np.column_stack((settings.radial_hue_offset, gap, split, settings.exposure_stops)),
        np.column_stack((tangent, middle, np.roll(tangent, -1), np.roll(settings.exposure_stops, -1))),
        np.column_stack((left, density, right, np.ones(6))),
    ), axis=1)


def _sector(hue):
    position = (hue - ANCHOR_DEGREES[0]) % 360. / 60.
    index = np.minimum(position.astype(int), 5)
    return index, position - index


def apply_state(state, settings, *, invert=False):
    """Move hue and density on the original sectors. Exposure runs separately."""
    if not isinstance(settings, Warp6Settings):
        raise TypeError('settings must be Warp6Settings')
    q = np.asarray(state, dtype=np.float64)
    if q.shape[-1:] != (3,) or not np.isfinite(q).all():
        raise ValueError('Warp6 state must contain finite J/a/b triples')
    if not (settings.rotates or settings.scales):
        return q.copy()
    wheel = sectors(settings)
    a, b = q[..., 1], q[..., 2]
    hue = np.rad2deg(np.arctan2(b, a))
    if invert:
        edges = np.r_[0., np.cumsum(wheel[:, 0, 1])]
        relative = (hue - ANCHOR_DEGREES[0] - settings.radial_hue_offset[0]) % 360.
        i = np.searchsorted(edges[1:-1], relative, side='right')
        t = np.clip((relative - edges[i]) / wheel[i, 0, 1], 0., 1.)
    else:
        i, t = _sector(hue)
    out = q.copy()
    if settings.rotates:
        gap, split = wheel[i, 0, 1], wheel[i, 0, 2]
        upper = t >= (split if invert else .5)
        width = np.where(upper, 1.-split, split)
        start = np.where(upper, split, 0.)
        rate = gap * width / 30.
        left = wheel[i, 1, upper.astype(int)]
        right = wheel[i, 1, upper.astype(int)+1]
        if invert:
            t = .5 * (upper + inverse_rational((t-start)/width, rate, left, right))
            angle = 30. + 60.*(i+t) - hue
        else:
            y = rational(2.*t-upper, rate, left, right)
            angle = wheel[i, 0, 0] + gap*(start + width*y) - 60.*t
        angle = np.deg2rad(angle)
        c, s = np.cos(angle), np.sin(angle)
        out[..., 1], out[..., 2] = c*a - s*b, s*a + c*b
    if settings.scales:
        left, center, right = np.moveaxis(wheel[i, 2, :3], -1, 0)
        x = 2. * t - 1.
        gain = center + np.maximum(-x, 0.) * (left - center) + np.maximum(x, 0.) * (right - center)
        if invert:
            gain = 1. / gain
        # Preserve J² + k M on the new ray. Divide by sqrt(energy) first
        # so the positive root never needs a fourth power of J.
        j = q[..., 0]
        km = spec.WARP_HK * np.hypot(a, b)
        root = np.hypot(j, np.sqrt(km))
        half = np.divide(.5 * km * gain, root, out=np.zeros_like(root), where=root > 0.)
        scale = np.divide(root, np.hypot(j, half) + half, out=np.ones_like(root),
                          where=(root > 0.) & (gain != 1.))
        out[..., 0] *= scale
        out[..., 1:] *= (gain * scale)[..., None]
    return out


def expose(points, settings, *, inverse=False):
    """Linearly interpolate EV on the final hue, fading to zero on neutrals."""
    if not any(settings.exposure_stops):
        return points
    j, a, b = np.moveaxis(points, -1, 0)
    i, t = _sector(np.rad2deg(np.arctan2(b, a)))
    stops = np.asarray(settings.exposure_stops)
    ev = stops[i] + t*(stops[(i+1) % 6] - stops[i])
    scale = np.maximum(np.maximum(np.abs(a), np.abs(b)), np.abs(j))
    scale = np.where(scale > 0., scale, 1.)
    c2 = (a/scale)**2 + (b/scale)**2
    weight = np.divide(c2, c2 + (j/scale*settings.neutral_protection)**2,
                       out=np.zeros_like(c2), where=c2 > 0.)
    return points * np.exp2((-ev if inverse else ev)*weight)[..., None]


def project(settings, *, active_field=None, active_index=None, requested=None):
    """Keep authored hue destinations ordered during single-control edits."""
    if not isinstance(settings, Warp6Settings):
        raise TypeError('settings must be Warp6Settings')
    if active_field is None and active_index is None and requested is None:
        if not certificate(settings):
            raise ValueError('Warp destinations must define one positive winding')
        return settings
    return _author_edit(settings, active_index, (active_field,), (requested,))


def project_pair(settings, *, active_fields, active_index, requested):
    fields = tuple(active_fields)
    if len(fields) != 2 or len(set(fields)) != 2:
        raise ValueError('Warp6 pair edits require two distinct Warp fields')
    return _author_edit(settings, active_index, fields, tuple(requested))


def _author_edit(settings, index, fields, requested):
    if (type(index) is not int or index not in range(6) or len(fields) != len(requested)
            or not all(name in FIELD_RANGES for name in fields)
            or not all(math.isfinite(value) for value in requested)):
        raise ValueError('Warp authoring requires finite values and a valid anchor')
    project(settings)
    edits = {}
    for name, value in zip(fields, requested):
        row = settings.field(name)
        low, high = FIELD_RANGES[name]
        if name == 'radial_hue_offset':
            # Remain on the starting winding branch as the handle moves.
            gaps = _gaps(row)
            guard = spec.MIN_HUE_GAP + 4.*np.spacing(np.float32(360.))
            low = max(low, row[index] - max(0., gaps[index-1] - guard))
            high = min(high, row[index] + max(0., gaps[index] - guard))
        value = float(np.float32(max(low, min(high, value))))
        edits[name] = row[:index] + (value,) + row[index+1:]
    return project(replace(settings, **edits))
