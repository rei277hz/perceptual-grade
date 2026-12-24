"""Authoritative settings for the A02_1000 Grade."""
from dataclasses import dataclass, field
from numbers import Real

import numpy as np

from ..color_core import chroma_slope
from . import a02_spec
from .warp6 import Warp6Settings, certificate as warp6_certificate

SATURATION_AXIS_SCALE = chroma_slope.SATURATION_AXIS_SCALE
D65 = (.3127, .329)
SPACES = ('Linear Rec.709', 'Linear Rec.2020', 'ACEScg')
TONE_INPUT_WHITE_NITS = a02_spec.REFERENCE
TONE_DESTINATIONS = tuple(a02_spec.DESTINATIONS[name] for name in ('shadows', 'midtones', 'highlights'))
_LIMITS = a02_spec.LIMITS
TONE_INPUT_LIMITS = tuple(_LIMITS[f'input_{name}_ev'] for name in ('shadows', 'midtones', 'highlights'))
TONE_LIMITS = {name: _LIMITS[name] for name in (
    'tone_tangent_stops', 'shadow_contrast', 'color_follows_contrast', 'merged_black_level',
)}
APPEARANCE_LIMITS = {name: _LIMITS[name] for name in (
    'saturation_contrast', 'saturation_stops', 'sqrt_chroma_compression_strength',
    'saturation_knee', 'compression_slope',
)}
OUTPUT_LIMITS = {name.removeprefix('output_'): limits for name, limits in _LIMITS.items()
                 if name.startswith('output_')}


def _check_fields(settings, limits):
    for name, (low, high) in limits.items():
        value = float(getattr(settings, name))
        if not low <= value <= high:
            raise ValueError(f'{name} must be between {low} and {high}')
        object.__setattr__(settings, name, value)


@dataclass(frozen=True)
class LinearSettings:
    """Linear controls in the reference convention (balance gain is 2**-balance)."""
    exposure: float = 0.
    source_xy: tuple = D65
    balance: tuple = (0., 0.)
    spread: tuple = (0., 0.)
    heading: tuple = (0., 0.)
    matrix: tuple | None = None

    def __post_init__(self):
        for name in ('source_xy', 'balance', 'spread', 'heading'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.matrix is not None:
            object.__setattr__(self, 'matrix', tuple(tuple(row) for row in self.matrix))


@dataclass(frozen=True)
class ToneSettings:
    """Source EV offsets are relative to each fixed destination in nits."""
    input_ev: tuple = (0., 0., 0.)
    tone_tangent_stops: float = 0.
    shadow_contrast: float = 0.
    color_follows_contrast: float = 0.
    merged_black_level: float = 0.

    @property
    def input_nits(self):
        return tuple(nits * 2.**ev for nits, ev in zip(TONE_DESTINATIONS, self.input_ev))

    def __post_init__(self):
        object.__setattr__(self, 'input_ev', tuple(map(float, self.input_ev)))
        if (len(self.input_ev) != 3
                or any(not low <= value <= high
                       for value, (low, high) in zip(self.input_ev, TONE_INPUT_LIMITS))
                or self.input_ev[0] >= self.input_ev[1] + 8.):
            raise ValueError('Tone input levels must be strictly increasing and within their EV ranges')
        _check_fields(self, TONE_LIMITS)


@dataclass(frozen=True)
class ToningSettings:
    targets: tuple = ((0., 0.),) * 5

    def __post_init__(self):
        targets = np.asarray(self.targets, dtype=np.float64)
        if targets.shape != (5, 2) or not np.isfinite(targets).all() or np.any(np.abs(targets) > 100.):
            raise ValueError('Toning requires five finite a/b destinations in [-100, 100]')
        object.__setattr__(self, 'targets', tuple(tuple(float(v) for v in row) for row in targets))


@dataclass(frozen=True)
class AppearanceSettings:
    saturation_contrast: float = 1.
    saturation_stops: float = 0.
    sqrt_chroma_compression_strength: float = 0.
    saturation_knee: float = .65
    compression_slope: float = 0.

    def __post_init__(self):
        _check_fields(self, APPEARANCE_LIMITS)
        chroma_slope.validate_path(self)

    @property
    def active(self):
        return (self.saturation_contrast != 1. or self.saturation_stops != 0.
                or self.sqrt_chroma_compression_strength != 0.)


@dataclass(frozen=True)
class OutputSettings:
    limit_to_gamut: bool = True
    cyan_threshold: float = .8
    magenta_threshold: float = .8
    yellow_threshold: float = .8
    shared_limit: float = 1.

    def __post_init__(self):
        if not isinstance(self.limit_to_gamut, bool):
            raise ValueError('Limit to Gamut must be boolean')
        _check_fields(self, OUTPUT_LIMITS)


@dataclass(frozen=True)
class Settings:
    """Open Grade settings, independent of the consuming node."""
    linear: LinearSettings = field(default_factory=LinearSettings)
    warp: Warp6Settings = field(default_factory=Warp6Settings)
    tone: ToneSettings = field(default_factory=ToneSettings)
    toning: ToningSettings = field(default_factory=ToningSettings)
    appearance: AppearanceSettings = field(default_factory=AppearanceSettings)
    space: str = 'Linear Rec.709'

    def __post_init__(self):
        for name, kind in (('linear', LinearSettings), ('tone', ToneSettings),
                           ('warp', Warp6Settings), ('toning', ToningSettings),
                           ('appearance', AppearanceSettings)):
            value = getattr(self, name)
            if isinstance(value, dict):
                object.__setattr__(self, name, kind(**value))
            elif not isinstance(value, kind):
                raise ValueError(f'{name} must be {kind.__name__}')
        if not warp6_certificate(self.warp):
            raise ValueError('Warp settings must define a certified invertible transform')
        if self.space not in SPACES:
            raise ValueError(f'Unsupported scene RGB space: {self.space}')

    def a02_controls(self, output=OutputSettings()):
        """Export native A02_1000 sliders without introducing a second Grade state."""
        if self.linear.matrix is not None:
            raise ValueError('A custom XYZ matrix cannot be encoded as A02_1000 sliders')
        controls = dict(exposure=self.linear.exposure,
                        source_x=self.linear.source_xy[0], source_y=self.linear.source_xy[1],
                        warp_neutral_protection=self.warp.neutral_protection)
        for field in ('balance', 'spread', 'heading'):
            for axis, value in zip(('cr', 'yb'), getattr(self.linear, field)):
                controls[f'{axis}_{field}'] = value
        for name, value in zip(a02_spec.DESTINATIONS, self.tone.input_ev):
            controls[f'input_{name}_ev'] = value
        for field in TONE_LIMITS:
            controls[field] = getattr(self.tone, field)
        for name, pair in zip(a02_spec.TONING_NAMES, self.toning.targets):
            controls[f'toning_{name}_a'], controls[f'toning_{name}_b'] = pair
        for field in APPEARANCE_LIMITS:
            controls[field] = getattr(self.appearance, field)
        for field in a02_spec.WARP_FIELDS:
            for i, value in enumerate(getattr(self.warp, field)):
                controls[a02_spec.warp_name(field, i)] = value
        for field in OUTPUT_LIMITS:
            controls[f'output_{field}'] = getattr(output, field)
        return {name: controls[name] for name in a02_spec.CONTROL_NAMES}


@dataclass(frozen=True)
class StackEntrySettings:
    settings: Settings
    direction: str = "FORWARD"


def split_stack_entries(entries):
    """Bare Grade settings are the original, all-forward Stack input."""
    entries = tuple(StackEntrySettings(item) if isinstance(item, Settings) else item
                    for item in entries)
    return tuple(item.settings for item in entries), tuple(item.direction for item in entries)


def stack_directions(count, directions=None):
    if directions is None:
        return ("FORWARD",) * count
    if not isinstance(directions, (tuple, list)) or len(directions) != count:
        raise ValueError("Stack directions must match the number of Grades")
    if any(item not in ("FORWARD", "INVERSE") for item in directions):
        raise ValueError("Stack directions must be FORWARD or INVERSE")
    return tuple(directions)


def from_a02(controls, *, space='ACEScg', limit_to_gamut=False):
    """Split a full lut-fit A02_1000 slider record into Grade and node Output."""
    if set(controls) != set(a02_spec.CONTROL_NAMES):
        raise ValueError('Expected all A02_1000 controls')
    for name, (low, high) in _LIMITS.items():
        value = controls[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not low <= value <= high:
            raise ValueError(f'{name} must be between {low} and {high}')

    def pair(field):
        return tuple(controls[f'{axis}_{field}'] for axis in ('cr', 'yb'))

    linear = LinearSettings(
        exposure=controls['exposure'], source_xy=(controls['source_x'], controls['source_y']),
        balance=pair('balance'), spread=pair('spread'), heading=pair('heading'),
    )
    tone = ToneSettings(
        input_ev=tuple(controls[f'input_{name}_ev'] for name in a02_spec.DESTINATIONS),
        **{name: controls[name] for name in TONE_LIMITS},
    )
    warp = Warp6Settings(
        neutral_protection=controls['warp_neutral_protection'],
        **{field: tuple(controls[a02_spec.warp_name(field, i)] for i in range(len(a02_spec.HUES)))
           for field in a02_spec.WARP_FIELDS},
    )
    toning = ToningSettings(tuple(
        (controls[f'toning_{name}_a'], controls[f'toning_{name}_b']) for name in a02_spec.TONING_NAMES
    ))
    appearance = AppearanceSettings(**{name: controls[name] for name in APPEARANCE_LIMITS})
    output = OutputSettings(limit_to_gamut=limit_to_gamut,
                            **{name: controls[f'output_{name}'] for name in OUTPUT_LIMITS})
    return Settings(linear=linear, tone=tone, warp=warp, toning=toning,
                    appearance=appearance, space=space), output
