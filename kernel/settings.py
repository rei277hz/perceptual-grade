"""Authoritative settings for the six-stage native Grade."""
from dataclasses import dataclass, field

import math
import numpy as np

from ..color_core import chroma_slope
from .warp6 import Warp6Settings, certificate as warp6_certificate

LOW_Y = 0.015507796089266005
SATURATION_AXIS_SCALE = chroma_slope.SATURATION_AXIS_SCALE
D65 = (.3127, .329)
SPACES = ('Linear Rec.709', 'Linear Rec.2020', 'ACEScg')
TONE_PEAKS = (500, 1000, 2000, 4000)
TONE_INPUT_WHITE_NITS = 203.
# Inward-rounded 0.1-nit endpoints leave 0.001 in J/100 on either side of white.
TONE_INPUT_LIMITS = ((.01, 50.), (.1, 202.4), (203.6, 10000.))
TONE_LIMITS = {
    'black_compression_nits': (0., 10.),
}
APPEARANCE_LIMITS = {
    'saturation_contrast': (.1, 4.),
    'saturation_pivot': (.01, .99), 'shadow_chroma': (-4., 4.),
    'highlight_chroma': (-4., 4.), 'tone_crossover': (.1, 1.4),
    'tone_crossover_width': (.25, 2.),
    **chroma_slope.LIMITS,
}
ZERO42 = ((0., 0.),) * 4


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
    """Tone curve controls."""
    input_nits: tuple = (LOW_Y*203., .18*203., 1000.)
    fit: int = 0
    reference_nits: float = 203.
    peak_nits: float = 1000.
    black_compression_nits: float = 0.

    def __post_init__(self):
        object.__setattr__(self, 'input_nits', tuple(self.input_nits))
        values = np.asarray(self.input_nits, dtype=np.float64)
        if (values.shape != (3,) or not np.isfinite(values).all()
                or any(not low <= value <= high
                       for value, (low, high) in zip(values, TONE_INPUT_LIMITS))
                or np.any(np.diff(values) <= 0.)):
            raise ValueError('Tone input levels must be strictly increasing and within their slider ranges')
        if self.reference_nits != 203.:
            raise ValueError('Tone reference must be 203 nits')
        if self.peak_nits not in TONE_PEAKS:
            raise ValueError('Tone peak must be 500, 1000, 2000, or 4000 nits')
        if isinstance(self.fit, bool) or self.fit not in (-2, -1, 0, 1, 2):
            raise ValueError('Tone fit must be an integer from -2 through 2')
        if not math.isfinite(self.black_compression_nits) or not 0. <= self.black_compression_nits <= 10.:
            raise ValueError('Black Compression must be between 0 and 10 nits')


@dataclass(frozen=True)
class AdaptanceSettings:
    targets: tuple = ZERO42

    def __post_init__(self):
        targets = np.asarray(self.targets, dtype=np.float64)
        if targets.shape != (4, 2) or not np.isfinite(targets).all() or np.any(np.abs(targets) > 100.):
            raise ValueError('Adaptance requires four finite a/b destinations in [-100, 100]')
        object.__setattr__(self, 'targets', tuple(tuple(float(v) for v in row) for row in targets))


@dataclass(frozen=True)
class AppearanceSettings:
    saturation_contrast: float = 1.
    saturation_pivot: float = .5
    shadow_chroma: float = 0.
    highlight_chroma: float = 0.
    tone_crossover: float = .45
    tone_crossover_width: float = 1.
    chroma_compression_strength: float = 0.
    saturation_knee: float = .65
    compression_slope: float = 0.

    def __post_init__(self):
        for name, (low, high) in APPEARANCE_LIMITS.items():
            value = float(getattr(self, name))
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f'{name} must be between {low} and {high}')
            object.__setattr__(self, name, value)
        chroma_slope.validate_path(self)

    @property
    def active(self):
        return (self.saturation_contrast != 1. or self.shadow_chroma != 0.
                or self.highlight_chroma != 0. or self.chroma_compression_strength != 0.)


OUTPUT_LIMITS = {
    'magenta_threshold': (0., 1.), 'magenta_limit': (1., 2.),
    'yellow_threshold': (0., 1.), 'yellow_limit': (1., 2.),
    'cyan_threshold': (0., 1.), 'cyan_limit': (1., 2.),
    'roll_off': (.5, 4.),
}


@dataclass(frozen=True)
class OutputSettings:
    limit_to_gamut: bool = True
    magenta_threshold: float = .8
    magenta_limit: float = 1.
    yellow_threshold: float = .8
    yellow_limit: float = 1.
    cyan_threshold: float = .8
    cyan_limit: float = 1.
    roll_off: float = 1.2

    def __post_init__(self):
        if not isinstance(self.limit_to_gamut, bool):
            raise ValueError('Limit to Gamut must be boolean')
        for name, (low, high) in OUTPUT_LIMITS.items():
            value = getattr(self, name)
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f'{name} must be finite and between {low} and {high}')


@dataclass(frozen=True)
class Settings:
    """Open Grade settings, independent of the consuming node."""
    linear: LinearSettings = field(default_factory=LinearSettings)
    warp: Warp6Settings = field(default_factory=Warp6Settings)
    tone: ToneSettings = field(default_factory=ToneSettings)
    adaptance: AdaptanceSettings = field(default_factory=AdaptanceSettings)
    appearance: AppearanceSettings = field(default_factory=AppearanceSettings)
    space: str = 'Linear Rec.709'

    def __post_init__(self):
        for name, kind in (('linear', LinearSettings), ('tone', ToneSettings),
                           ('warp', Warp6Settings), ('adaptance', AdaptanceSettings),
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
