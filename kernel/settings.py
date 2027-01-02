"""Authoritative settings for the Grade."""
from dataclasses import dataclass, field

import numpy as np

from . import spec
from .warp6 import Warp6Settings, certificate as warp6_certificate

D65 = (.3127, .329)
SPACES = ('Linear Rec.709', 'Linear Rec.2020', 'ACEScg')
TONE_DESTINATIONS = spec.TONE_NITS
TONE_MIN_GAP = spec.MIN_TONE_GAP
_LIMITS = spec.LIMITS
TONE_LEVEL_FIELDS = ('toe_lift_ev', 'input_midtones_ev', 'input_highlights_ev')
TONE_INPUT_LIMITS = tuple(_LIMITS[name] for name in TONE_LEVEL_FIELDS)
TONE_LIMITS = {name: _LIMITS[name] for name in (
    'midtone_contrast', 'white_contrast', 'merged_black_level',
)}
APPEARANCE_LIMITS = {name: _LIMITS[name] for name in (
    'saturation_contrast', 'saturation_stops', 'shadow_saturation', 'highlight_saturation',
)}
OUTPUT_LIMITS = {name: _LIMITS[name] for name in spec.OUTPUT_NAMES}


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
    """Toe Lift, Midtones input and Highlights input in public slider order."""
    input_ev: tuple = (0., 0., 0.)
    midtone_contrast: float = 0.
    white_contrast: float = 0.
    merged_black_level: float = 0.

    @property
    def toe_lift_ev(self):
        return self.input_ev[0]

    @property
    def input_nits(self):
        toe, mid, peak = self.input_ev
        return tuple(nits * 2.**ev for nits, ev in zip(TONE_DESTINATIONS, (-toe, mid, peak)))

    def __post_init__(self):
        object.__setattr__(self, 'input_ev', tuple(map(float, self.input_ev)))
        if (len(self.input_ev) != 3
                or any(not low <= value <= high
                       for value, (low, high) in zip(self.input_ev, TONE_INPUT_LIMITS))
                or spec.neutral(self.input_nits[1]) < spec.neutral(self.input_nits[0]) + TONE_MIN_GAP):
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
    shadow_saturation: float = 0.
    highlight_saturation: float = 0.

    def __post_init__(self):
        _check_fields(self, APPEARANCE_LIMITS)

    @property
    def active(self):
        return (self.saturation_contrast != 1. or self.saturation_stops != 0.
                or self.shadow_saturation != 0. or self.highlight_saturation != 0.)


@dataclass(frozen=True, kw_only=True)
class OutputSettings:
    protection: float = spec.DEFAULTS["protection"]
    compression_reach: float = spec.DEFAULTS["compression_reach"]
    compression_density: float = spec.DEFAULTS["compression_density"]
    compression_enabled: bool = True
    clip_negative: bool = False

    def __post_init__(self):
        if not isinstance(self.compression_enabled, bool) or not isinstance(self.clip_negative, bool):
            raise ValueError('Gamut Compression and Clip Negative must be boolean')
        _check_fields(self, OUTPUT_LIMITS)

    @property
    def compression_coefficient(self):
        """One derived scalar per node. Zero bypasses compression independently of clipping."""
        if not self.compression_enabled or not self.compression_reach:
            return 0.
        w = (1. - self.protection) * (1. - self.compression_reach)
        return 1. - (w / (w + spec.REACH_SCALE * self.compression_reach))**spec.COMPRESSION_POWER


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
