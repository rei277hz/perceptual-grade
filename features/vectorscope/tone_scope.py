"""Tone Curve lightness histogram from final Grade appearance samples."""

import numpy as np

from . import appearance_scope
from ...kernel.pg014_spec import TONE_J


_HISTOGRAM_BINS = 128


def peak_j(tone):
    """Return neutral J at the fixed 1000-nit destination, in the tone curve's units."""
    return TONE_J[-1] / 100.


def histogram(appearance, tone, *, shared=None):
    """Bin alpha-weighted lightness from final Grade appearance pixels."""
    maximum = peak_j(tone)
    shared = appearance_scope.features(appearance) if shared is None else shared
    if not isinstance(shared, appearance_scope.AppearanceFeatures):
        raise TypeError("Tone histogram features must be shared AppearanceFeatures")
    weights = np.minimum(shared.alpha, 1.)
    after = shared.lightness / 100.
    visible = after <= maximum
    histogram = np.histogram(after[visible], bins=_HISTOGRAM_BINS,
                             range=(0., maximum), weights=weights[visible])[0]
    histogram = histogram.astype(np.float32)
    histogram.setflags(write=False)
    return histogram


