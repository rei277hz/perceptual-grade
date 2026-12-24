"""Tone Curve lightness histogram from final Grade appearance samples."""

import numpy as np

from ...color_core.modcam16 import signed_hk
from ...kernel.a02_spec import TONE_J


_HISTOGRAM_BINS = 128


def peak_j(tone):
    """Return neutral J at the fixed 1000-nit destination, in the tone curve's units."""
    return TONE_J[-1] / 100.


def histogram(appearance, tone):
    """Bin alpha-weighted lightness from final Grade appearance pixels."""
    maximum = peak_j(tone)
    pixels = np.asarray(appearance, dtype=np.float64)
    valid = np.isfinite(pixels).all(axis=-1) & (pixels[..., 3] > 0.)
    samples = pixels[valid]
    weights = np.minimum(samples[:, 3], 1.)
    chroma = np.hypot(samples[:, 1], samples[:, 2])
    after = signed_hk(samples[:, 0], chroma) / 100.
    visible = after <= maximum
    histogram = np.histogram(after[visible], bins=_HISTOGRAM_BINS,
                             range=(0., maximum), weights=weights[visible])[0]
    histogram = histogram.astype(np.float32)
    histogram.setflags(write=False)
    return histogram


