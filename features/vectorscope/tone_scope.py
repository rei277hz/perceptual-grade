"""Stage 1+2 appearance samples and the Tone Curve lightness histogram."""

import numpy as np

from ...color_core.modcam16 import encode_cones, signed_hk
from ...kernel.prepare import nits_to_j, prepare_tone


_HISTOGRAM_BINS = 128


def peak_j(tone):
    """Return neutral J at the selected peak, in the tone curve's units."""
    return float(nits_to_j(tone.peak_nits, tone.reference_nits))


def stage2_appearance(rgba, linear, tone):
    """Return every valid source pixel after Stage 1 and Stage 2, before Stage 3."""
    tone = prepare_tone(tone)
    pixels = np.asarray(rgba, dtype=np.float64)
    if pixels.ndim != 3 or pixels.shape[-1] != 4 or min(pixels.shape[:2]) < 1:
        raise ValueError("Tone scope input must be a nonempty RGBA image")
    valid = np.isfinite(pixels).all(axis=-1) & (pixels[..., 3] > 0.)
    output = np.zeros(pixels.shape, dtype=np.float64)
    if np.any(valid):
        samples = pixels[valid]
        cones = samples[:, :3] @ linear.linear_to_cones.T
        encoded = encode_cones(cones, constants=(tone.fl, tone.aw))
        points = np.concatenate((encoded.ja[..., None], encoded.q[..., 1:]), axis=-1)
        output[valid, :3] = tone.forward(points)
        output[valid, 3] = samples[:, 3]
    output.setflags(write=False)
    return output


def histogram(appearance, tone):
    """Bin alpha-weighted lightness from pre-Stage-3 appearance pixels."""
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


def analyze(rgba, linear, tone):
    """Bin alpha-weighted lightness after Linear and Stage 2."""
    appearance = stage2_appearance(rgba, linear, tone)
    return histogram(appearance, tone)
