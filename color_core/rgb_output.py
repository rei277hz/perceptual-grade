"""Forward gamut compression on linear RGB channel deficits."""
import numpy as np


def compress_rgb(rgb, thresholds, limits, roll_off):
    """Return nonnegative RGB, preserving a positive peak without an upper cap.

    Columns of thresholds and limits are Cyan, Magenta, Yellow respectively.
    Callers validate controls when constructing their immutable settings.
    """
    values = np.asarray(rgb, dtype=np.float64)
    if values.shape[-1:] != (3,) or not np.isfinite(values).all():
        raise ValueError("Output requires finite linear RGB triples")
    peak = np.max(values, axis=-1, keepdims=True)
    width = 1. - np.asarray(thresholds)
    reach = np.asarray(limits) - 1.
    result = np.maximum(values, 0.)
    # Test endpoints before division, including for a tiny positive peak.
    active = ((peak > 0.) & (reach > 0.) & (width > 0.)
              & (values < peak * width) & (values > -peak * reach))
    if not np.any(active):
        return result
    w = np.where(active, width, 1.)
    excess = w - np.divide(values, peak, out=np.zeros_like(values), where=active)
    curve = 1. - (w / (w + reach)) ** roll_off
    shoulder = excess / (1. + curve * (excess / w) ** roll_off) ** (1. / roll_off)
    return np.where(active, np.maximum(result, peak * (w - shoulder)), result)
