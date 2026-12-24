"""Apply the consuming node's Output once to signed working-space RGBA."""
import numpy as np

from .settings import OutputSettings


def _pixels(rgba):
    values = np.asarray(rgba, dtype=np.float64)
    if values.shape[-1:] != (4,) or not np.isfinite(values).all():
        raise ValueError("Output requires finite RGBA pixels")
    return values


def inspect_output_rgb(rgba, settings=OutputSettings()):
    """Compare against the configured mapping even when limiting is disabled."""
    opened = _pixels(rgba)
    mapped = opened.copy()
    rgb = opened[..., :3]
    peak = np.maximum(np.max(rgb, axis=-1, keepdims=True), 0.)
    width = 1. - np.array((settings.cyan_threshold, settings.magenta_threshold, settings.yellow_threshold))
    reach = settings.shared_limit - 1.
    hard = np.maximum(rgb, 0.)
    if reach == 0.:
        mapped[..., :3] = hard
    else:
        join = .5 * width * reach / (width + reach)
        active = (rgb > -peak*reach) & (rgb < peak*width) & (width > 0.)
        x = np.where(active, rgb, 0.) / np.where(peak > 0., peak, 1.)
        t = np.where(x < 0., 1. + x/reach, 1. - x/np.where(width > 0., width, 1.))
        mapped[..., :3] = np.where(active, hard + peak*(join*t*t), hard)
    return opened, mapped, np.any(mapped[..., :3] != opened[..., :3], axis=-1)


def output_rgb(rgba, settings=OutputSettings()):
    if not settings.limit_to_gamut:
        return _pixels(rgba)
    return inspect_output_rgb(rgba, settings)[1]
