"""Apply the consuming node's Output once to signed working-space RGBA."""
import numpy as np

from ..color_core.rgb_output import compress_rgb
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
    mapped[..., :3] = compress_rgb(
        opened[..., :3],
        (settings.cyan_threshold, settings.magenta_threshold, settings.yellow_threshold),
        (settings.cyan_limit, settings.magenta_limit, settings.yellow_limit),
        settings.roll_off,
    )
    return opened, mapped, np.any(mapped[..., :3] != opened[..., :3], axis=-1)


def output_rgb(rgba, settings=OutputSettings()):
    if not settings.limit_to_gamut:
        return _pixels(rgba)
    return inspect_output_rgb(rgba, settings)[1]
