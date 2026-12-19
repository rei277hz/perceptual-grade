"""Native CIE 1931 xy coverage of the selected Grade's output."""

from dataclasses import dataclass

import numpy as np

from ...color_core import linear as color_linear
from . import analysis


X_MAX = .8
Y_MAX = .9
_WIDTH = analysis.SIZE
_HEIGHT = round(_WIDTH * Y_MAX / X_MAX)

# CIE 1931 2° standard observer, xy rounded to four decimals. Samples run
# from 380 to 700 nm in 5 nm steps. The renderer adds the line of purples.
# CIE, 2019, https://doi.org/10.25039/CIE.DS.xvudnb9b
SPECTRAL_LOCUS = (
    (.1741, .0050), (.1740, .0050), (.1738, .0049), (.1736, .0049),
    (.1733, .0048), (.1730, .0048), (.1726, .0048), (.1721, .0048),
    (.1714, .0051), (.1703, .0058), (.1689, .0069), (.1669, .0086),
    (.1644, .0109), (.1611, .0138), (.1566, .0177), (.1510, .0227),
    (.1440, .0297), (.1355, .0399), (.1241, .0578), (.1096, .0868),
    (.0913, .1327), (.0687, .2007), (.0454, .2950), (.0235, .4127),
    (.0082, .5384), (.0039, .6548), (.0139, .7502), (.0389, .8120),
    (.0743, .8338), (.1142, .8262), (.1547, .8059), (.1929, .7816),
    (.2296, .7543), (.2658, .7243), (.3016, .6923), (.3374, .6588),
    (.3731, .6245), (.4087, .5896), (.4441, .5547), (.4788, .5202),
    (.5125, .4866), (.5448, .4544), (.5752, .4242), (.6029, .3965),
    (.6270, .3725), (.6482, .3514), (.6658, .3340), (.6801, .3197),
    (.6915, .3083), (.7006, .2993), (.7079, .2920), (.7140, .2859),
    (.7190, .2809), (.7230, .2770), (.7260, .2740), (.7283, .2717),
    (.7300, .2700), (.7311, .2689), (.7320, .2680), (.7327, .2673),
    (.7334, .2666), (.7340, .2660), (.7344, .2656), (.7346, .2654),
    (.7347, .2653),
)


@dataclass(frozen=True, eq=False)
class OutputScope:
    rgba: np.ndarray
    outside: int


def analyze(rgba, space, mask=None):
    """Plot native chromaticities. Adapt to Rec.709 only for density tint."""
    pixels = np.asarray(rgba, dtype=np.float64)
    if pixels.ndim != 3 or pixels.shape[-1] != 4 or min(pixels.shape[:2]) < 1:
        raise ValueError("Output scope input must be a nonempty RGBA image")
    visible = np.isfinite(pixels).all(axis=-1) & (pixels[..., 3] > 0.)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != visible.shape:
            raise ValueError("Output scope clip mask must match the RGBA image")
        visible &= mask
    samples = pixels[visible]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        xyz = samples[:, :3] @ np.asarray(color_linear.rgb_to_xyz(space)).T
        total = xyz.sum(axis=1)
        xy = xyz[:, :2] / total[:, None]
    defined = np.isfinite(total) & (total != 0.) & np.isfinite(xy).all(axis=1)
    inside = defined & (xy >= 0.).all(axis=1) & (xy <= (X_MAX, Y_MAX)).all(axis=1)
    outside = int(np.count_nonzero(defined & ~inside))
    columns, rows = (xy[inside] * (_WIDTH / X_MAX, _HEIGHT / Y_MAX)).astype(np.intp).T
    bins = np.minimum(rows, _HEIGHT - 1) * _WIDTH + np.minimum(columns, _WIDTH - 1)
    weights = np.clip(samples[inside, 3], 0., 1.)
    code = analysis.rec709_code(samples[inside, :3] @ analysis.linear_to_rec709(space).T)
    mass, energy = analysis.bin_colors(bins, (_HEIGHT, _WIDTH), weights, code)
    return OutputScope(analysis.trace_rgba(*analysis.splat_components(mass, energy)), outside)
