"""Fixed fitted-inverse lookup shared by native node and parameter builders."""

from functools import lru_cache

import numpy as np

from .layouts import ADAPTANCE_LOOKUP_CELLS


NUMERATOR = (
    (0.0660099495931808, 0.07066128992154513, 0.2687849865579282,
     -0.3488768007381593, -0.6742038716866061, 0.043308049927291314,
     0.10476937901821248),
    (0.02390251438198082, -0.06388643063829716, -0.14154542815507368,
     -0.261090286355257, -0.2229834974809911, 0.014130689972232435,
     0.029600663997428445),
    (-0.008515774938789078, -0.04585316979594023, -0.06144744942169156,
     -0.014691321220921427, 0.015085436745979841, -0.010303191231916031,
     -0.016022571832033705),
    (-0.00041059393555684803, 0.003196681764460878, 0.013323298149056154,
     0.005434426939639782, -0.014460213950879375, -0.0033550480832023055,
     0.007164852416304157),
)
DENOMINATOR = (
    (0.05151740740221211, 0.14216236075848815, 0.6939050635090053,
     0.6507862467982515, 1.6143598883678496),
    (0.0422613648255889, 0.07928854181099848, 0.2921013774258958,
     0.21269872642051502, 0.3933620157329094),
    (0.007410699780579233, 0.002700838826614857, -0.027673280367566,
     -0.052389155978450064, -0.0034236111629679655),
)

CELLS = ADAPTANCE_LOOKUP_CELLS


def _polynomial(coefficients, x, y):
    value = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y)), dtype=np.float64)
    for row in reversed(coefficients):
        horizontal = row[-1]
        for coefficient in reversed(row[:-1]):
            horizontal = horizontal * y + coefficient
        value = value * x + horizontal
    return value


def rho(b, p):
    """Evaluate the authoritative fitted correction in its normalized domain."""
    x = np.clip(3. * np.asarray(b, dtype=np.float64) - 1., -1., 1.)
    y = np.clip(2. * np.asarray(p, dtype=np.float64) - 1., -1., 1.)
    return 1. + np.asarray(p) * (1. - np.asarray(p)) * (
        _polynomial(NUMERATOR, x, y) / _polynomial(DENOMINATOR, x, y)
    )


@lru_cache(maxsize=1)
def grid():
    """Return immutable rho samples over b in [0, 2/3] and p in [0, 1]."""
    b = np.linspace(0., 2. / 3., CELLS + 1)
    p = np.linspace(0., 1., CELLS + 1)
    values = np.asarray(rho(b[None, :], p[:, None]), dtype=np.float32)
    values.setflags(write=False)
    return values


@lru_cache(maxsize=1)
def rgba_grid():
    """Return the same rho field in a directly bilinear-sampled RGBA image."""
    values = grid()
    pixels = np.zeros((*values.shape, 4), dtype=np.float32)
    pixels[..., 0] = values
    pixels[..., 3] = 1.
    pixels.setflags(write=False)
    return pixels
