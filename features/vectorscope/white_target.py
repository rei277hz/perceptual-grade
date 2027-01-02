"""Select the scene-linear samples steered by a manual source-white drag."""

from concurrent.futures import CancelledError
from dataclasses import dataclass

import numpy as np


_MAX_SAMPLES = 256
_GRAY_EDGE_POWER = 8
_CHI_SQUARE_95 = 5.991464547107979
_EDGE_SIGNAL_FRACTION = 0.03
_EDGE_OUTLIER_MULTIPLE = 2.0
_EDGE_OUTLIER_PERCENTILE = 90


@dataclass(frozen=True, eq=False)
class WhiteTarget:
    """Read-only observed source RGB rows and their normalized weights."""

    rgb: np.ndarray
    weights: np.ndarray


def _freeze(rgb, weights):
    rgb = rgb.copy()
    weights = weights / weights.sum()
    rgb.setflags(write=False)
    weights.setflags(write=False)
    return WhiteTarget(rgb, weights)


def _checkpoint(cancel):
    if cancel is not None and cancel.is_set():
        raise CancelledError()


def _representatives(rgb, weights, limit, cancel):
    """Stratify observed colors by mass, independently of spatial tiling."""
    if len(weights) <= limit:
        return rgb, weights
    if np.all(rgb == rgb[0]):
        return rgb[:1], np.array((weights.sum(),))
    _checkpoint(cancel)
    order = np.lexsort((rgb[:, 2], rgb[:, 1], rgb[:, 0]))
    _checkpoint(cancel)
    rgb, weights = rgb[order], weights[order]
    starts = np.r_[0, np.flatnonzero(np.any(rgb[1:] != rgb[:-1], axis=1)) + 1]
    rgb = rgb[starts]
    weights = np.add.reduceat(weights, starts)
    if len(weights) <= limit:
        return rgb, weights
    cumulative = np.cumsum(weights)
    stratum_mass = cumulative[-1] / limit
    midpoints = (np.arange(limit) + 0.5) * stratum_mass
    indices = np.searchsorted(cumulative, midpoints)
    indices, counts = np.unique(indices, return_counts=True)
    return rgb[indices], counts * stratum_mass


def _mean_and_covariance(values, weights):
    """Return the weighted mean and estimated covariance of that mean."""
    weights = weights / weights.max()
    weights /= weights.sum()
    inverse_count = float(weights @ weights)
    if inverse_count > 1 / 3 + 1e-15:
        return None
    mean = weights @ values
    centered = values - mean
    covariance = (centered * weights[:, None]).T @ centered
    # Kish effective count and the finite-sample correction for the mean.
    return mean, covariance * (inverse_count / (1 - inverse_count))


def _gray_edge(rgb, alpha, transform, cancel):
    values = np.abs(rgb[alpha > 0.0])
    positive = values[values > 0.0]
    if not positive.size:
        return None

    # Use 3% of the 99th percentile of nonzero channel magnitudes as the
    # relative signal floor. Population percentiles give each opaque or
    # partially covered observation one vote in the cutoffs. Pooling below
    # weights each surviving edge by its lower endpoint alpha.
    maximum = positive.max()
    signal = np.percentile(positive / maximum, 99)
    _checkpoint(cancel)
    normalized = rgb / maximum
    delta = np.abs(np.concatenate((
        (normalized[:, 1:] - normalized[:, :-1]).reshape(-1, 3),
        (normalized[1:] - normalized[:-1]).reshape(-1, 3),
    )))
    support = np.concatenate((
        np.minimum(alpha[:, 1:], alpha[:, :-1]).ravel(),
        np.minimum(alpha[1:], alpha[:-1]).ravel(),
    ))
    amplitude = delta.max(axis=1)
    _checkpoint(cancel)
    measurable = (support > 0.0) & (amplitude > signal * _EDGE_SIGNAL_FRACTION)
    if not np.any(measurable):
        return None
    delta, support, amplitude = delta[measurable], support[measurable], amplitude[measurable]

    # L8 pooling emphasizes coherent edges. Reject the isolated upper tail
    # beyond twice the 90th-percentile amplitude, where a few HDR or object
    # discontinuities could otherwise dominate even after energy clipping.
    cap = np.percentile(amplitude, _EDGE_OUTLIER_PERCENTILE)
    _checkpoint(cancel)
    evidence = amplitude <= _EDGE_OUTLIER_MULTIPLE * cap
    delta, support, amplitude = delta[evidence], support[evidence], amplitude[evidence]
    if not amplitude.size:
        return None
    channel_energy = (delta / amplitude[:, None]) ** _GRAY_EDGE_POWER
    _checkpoint(cancel)
    energy = channel_energy.sum(axis=1)
    weights = support * energy * (amplitude / amplitude.max()) ** _GRAY_EDGE_POWER
    evidence = weights > 0.0
    if not np.any(evidence):
        return None
    moments = _mean_and_covariance(
        (channel_energy / energy[:, None])[evidence], weights[evidence],
    )
    if moments is None:
        return None
    pooled, covariance = moments

    root = pooled ** (1 / _GRAY_EDGE_POWER)
    corrected = transform @ root
    total = corrected.sum()
    if (not np.isfinite(corrected).all() or not np.isfinite(total)
            or total <= 1e-12 * np.max(np.abs(corrected))):
        return None
    point = corrected[[0, 2]] / total
    if not np.isfinite(point).all():
        return None
    # Delta method for the eighth root, then corrected R/sum and B/sum.
    # A channel with zero pooled energy also has zero sample variance.
    derivative = np.divide(root, _GRAY_EDGE_POWER * pooled, out=np.zeros_like(root),
                           where=pooled > 0.0)
    jacobian = (transform[[0, 2]] - point[:, None] * transform.sum(axis=0)) / total
    with np.errstate(over="ignore", invalid="ignore"):
        jacobian *= derivative
        uncertainty = jacobian @ covariance @ jacobian.T
    if not np.isfinite(uncertainty).all():
        return None
    return point, uncertainty


def _density_peaks(mass):
    """Return local maxima in descending density, with row-major ties."""
    padded = np.pad(mass, 1)
    height, width = mass.shape
    peak = mass > 0.0
    for row in range(3):
        for column in range(3):
            if (row, column) != (1, 1):
                peak &= mass >= padded[row:row + height, column:column + width]
    bins = np.flatnonzero(peak)
    order = np.argsort(-mass.ravel()[bins], kind="stable")
    return bins[order]


def _neutral_cluster(rgb, weights, corrected, bins, mass, kernel, normalization,
                     guide, cancel):
    point, edge_covariance = guide
    totals = corrected.sum(axis=1)
    # Unit chromaticity separates a dark color from a neutral at the same
    # displayed CbCr location. Omit near-canceling signed values as evidence.
    supported = np.isfinite(totals) & (totals > 1e-12 * np.max(np.abs(corrected), axis=1))
    if not np.any(supported):
        return None
    chromaticity = corrected[supported][:, [0, 2]] / totals[supported, None]
    rgb, weights, bins = rgb[supported], weights[supported], bins[supported]
    size = len(mass)
    radius = len(kernel) // 2
    _checkpoint(cancel)
    order = np.argsort(bins, kind="stable")
    _checkpoint(cancel)
    offsets = np.searchsorted(bins[order], np.arange(size * size + 1))
    rows, columns = np.divmod(bins, size)

    for peak in _density_peaks(mass):
        _checkpoint(cancel)
        row, column = divmod(peak, size)
        first_column, last_column = max(0, column - radius), min(size, column + radius + 1)
        members = np.concatenate([
            order[offsets[nearby * size + first_column]:offsets[nearby * size + last_column]]
            for nearby in range(max(0, row - radius), min(size, row + radius + 1))
        ])
        if len(members) < 3:
            continue

        # Match the plot's separable, edge-normalized Gaussian contribution.
        member_rows, member_columns = rows[members], columns[members]
        row_weight = kernel[member_rows - row + radius] / normalization[member_rows]
        column_weight = kernel[member_columns - column + radius] / normalization[member_columns]
        contribution = weights[members] * row_weight * column_weight
        moments = _mean_and_covariance(chromaticity[members], contribution)
        if moments is None:
            continue
        mean, cluster_covariance = moments

        # Both estimates contribute uncertainty. The two-dimensional 95%
        # ellipse has a one-part-per-million standard error floor in each
        # direction, including directions with exactly zero variance.
        combined = edge_covariance + cluster_covariance
        if not np.isfinite(combined).all():
            continue
        variances, axes = np.linalg.eigh(combined)
        residual = axes.T @ (mean - point)
        distance = np.sum(residual ** 2 / np.maximum(variances, 1e-12))
        if distance <= _CHI_SQUARE_95:
            selected, selected_weights = _representatives(rgb[members], contribution, _MAX_SAMPLES, cancel)
            return _freeze(selected, selected_weights)
    return None


def _gray_world(rgb, alpha, visible, cancel):
    usable = alpha > 0.0
    black = usable & ~np.any(rgb != 0.0, axis=-1)
    color = usable & ~black
    visible_color = visible & color
    if not np.any(visible_color):
        return None

    # A Gray-World fallback uses whole-image alpha weights. Collapse exact
    # black to one row to preserve its mass, and retain one visible nonblack
    # row so stratification cannot drop a small responsive feature.
    reference_indices = np.flatnonzero(visible_color)
    reference = reference_indices[np.argmax(alpha.ravel()[reference_indices])]
    rows = rgb.reshape(-1, 3)
    flat_alpha = alpha.ravel()
    color.flat[reference] = False
    representatives = [rows[reference:reference + 1]]
    weights = [flat_alpha[reference:reference + 1]]
    if np.any(black):
        representatives.append(rgb[black][:1])
        weights.append(np.array([alpha[black].sum()]))
    other_rgb, other_weights = _representatives(
        rgb[color], alpha[color], _MAX_SAMPLES - len(representatives), cancel,
    )
    return _freeze(np.concatenate((*representatives, other_rgb)),
                   np.concatenate((*weights, other_weights)))


def select(rgba, corrected, visible, bins, mass, kernel, normalization, transform, *,
           sources=None, cancel=None):
    """Prefer the densest supported Gray-Edge cluster, then use Gray-World."""
    _checkpoint(cancel)
    rgb = rgba[..., :3]
    valid = np.isfinite(rgba).all(axis=-1) & (rgba[..., 3] > 0)
    alpha = np.where(valid, np.minimum(rgba[..., 3], 1.0), 0.0)
    _checkpoint(cancel)
    guide = _gray_edge(np.where(valid[..., None], rgb, 0.0), alpha, transform, cancel)
    _checkpoint(cancel)
    if sources is not None:
        rgb = sources[..., :3]
    if guide is not None:
        target = _neutral_cluster(
            rgb[visible], alpha[visible], corrected[visible], bins, mass, kernel,
            normalization, guide, cancel,
        )
        if target is not None:
            return target
    _checkpoint(cancel)
    return _gray_world(rgb, alpha, visible, cancel)
