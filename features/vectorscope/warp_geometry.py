"""Handle and contour geometry on the compressed modCAM16 saturation disk."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from ...kernel.prepare import adaptance_displacement, saturation_position, saturation_value
from ...kernel.settings import SATURATION_AXIS_SCALE
from ...kernel.warp6 import ANCHOR_DEGREES, FIELD_RANGES, apply_state, project, project_pair
from .appearance_scope import saturation_coordinates
from .geometry import tone_model


# Keep the target tied to the shared chart equation as it evolves.
_REFERENCE_RAW_SATURATION = .75 * saturation_value(.9)
_REFERENCE_SATURATION = float(saturation_position(_REFERENCE_RAW_SATURATION))
_PERPENDICULAR_HALF_LENGTH = .2 * _REFERENCE_SATURATION
_ANGLES = np.deg2rad(ANCHOR_DEGREES)
# Screen x=-b and y=+a rotates each radial unit vector by 90 degrees.
_REFERENCE = _REFERENCE_SATURATION * np.column_stack((-np.sin(_ANGLES), np.cos(_ANGLES)))
_REFERENCE.setflags(write=False)


def _contour_rays():
    levels = saturation_value((.2, .4, .6, .8, .95))
    angle = np.linspace(0., 2. * math.pi, 97)
    rays = np.ones((len(levels), len(angle), 3))
    rays[..., 1] = levels[:, None] * np.cos(angle)
    rays[..., 2] = levels[:, None] * np.sin(angle)
    return rays


_CONTOUR_RAYS = _contour_rays()


@dataclass(frozen=True, eq=False)
class WarpWeb:
    corners: np.ndarray
    perpendicular_segments: np.ndarray
    centers: np.ndarray
    spokes: np.ndarray
    contours: tuple[np.ndarray, ...]
    edges: np.ndarray
    reference: np.ndarray


def radial_point(warp, index):
    """Project the radial guide tip. Exposure scales J and a/b equally."""
    if type(index) is not int or index not in range(6):
        raise ValueError("Warp anchor index must be an integer from 0 through 5")
    return np.array(_spoke_point(index, warp.radial_spread[index], warp.radial_hue_offset[index]))


def _spoke_point(index, spread, hue):
    angle = math.radians(ANCHOR_DEGREES[index] + hue)
    saturation = _REFERENCE_RAW_SATURATION * (1. + .01 * spread)
    radius = saturation / math.hypot(SATURATION_AXIS_SCALE, saturation)
    return -radius * math.sin(angle), radius * math.cos(angle)


def _perpendicular_offset(warp, index):
    angle = math.radians(ANCHOR_DEGREES[index] + warp.perpendicular_hue_offset[index])
    length = _PERPENDICULAR_HALF_LENGTH * (1. + .01 * warp.perpendicular_spread[index])
    return -length * np.array((math.cos(angle), math.sin(angle)))


def perpendicular_point(warp, index, side):
    """Return the diamond on the negative or positive side (-1 or +1)."""
    return .5 * radial_point(warp, index) + side * _perpendicular_offset(warp, index)


@lru_cache(maxsize=16)
def web(warp, adaptance, tone, tone_index):
    """Return read-only geometry for S/M/W/H, or the All view with no contours."""
    if tone_index is not None and (
            type(tone_index) is not int or tone_index not in range(4)):
        raise ValueError("tone_index must be an integer from 0 through 3 or None")
    heights = 100. * tone_model(tone).target[1:]
    corners = np.array([radial_point(warp, i) for i in range(6)])
    midpoints = .5 * corners
    offsets = np.array([_perpendicular_offset(warp, i) for i in range(6)])
    perpendicular_segments = np.stack((midpoints - offsets, midpoints + offsets), axis=1)
    centers = saturation_coordinates(heights, adaptance.targets)
    spokes = np.stack((np.zeros_like(corners), corners), axis=1)
    edges = np.stack((corners, np.roll(corners, -1, axis=0)), axis=1)
    contours = ()
    if tone_index is not None:
        # Tone multiplies J and a/b by the same gain. Each ray therefore has
        # exactly this opponent/J ratio at the selected post-Tone height.
        height = heights[tone_index]
        warped = apply_state(_CONTOUR_RAYS, warp)
        ab = warped[..., 1:] * (height / warped[..., :1])
        target = np.asarray(adaptance.targets[tone_index])
        if np.any(target):
            ab = adaptance_displacement(ab, target, height * adaptance.half_influence_saturation)
        contour_points = saturation_coordinates(height, ab)
        contour_points.setflags(write=False)
        contours = tuple(contour_points)
    for array in (corners, perpendicular_segments, centers, spokes, edges):
        array.setflags(write=False)
    return WarpWeb(corners, perpendicular_segments, centers, spokes, contours, edges, _REFERENCE)


def _opponent_direction(point):
    x, y = point
    radius = math.hypot(x, y)
    if radius == 0.:
        return 0., np.zeros(2)
    saturation = saturation_value(min(radius, np.nextafter(1., 0.)))
    return saturation, np.array((y, -x)) / radius


def radial_values(warp, index, point):
    saturation, direction = _opponent_direction(point)
    spread = 100. * (saturation / _REFERENCE_RAW_SATURATION - 1.)
    offset = warp.radial_hue_offset[index]
    if saturation > 0.:
        angle = math.degrees(math.atan2(direction[1], direction[0]))
        offset = (angle - ANCHOR_DEGREES[index] + 180.) % 360. - 180.
    return float(np.clip(spread, *FIELD_RANGES["radial_spread"])), offset


def _tangent_values(index, point, side, spread, hue, start_offset):
    x, y = _spoke_point(index, spread, hue)
    dx = side * (point[0] - .5 * x)
    dy = side * (point[1] - .5 * y)
    distance = math.hypot(dx, dy)
    # A screen-to-chart round trip can put the midpoint a few ulps off zero.
    if distance <= 4. * math.ulp(1.):
        return -100., start_offset
    angle = math.degrees(math.atan2(-dy, -dx)) - ANCHOR_DEGREES[index]
    return 100. * (distance / _PERPENDICULAR_HALF_LENGTH - 1.), (angle + 180.) % 360. - 180.


def project_handle(warp, index, point, side):
    """Solve the grabbed diamond or radial tip against its gesture-start Warp."""
    point = np.asarray(point, dtype=np.float64)
    if point.shape != (2,) or not np.isfinite(point).all() or side not in (-1, 1, None):
        raise ValueError("Warp handles require a finite chart point and valid side")
    target_for_spoke = None
    if side is None:
        if np.array_equal(point, radial_point(warp, index)):
            return warp
        fields = ("radial_spread", "radial_hue_offset")
        requested = radial_values(warp, index, point)
    else:
        if np.array_equal(point, perpendicular_point(warp, index, side)):
            return warp
        fields = ("perpendicular_spread", "perpendicular_hue_offset")

        def target_for_spoke(spread, hue):
            return _tangent_values(index, point, side, spread, hue, warp.perpendicular_hue_offset[index])

        requested = target_for_spoke(warp.radial_spread[index], warp.radial_hue_offset[index])

    # Converting a straight drag to polar coordinates can add a few ulps
    # to the hue. Keep the original orientation even at the spread limit.
    hue_delta = math.remainder(requested[1] - warp.field(fields[1])[index], 360.)
    if side is None and abs(hue_delta) <= 8. * math.ulp(360.):
        return project(warp, active_index=index, active_field=fields[0], requested=requested[0])
    return project_pair(warp, active_index=index,
                        active_fields=fields,
                        requested=requested, target_for_spoke=target_for_spoke)


def center_values(index, point, *, tone):
    """Convert a chart point back to the selected tone's raw Adaptance a/b."""
    height = 100. * tone_model(tone).target[index + 1]
    saturation, direction = _opponent_direction(point)
    # At the RNA box boundary preserve the hue of the pointer.
    extent = max(abs(direction))
    distance = min(saturation * height, 100. / extent) if extent else 0.
    return tuple(direction * distance)


def handle_at(rect, warp, tone_index, point, scale, *, adaptance, tone):
    x, y, width, height = rect
    origin = np.array((x + width / 2., y + height / 2.))
    extent = np.array((width / 2., height / 2.))
    geometry = web(warp, adaptance, tone, tone_index)
    handles = []
    if tone_index is not None:
        handles.append(("center", tone_index, None, geometry.centers[tone_index]))
    handles.extend(("radial", index, None, value) for index, value in enumerate(geometry.corners))
    for index, segment in enumerate(geometry.perpendicular_segments):
        handles.extend(("perpendicular", index, side, value)
                       for side, value in zip((-1, 1), segment, strict=True))
    distance, family, index, side = min(
        ((math.dist(point, origin + extent * value), family, index, side)
         for family, index, side, value in handles), key=lambda hit: hit[0],
    )
    return (family, index, side) if distance <= 8. * scale else None
