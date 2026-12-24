"""Handle geometry on the compressed modCAM16 saturation disk."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from ...kernel.prepare import saturation_position, saturation_value
from ...kernel.settings import SATURATION_AXIS_SCALE
from ...kernel.warp6 import ANCHOR_DEGREES, FIELD_RANGES, project, project_pair
from .appearance_scope import saturation_coordinates
from ...kernel.a02_spec import TONING_J


# Keep the target tied to the shared chart equation as it evolves.
_REFERENCE_RAW_SATURATION = .75 * saturation_value(.9)
_REFERENCE_SATURATION = float(saturation_position(_REFERENCE_RAW_SATURATION))
_ANGLES = np.deg2rad(ANCHOR_DEGREES)
# Screen x=-b and y=+a rotates each radial unit vector by 90 degrees.
_REFERENCE = _REFERENCE_SATURATION * np.column_stack((-np.sin(_ANGLES), np.cos(_ANGLES)))
_REFERENCE.setflags(write=False)


@dataclass(frozen=True, eq=False)
class WarpWeb:
    corners: np.ndarray
    midpoints: np.ndarray
    centers: np.ndarray
    spokes: np.ndarray
    edges: np.ndarray
    reference: np.ndarray


def radial_point(warp, index):
    """Project the radial guide tip. Exposure scales J and a/b equally."""
    if type(index) is not int or index not in range(6):
        raise ValueError("Warp anchor index must be an integer from 0 through 5")
    return np.array(_spoke_point(index, warp.radial_density[index], warp.radial_hue_offset[index]))


def _spoke_point(index, spread, hue):
    angle = math.radians(ANCHOR_DEGREES[index] + hue)
    saturation = _REFERENCE_RAW_SATURATION * (1. + .01 * spread)
    radius = saturation / math.hypot(SATURATION_AXIS_SCALE, saturation)
    return -radius * math.sin(angle), radius * math.cos(angle)


def _interval(warp, index):
    other = (index + 1) % 6
    angle = ANCHOR_DEGREES[index] + warp.radial_hue_offset[index]
    gap = (60. + warp.radial_hue_offset[other] - warp.radial_hue_offset[index]) % 360.
    gain = math.sqrt((1. + .01 * warp.radial_density[index])
                     * (1. + .01 * warp.radial_density[other]))
    return angle, gap, gain


def midpoint_point(warp, index):
    angle, gap, gain = _interval(warp, index)
    angle += gap * (.5 + .005 * warp.midpoint_hue[index])
    gain *= 2. ** warp.midpoint_density[index]
    return np.array(_spoke_point(index, 100. * (gain - 1.), angle - ANCHOR_DEGREES[index]))


@lru_cache(maxsize=16)
def web(warp, toning):
    """The five Toning centers use fixed destinations independent of Tone inputs."""
    corners = np.array([radial_point(warp, i) for i in range(6)])
    midpoints = np.array([midpoint_point(warp, i) for i in range(6)])
    centers = saturation_coordinates(np.asarray(TONING_J), toning.targets)
    spokes = np.stack((np.zeros_like(corners), corners), axis=1)
    path = np.stack((corners, midpoints), axis=1).reshape(-1, 2)
    edges = np.stack((path, np.roll(path, -1, axis=0)), axis=1)
    for array in (corners, midpoints, centers, spokes, edges):
        array.setflags(write=False)
    return WarpWeb(corners, midpoints, centers, spokes, edges, _REFERENCE)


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
    return float(np.clip(spread, *FIELD_RANGES["radial_density"])), offset


def project_handle(warp, index, point, *, midpoint=False):
    """Project a pointer onto a primary or the interval between two primaries."""
    point = np.asarray(point, dtype=np.float64)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("Warp handles require a finite chart point")
    if np.array_equal(point, (midpoint_point if midpoint else radial_point)(warp, index)):
        return warp
    if midpoint:
        fields = ("midpoint_density", "midpoint_hue")
        angle, gap, gain = _interval(warp, index)
        saturation, direction = _opponent_direction(point)
        density, hue = -1., warp.midpoint_hue[index]
        if saturation > 0.:
            density = math.log2(saturation / (_REFERENCE_RAW_SATURATION * gain))
            pointer = math.degrees(math.atan2(direction[1], direction[0]))
            hue = 200. * math.remainder(pointer - angle - .5 * gap, 360.) / gap
        requested = (density, hue)
    else:
        fields = ("radial_density", "radial_hue_offset")
        requested = radial_values(warp, index, point)
    if abs(requested[1] - warp.field(fields[1])[index]) <= 8. * math.ulp(360.):
        return project(warp, active_index=index, active_field=fields[0], requested=requested[0])
    return project_pair(warp, active_index=index, active_fields=fields, requested=requested)


def center_values(index, point):
    """Convert a chart point to the selected Toning pair."""
    height = TONING_J[index]
    saturation, direction = _opponent_direction(point)
    # At the RNA box boundary preserve the hue of the pointer.
    extent = max(abs(direction))
    distance = min(saturation * height, 100. / extent) if extent else 0.
    return tuple(direction * distance)


def handle_at(rect, warp, tone_index, point, scale, *, toning):
    if tone_index is not None and (
            type(tone_index) is not int or tone_index not in range(5)):
        raise ValueError("tone_index must be an integer from 0 through 4 or None")
    x, y, width, height = rect
    origin = np.array((x + width / 2., y + height / 2.))
    extent = np.array((width / 2., height / 2.))
    geometry = web(warp, toning)
    handles = []
    if tone_index is not None:
        handles.append(("center", tone_index, geometry.centers[tone_index]))
    handles.extend(("radial", index, value) for index, value in enumerate(geometry.corners))
    handles.extend(("midpoint", index, value) for index, value in enumerate(geometry.midpoints))
    distance, family, index = min(
        ((math.dist(point, origin + extent * value), family, index)
         for family, index, value in handles), key=lambda hit: hit[0],
    )
    return (family, index) if distance <= 8. * scale else None
