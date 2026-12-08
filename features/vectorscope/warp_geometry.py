"""Handle and contour geometry on the compressed modCAM16 saturation disk."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np

from ...kernel.prepare import adaptance_displacement, saturation_position, saturation_value
from ...kernel.warp6 import ANCHOR_DEGREES, FIELD_RANGES, anchor_matrix, apply_state
from .appearance_scope import saturation_coordinates
from .geometry import tone_model


# Keep the target tied to the shared chart equation as it evolves.
_REFERENCE_RAW_SATURATION = .75 * saturation_value(.9)
_REFERENCE_SATURATION = float(saturation_position(_REFERENCE_RAW_SATURATION))
_ANGLES = np.deg2rad(ANCHOR_DEGREES)
_RADIAL_AXES = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))
_TANGENT_AXES = np.column_stack((-np.sin(_ANGLES), np.cos(_ANGLES)))
# Screen x=-b and y=+a rotates each radial unit vector by 90 degrees.
_REFERENCE = _REFERENCE_SATURATION * _TANGENT_AXES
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
    tangents: np.ndarray
    centers: np.ndarray
    spokes: np.ndarray
    contours: tuple[np.ndarray, ...]
    edges: np.ndarray
    reference: np.ndarray


def warp_point(warp, index, family):
    """Project one Warp matrix axis. Exposure scales J and a/b equally."""
    if type(index) is not int or index not in range(6):
        raise ValueError("Warp anchor index must be an integer from 0 through 5")
    if family not in ("radial", "perpendicular"):
        raise ValueError("Warp family must be radial or perpendicular")
    axis = (_RADIAL_AXES if family == "radial" else _TANGENT_AXES)[index]
    return saturation_coordinates(1., _REFERENCE_RAW_SATURATION * (anchor_matrix(warp, index) @ axis))


@lru_cache(maxsize=16)
def web(warp, adaptance, tone, tone_index):
    """Return read-only geometry for S/M/W/H, or the All view with no contours."""
    if tone_index is not None and (
            type(tone_index) is not int or tone_index not in range(4)):
        raise ValueError("tone_index must be an integer from 0 through 3 or None")
    heights = 100. * tone_model(tone).target[1:]
    corners = np.array([warp_point(warp, i, "radial") for i in range(6)])
    tangents = np.array([warp_point(warp, i, "perpendicular") for i in range(6)])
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
            ab = adaptance_displacement(ab, target, height * adaptance.half_saturation)
        contour_points = saturation_coordinates(height, ab)
        contour_points.setflags(write=False)
        contours = tuple(contour_points)
    for array in (corners, tangents, centers, spokes, edges):
        array.setflags(write=False)
    return WarpWeb(corners, tangents, centers, spokes, contours, edges, _REFERENCE)


def _opponent_direction(point):
    x, y = point
    radius = math.hypot(x, y)
    if radius == 0.:
        return 0., np.zeros(2)
    saturation = saturation_value(min(radius, np.nextafter(1., 0.)))
    return saturation, np.array((y, -x)) / radius


def _anchor_values(warp, index, point, family):
    saturation, direction = _opponent_direction(point)
    spread = 100. * (saturation / _REFERENCE_RAW_SATURATION - 1.)
    hue_field = family + "_hue_offset"
    offset = warp.field(hue_field)[index]
    if saturation > 0.:
        base = ANCHOR_DEGREES[index] + (90. if family == "perpendicular" else 0.)
        angle = math.degrees(math.atan2(direction[1], direction[0]))
        offset = (angle - base + 180.) % 360. - 180.
    return (float(np.clip(spread, *FIELD_RANGES[family + "_spread"])),
            float(np.clip(offset, *FIELD_RANGES[hue_field])))


def radial_values(warp, index, point):
    return _anchor_values(warp, index, point, "radial")


def tangent_values(warp, index, point):
    return _anchor_values(warp, index, point, "perpendicular")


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
        handles.append(("center", tone_index, geometry.centers[tone_index]))
    for family, points in (("radial", geometry.corners), ("perpendicular", geometry.tangents)):
        handles.extend((family, index, value) for index, value in enumerate(points))
    distance, family, index = min(
        ((math.dist(point, origin + extent * value), family, index)
         for family, index, value in handles), key=lambda hit: hit[0],
    )
    return (family, index) if distance <= 8. * scale else None
