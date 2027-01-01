"""Source-white drag response for a frozen vectorscope sample cohort."""

from dataclasses import dataclass, replace

import numpy as np

from ...kernel.output import output_rgb
from ...kernel.prepare import PreparedGrade, prepare, prepare_linear, project_source_white, project_source_white_component
from ...kernel.settings import OutputSettings, Settings
from .analysis import _project, linear_to_rec709
from .white_target import WhiteTarget


_DRAG_GAIN = 0.25
_WHITE_DIFFERENCE = 1e-4
_MIN_RESPONSE = 1e-8


@dataclass(frozen=True, eq=False)
class WhiteDrag:
    """Steer the same alpha-weighted input cohort for the entire gesture."""

    _target: WhiteTarget
    _grade: PreparedGrade
    _to_rec709: np.ndarray
    _output_settings: OutputSettings

    @classmethod
    def from_target(cls, target: WhiteTarget | None, settings, output_settings: OutputSettings):
        """Freeze the cohort already selected by the matching Linear analysis."""
        if not isinstance(settings, Settings) or target is None or settings.linear.matrix is not None:
            return None

        try:
            to_rec709 = linear_to_rec709(settings.space)
            to_rec709.setflags(write=False)
            drag = cls(target, prepare(settings), to_rec709, output_settings)
            xy = np.asarray(project_source_white(settings.linear.source_xy))
            return drag if drag._inverse_response(xy) is not None else None
        except (ValueError, np.linalg.LinAlgError):
            return None

    def _position(self, xy):
        linear = prepare_linear(
            replace(self._grade.linear.settings, source_xy=tuple(xy)), self._grade.space,
        )
        prepared = replace(self._grade, linear=linear)
        rgba = np.concatenate((self._target.rgb,
                               np.ones((len(self._target.rgb), 1))), axis=1)
        result = output_rgb(prepared.forward_rgb(rgba), self._output_settings, prepared.space)
        cb, cr = _project(result[..., :3], np.eye(3), self._to_rec709)
        return self._target.weights @ np.column_stack((cb, cr))

    def _inverse_response(self, xy):
        jacobian = np.zeros((2, 2))
        for axis in range(2):
            low, high = xy.copy(), xy.copy()
            low[axis] -= _WHITE_DIFFERENCE
            high[axis] += _WHITE_DIFFERENCE
            low[axis] = project_source_white_component(low, axis)
            high[axis] = project_source_white_component(high, axis)
            span = high[axis] - low[axis]
            if span > 1e-12:
                jacobian[:, axis] = (self._position(high) - self._position(low)) / span
        if not np.isfinite(jacobian).all():
            return None
        left, singular, right = np.linalg.svd(jacobian)
        if singular[0] < _MIN_RESPONSE:
            return None
        damping = 0.04 * singular[0]
        return right.T @ np.diag(singular / (np.square(singular) + damping * damping)) @ left.T

    def move(self, original, dx, dy, side):
        """Return source xy for a pointer delta with positive y pointing up."""
        pointer = np.asarray((dx, dy), dtype=np.float64)
        distance = np.linalg.norm(pointer)
        if (not np.isfinite(side) or side <= 0
                or not np.isfinite(distance) or distance == 0):
            return original
        pointer /= distance
        travel = distance / side * _DRAG_GAIN
        try:
            xy = np.asarray(project_source_white(original))
            inverse = self._inverse_response(xy)
            if inverse is None:
                return original
            step = inverse @ pointer
            length = np.linalg.norm(step)
            if length < 1e-15:
                return original
            step *= travel / length
            before = self._position(xy)
            for _ in range(8):
                trial = project_source_white(xy + step)
                if np.linalg.norm(trial - xy) < 1e-12:
                    break
                progress = (self._position(trial) - before) @ pointer
                if progress > 1e-12:
                    return trial
                step *= 0.5
        except (ValueError, np.linalg.LinAlgError):
            return original
        return original
