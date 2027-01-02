"""Source-white drag response for a frozen vectorscope sample cohort."""

from dataclasses import dataclass, field, replace

import numpy as np

from ...kernel.output import output_rgb
from ...kernel.prepare import PreparedGrade, prepare, prepare_linear, project_source_white, project_source_white_component
from ...kernel.settings import LinearSettings, OutputSettings, Settings
from ...kernel.tables import readonly
from .analysis import _project, linear_to_rec709
from .white_target import WhiteTarget


_DRAG_GAIN = 0.25
_WHITE_DIFFERENCE = 1e-4
_MIN_RESPONSE = 1e-8


@dataclass(frozen=True, eq=False)
class WhiteDrag:
    """Steer a frozen set of samples from one pointer and source-white origin."""

    _target: WhiteTarget
    _grade: PreparedGrade
    _to_rec709: np.ndarray
    _output_settings: OutputSettings
    _origin: np.ndarray = field(init=False)
    _inverse: np.ndarray = field(init=False)
    _baseline: np.ndarray = field(init=False)

    @property
    def source_xy(self):
        return self._grade.linear.settings.source_xy

    def follows(self, target):
        return self._target is target

    def __post_init__(self):
        # The origin stays fixed until an explicit reset or target handoff.
        xy = readonly(project_source_white(self.source_xy))
        inverse = self._inverse_response(xy)
        if inverse is None:
            raise ValueError("The white target has no usable response")
        object.__setattr__(self, "_origin", xy)
        object.__setattr__(self, "_inverse", readonly(inverse))
        object.__setattr__(self, "_baseline", readonly(self._position(xy)))

    @classmethod
    def from_target(cls, target: WhiteTarget | None, settings, output_settings: OutputSettings):
        """Evaluate a frozen cohort at the gesture's current Grade and Output settings."""
        if not isinstance(settings, Settings) or target is None or settings.linear.matrix is not None:
            return None

        try:
            to_rec709 = linear_to_rec709(settings.space)
            to_rec709.setflags(write=False)
            return cls(target, prepare(settings), to_rec709, output_settings)
        except (ValueError, np.linalg.LinAlgError):
            return None

    @classmethod
    def from_center(cls, settings):
        """Steer a virtual Cb=Cr=0 sample with just the live CAT16 adaptation."""
        if settings.linear.matrix is not None:
            return None
        linear = LinearSettings(source_xy=settings.linear.source_xy)
        try:
            matrix = prepare_linear(linear, settings.space).rgb_matrix
            # Undo the current adaptation so the starting point is neutral
            # even on a repeat press with a non-D65 source white.
            rgb = np.linalg.solve(matrix, np.full(3, .18))
        except (ValueError, np.linalg.LinAlgError):
            return None
        target = WhiteTarget(readonly(rgb[None, :]), readonly(np.ones(1)))
        return cls.from_target(target, Settings(space=settings.space, linear=linear), OutputSettings())

    def rebase(self, xy):
        """Recompute the response after an explicit reset within the gesture."""
        try:
            linear = prepare_linear(replace(self._grade.linear.settings, source_xy=xy), self._grade.space)
            return replace(self, _grade=replace(self._grade, linear=linear))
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

    def move(self, dx, dy, side):
        """Return source xy for a pointer delta with positive y pointing up."""
        pointer = np.asarray((dx, dy), dtype=np.float64)
        distance = np.linalg.norm(pointer)
        if (not np.isfinite(side) or side <= 0
                or not np.isfinite(distance) or distance == 0):
            return self.source_xy
        pointer /= distance
        travel = distance / side * _DRAG_GAIN
        try:
            step = self._inverse @ pointer
            length = np.linalg.norm(step)
            if length < 1e-15:
                return self.source_xy
            step *= travel / length
            for _ in range(8):
                trial = project_source_white(self._origin + step)
                if np.linalg.norm(trial - self._origin) < 1e-12:
                    break
                progress = (self._position(trial) - self._baseline) @ pointer
                if progress > 1e-12:
                    return trial
                step *= 0.5
        except (ValueError, np.linalg.LinAlgError):
            return self.source_xy
        return self.source_xy
