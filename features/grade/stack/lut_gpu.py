"""GPU-only ordered full Grade Stack baking in the private Blender helper."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from threading import current_thread, main_thread
import time
from typing import Optional

import numpy as np

from ....kernel import lut
from ....kernel.prepare import inverse_linear
from ....kernel.settings import stack_directions
from ....kernel.grade_parameters import (
    MATRIX_BLUE_SLOT, MATRIX_NEUTRAL_SLOT, MATRIX_RED_SLOT,
    OUTPUT_MATRIX_ROW_SLOTS, prepare_parameters,
)
from .lut_shader import grade_source


DISPATCH_SAMPLES = 4096
_LOCAL_SIZE = 64


@dataclass(frozen=True)
class PreparedStack:
    settings: tuple
    space: str
    cube: object
    diagnostics: Optional[object] = None
    directions: tuple = ()
    backend: str = "GPU"


def _signature(settings, space, directions):
    payload = ("pg-0.1.4-stack", lut.STACK_COMPOSITION_SCHEMA, space,
               tuple(asdict(item) for item in settings))
    if "INVERSE" in directions:
        payload += (lut.STACK_INVERSE_SCHEMA, directions)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf8")).hexdigest()


def _parameters(prepared, to_lut, from_lut):
    """Bind each Grade's input and output conversion to the fixed ACEScg cube."""
    rows = []
    for grade in prepared:
        parameters = grade.parameters or prepare_parameters(grade)
        pixels = parameters.pixels.copy()
        input_matrix = grade.linear_to_cones @ from_lut
        output_matrix = to_lut @ grade.from_cones
        pixels[0, (MATRIX_RED_SLOT, MATRIX_NEUTRAL_SLOT, MATRIX_BLUE_SLOT), :3] = (
            _neutral_columns(input_matrix)
        )
        pixels[0, OUTPUT_MATRIX_ROW_SLOTS, :3] = output_matrix
        neutral_gain = math.fsum(float(value) for value in output_matrix.flat) / 3.0
        pixels[0, OUTPUT_MATRIX_ROW_SLOTS, 3] = neutral_gain
        if not np.isfinite(pixels).all():
            raise ValueError("Stack conversion matrices must be finite float32")
        rows.append(pixels)
    return np.concatenate(rows)


def _neutral_columns(matrix):
    """GPU coefficients for (red - green), green, and (blue - green)."""
    with np.errstate(over="ignore"):
        packed = np.asarray((matrix[:, 0], tuple(math.fsum(row) for row in matrix),
                             matrix[:, 2]), dtype=np.float32)
    if not np.isfinite(packed).all():
        raise ValueError("Stack Linear transform must be finite float32")
    return packed


def _inverse_matrix(grade, from_lut, index):
    """Invert the same packed neutral-axis coefficients in both Stack backends."""
    red, neutral, blue = _neutral_columns(grade.linear_to_cones @ from_lut).astype(np.float64)
    matrix = np.column_stack((red, neutral - red - blue, blue))
    return inverse_linear(grade.linear, matrix, f"Inverse Grade {index + 1}")


def _inverse_transforms(prepared, directions, from_lut):
    """Store Linear inverses in the coefficient form used by stack_value."""
    pixels = np.zeros((len(prepared), 3, 4), dtype=np.float32)
    for index, direction in enumerate(directions):
        if direction == "INVERSE":
            inverse = _inverse_matrix(prepared[index], from_lut, index)
            pixels[index, :, :3] = _neutral_columns(inverse)
    return pixels


class StackGPUBackend:
    """Reuse programs; keep all textures and passes on the helper main thread."""

    def __init__(self):
        self._gpu = None
        self._shaders = {}
        self._edge_shader = None

    def create_prepared(self, prepared, working_space, progressive, *, settings=(), directions=None):
        _require_main_thread()
        prepared = tuple(prepared)
        if any(item.space != working_space for item in prepared):
            raise ValueError("Stack preparation belongs to another working space")
        directions = stack_directions(len(prepared), directions)
        basis = lut.basis(working_space)
        inverse_transforms = (
            _inverse_transforms(prepared, directions, basis[1])
            if "INVERSE" in directions else None
        )
        if len(settings) != len(prepared):
            raise ValueError("Each prepared Grade requires its settings snapshot")
        shaders = {}
        for direction in set(directions or ("FORWARD",)):
            shaders[direction] = self._ensure_shader(bool(prepared), direction == "INVERSE")
        return StackLUTBaker(
            self, prepared, working_space, progressive, tuple(settings), directions,
            basis, inverse_transforms, shaders,
        )

    def _ensure_shader(self, has_grades, mixed):
        import gpu

        _require_main_thread()
        gpu.init()
        if not gpu.capabilities.compute_shader_support_get():
            raise RuntimeError("Grade Stack LUT baking requires GPU compute shaders")
        source = (grade_source() if has_grades
                  else "#define EMPTY_STACK")
        if mixed:
            source = "#define STACK_INVERSE\n" + source
        if source in self._shaders:
            return self._shaders[source]
        info = gpu.types.GPUShaderCreateInfo()
        info.local_group_size(_LOCAL_SIZE, 1, 1)
        samplers = ("axis_values", "input_values")
        if has_grades:
            samplers += ("grade_parameters",)
        for binding, name in enumerate(samplers):
            info.sampler(binding, "FLOAT_2D", name)
        info.image(0, "RGBA32F", "FLOAT_2D", "output_pixels", qualifiers={"WRITE"})
        if has_grades:
            info.push_constant("INT", "grade_index")
        for name in ("cube_size", "sample_start", "sample_count", "output_width", "first_grade"):
            info.push_constant("INT", name)
        info.compute_source(source + _VALUE_SHADER)
        shader = gpu.shader.create_from_info(info)
        if self._edge_shader is None:
            edge = gpu.types.GPUShaderCreateInfo()
            edge.local_group_size(_LOCAL_SIZE, 1, 1)
            edge.sampler(0, "FLOAT_2D", "input_values")
            edge.image(0, "RGBA32F", "FLOAT_2D", "output_pixels", qualifiers={"WRITE"})
            for name in ("cube_size", "sample_start", "sample_count", "output_width"):
                edge.push_constant("INT", name)
            edge.compute_source(_EDGE_SHADER)
            self._edge_shader = gpu.shader.create_from_info(edge)
        self._gpu = gpu
        self._shaders[source] = shader
        return shader

    def close(self):
        _require_main_thread()
        self._shaders.clear()
        self._edge_shader = self._gpu = None


class StackLUTBaker:
    """Dispatch ordered complete grades, then derive actual grid edge vectors."""

    def __init__(self, backend, prepared, space, progressive, settings, directions,
                 basis, inverse_transforms, shaders):
        self.backend = backend
        self.prepared = prepared
        self.shaders = shaders
        self.to_lut, self.from_lut = basis
        self.signature = _signature(settings, space, directions)
        self.space = space
        self.settings = settings
        self.directions = directions
        self._mixed = inverse_transforms is not None
        self.progressive = bool(progressive)
        self.size = lut.PREVIEW_SIZE if progressive else lut.SIZE
        self.cursor = self._grade = 0
        self._edges = False
        self._output = self._values = self._axis_texture = None
        self._parameter_texture = None
        self._readback_pending = self._closed = False
        self.texture_allocation_seconds = {"preview": 0.0, "full": 0.0}
        self.readback_seconds = {"preview": 0.0, "full": 0.0}
        self._create_resources(inverse_transforms)
        self._create_phase()

    @property
    def sample_count(self):
        return self.size**3

    def _texture(self, pixels):
        pixels = np.asarray(pixels, dtype=np.float32)
        height, width, _ = pixels.shape
        return self.backend._gpu.types.GPUTexture(
            (width, height), format="RGBA32F",
            data=self.backend._gpu.types.Buffer("FLOAT", pixels.shape, pixels),
        )

    def _create_resources(self, inverse_transforms):
        if self.prepared:
            parameters = _parameters(self.prepared, self.to_lut, self.from_lut)
            if inverse_transforms is not None:
                inverse_start = parameters.shape[1]
                parameters = np.pad(parameters, ((0, 0), (0, 3), (0, 0)))
                parameters[:, inverse_start:, :] = inverse_transforms
            self._parameter_texture = self._texture(parameters)

    def _create_phase(self):
        phase = "preview" if self.size == lut.PREVIEW_SIZE else "full"
        started = time.perf_counter()
        gpu = self.backend._gpu
        coordinates = lut.axis(lut.SIZE)
        if self.size == lut.PREVIEW_SIZE:
            coordinates = coordinates[::2]
        coordinates = np.asarray(coordinates, dtype=np.float32)
        self._axis_texture = gpu.types.GPUTexture(
            (self.size, 1), format="R32F",
            data=gpu.types.Buffer("FLOAT", (1, self.size), coordinates.reshape(1, self.size)),
        )
        height = (self.sample_count + lut.ATLAS_WIDTH - 1) // lut.ATLAS_WIDTH
        self._values = tuple(gpu.types.GPUTexture((lut.ATLAS_WIDTH, height), format="RGBA32F")
                             for _ in range(2))
        self._output = gpu.types.GPUTexture(
            (lut.ATLAS_WIDTH, lut.atlas_height(self.size)), format="RGBA32F",
        )
        if self._mixed:
            self._inverse_max_residual = 0.0
            self._inverse_approximate = np.zeros(self.sample_count, dtype=bool)
        self.texture_allocation_seconds[phase] += time.perf_counter() - started

    def advance(self):
        _require_main_thread()
        if self._closed:
            raise RuntimeError("Grade Stack LUT baker is closed")
        if self._readback_pending:
            cube = self._readback()
            diagnostics = None
            if self._mixed:
                diagnostics = {
                    "inverse_approximate_vertices": int(np.count_nonzero(self._inverse_approximate)),
                    "inverse_max_residual": self._inverse_max_residual,
                }
            result = PreparedStack(self.settings, self.space, cube,
                                   diagnostics=diagnostics, directions=self.directions)
            if self.progressive:
                self.progressive = False
                self.size = lut.SIZE
                self.cursor = self._grade = 0
                self._edges = self._readback_pending = False
                self._create_phase()
                return "preview", result
            return "full", result

        count = min(DISPATCH_SAMPLES, self.sample_count - self.cursor)
        gpu = self.backend._gpu
        direction = "FORWARD" if self._edges or not self.directions else self.directions[self._grade]
        inverse = direction == "INVERSE"
        shader = self.backend._edge_shader if self._edges else self.shaders[direction]
        shader.bind()
        if self._edges:
            shader.uniform_sampler("input_values", self._values[(self._grade - 1) % 2])
            shader.image("output_pixels", self._output)
        else:
            shader.uniform_sampler("axis_values", self._axis_texture)
            shader.uniform_sampler("input_values", self._values[(self._grade + 1) % 2])
            if self.prepared:
                shader.uniform_sampler("grade_parameters", self._parameter_texture)
                shader.uniform_int("grade_index", self._grade)
            shader.uniform_int("first_grade", int(self._grade == 0))
            shader.image("output_pixels", self._values[self._grade % 2])
        for name, value in (("cube_size", self.size), ("sample_start", self.cursor),
                            ("sample_count", count), ("output_width", lut.ATLAS_WIDTH)):
            shader.uniform_int(name, value)
        gpu.compute.dispatch(shader, (count + _LOCAL_SIZE - 1) // _LOCAL_SIZE, 1, 1)
        self.cursor += count
        if self.cursor == self.sample_count:
            self.cursor = 0
            if self._edges:
                self._readback_pending = True
            else:
                if inverse:
                    rgba = np.asarray(self._values[self._grade % 2].read(), dtype=np.float32)
                    errors = rgba.reshape(-1, 4)[:self.sample_count, 3]
                    maximum = float(np.max(errors))
                    if not math.isfinite(maximum):
                        raise ArithmeticError(f"Could not solve a finite inverse for Grade {self._grade + 1}")
                    self._inverse_max_residual = max(self._inverse_max_residual, maximum)
                    self._inverse_approximate |= errors > 1.0
                self._grade += 1
                self._edges = self._grade == max(1, len(self.prepared))
        return None

    def _readback(self):
        phase = "preview" if self.size == lut.PREVIEW_SIZE else "full"
        started = time.perf_counter()
        count, size = self.sample_count, self.size
        pixels = np.asarray(self._output.read(), dtype=np.float32).reshape(-1, 4)
        fields = pixels[:4 * count, :3].copy().reshape(4, size, size, size, 3)
        if not np.isfinite(fields).all():
            if np.isposinf(fields[0]).all(axis=-1).any():
                raise ArithmeticError("An intermediate Grade could not decode to finite RGB")
            raise ArithmeticError("Stack GPU baking produced nonfinite values")
        for array in (fields, self.to_lut, self.from_lut):
            array.flags.writeable = False
        cube = lut.LinearCube(fields[0], fields[1:], self.signature, self.space,
                              self.to_lut, self.from_lut, size)
        self._output = self._values = self._axis_texture = None
        self.readback_seconds[phase] += time.perf_counter() - started
        return cube

    def close(self):
        _require_main_thread()
        self._output = self._values = self._axis_texture = None
        self._parameter_texture = None
        self._closed = True


def _require_main_thread():
    if current_thread() is not main_thread():
        raise RuntimeError("Grade Stack GPU baking requires the current Blender process's main thread")


_VALUE_SHADER = r"""

void main() {
    int local_index = int(gl_GlobalInvocationID.x);
    if (local_index >= sample_count) return;
    int index = sample_start + local_index;
    ivec2 pixel = ivec2(index % output_width, index / output_width);
    vec4 value;
    if (first_grade != 0) {
        int blue = index % cube_size;
        int green = (index / cube_size) % cube_size;
        int red = index / (cube_size * cube_size);
        value = vec4(texelFetch(axis_values, ivec2(red, 0), 0).r,
                     texelFetch(axis_values, ivec2(green, 0), 0).r,
                     texelFetch(axis_values, ivec2(blue, 0), 0).r, 1.0);
    } else {
        value = texelFetch(input_values, pixel, 0);
    }
#ifndef EMPTY_STACK
    if (!any(isinf(value)) && !any(isnan(value))) {
#ifdef STACK_INVERSE
        float residual;
        vec3 solved = stack_inverse(value.xyz, residual);
        value = vec4(solved, residual);
#else
        value = vec4(grade_value(value.xyz), 1.0);
#endif
    }
#endif
    imageStore(output_pixels, pixel, value);
}
"""

_EDGE_SHADER = r"""
vec3 value_at(int index) {
    return texelFetch(input_values, ivec2(index % output_width, index / output_width), 0).xyz;
}
void store_at(int index, vec3 value) {
    imageStore(output_pixels, ivec2(index % output_width, index / output_width), vec4(value, 1.0));
}
void main() {
    int local_index = int(gl_GlobalInvocationID.x);
    if (local_index >= sample_count) return;
    int index = sample_start + local_index;
    int count = cube_size * cube_size * cube_size;
    int blue = index % cube_size;
    int green = (index / cube_size) % cube_size;
    int red = index / (cube_size * cube_size);
    vec3 value = value_at(index);
    store_at(index, value);
    store_at(count + index, red < cube_size - 1 ? value_at(index + cube_size * cube_size) - value : vec3(0.0));
    store_at(2 * count + index, green < cube_size - 1 ? value_at(index + cube_size) - value : vec3(0.0));
    store_at(3 * count + index, blue < cube_size - 1 ? value_at(index + 1) - value : vec3(0.0));
}
"""


__all__ = ("DISPATCH_SAMPLES", "PreparedStack", "StackGPUBackend", "StackLUTBaker")
