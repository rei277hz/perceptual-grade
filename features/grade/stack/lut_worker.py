"""Back-to-back Stack LUT calculations in a private Blender helper process."""

import asyncio
import os
import time

import numpy as np

from ....kernel import lut
from ....kernel.settings import stack_directions
from .lut_codec import freeze_prepared, thaw_settings
from ..preparation import GradePreparer


class StackWorker:
    """One process-owned backend, reused across serial helper operations."""

    def __init__(self):
        self.backends = {}
        self.preparer = GradePreparer()

    def dispatch(self, operation, inputs, context):
        if operation == "gpu_probe":
            return self.probe(context)
        if operation == "stack_lut":
            return self.bake(inputs, context)
        raise ValueError("Unknown Stack helper operation: " + operation)

    def probe(self, context):
        """Exercise the selected backend before admitting its jobs."""
        if context.role == "cpu":
            backend = self._backend("CPU")
            return self._probe_cpu(backend, context)
        if context.role != "gpu":
            raise RuntimeError("Grade Stack helper role must be GPU or CPU")
        backend = self._backend("GPU")
        context.checkpoint()
        job = backend.create_prepared((), "ACEScg", False)
        try:
            prepared = None
            while prepared is None:
                context.checkpoint()
                receipt = job.advance()
                if receipt is not None:
                    _quality, prepared = receipt
            cube = prepared.cube
            for index in ((0, 0, 0), (32, 17, 8), (64, 64, 64)):
                expected = lut.axis()[list(index)]
                if not np.allclose(cube.values[index], expected, rtol=2e-6, atol=1e-4):
                    raise ArithmeticError("Grade Stack GPU probe did not preserve identity")
            context.checkpoint()
            return {"conformance": True, "backend": "GPU", "worker_pid": os.getpid(),
                    "device": backend._gpu.platform.renderer_get()}
        finally:
            job.close()

    def _probe_cpu(self, backend, context):
        context.checkpoint()
        job = backend.create_prepared((), "ACEScg", False)
        try:
            prepared = None
            while prepared is None:
                context.checkpoint()
                receipt = job.advance()
                if receipt is not None:
                    _quality, prepared = receipt
            cube = prepared.cube
            for index in ((0, 0, 0), (32, 17, 8), (64, 64, 64)):
                expected = lut.axis()[list(index)]
                if not np.allclose(cube.values[index], expected, rtol=2e-6, atol=1e-4):
                    raise ArithmeticError("Grade Stack CPU probe did not preserve identity")
            context.checkpoint()
            return {"conformance": True, "backend": "CPU", "worker_pid": os.getpid()}
        finally:
            job.close()

    def bake(self, inputs, context):
        started = time.perf_counter()
        context.checkpoint()
        settings = thaw_settings(inputs["settings"])
        directions = stack_directions(len(settings), inputs.get("directions"))
        space = inputs["working_space"]
        backend_name = inputs["backend"]
        if backend_name not in ("GPU", "CPU") or context.role != backend_name.lower():
            raise RuntimeError("Grade Stack solver does not match its helper role")
        backend = self._backend(backend_name)
        progressive = bool(inputs["progressive"])
        preparation_rows = {}

        def timing(signature, component, began, finished):
            row = preparation_rows.setdefault(signature, {
                "signature": signature, "components": {},
            })
            row["components"][component] = finished - began

        self.preparer.on_timing = timing

        async def prepare_all():
            results = await asyncio.gather(
                *(self.preparer.prepare(item) for item in settings),
                return_exceptions=True,
            )
            # A preparation may fail while its siblings still own workers.
            # Wait for every physical writer before propagating any failure.
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            return tuple(results)

        preparation_started = time.perf_counter()
        try:
            prepared_grades = asyncio.run(prepare_all())
        finally:
            self.preparer.on_timing = None
        preparation_wall = time.perf_counter() - preparation_started
        context.checkpoint()
        reused = bool(getattr(backend, "_shaders", {}))
        job = backend.create_prepared(
            prepared_grades, space, progressive, settings=settings, directions=directions,
        )
        setup_seconds = time.perf_counter() - started
        phase = "preview" if progressive else "full"
        phases = {}

        def phase_metrics():
            return phases.setdefault(phase, {
                "dispatch_batches": 0,
                "dispatch_submission_seconds": 0.0,
                "readback_seconds": 0.0,
                "inter_step_wait_seconds": 0.0,
                "texture_allocation_seconds": 0.0,
            })

        try:
            previous_finished = None
            while True:
                context.checkpoint()
                metrics = phase_metrics()
                step_started = time.perf_counter()
                if previous_finished is not None:
                    metrics["inter_step_wait_seconds"] += step_started - previous_finished
                readback = getattr(job, "_readback_pending", False)
                receipt = job.advance()
                previous_finished = time.perf_counter()
                if readback:
                    metrics["readback_seconds"] = getattr(
                        job, "readback_seconds", {},
                    ).get(phase, 0.0)
                else:
                    metrics["dispatch_batches"] += 1
                    metrics["dispatch_submission_seconds"] += previous_finished - step_started
                metrics["texture_allocation_seconds"] = getattr(
                    job, "texture_allocation_seconds", {},
                ).get(phase, 0.0)
                if receipt is None:
                    continue
                quality, prepared = receipt
                calculated_at = time.perf_counter()
                diagnostics = {
                    **(prepared.diagnostics or {}),
                    "worker_pid": os.getpid(),
                    "worker_started_at": started,
                    "worker_calculated_at": calculated_at,
                    "worker_setup_seconds": setup_seconds,
                    "worker_program_reused": reused,
                    "backend": backend_name,
                    "grade_preparation": list(preparation_rows.values()),
                    "grade_preparation_wall_seconds": preparation_wall,
                    "phases": {name: dict(values) for name, values in phases.items()},
                }
                payload = freeze_prepared(prepared, diagnostics)
                diagnostics["worker_receipt_prepared_at"] = time.perf_counter()
                context.checkpoint()
                if quality == "full":
                    return payload
                if quality != "preview" or not progressive:
                    raise RuntimeError("Stack helper emitted unexpected quality")
                context.preview(payload)
                # Cancellation requested after this receipt is observed at the
                # next dispatch boundary; physical retirement precedes reuse.
                phase = "full"
                previous_finished = None
        finally:
            job.close()

    def close(self):
        try:
            for backend in self.backends.values():
                backend.close()
        finally:
            self.preparer.close()

    def _backend(self, name):
        backend = self.backends.get(name)
        if backend is None:
            if name == "GPU":
                from .lut_gpu import StackGPUBackend

                backend = StackGPUBackend()
            elif name == "CPU":
                from .lut_cpu import StackCPUBackend

                backend = StackCPUBackend()
            else:
                raise ValueError("Grade Stack solver must be GPU or CPU")
            self.backends[name] = backend
        return backend


def create():
    return StackWorker()
