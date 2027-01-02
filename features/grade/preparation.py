"""Concurrent, host-free preparation of open Grades."""

# pg-book: technical-report/en#grade-policy.preparation-join

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
import threading
import time

from ...kernel.prepare import PreparedGrade, prepare
from ...kernel.settings import Settings
from ...kernel.grade_parameters import prepare_parameters
from ...runtime import timing_recording


PREPARATION_SCHEMA = 12


def preparation_signature(settings: Settings) -> str:
    """Identify the complete immutable numerical input."""
    if not isinstance(settings, Settings):
        raise TypeError("Grade preparation requires frozen Settings")
    encoded = json.dumps(
        (PREPARATION_SCHEMA, asdict(settings)),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class GradePreparer:
    """Own a bounded worker pool for one lifecycle.

    ``prepare`` is awaited on its caller's loop; the owner retains no loop.
    ``on_timing(signature, component, started, finished)`` runs on that loop,
    after worker retirement. Its times use ``time.perf_counter``. ``join``
    covers Grade preparation and its packed parameter image.
    Close only after callers have drained their aggregate preparations.
    """

    def __init__(self, workers=3, on_timing=None):
        if workers < 1:
            raise ValueError("Grade preparation needs at least one worker")
        self._executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="grade-preparation"
        )
        self._lock = threading.RLock()
        self._closed = False
        self.on_timing = on_timing

    async def prepare(self, settings: Settings) -> PreparedGrade:
        """Submit one complete snapshot and keep the slot until the worker retires."""
        signature = preparation_signature(settings)
        started = time.perf_counter_ns()
        recording, request_signature = timing_recording.current_preparation()
        stages = []

        def measure(stage, operation, value):
            start = time.perf_counter_ns()
            try:
                return operation(value)
            finally:
                stages.append((stage, start, time.perf_counter_ns()))

        def snapshot():
            grade = measure("prepare_grade", prepare, settings)
            parameters = measure("prepare_parameter_image", prepare_parameters, grade)
            return replace(grade, parameters=parameters)

        with self._lock:
            if self._closed:
                raise RuntimeError("Grade preparer is closed")
            job = asyncio.get_running_loop().run_in_executor(self._executor, snapshot)

        # Withdrawing a request cannot interrupt its writer. Even repeated
        # cancellation must leave the aggregate lane occupied until retirement.
        cancelled = None
        while not job.done():
            try:
                await asyncio.shield(job)
            except asyncio.CancelledError as error:
                cancelled = error
            except Exception:
                break

        finished = time.perf_counter_ns()
        stages.append(("prepare_total", started, finished))
        try:
            for stage, start, end in stages:
                if recording is not None:
                    recording.emit(stage, start_ns=start, end_ns=end,
                                   preparation_signature=request_signature,
                                   numerical_signature=signature)
                if self.on_timing is not None and stage != "prepare_parameter_image":
                    component = "grade" if stage == "prepare_grade" else "join"
                    self.on_timing(signature, component, start / 1e9, end / 1e9)
        finally:
            # Prefer the original preparation failure over a diagnostic failure.
            if cancelled is not None:
                if not job.cancelled():
                    job.exception()
                raise cancelled
            result = job.result()
        return result

    def close(self):
        """Fence new work and retire all pool writers before releasing caches."""
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=True)
