"""Concurrent, host-free preparation of complete six-stage Grades."""

# pg-book: technical-report/en#grade-policy.preparation-join

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
import threading
import time

from ...kernel.boundary import RESOURCE_SCHEMA
from ...kernel.prepare import PreparedGrade, prepare
from ...kernel.settings import Settings
from ...kernel.stage2_parameters import prepare_parameters
from ...runtime import timing_recording


PREPARATION_SCHEMA = 5


def preparation_signature(settings: Settings) -> str:
    """Identify the complete immutable numerical input."""
    if not isinstance(settings, Settings):
        raise TypeError("Grade preparation requires frozen Settings")
    encoded = json.dumps(
        (PREPARATION_SCHEMA, RESOURCE_SCHEMA, asdict(settings)),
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

    @staticmethod
    def _run(component, prepare):
        started = time.perf_counter()
        try:
            value = prepare()
        except Exception as error:
            return component, None, error, started, time.perf_counter()
        return component, value, None, started, time.perf_counter()

    def _trace(self, signature, component, started, finished):
        if self.on_timing is not None:
            self.on_timing(signature, component, started, finished)

    async def prepare(self, settings: Settings) -> PreparedGrade:
        """Launch every required component before awaiting any one of them."""
        signature = preparation_signature(settings)
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        recording, request_signature = timing_recording.current_preparation()

        def observe(stage, start_ns, end_ns):
            recording.emit(stage, start_ns=start_ns, end_ns=end_ns,
                           preparation_signature=request_signature, numerical_signature=signature)

        components = (
            ("grade", lambda: prepare(settings, full_fields=True)),
        )
        component_stages = {"grade": "prepare_grade"}
        with self._lock:
            if self._closed:
                raise RuntimeError("Grade preparer is closed")
            children = tuple(
                loop.run_in_executor(self._executor, self._run, name, prepare)
                for name, prepare in components
            )

        # Process receipts as each child retires. The group below retains the
        # aggregate slot until every worker has physically returned, including
        # when a child or a diagnostic callback fails.
        first_error = None
        trace_error = None

        async def receive(name, child):
            nonlocal first_error, trace_error
            component, value, error, child_started, child_finished = await child
            if component != name:
                raise RuntimeError("Preparation receipt has the wrong component")
            if error is not None and first_error is None:
                first_error = error
            if recording is not None:
                observe(component_stages[name], round(child_started * 1e9),
                        round(child_finished * 1e9))
            try:
                self._trace(signature, name, child_started, child_finished)
            except Exception as error:
                if trace_error is None:
                    trace_error = error
            return value

        group = asyncio.gather(
            *(receive(name, child) for (name, _), child in zip(components, children)),
            return_exceptions=True,
        )
        try:
            results = await asyncio.shield(group)
        except asyncio.CancelledError:
            # Cancellation withdraws the caller, but cannot claim a running
            # executor function has stopped. Keep our physical retirement fence.
            await asyncio.shield(group)
            raise
        for result in results:
            if isinstance(result, BaseException):
                raise result

        if first_error is not None:
            finished = time.perf_counter()
            if recording is not None:
                observe("prepare_total", round(started * 1e9), round(finished * 1e9))
            self._trace(signature, "join", started, finished)
            raise first_error
        if trace_error is not None:
            raise trace_error
        prepared = results[0]
        # The small atlas assembly belongs to the complete snapshot's timing.
        # Shield its worker just as the parallel children: cancellation must
        # not release a scheduler slot before physical preparation retires.
        def assemble():
            if recording is None:
                return prepare_parameters(prepared)
            assembly_started = time.perf_counter_ns()
            try:
                return prepare_parameters(prepared)
            finally:
                observe("prepare_atlas", assembly_started, time.perf_counter_ns())

        packing = loop.run_in_executor(self._executor, assemble)
        try:
            parameters = await asyncio.shield(packing)
        except asyncio.CancelledError:
            await asyncio.shield(packing)
            raise
        finished = time.perf_counter()
        if recording is not None:
            observe("prepare_total", round(started * 1e9), round(finished * 1e9))
        self._trace(signature, "join", started, finished)
        return replace(prepared, parameters=parameters)

    def close(self):
        """Fence new work and retire all pool writers before releasing caches."""
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=True)
