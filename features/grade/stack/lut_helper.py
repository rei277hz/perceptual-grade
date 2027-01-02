"""Foreground polling adapter for process-owned Stack LUT bakers."""

from concurrent.futures import CancelledError
from pathlib import Path
from threading import current_thread, main_thread

from ....kernel.settings import split_stack_entries, stack_directions
from .lut_codec import freeze_settings, thaw_prepared
from ....runtime.execution import HelperRuntime


class StackHelperBackend:
    """One lifecycle-owned helper service; construction starts no process."""

    def __init__(self):
        self.runtimes = {}

    def _ensure_runtime(self, backend):
        _require_main_thread()
        role = _backend_role(backend)
        runtime, probe = self.runtimes.get(backend, (None, None))
        if runtime is not None:
            if not runtime.physical_terminal():
                if probe is None:
                    raise RuntimeError("Stack helper startup probe is unavailable")
                return runtime, probe
            if runtime.phase not in ("failed", "closed"):
                runtime.poll()
            if runtime.phase not in ("retiring", "failed", "closed"):
                return runtime, probe
            runtime.close()
        runtime = HelperRuntime(
            package=_helper_package_root(),
            worker_module="features.grade.stack.lut_worker",
            role=role,
        )
        self.runtimes[backend] = runtime, None
        probe = runtime.start_probe()
        self.runtimes[backend] = runtime, probe
        return runtime, probe

    def create_job(self, payload, progressive, *, profile=False):
        _require_main_thread()
        _entries, _working_space, backend = _stack_payload(payload)
        runtime, probe = self._ensure_runtime(backend)
        return HelperStackJob(self, runtime, probe, payload, progressive, profile=profile)

    def close(self):
        _require_main_thread()
        failures = []
        for runtime, _probe in tuple(self.runtimes.values()):
            try:
                runtime.close()
                if not runtime.physical_terminal():
                    raise RuntimeError("Stack helper has not physically retired")
            except Exception as error:
                failures.append(error)
        if failures:
            if len(failures) == 1:
                raise failures[0]
            raise ExceptionGroup("Could not retire Stack helpers", failures)
        self.runtimes.clear()


class HelperStackJob:
    """Poll one Stack computation through preview and physical retirement."""

    def __init__(self, backend, runtime, probe, payload, progressive, *, profile=False):
        entries, working_space, solver = _stack_payload(payload)
        settings, directions = split_stack_entries(entries)
        self.backend = backend
        self.runtime = runtime
        self.probe = probe
        self.profile = profile
        self.solver = solver
        self.inputs = {
            "settings": freeze_settings(settings),
            "directions": stack_directions(len(settings), directions),
            "working_space": working_space,
            "progressive": bool(progressive),
            "backend": solver,
        }
        self.handle = None
        self.preview_emitted = False
        self.cancelled = False

    def advance(self):
        _require_main_thread()
        if self.handle is None:
            if self.cancelled:
                raise CancelledError("Stack preparation superseded")
            if not self.probe.poll():
                return None
            self.probe.result()
            self.handle = self.runtime.submit("stack_lut", self.inputs, profile=self.profile)
        finished = self.handle.poll()
        if (self.inputs["progressive"] and not self.cancelled
                and not self.preview_emitted):
            preview = self.handle.preview
            if preview is not None:
                self._validate_backend(preview)
                self.preview_emitted = True
                return "preview", thaw_prepared(preview)
        if not finished:
            return None
        result = self.handle.result()
        self._validate_backend(result)
        return "full", thaw_prepared(result)

    def _validate_backend(self, payload):
        if not isinstance(payload, dict) or payload.get("backend") != self.solver:
            raise RuntimeError("Stack helper result used a different solver")

    def cancel(self):
        """Withdraw interest now; advance keeps polling until the writer retires."""
        _require_main_thread()
        if self.cancelled:
            return
        self.cancelled = True
        if self.handle is not None:
            self.handle.cancel()

    def close(self):
        _require_main_thread()
        if self.handle is not None and not self.handle.poll():
            raise RuntimeError("Stack preparation closed before helper retirement")


def _require_main_thread():
    if current_thread() is not main_thread():
        raise RuntimeError("Stack helper transport must be polled on Blender's main thread")


def _helper_package_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "runtime" / "worker_main.py").is_file():
            return parent
    raise RuntimeError("Could not locate the packaged helper runtime")


def _stack_payload(payload):
    if not isinstance(payload, tuple) or len(payload) != 3:
        raise ValueError("Stack preparation requires entries, working space, and solver")
    entries, working_space, backend = payload
    _backend_role(backend)
    return entries, working_space, backend


def _backend_role(backend):
    if backend not in ("GPU", "CPU"):
        raise ValueError("Grade Stack solver must be GPU or CPU")
    return backend.lower()
