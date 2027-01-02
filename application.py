"""Composition root for the Blender extension."""

from time import monotonic

from .runtime.host_callbacks import HostCallbackRouter
from .runtime.scheduler import WorkScheduler
from .policy import application as policy


class AddonRuntime:
    def __init__(self, bpy):
        self.callbacks = HostCallbackRouter(bpy)
        self.scheduler = WorkScheduler()
        self._scheduler_timer = self._scheduler_tick
        self.grade = None
        self.bake = None
        self.timing_recording = None
        self.capture_helper = None
        self._next_probe_check = None
        self._operation = policy.new()
        self._driving = False
        self._shutdown_retry = self._retry_unregister
        self._retrying_shutdown = False

    @property
    def _shutdown_phase(self):
        return self._operation.phase if policy.closing(self._operation) else None

    def _scheduler_tick(self):
        failed = False
        if self.grade is not None and self.scheduler.phase != "closed":
            try:
                self.grade.observe_scheduled_work()
            except Exception as error:
                failed = True
                print("Perceptual Grade work observation failed:", error)
        try:
            delay = self.scheduler.advance(observation_failed=failed)
        except Exception as error:
            failed = True
            print("Perceptual Grade scheduler failed:", error)
            delay = None
        if self.grade is not None and self.scheduler.phase == "ready":
            try:
                self.grade.collect_viewer_receipts()
            except Exception as error:
                failed = True
                print("Perceptual Grade Viewer observation failed:", error)
            if not failed and delay is None and self._next_probe_check is not None:
                try:
                    self._idle_probe()
                except Exception as error:
                    self._next_probe_check = None
                    print("Perceptual Grade idle capture probe failed:", error)
        if self.scheduler.phase == "closed":
            return None
        return 0.02 if delay is None else max(0.005, min(0.02, delay))

    def _idle_probe(self):
        helper = self.capture_helper
        probe = helper.probe
        pending = None if probe is None else not probe.done()
        if pending is False:
            return
        if probe is None:
            now = monotonic()
            if now < self._next_probe_check:
                return
            self._next_probe_check = now + 0.25
        idle = self.grade.capture_idle()
        selected = idle and probe is None and self.grade.vectorscope_ui.shader_selected()
        effects = policy.idle_probe(self._operation, idle, selected, pending)
        helper.apply_idle_probe(effects)

    def register(self):
        if (self._shutdown_phase is not None
                or self.grade is not None and self.grade.registration_cleanup_needed()):
            self.unregister()
        self._drive("register")

    def unregister(self):
        if self.grade is not None or self._shutdown_phase is not None:
            self._drive("unregister")

    def _drive(self, event):
        if self._driving:
            raise RuntimeError("Extension registration change already in progress")
        self._driving = True
        errors = []
        try:
            self._operation, effects = policy.step(self._operation, policy.Event(event))
            while effects.action is not None:
                action = effects.action
                if action == "schedule_retry":
                    self._schedule_shutdown_retry(errors[-1])
                    break
                if action == "release":
                    self.grade = self.bake = self.capture_helper = None
                    break
                failed = False
                try:
                    self._apply(action)
                except Exception as error:
                    errors.append(error)
                    failed = True
                self._operation, effects = policy.step(
                    self._operation, policy.Event("receipt", action, failed))
        finally:
            self._driving = False
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ExceptionGroup("Extension startup and rollback both failed", errors)

    def _apply(self, action):
        if action == "grade":
            from .runtime.capture_helper import CaptureHelperBackend
            from .features.grade import host as grade

            self.grade = grade
            if self.capture_helper is None:
                self.capture_helper = CaptureHelperBackend()
                self._next_probe_check = 0.0
            if self.scheduler.phase == "closed":
                self.scheduler = WorkScheduler()
            grade.register(self.callbacks, scheduler=self.scheduler)
        elif action == "bake":
            # Save the cleanup handle before the first fallible registration step.
            self.bake = self.grade.bake_controller_handle()
            self.grade.register_bake(self.capture_helper.create_job)
        elif action == "scope":
            self.grade.register_scope(self.capture_helper.create_job)
        elif action == "timing":
            from .features import timing_recording

            self.timing_recording = timing_recording
            timing_recording.register(self.grade, self.callbacks)
        elif action == "timer":
            self.callbacks.ensure_timer("application", self._scheduler_timer,
                                        first_interval=0.0, persistent=True)
        elif action == "grade_admission":
            if self.timing_recording is not None:
                self.timing_recording.unregister(self.callbacks)
                self.timing_recording = None
            if self.grade is not None:
                self.grade.close_admission()
        elif action == "bake_begin":
            if self.bake is not None:
                self.bake.begin_shutdown()
        elif action == "vectorscope_begin":
            from .features.vectorscope import ui as vectorscope

            vectorscope.begin_shutdown()
            self.scheduler.close()
        elif action == "capture_retirement":
            if self.capture_helper is not None:
                self.capture_helper.close()
        elif action == "bake_finish":
            if self.bake is not None:
                self.bake.finish_shutdown()
        elif action == "vectorscope_finish":
            from .features.vectorscope import ui as vectorscope

            vectorscope.finish_shutdown()
        elif action == "feature_teardown":
            self._teardown()
        else:
            raise RuntimeError(f"Unknown application action {action}")

    def _teardown(self):
        from .features.vectorscope import ui as vectorscope

        errors = []
        try:
            self.callbacks.unregister_timer("application", self._scheduler_timer)
        except Exception as error:
            errors.append(error)
        try:
            vectorscope.unregister()
        except Exception as error:
            errors.append(error)
        if self.bake is not None:
            try:
                self.bake.withdraw_tasks()
            except Exception as error:
                errors.append(error)
        try:
            if self.grade is not None:
                self.grade.unregister()
        except Exception as error:
            errors.append(error)
        if not self._retrying_shutdown:
            try:
                self.callbacks.unregister_timer("application", self._shutdown_retry)
            except Exception as error:
                errors.append(error)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ExceptionGroup("Extension teardown failed", errors)

    def _schedule_shutdown_retry(self, failure):
        try:
            self.callbacks.ensure_timer(
                "application", self._shutdown_retry,
                first_interval=0.1, persistent=True,
            )
        except Exception as timer_error:
            raise ExceptionGroup(
                "Extension shutdown and retry scheduling both failed",
                [failure, timer_error],
            ) from failure

    def _retry_unregister(self):
        self._retrying_shutdown = True
        try:
            self._drive("retry")
        except Exception as error:
            print("Perceptual Grade extension shutdown failed:", error)
            return 0.1
        finally:
            self._retrying_shutdown = False
        return None


_runtime = None


def register():
    global _runtime
    if _runtime is None:
        import bpy

        _runtime = AddonRuntime(bpy)
    _runtime.register()


def unregister():
    if _runtime is not None:
        _runtime.unregister()


def invalidate_image(image):
    from .features.grade.host import invalidate_source

    return invalidate_source(image)
