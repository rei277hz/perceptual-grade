"""Transient, latest-demand coordination for Grade Gizmo scopes."""

# pg-book: technical-report/en#grade-policy.vectorscope

from collections import OrderedDict, deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
import hashlib
from itertools import count
import shutil
import threading
import time

import numpy as np

from ...kernel.prepare import prepare
from ...kernel.settings import D65, Settings, OutputSettings
from ...kernel.output import inspect_output_rgb, output_rgb
from ...policy.scheduler import admitted as task_admitted
from ...runtime.publication import PublicationDeferred
from . import analysis, appearance_scope, output_scope, routes, tone_scope, warp_scope
from .capture import capture_loaded_image
from .policy import scope as policy
from .white_target import WhiteTarget


MAX_CAPTURE_BYTES = 512 * 512 * 4 * 4
CACHE_LIMIT = 8
CACHE_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class _InputAnalysis:
    vectorscope: np.ndarray
    tone_histogram: np.ndarray
    appearance: appearance_scope.AppearanceScope
    white_target: WhiteTarget | None = None
    warp: tuple[np.ndarray, ...] | None = None
    output: output_scope.OutputScope | None = None


@dataclass(frozen=True)
class _PixelAnalysis:
    value: _InputAnalysis
    timings: tuple
    started: int
    finished: int


@dataclass(frozen=True)
class _Payload:
    route: object
    settings: Settings
    source_epoch: int
    final_pixels: bool
    include_warp: bool = False
    include_output: bool = False
    affected_only: bool = False
    output_settings: OutputSettings = OutputSettings()

    @property
    def space(self):
        return self.settings.space

    def analyze(self, rgba):
        return self.evaluate(rgba).value

    def evaluate(self, rgba):
        return _analyze_pixels(self.settings, rgba, final_pixels=self.final_pixels,
                               include_warp=self.include_warp,
                               include_output=self.include_output,
                               affected_only=self.affected_only, output_settings=self.output_settings,
                               muted=bool(self.route.get("muted")))


@dataclass(frozen=True)
class _CaptureTicket:
    key: object
    generation: int
    capture_signature: str
    source_signature: str
    analysis_signature: str
    source_generation: int
    revision: int


@dataclass(frozen=True)
class _ActiveCapture:
    ticket: _CaptureTicket
    payload: _Payload
    job: object
    root: object


@dataclass(frozen=True)
class _ActiveAnalysis:
    ticket: _CaptureTicket
    samples: np.ndarray
    future: object
    source: str
    lookup_timing: tuple | None = None


@dataclass
class _PlaybackCapture:
    """One authorized input snapshot for the lifetime of an open playback binding."""

    signature: str
    domain: tuple
    samples: np.ndarray | None


def _capture_domain(route, space, affected_only=False):
    view = route.get("view", {})
    return (route.get("source_signature"), route.get("scene_key"), route.get("object_key"),
            view.get("viewport"), view.get("view_layer"), view.get("engine"), space,
            bool(affected_only) if route.get("stack") else False)


def _analyze_pixels(settings, rgba, *, final_pixels=False, include_warp=False,
                    include_output=False, affected_only=False, muted=False, output_settings=OutputSettings()):
    """Apply the complete prepared Grade before deriving scope plots."""
    started = time.perf_counter_ns()
    grade = prepare(settings)
    prepared_finished = time.perf_counter_ns()
    # Nonfinite and fully transparent observations contribute no density.
    pixels = np.asarray(rgba, dtype=np.float64)
    visible = np.isfinite(pixels).all(axis=-1) & (pixels[..., 3] > 0.)
    pixels = np.where(visible[..., None], pixels, 0.)
    affected = None
    if final_pixels:
        # A Stack capture already carries its own inspection selector.
        # Unaffected black pixels have undefined xy and drop out naturally.
        final_rgb = pixels
        final_appearance = grade.appearance_from_rgb(pixels)
        if affected_only and muted:
            affected = np.zeros(visible.shape, dtype=bool)
    elif include_output and affected_only:
        opened, limited, affected = inspect_output_rgb(grade.forward_rgb(pixels), output_settings)
        final_rgb = limited if output_settings.limit_to_gamut else opened
        final_appearance = grade.appearance_from_rgb(final_rgb)
    else:
        final_rgb = output_rgb(grade.forward_rgb(pixels), output_settings)
        final_appearance = grade.appearance_from_rgb(final_rgb)
    transform_finished = time.perf_counter_ns()
    if final_pixels:
        trace = analysis.analyze(final_rgb, np.eye(3), settings.space)
        white_target = None
    else:
        trace, white_target = analysis.analyze_with_white_target(
            final_rgb, np.eye(3), settings.space, sources=pixels,
        )
    vectorscope_finished = time.perf_counter_ns()
    histogram = tone_scope.histogram(final_appearance, settings.tone)
    histogram_finished = time.perf_counter_ns()
    distribution = appearance_scope.analyze(
        final_appearance, tone_scope.peak_j(settings.tone),
    )
    distribution_finished = time.perf_counter_ns()
    timings = [
        ("grade_prepare", started, prepared_finished),
        ("grade_transform", prepared_finished, transform_finished),
        ("result_vectorscope", transform_finished, vectorscope_finished),
        ("tone_histogram", vectorscope_finished, histogram_finished),
        ("appearance_distribution", histogram_finished, distribution_finished),
    ]
    warp = None
    finished = distribution_finished
    if include_warp:
        warp = warp_scope.analyze(final_rgb[..., :3], final_appearance,
                                  grade.tone.target, settings.space)
        finished = time.perf_counter_ns()
        timings.append(("warp_density", distribution_finished, finished))
    output = None
    if include_output:
        output = output_scope.analyze(final_rgb, settings.space, affected)
        output_finished = time.perf_counter_ns()
        timings.append(("output_chromaticity", finished, output_finished))
        finished = output_finished
    return _PixelAnalysis(
        _InputAnalysis(trace, histogram, distribution, white_target, warp, output),
        tuple(timings),
        started, finished,
    )


@dataclass(frozen=True)
class _AppearanceKey:
    editor: object


def _editor_key(key):
    return key.editor if isinstance(key, _AppearanceKey) else key


@dataclass(frozen=True)
class _Editor:
    binding: tuple
    frame: tuple
    stage: str


@dataclass(frozen=True)
class DisplayState:
    rgba: np.ndarray | None
    status: str
    error: str | None
    tone_histogram: np.ndarray | None = None
    appearance: appearance_scope.AppearanceScope | None = None
    appearance_status: str | None = None
    appearance_error: str | None = None
    warp: tuple[np.ndarray, ...] | None = None
    output: output_scope.OutputScope | None = None

    @property
    def brightness(self):
        return None if self.rgba is None else self.rgba[..., 3]


@dataclass(frozen=True)
class WhiteDragReceipt:
    editor: object
    binding: tuple
    frame: tuple
    capture_signature: str
    source_generation: int
    source_epoch: int
    grade_witness: str


@dataclass(frozen=True)
class _ScopeWatch:
    images: frozenset
    mesh_witnesses: object
    input_tree_pointers: frozenset
    owner_pointer: object
    owner_tree_pointer: object
    input_graph_covered: bool
    coverage_invariant: bool
    owner_kind: str
    has_render_layers: bool
    target_grade_pointer: int | None = None
    target_kernel_pointer: int | None = None
    superseded_output_pointers: frozenset = frozenset()

    @property
    def output_only_pointers(self):
        current = frozenset(
            pointer for pointer in (self.target_grade_pointer,
                                    self.target_kernel_pointer)
            if pointer is not None
        )
        return current | self.superseded_output_pointers


class ScopeRuntime:
    """Capture source pixels and derive Grade plots outside the draw callback."""

    def __init__(self, snapshot_scope, working_space, *, grade_settings, create_job,
                 gate=None, upstream_ready=None, clock=time.monotonic,
                 scheduler=None, consistency_keys=None, resource_ready=None,
                 analysis_executor=None, output_settings=None):
        self.snapshot_scope = snapshot_scope
        self.create_job = create_job
        self.grade_settings = grade_settings
        self.output_settings = output_settings or (lambda node: OutputSettings())
        self.working_space = working_space
        self.gate = gate
        self.upstream_ready = upstream_ready
        self.clock = clock
        # The application scheduler owns ordering when supplied. The scalar
        # scope policy below still owns generation and publication decisions.
        self.coordinator = scheduler
        self.consistency_keys = consistency_keys
        self.resource_ready = resource_ready
        self.scope_states = {}
        self.scheduler = policy.SchedulerState()
        self.demands = {}
        self.queue = deque()
        self.queued = {}
        self._plot_prerequisites = {}
        self._plot_grades = {}
        self._paused_capture = None
        self.on_display = None
        self.queue_tokens = count(1)
        self.payloads = {}
        self._input_analyses = {}
        self.displays = {}
        self.playing_scenes = set()
        self.playback_inputs = {}
        self.last_captures = {}
        self.samples = OrderedDict()
        self.sample_bytes = 0
        self.active = None
        self.analysis_active = None
        self.analysis_executor = (ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="vectorscope-analysis",
        ) if analysis_executor is None else analysis_executor)
        self._shutting_down = False
        self.editors = {}
        self.revisions = {}
        self.source_epochs = {}
        self.epoch = count(1)
        self.dependencies = {}
        self.watches = {}
        self._observations = threading.Lock()
        self._main_thread = threading.main_thread()
        self.timing = None

    def _record_timing(self, stage, started, finished, ticket, metadata=None):
        callback = self.timing
        if callback is None or started is None:
            return
        try:
            payload = self.payloads.get(ticket.key)
            details = {"clock": "host", "operation": "vectorscope_capture",
                       "capture_generation": ticket.generation}
            if payload is not None:
                details["owner_kind"] = payload.route["owner_kind"]
            details.update(metadata or {})
            callback(stage, started, finished, ticket, details)
        except Exception:
            # Diagnostics must never make a scope unavailable.
            pass

    def _clock(self):
        return time.perf_counter_ns() if self.timing is not None else None

    def _revision(self, key):
        with self._observations:
            return self.revisions.get(key, 0)

    @staticmethod
    def _key(node_editor_key):
        if isinstance(node_editor_key, list):
            return tuple(node_editor_key)
        return node_editor_key

    @staticmethod
    def _digest(value):
        return hashlib.sha256(repr(value).encode("utf8")).hexdigest()

    @staticmethod
    def _selection(node):
        return (int(node.id_data.as_pointer()), int(node.as_pointer()))

    @staticmethod
    def _target(node):
        grade = getattr(node, "pg_grade", None)
        return int(node.as_pointer()), None if grade is None else int(grade.as_pointer())

    def _scope_state(self, key):
        return self.scope_states.get(key, policy.ScopeState())

    def _dispatch(self, key, event, *, samples=None, trace=None, capture=None, timings=()):
        previous = self._scope_state(key)
        transition = policy.step(policy.State(previous, self.scheduler), event)
        self.scope_states[key] = transition.state.scope
        self.scheduler = transition.state.scheduler
        effects = transition.effects
        if event.kind in {"request", "derived_request"}:
            scope = transition.state.scope
            if scope.desired_generation is None:
                self.demands.pop(key, None)
            else:
                self.demands[key] = _CaptureTicket(
                    key, scope.desired_generation, scope.capture_signature,
                    scope.source_signature, scope.analysis_signature,
                    scope.source_generation, scope.revision,
                )
        elif event.kind in {"release", "unavailable", "reset", "playback_end"}:
            scope = transition.state.scope
            if scope.desired_generation is None:
                self.demands.pop(key, None)
        if (event.kind == "request" and self.coordinator is not None
                and previous.waiting and not transition.state.scope.waiting):
            self.coordinator.wake(self._task_key(key))
        if timings:
            ticket = self.demands[key]
            now = self._clock()
            self._record_timing("request", now, now, ticket)
            for stage, started, finished in timings:
                self._record_timing(stage, started, finished, ticket)
        self._apply(key, effects, event, samples=samples, trace=trace, capture=capture)
        if self.on_display is not None and (
                effects.publish or effects.clear or previous.failure_error
                != transition.state.scope.failure_error):
            self.on_display((_editor_key(key),))
        active_analysis = self.analysis_active
        task_key = self._task_key(key)
        if (self.coordinator is not None and active_analysis is not None
                and active_analysis.ticket.key == key
                and not self.coordinator.has(task_key)):
            self._register_task(key)
        return effects

    def _apply(self, key, effects, event, *, samples=None, trace=None, capture=None):
        if effects.clear:
            self.displays.pop(key, None)
            self._input_analyses.pop(key, None)
        if effects.remove_queue:
            self._remove_queued(key, event.ticket_generation,
                                 keep_task=event.kind == "started")
        if effects.enqueue:
            ticket = self.demands.get(key)
            if ticket is not None:
                self._enqueue(ticket, keep_priority=event.kind == "deferred")
        if effects.retain_samples and capture is not None:
            self._remember_samples(capture.capture_signature, samples)
            frozen = self.playback_inputs.get(key)
            if frozen is not None and frozen.signature == capture.capture_signature:
                frozen.samples = samples
            else:
                payload = self.payloads.get(key)
                demand = self.demands.get(key)
                if payload is not None and demand is not None and (
                        demand.capture_signature == capture.capture_signature):
                    self.last_captures[key] = (
                        capture.capture_signature,
                        _capture_domain(payload.route, payload.space, payload.affected_only),
                    )
        if effects.publish:
            started = self._clock()
            if isinstance(trace, _InputAnalysis):
                self._input_analyses[key] = (capture.analysis_signature, trace)
                trace = trace.vectorscope
            else:
                self._input_analyses.pop(key, None)
            self.displays[key] = trace
            if started is not None:
                demand = capture or self.demands.get(key)
                readout = policy.status(self._scope_state(key), self._revision(key), True)
                if demand is not None:
                    self._record_timing("publish", started, self._clock(), demand, {
                        "current": readout.status == "current",
                        "capture_generation": (
                            demand.generation if capture is None else capture.generation
                        ),
                    })
        if effects.start:
            queued = self.queued.get(key)
            if queued is not None and queued[1].generation == event.ticket_generation:
                self._start(queued[1])
        if effects.cancel and self.active is not None:
            ticket, job = self.active.ticket, self.active.job
            if ticket.key == key and ticket.generation == self._scope_state(key).active_generation:
                if self.coordinator is None:
                    job.cancel()
                else:
                    self._pause_scheduled(key)
        if (effects.cancel and self.analysis_active is not None
                and self.analysis_active.ticket.key == key):
            self.analysis_active.future.cancel()

    def _enqueue(self, ticket, *, keep_priority=False):
        queued = self.queued.get(ticket.key)
        previous_ticket = None if queued is None else queued[1]
        if queued is None:
            token = next(self.queue_tokens)
            self.queue.append((ticket.key, token))
        else:
            token, _previous = queued
        self.queued[ticket.key] = (token, ticket)
        if self.coordinator is None:
            return
        task_key = self._task_key(ticket.key)
        same_cached_source = (
            previous_ticket is not None
            and previous_ticket.capture_signature == ticket.capture_signature
            and self._cached_samples(ticket.capture_signature) is not None
            and self.coordinator.has(task_key)
        )
        if same_cached_source or (keep_priority and self.coordinator.has(task_key)):
            self.coordinator.wake(task_key)
            return
        self._register_task(ticket.key)

    @staticmethod
    def _task_key(key):
        return ("vectorscope_capture", key)

    def focus(self, key):
        if self.coordinator is not None:
            self.coordinator.focus(key)

    def _register_task(self, key):
        if self.coordinator is None:
            return
        task_key = self._task_key(key)
        editor_key = _editor_key(key)
        ticket = self.demands.get(key)
        cached = (ticket is not None
                  and self._cached_samples(ticket.capture_signature) is not None)
        prerequisites = () if cached else self._plot_prerequisites.get(key, ())
        needs_gpu = self._capture_needs_gpu(key)
        self.coordinator.submit(
            task_key,
            "plot",
            lambda key=key, needs_gpu=needs_gpu: self._advance_scheduled_with_resource(
                key, needs_gpu,
            ),
            on_pause=lambda key=key: self._pause_scheduled(key),
            on_error=lambda error, key=key: self._scheduled_error(key, error),
            pause_group="capture",
            ready=lambda key=key: self._task_ready(key),
            editor=editor_key,
            prerequisites=prerequisites,
            resources=("gpu",) if needs_gpu else (),
            playback_capture=not cached,
            playback_scope=key in self.playback_inputs,
            playback_scope_active=lambda: (key in self.playback_inputs
                                           and self.analysis_active is not None
                                           and self.analysis_active.ticket.key == key),
        )

    def _capture_needs_gpu(self, key):
        analysis_active = self.analysis_active
        if analysis_active is not None and analysis_active.ticket.key == key:
            return False
        ticket = self.demands.get(key)
        return (ticket is not None
                and self._cached_samples(ticket.capture_signature) is None)

    def _advance_scheduled_with_resource(self, key, needs_gpu):
        if (self.analysis_active is not None
                and self.analysis_active.ticket.key == key):
            return self._advance_scheduled(key)
        if (needs_gpu and self.resource_ready is not None
                and not self.resource_ready()):
            return 1 / 60
        return self._advance_scheduled(key)

    def _task_ready(self, key):
        if self._paused_capture is not None:
            return False
        if self.active is not None and self.active.ticket.key == key:
            return True
        if (self.analysis_active is not None
                and self.analysis_active.ticket.key == key):
            return True
        if key not in self.queued or self._scope_state(key).waiting:
            return False
        ticket = self.demands.get(key)
        if (ticket is not None
                and self._cached_samples(ticket.capture_signature) is not None):
            return True
        editor = self.editors.get(key)
        if editor is not None and editor.frame[0] in self.playing_scenes:
            return False
        return (self.upstream_ready is None
                or self.upstream_ready(self._plot_grades.get(key, ())))

    def _pause_scheduled(self, key):
        active = self.active
        if (active is not None and active.ticket.key == key
                and self._paused_capture is None):
            self._paused_capture = active.ticket
            active.job.cancel()
            if not self._shutting_down and self.coordinator.phase != "closed":
                self.coordinator.submit(
                    self._retirement_task_key(), "lifecycle", self._retire_paused_capture,
                    pause_group="capture", resources=("gpu",),
                )

    def _retirement_task_key(self):
        return ("vectorscope_retirement", id(self))

    def _scheduled_error(self, key, error):
        if key in self.queued:
            self._unavailable(key, error, self._revision(key))

    def _retire_paused_capture(self):
        if self.active is None:
            return None
        ticket, job, root = (
            self.active.ticket, self.active.job, self.active.root,
        )
        if self._paused_capture != ticket:
            return None
        try:
            if not job.retired():
                return 1 / 60
        except Exception as error:
            self._scheduled_error(ticket.key, error)
            raise
        if root is not None:
            shutil.rmtree(root, ignore_errors=True)
        self.active = None
        self._paused_capture = None
        self._dispatch_ticket(ticket, "deferred", resume=True)
        return None

    def _withdraw_task(self, key):
        if self.coordinator is not None:
            self.coordinator.withdraw(self._task_key(key))

    def _advance_scheduled(self, key):
        """Advance one capture phase for the coordinator's task slot."""
        queued = self.queued.get(key)
        active = self.active
        analysis_active = self.analysis_active
        if active is None and analysis_active is None and queued is None:
            return None
        if self._paused_capture is not None:
            return 1 / 60
        if analysis_active is not None:
            if analysis_active.ticket.key != key:
                return 1 / 60
            self._poll_analysis_once()
            return (1 / 60 if self.analysis_active is not None or key in self.queued
                    else None)
        if active is not None and active.ticket.key != key:
            return 1 / 60
        if active is None:
            ticket = queued[1]
            self._dispatch(key, policy.Event("schedule", ticket_generation=ticket.generation))
            active = self.active
            return 1 / 60 if active is not None or key in self.queued else None
        self._poll_active_once()
        return 1 / 60 if self.active is not None or key in self.queued else None

    def _remove_queued(self, key, generation=None, *, keep_task=False):
        queued = self.queued.get(key)
        if queued is None:
            return
        token, ticket = queued
        if generation is not None and ticket.generation != generation:
            return
        del self.queued[key]
        self.queue.remove((key, token))
        active = self.active
        analysis_active = self.analysis_active
        task_is_in_flight = (
            active is not None and active.ticket.key == key
            or analysis_active is not None and analysis_active.ticket.key == key
        )
        if self.coordinator is not None and not keep_task and not task_is_in_flight:
            self.coordinator.withdraw(self._task_key(key))

    def _dispatch_ticket(self, ticket, kind, *, samples=None, trace=None, **values):
        return self._dispatch(
            ticket.key,
            policy.Event(kind, ticket_generation=ticket.generation, **values),
            samples=samples,
            trace=trace,
            capture=ticket,
        )

    def _schedule_next(self):
        if self.coordinator is not None:
            return
        if self.active is not None or self.scheduler.busy:
            return
        for key, token in tuple(self.queue):
            queued = self.queued.get(key)
            if queued is None or queued[0] != token:
                continue
            ticket = queued[1]
            effects = self._dispatch(
                key,
                policy.Event("schedule", ticket_generation=ticket.generation),
            )
            if effects.start:
                return

    def _remember_samples(self, signature, rgba):
        rgba.setflags(write=False)
        previous = self.samples.pop(signature, None)
        if previous is not None:
            self.sample_bytes -= previous.nbytes
        self.samples[signature] = rgba
        self.sample_bytes += rgba.nbytes
        while (len(self.samples) > CACHE_LIMIT or self.sample_bytes > CACHE_BYTES):
            _key, removed = self.samples.popitem(last=False)
            self.sample_bytes -= removed.nbytes

    def _cached_samples(self, signature):
        samples = self.samples.get(signature)
        if samples is not None:
            self.samples.move_to_end(signature)
        else:
            for frozen in self.playback_inputs.values():
                if frozen.signature == signature and frozen.samples is not None:
                    return frozen.samples
        return samples

    @staticmethod
    def _validated_samples(rgba):
        import numpy as np

        values = np.asarray(rgba, dtype=np.float32)
        if (values.ndim != 3 or values.shape[-1] != 4
                or values.size * values.dtype.itemsize > MAX_CAPTURE_BYTES
                or min(values.shape[:2]) < 1):
            raise ValueError("Vectorscope capture returned invalid or oversized RGBA pixels")
        return np.ascontiguousarray(values)

    @staticmethod
    def _mesh_witness(mesh):
        try:
            return routes.vectorscope_mesh_witness(mesh)
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            return None

    def playback_begin(self, scene_pointer):
        if scene_pointer in self.playing_scenes or self._shutting_down:
            return ()
        keys = tuple(key for key, editor in self.editors.items()
                     if editor.frame[0] == scene_pointer)
        for key in keys:
            ticket = self.demands.get(key)
            payload = self.payloads.get(key)
            if ticket is None or payload is None:
                continue
            domain = _capture_domain(payload.route, payload.space, payload.affected_only)
            active = self.active
            analysis = self.analysis_active
            signature = ticket.capture_signature
            samples = self._cached_samples(signature)
            previous = self.last_captures.get(key)
            if samples is None and previous is not None and previous[1] == domain:
                samples = self._cached_samples(previous[0])
                if samples is not None:
                    signature = previous[0]
            if (samples is None and active is None and analysis is None
                    and key in self.queued and self.coordinator is not None
                    and threading.current_thread() is self._main_thread):
                self.coordinator.dispatch_playback_capture(self._task_key(key))
                samples = self._cached_samples(signature)
            active = self.active
            analysis = self.analysis_active
            has_capture = (active is not None and self._paused_capture is None
                           and active.ticket.key == key
                           and active.ticket.capture_signature == ticket.capture_signature)
            if has_capture:
                signature = ticket.capture_signature
                samples = self._cached_samples(signature)
            if (analysis is not None and analysis.ticket.key == key
                    and analysis.ticket.capture_signature == ticket.capture_signature):
                samples = analysis.samples
                signature = ticket.capture_signature
            if samples is not None or has_capture:
                self.playback_inputs[key] = _PlaybackCapture(signature, domain, samples)
                if self.coordinator is not None:
                    self.coordinator.mark_playback_scope(self._task_key(key), True)
            elif self._scope_state(key).desired_generation is not None:
                self._release_playback_demand(key)
        self.playing_scenes.add(scene_pointer)
        return keys

    def _release_playback_demand(self, key, *, stopped=False):
        self.playback_inputs.pop(key, None)
        if self.coordinator is not None:
            self.coordinator.mark_playback_scope(self._task_key(key), False)
        event = policy.Event("playback_end" if stopped else "release")
        self._dispatch(key, event)
        self._dispatch(_AppearanceKey(key), event)

    def playback_end(self, scene_pointer):
        if scene_pointer not in self.playing_scenes:
            return ()
        self.playing_scenes.remove(scene_pointer)
        keys = tuple(key for key, editor in self.editors.items()
                     if editor.frame[0] == scene_pointer)
        for key in keys:
            self._release_playback_demand(key, stopped=True)
            self.last_captures.pop(key, None)
            self.source_epochs[key] = next(self.epoch)
            self._mark_source_changed(key)
        return keys

    def has_editor(self, key):
        """Return whether the host still owns an observed editor binding."""
        key = self._key(key)
        with self._observations:
            return key in self.editors

    def observe_editor(self, key, context, node, viewport=None, *, frame, stage,
                       dragging, viewport_for=None, affected_only=False):
        """Reconcile one editor's input and appearance demands on the host timer."""
        if self._shutting_down or (self.coordinator is not None
                                  and not task_admitted("plot", self.coordinator.phase)):
            return None
        key = self._key(key)
        editor = _Editor(self._target(node), frame, stage)
        with self._observations:
            previous = self.editors.get(key)
        if previous is not None and (previous.binding != editor.binding
                                     or previous.frame[0] != frame[0]):
            self.release(key)
        with self._observations:
            self.editors[key] = editor
        appearance = _AppearanceKey(key)
        appearance_enabled = stage == "TONE"
        input_revision = self._revision(key)
        appearance_revision = self._revision(appearance)
        try:
            if viewport_for is not None:
                viewport = viewport_for()
        except Exception as error:
            self._unavailable(key, error, input_revision)
            if appearance_enabled:
                self._unavailable(appearance, error, appearance_revision)
            return self.display_state(key, node, frame=frame, stage=stage)
        source = self._observe(key, context, node, viewport, affected_only)

        if not appearance_enabled:
            appearance_state = self._scope_state(appearance)
            if appearance_state.desired_generation is not None:
                self._release(appearance)
        elif source is not None:
            try:
                self._observe_appearance(key, node)
            except Exception as error:
                self._unavailable(appearance, error, appearance_revision)
        else:
            input_state = self._scope_state(key)
            if input_state.failure_error is not None:
                self._unavailable(appearance, input_state.failure_error, appearance_revision)
        return self.display_state(key, node, frame=frame, stage=stage)

    def _observe_appearance(self, editor, node):
        key = _AppearanceKey(editor)
        input_demand = self.demands.get(editor)
        if input_demand is None:
            return
        revision = self._revision(key)
        samples = self._appearance_inputs(editor, node)
        effects = self._dispatch(key, policy.Event(
            "derived_request", capture_signature=input_demand.capture_signature,
            source_signature=input_demand.capture_signature,
            analysis_signature=input_demand.analysis_signature,
            source_generation=input_demand.source_generation,
            analysis_generation=input_demand.generation,
            ready=samples is not None, revision=revision,
        ))
        if effects.evaluate_derived and samples is not None:
            cached = self._input_analyses.get(editor)
            if cached is not None and cached[0] == input_demand.analysis_signature:
                analysis_result = cached[1]
                self._publish_appearance(input_demand, analysis_result)
            elif not self._tone_task_pending(editor):
                self._queue_cached_analysis(editor, input_demand)
                if self.coordinator is None:
                    self._schedule_next()

    def _tone_task_pending(self, editor):
        if (editor in self.queued
                or self.active is not None and self.active.ticket.key == editor
                or self.analysis_active is not None
                and self.analysis_active.ticket.key == editor):
            return True
        return (self.coordinator is not None
                and self.coordinator.has(self._task_key(editor)))

    def _queue_cached_analysis(self, editor, current):
        revision = self._revision(editor) + 1
        with self._observations:
            self.revisions[editor] = revision
        self._dispatch(editor, policy.Event(
            "request", capture_signature=current.capture_signature,
            source_signature=current.source_signature,
            analysis_signature=current.analysis_signature,
            ready=True, revision=revision,
        ))

    def _publish_appearance(self, input_ticket, analysis_result):
        editor = input_ticket.key
        current = self.demands.get(editor)
        key = _AppearanceKey(editor)
        appearance_ticket = self.demands.get(key)
        if (current is None
                or current.capture_signature != input_ticket.capture_signature
                or current.source_signature != input_ticket.source_signature
                or current.source_generation != input_ticket.source_generation
                or current.generation < input_ticket.generation
                or appearance_ticket is None
                or appearance_ticket.capture_signature != input_ticket.capture_signature
                or appearance_ticket.source_generation != input_ticket.source_generation):
            return
        effects = self._dispatch(key, policy.Event(
            "derived_result", ticket_generation=appearance_ticket.generation,
            capture_signature=appearance_ticket.capture_signature,
            source_signature=appearance_ticket.source_signature,
            analysis_signature=input_ticket.analysis_signature,
            source_generation=input_ticket.source_generation,
            analysis_generation=input_ticket.generation,
            revision=appearance_ticket.revision, success=True,
        ), trace=analysis_result.appearance)
    def _analyze_payload(self, payload, rgba):
        analyzed = payload.evaluate(rgba)
        return analyzed.value, analyzed.timings

    def _appearance_inputs(self, editor, node):
        payload = self.payloads.get(editor)
        state = self._scope_state(editor)
        if (not isinstance(payload, _Payload)
                or state.desired_generation is None
                or state.published_source_generation != state.source_generation):
            return None
        with self._observations:
            observed = self.editors.get(editor)
            if (observed is None or observed.binding != self._target(node)
                    or self.source_epochs.get(editor) != payload.source_epoch):
                return None
        demand = self.demands.get(editor)
        if demand is None:
            return None
        return self._cached_samples(demand.capture_signature)

    def _observe(self, key, context, node, viewport, affected_only):
        if threading.current_thread() is not self._main_thread:
            raise RuntimeError("Vectorscope observation must run on Blender's main thread")
        revision = self._revision(key)
        frame = self.editors[key].frame
        try:
            playing = self.editors[key].frame[0] in self.playing_scenes
            frozen = self.playback_inputs.get(key)
            if playing and frozen is None:
                return None
            route_started = self._clock()
            dependencies = []
            upstream = []
            watch = {}
            route_options = {"dependencies": dependencies,
                             "upstream_grades": upstream, "watch": watch}
            route = routes.describe_vectorscope(
                node, context, viewport,
                inspect_output=bool(self.editors[key].stage == "OUTPUT"
                                    and affected_only),
                **route_options,
            )
            settings = self.grade_settings(
                node, frame=frame, context=context,
                inspect_output=bool(self.editors[key].stage == "OUTPUT"
                                    and affected_only
                                    and not getattr(node, "mute", False)),
            )
            if not isinstance(settings, Settings):
                raise TypeError("Vectorscope Grade callback must return complete Settings")
            space = settings.space
            selection = self._selection(node), self._target(node)
            if frozen is not None and _capture_domain(route, space, affected_only) != frozen.domain:
                self._release_playback_demand(key)
                return None
            pointers = frozenset(
                int(item.as_pointer()) for item in dependencies
                if getattr(item, "as_pointer", None) is not None
            )
            with self._observations:
                self.dependencies[key] = pointers
                previous_watch = self.watches.get(key)
                epoch = self.source_epochs.get(key)
                if epoch is None:
                    epoch = next(self.epoch)
                    self.source_epochs[key] = epoch
            mesh_witnesses = {}
            needs_mesh_witnesses = (route["owner_kind"] in {"material", "world"}
                                    or route["owner_kind"] == "compositor"
                                    and route.get("has_render_layers", False))
            if needs_mesh_witnesses:
                previous_meshes = ({} if previous_watch is None
                                   else previous_watch.mesh_witnesses)
                for dependency in dependencies:
                    kind = str(getattr(getattr(dependency, "bl_rna", None),
                                       "identifier", type(dependency).__name__))
                    if kind != "Mesh":
                        continue
                    pointer = int(dependency.as_pointer())
                    if pointer in previous_meshes:
                        mesh_witnesses[pointer] = previous_meshes[pointer]
                    else:
                        mesh_witnesses[pointer] = self._mesh_witness(dependency)
            input_dependencies = frozenset(watch.get("input_dependency_pointers", ()))
            superseded_outputs = frozenset() if previous_watch is None else frozenset(
                pointer for pointer in previous_watch.output_only_pointers
                if pointer in pointers and pointer not in input_dependencies
            )
            scope_watch = _ScopeWatch(
                frozenset(pointer for pointer, kind in (
                    (int(item.as_pointer()), str(getattr(
                        getattr(item, "bl_rna", None), "identifier", type(item).__name__)))
                    for item in dependencies
                    if getattr(item, "as_pointer", None) is not None
                ) if kind == "Image"),
                mesh_witnesses,
                frozenset(watch.get("input_tree_pointers", ())),
                watch.get("owner_pointer"), watch.get("owner_tree_pointer"),
                bool(watch.get("input_graph_covered", False)),
                bool(watch.get("coverage_invariant", False)),
                route["owner_kind"], bool(route.get("has_render_layers", False)),
                watch.get("target_grade_pointer"),
                watch.get("target_kernel_pointer"),
                superseded_outputs,
            )
            with self._observations:
                self.watches[key] = scope_watch
            source_signature = self._digest((selection, route["source_signature"]))
            capture_identity = (route["capture_signature"], selection, epoch,
                                bool(affected_only) if route.get("stack") else False)
            capture_signature = (frozen.signature if frozen is not None
                                 else self._digest(capture_identity))
            final_pixels = bool(getattr(node, "mute", False) or route.get("capture_output"))
            include_warp = self.editors[key].stage == "WARP"
            include_output = self.editors[key].stage == "OUTPUT"
            output_settings = self.output_settings(node)
            analysis_signature = self._analysis_signature(
                capture_signature, settings, final_pixels, include_warp,
                include_output, affected_only, output_settings,
            )
            route_finished = self._clock()
            previous = self.demands.get(key)
            changed = (previous is None or previous.capture_signature != capture_signature
                       or previous.analysis_signature != analysis_signature
                       or previous.source_signature != source_signature
                       or previous.revision != revision)
            grades = tuple(upstream)
            samples = self._cached_samples(capture_signature)
            ready = (self.coordinator is not None or samples is not None
                     or self.upstream_ready is None or self.upstream_ready(grades))
            if changed:
                capture_started = self._clock()
                payload = _Payload(route, settings, epoch, final_pixels, include_warp,
                                   include_output, affected_only, output_settings)
                capture_finished = self._clock()
                lookup_finished = self._clock()
                timings = ()
                if route_started is not None:
                    timings = (
                        ("route_signature", route_started, route_finished),
                        ("grade_settings", capture_started, capture_finished),
                        ("cache_lookup", capture_finished, lookup_finished),
                    )
                self.payloads[key] = payload
                self._plot_grades[key] = grades
                if self.consistency_keys is not None:
                    self._plot_prerequisites[key] = tuple(self.consistency_keys(grades))
                self._dispatch(key, policy.Event(
                    "request", capture_signature=capture_signature,
                    source_signature=source_signature, analysis_signature=analysis_signature,
                    ready=ready, revision=revision,
                ), timings=timings)
                if self.coordinator is None and samples is not None:
                    self._schedule_next()
            elif ready == self._scope_state(key).waiting:
                self._dispatch(key, policy.Event(
                    "request", capture_signature=capture_signature,
                    source_signature=source_signature, analysis_signature=analysis_signature,
                    ready=ready, revision=revision,
                ))
            return route, upstream
        except Exception as error:
            self._unavailable(key, error, revision)

    def _analysis_signature(self, capture_signature, settings, final_pixels=False,
                            include_warp=False, include_output=False, affected_only=False,
                            output_settings=OutputSettings()):
        return self._digest((capture_signature, settings, final_pixels, include_warp,
                             include_output, affected_only, output_settings))

    def _white_drag_receipt(self, key, node, frame):
        demand = self.demands.get(key)
        payload = self.payloads.get(key)
        if (frame[0] in self.playing_scenes or demand is None
                or not isinstance(payload, _Payload)
                or getattr(node, "mute", False)
                or getattr(node, "pg_use_bake", False)
                or self._scope_state(key).waiting):
            return None
        with self._observations:
            editor = self.editors.get(key)
            if (editor is None or editor.frame != frame or editor.stage != "LINEAR"
                    or editor.binding != self._target(node)
                    or self.source_epochs.get(key) != payload.source_epoch):
                return None
        settings = self.grade_settings(node, frame=frame)
        witness = self._digest((replace(settings, linear=replace(settings.linear, source_xy=D65)),
                                self.output_settings(node)))
        return WhiteDragReceipt(key, self._target(node), frame, demand.capture_signature,
                                demand.source_generation, payload.source_epoch, witness)

    def begin_white_drag(self, key, node, *, frame):
        key = self._key(key)
        receipt = self._white_drag_receipt(key, node, frame)
        if (receipt is None or policy.status(
                self._scope_state(key), self._revision(key), True,
        ).status != "current"):
            return None
        demand = self.demands.get(key)
        settings = self.grade_settings(node, frame=frame)
        if (demand is None
                or demand.analysis_signature != self._analysis_signature(
                    demand.capture_signature, settings, output_settings=self.output_settings(node),
                )):
            return None
        cached = self._input_analyses.get(key)
        if cached is None or cached[0] != demand.analysis_signature:
            return None
        target = cached[1].white_target
        if target is None:
            return None
        return receipt, target, settings

    def white_drag_current(self, receipt, node, *, frame, stage):
        return (stage == "LINEAR"
                and self._white_drag_receipt(receipt.editor, node, frame) == receipt)

    def display_state(self, key, node, *, frame, stage):
        """Read display receipts against live context without resolving a route."""
        key = self._key(key)
        appearance = _AppearanceKey(key)
        with self._observations:
            editor = self.editors.get(key)
            revision = self.revisions.get(key, 0)
            appearance_revision = self.revisions.get(appearance, 0)
            source_epoch = self.source_epochs.get(key)
        plot = self.displays.get(key)
        payload = self.payloads.get(key)
        space_matches = (not isinstance(payload, _Payload)
                         or payload.space == self.working_space())
        epoch_matches = not isinstance(payload, _Payload) or payload.source_epoch == source_epoch
        tone = stage == "TONE"
        cached_analysis = self._input_analyses.get(key)
        readout = policy.project(
            self._scope_state(key), self._scope_state(appearance),
            editor is not None and editor.binding == self._target(node)
            and editor.stage == stage and editor.frame[0] == frame[0],
            editor is not None and frame == editor.frame and space_matches and epoch_matches,
            tone, plot is not None,
            revision, appearance_revision,
        )
        if frame[0] in self.playing_scenes:
            readout = policy.playback_readout(readout)
        if not readout.visible:
            return None
        plot = plot if readout.input_show_plot else None
        if stage == "WARP":
            warp = (cached_analysis[1].warp
                    if plot is not None and cached_analysis is not None else None)
            return DisplayState(
                None, readout.input_status, readout.input_error, warp=warp,
            )
        if stage == "OUTPUT":
            output = (cached_analysis[1].output
                      if plot is not None and cached_analysis is not None else None)
            return DisplayState(
                None, readout.input_status, readout.input_error, output=output,
            )
        if readout.appearance_status == "none":
            return DisplayState(plot, readout.input_status, readout.input_error)
        trace = None
        if readout.appearance_show_plot:
            trace = self.displays.get(appearance)
        histogram = (cached_analysis[1].tone_histogram
                     if tone and cached_analysis is not None and readout.input_show_plot else None)
        return DisplayState(None, readout.input_status, readout.input_error, histogram, trace,
                            readout.appearance_status, readout.appearance_error)

    def record_draw(self, key, trace):
        if self.timing is None or self.displays.get(key) is not trace:
            return
        status = policy.status(self._scope_state(key), self._revision(key), True)
        if status.status != "current":
            return
        ticket = self.demands.get(key)
        if ticket is not None:
            now = self._clock()
            self._record_timing("draw", now, now, ticket)

    def _start(self, ticket):
        payload = self.payloads[ticket.key]
        root = None
        try:
            editor = self.editors.get(ticket.key)
            playing = editor is not None and editor.frame[0] in self.playing_scenes
            frozen = self.playback_inputs.get(ticket.key)
            if playing and (frozen is None or ticket.capture_signature != frozen.signature):
                self._dispatch_ticket(ticket, "deferred")
                return
            lookup_started = self._clock()
            samples = self._cached_samples(ticket.capture_signature)
            if samples is not None:
                lookup_finished = self._clock()
                self._begin_analysis(
                    ticket, payload, samples, "cached",
                    lookup_timing=(lookup_started, lookup_finished),
                )
                return
            if playing:
                self._dispatch_ticket(ticket, "deferred")
                return
            gate = None if self.gate is None else self.gate()
            with nullcontext() if gate is None else gate.commit():
                direct_started = self._clock()
                rgba = capture_loaded_image(payload.route)
                direct_finished = self._clock()
                if rgba is None:
                    snapshot_started = self._clock()
                    root, snapshot, images = self.snapshot_scope(payload.route)
                    snapshot_finished = self._clock()
            self._record_timing("direct_readback", direct_started, direct_finished, ticket)
            if rgba is None:
                self._record_timing("snapshot", snapshot_started, snapshot_finished, ticket)
                inputs = {"snapshot_path": str(snapshot), "images": images,
                          "route": payload.route}
                profile = {} if self.timing is None else {"profile": True}
                job = self.create_job(inputs, operation="vectorscope_capture", **profile)
                self.active = _ActiveCapture(ticket, payload, job, root)
                self._dispatch_ticket(ticket, "started")
                return
            rgba = self._validated_samples(rgba)
            self._begin_analysis(ticket, payload, rgba, "direct")
        except PublicationDeferred:
            if root is not None:
                shutil.rmtree(root, ignore_errors=True)
            self._dispatch_ticket(ticket, "deferred")
        except Exception as error:
            if root is not None:
                shutil.rmtree(root, ignore_errors=True)
            self.active = None
            self._dispatch_ticket(
                ticket, "capture_result", error=str(error),
                revision=self._revision(ticket.key),
            )

    def poll(self):
        """Advance at most one helper response without waiting for its render."""
        if threading.current_thread() is not self._main_thread:
            raise RuntimeError("Vectorscope helper polling must run on Blender's main thread")
        if self.coordinator is not None:
            analysis_active = self.analysis_active
            if (analysis_active is not None
                    and not self.coordinator.has(self._task_key(analysis_active.ticket.key))):
                self._register_task(analysis_active.ticket.key)
            return bool(self.active is not None or self.analysis_active is not None
                        or self.queued)
        if self.active is None:
            if self.analysis_active is not None:
                return self._poll_analysis_once()
            self._schedule_next()
            return (self.active is not None or self.analysis_active is not None
                    or bool(self.queue))
        return self._poll_active_once()

    def _poll_active_once(self):
        active = self.active
        ticket, payload, job, root = (
            active.ticket, active.payload, active.job, active.root,
        )
        rgba = None
        try:
            poll_started = self._clock()
            worker_result = job.advance()
            self._record_timing("helper_poll", poll_started, self._clock(), ticket)
            if worker_result is None:
                return True
            scope = self._scope_state(ticket.key)
            if (policy.result_current(scope, ticket.generation)
                    and (self.coordinator is None or scope.capture_signature == ticket.capture_signature)):
                rgba = self._validated_samples(worker_result["rgba"])
            if rgba is not None and self.timing is not None and job.timings:
                metadata = {"helper_reused": job.helper_reused,
                            "capture_width": rgba.shape[1], "capture_height": rgba.shape[0]}
                for stage, started, finished, clock in job.timings:
                    self._record_timing(stage, started, finished, ticket,
                                        dict(metadata, clock=clock))
        except Exception as error:
            failure = str(error)
        else:
            failure = None
        if root is not None:
            shutil.rmtree(root, ignore_errors=True)
        self.active = None
        if failure is None and rgba is not None:
            try:
                self._begin_analysis(ticket, payload, rgba, "helper")
            except Exception as error:
                self._dispatch_ticket(
                    ticket, "capture_result", success=False, error=str(error),
                    revision=self._revision(ticket.key),
                )
                return bool(self.queue)
            return bool(self.analysis_active is not None or self.queue)
        self._dispatch_ticket(
            ticket, "capture_result", success=failure is None,
            error=failure, revision=self._revision(ticket.key),
            allow_lagging=self.coordinator is None,
            samples=None,
        )
        return bool(self.queue)

    def _begin_analysis(self, ticket, payload, samples, source, *, lookup_timing=None):
        if self.analysis_active is not None:
            raise RuntimeError("Vectorscope analysis worker already has active demand")
        samples.setflags(write=False)
        future = self.analysis_executor.submit(payload.evaluate, samples)
        self.analysis_active = _ActiveAnalysis(
            ticket, samples, future, source, lookup_timing,
        )
        if self.coordinator is not None:
            self.coordinator.release_resources(
                self._task_key(ticket.key), ("gpu",),
            )
        if future.done():
            self._poll_analysis_once()

    def _poll_analysis_once(self):
        if threading.current_thread() is not self._main_thread:
            raise RuntimeError("Vectorscope analysis publication must run on Blender's main thread")
        active = self.analysis_active
        if active is None or not active.future.done():
            return active is not None
        self.analysis_active = None
        ticket = active.ticket
        try:
            analyzed = active.future.result()
            if active.lookup_timing is not None:
                started, finished = active.lookup_timing
                self._record_timing("cache_lookup", started, finished, ticket)
            if active.source == "cached":
                self._record_timing(
                    "cached_density", analyzed.started, analyzed.finished, ticket,
                    {"capture_width": active.samples.shape[1],
                     "capture_height": active.samples.shape[0]},
                )
            for stage, started, finished in analyzed.timings:
                self._record_timing(stage, started, finished, ticket,
                                    {"capture_width": active.samples.shape[1],
                                     "capture_height": active.samples.shape[0]})
            scope = self._scope_state(ticket.key)
            current = (policy.result_current(scope, ticket.generation)
                       and (self.coordinator is None
                            or scope.capture_signature == ticket.capture_signature))
            result = analyzed.value if current else None
            failure = None
        except CancelledError:
            result = None
            failure = None
        except Exception as error:
            result = None
            failure = str(error)

        self._dispatch_ticket(
            ticket, "capture_result", success=failure is None,
            error=failure, revision=self._revision(ticket.key),
            analysis_signature=ticket.analysis_signature,
            allow_lagging=result is not None,
            samples=active.samples if result is not None else None,
            trace=result,
        )
        if result is not None:
            self._publish_appearance(ticket, result)
            current = self.demands.get(ticket.key)
            if (current is not None
                    and current.capture_signature == ticket.capture_signature
                    and current.source_signature == ticket.source_signature
                    and current.source_generation == ticket.source_generation
                    and current.analysis_signature != ticket.analysis_signature):
                self._queue_cached_analysis(ticket.key, current)
        return bool(self.analysis_active is not None or self.queued)

    def invalidate(self, _scene=None, changed_ids=()):
        """Advance only source revisions whose captured dependencies changed."""
        identifiers = {}
        for value in changed_ids:
            try:
                pointer = int(value.as_pointer())
                kind = str(getattr(getattr(value, "bl_rna", None),
                                   "identifier", type(value).__name__))
            except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                continue
            if pointer:
                identifiers[pointer] = (kind, value)
        if not identifiers:
            return ()
        affected = []
        with self._observations:
            for key, dependencies in self.dependencies.items():
                watch = self.watches.get(key)
                if watch is None:
                    if dependencies & identifiers.keys():
                        self.source_epochs[key] = next(self.epoch)
                        self._mark_source_changed(key)
                        affected.append(key)
                    continue

                matching = {pointer: identifiers[pointer]
                            for pointer in dependencies & identifiers.keys()}
                output_pointers = watch.output_only_pointers
                matching = {pointer: value for pointer, value in matching.items()
                            if pointer not in output_pointers}
                changed = False
                pixels_changed = False
                current_meshes = dict(watch.mesh_witnesses)
                for pointer, (kind, value) in matching.items():
                    if kind == "Image":
                        if pointer in watch.images:
                            changed = True
                            pixels_changed = True
                        continue
                    if kind == "Mesh":
                        relevant = (watch.owner_kind in {"material", "world"}
                                    or watch.owner_kind == "compositor"
                                    and watch.has_render_layers)
                        if not relevant:
                            continue
                        previous = current_meshes.get(pointer)
                        if pointer not in current_meshes:
                            changed = True
                            pixels_changed = True
                            continue
                        current = self._mesh_witness(value)
                        if previous is None or current is None or current != previous:
                            changed = True
                            pixels_changed = True
                            current_meshes[pointer] = current
                        continue
                    if kind in {"Curve", "Curves", "PointCloud", "Volume"}:
                        if (watch.owner_kind in {"material", "world"}
                                or watch.owner_kind == "compositor"
                                and watch.has_render_layers):
                            changed = True
                            pixels_changed = True
                        continue
                    if watch.owner_kind in {"material", "world"}:
                        if not self._covered_shader_dependency(pointer, watch):
                            changed = True
                    elif (watch.owner_kind == "compositor" and watch.has_render_layers
                          and not (watch.input_graph_covered
                                   and pointer in watch.input_tree_pointers)):
                        changed = True

                if changed:
                    # Recheck semantic dependencies against the next frozen route.
                    # Pixel payload changes that lack a complete route signature
                    # also advance the capture epoch immediately.
                    if pixels_changed:
                        self.source_epochs[key] = next(self.epoch)
                    self._mark_source_changed(key)
                    affected.append(key)
                if current_meshes != watch.mesh_witnesses:
                    self.watches[key] = _ScopeWatch(
                        watch.images, current_meshes, watch.input_tree_pointers,
                        watch.owner_pointer, watch.owner_tree_pointer,
                        watch.input_graph_covered, watch.coverage_invariant,
                        watch.owner_kind,
                        watch.has_render_layers,
                        watch.target_grade_pointer,
                        watch.target_kernel_pointer,
                        watch.superseded_output_pointers,
                    )
        return tuple(dict.fromkeys(_editor_key(key) for key in affected))

    def _mark_source_changed(self, key):
        """Dirty the source receipt and its paired appearance receipt."""
        self.revisions[key] = self.revisions.get(key, 0) + 1
        if isinstance(key, _AppearanceKey):
            return
        appearance = _AppearanceKey(key)
        editor = self.editors.get(key)
        if editor is not None and editor.stage == "TONE":
            self.revisions[appearance] = self.revisions.get(appearance, 0) + 1

    def frame_changed(self, scene_pointer):
        """Invalidate all demands belonging to a scene before frame evaluation."""
        affected = []
        with self._observations:
            for key, editor in self.editors.items():
                if editor.frame[0] != scene_pointer:
                    continue
                if scene_pointer not in self.playing_scenes:
                    self.source_epochs[key] = next(self.epoch)
                    self._mark_source_changed(key)
                affected.append(_editor_key(key))
        return tuple(dict.fromkeys(affected))

    @staticmethod
    def _covered_shader_dependency(pointer, watch):
        return (watch.coverage_invariant and (
            pointer in watch.input_tree_pointers
            or pointer == watch.owner_pointer
            or pointer == watch.owner_tree_pointer
        ))

    def linear_changed(self, owner):
        return self._affected_editors(owner)

    def tone_changed(self, owner):
        return self._affected_editors(owner)

    def appearance_changed(self, owner):
        return self._affected_editors(owner)

    def _affected_editors(self, owner):
        try:
            pointer = int(owner.as_pointer())
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            return ()
        with self._observations:
            keys = []
            for key, editor in self.editors.items():
                if pointer not in editor.binding:
                    continue
                appearance = _AppearanceKey(key)
                self.revisions[key] = self.revisions.get(key, 0) + 1
                if editor.stage == "TONE":
                    self.revisions[appearance] = self.revisions.get(appearance, 0) + 1
                keys.append(key)
            return tuple(keys)

    def _forget_observation(self, key, *, release_binding=False):
        self.playback_inputs.pop(key, None)
        self.last_captures.pop(key, None)
        self.payloads.pop(key, None)
        self._plot_prerequisites.pop(key, None)
        self._plot_grades.pop(key, None)
        with self._observations:
            self.dependencies.pop(key, None)
            self.watches.pop(key, None)
            self.source_epochs.pop(key, None)
            if release_binding:
                if not isinstance(key, _AppearanceKey):
                    self.editors.pop(key, None)
                self.revisions.pop(key, None)

    def _unavailable(self, node_editor_key, error, revision=None):
        key = self._key(node_editor_key)
        current_revision = self._revision(key) if revision is None else revision
        self._forget_observation(key)
        self._dispatch(key, policy.Event("unavailable", error=str(error),
                                         revision=current_revision))

    def release(self, node_editor_key):
        key = self._key(node_editor_key)
        self.release_appearance(key)
        self._release(key)

    def release_appearance(self, node_editor_key):
        editor = self._key(node_editor_key)
        self._release(_AppearanceKey(editor))

    def _release(self, key):
        self._forget_observation(key, release_binding=True)
        if not (self.analysis_active is not None
                and self.analysis_active.ticket.key == key):
            self._withdraw_task(key)
        self._dispatch(key, policy.Event("release"))

    def reset(self):
        for key in tuple(self.scope_states):
            self._dispatch(key, policy.Event("reset"))
            if not (self.analysis_active is not None
                    and self.analysis_active.ticket.key == key):
                self._withdraw_task(key)
        self.payloads.clear()
        self._plot_prerequisites.clear()
        self._plot_grades.clear()
        self.samples.clear()
        self.playback_inputs.clear()
        self.playing_scenes.clear()
        self.last_captures.clear()
        self.sample_bytes = 0
        with self._observations:
            self.dependencies.clear()
            self.watches.clear()
            self.source_epochs.clear()
            self.editors.clear()
            self.revisions.clear()

    def begin_shutdown(self):
        """Withdraw all demand before the borrowed job owner is stopped."""
        if self._shutting_down:
            return
        self._shutting_down = True
        self.reset()

    def finish_shutdown(self):
        """Forget borrowed capture state after its owner has retired jobs."""
        if self.active is not None:
            ticket, job, root = (
                self.active.ticket, self.active.job, self.active.root,
            )
            retired = getattr(job, "retired", None)
            if not callable(retired) or not retired():
                raise RuntimeError("Cannot finish scope shutdown before capture retirement")
            if root is not None:
                shutil.rmtree(root, ignore_errors=True)
            self.active = None
            self._paused_capture = None
            self._dispatch_ticket(
                ticket, "capture_result",
                allow_lagging=False,
            )
        self.analysis_executor.shutdown(wait=True, cancel_futures=True)
        self.analysis_active = None
        self.scope_states.clear()
        self.payloads.clear()
        self.displays.clear()


__all__ = ("ScopeRuntime",)
