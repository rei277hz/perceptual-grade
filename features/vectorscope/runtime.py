"""Transient, latest-demand coordination for Grade Gizmo scopes."""

# pg-book: technical-report/en#grade-policy.vectorscope

from collections import OrderedDict
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
import hashlib
from itertools import count
import logging
import shutil
import threading
import time

import numpy as np

from ...kernel.prepare import _regional, _saturate, prepare, prepare_update
from ...kernel.settings import D65, Settings, OutputSettings
from ...kernel.output import output_chart, output_rgb, scope_output_rgb
from ...kernel.warp6 import apply_state as apply_warp, expose
from ...policy.scheduler import admitted as task_admitted
from ...runtime.capture_helper import CaptureOwner
from ...runtime.publication import PublicationDeferred
from . import analysis, appearance_scope, output_scope, routes, selection, tone_scope, warp_scope
from .capture import capture_loaded_image
from .policy import invalidation
from .policy import scope as policy
from .white_target import WhiteTarget


MAX_CAPTURE_BYTES = 512 * 512 * 4 * 4
CACHE_LIMIT = 8
CACHE_BYTES = 64 * 1024 * 1024
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class _InputAnalysis:
    vectorscope: np.ndarray | None
    tone_histogram: np.ndarray | None
    appearance: appearance_scope.AppearanceScope | None
    white_target: WhiteTarget | None = None
    warp: tuple[np.ndarray, ...] | warp_scope.Preview | None = None
    output: output_scope.OutputScope | None = None
    white_inputs: analysis.WhiteInputs | None = None

    @property
    def preview(self):
        if isinstance(self.warp, warp_scope.Preview):
            return self.warp
        return self.vectorscope if self.white_inputs is not None else None

    def complete_for(self, stage, drag=None):
        if stage == "TONE":
            return self.tone_histogram is not None and self.appearance is not None
        if stage == "LINEAR":
            return self.vectorscope is not None
        if stage == "WARP":
            if isinstance(self.warp, warp_scope.Preview):
                return self.warp.covers(drag)
            return (self.warp is not None and len(self.warp) == len(warp_scope.TONING_J) + 1
                    and all(trace is not None for trace in self.warp))
        return stage == "OUTPUT" and self.output is not None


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
    stage: str
    affected_only: bool = False
    output_settings: OutputSettings = OutputSettings()
    drag: warp_scope.Drag | None = None

    @property
    def space(self):
        return self.settings.space

    def evaluate(self, rgba, cache=None, source_identity=None, cancel_event=None):
        return _analyze_pixels(self.settings, rgba, final_pixels=self.final_pixels,
                               affected_only=self.affected_only, output_settings=self.output_settings,
                               muted=bool(self.route.get("muted")), stage=self.stage,
                               cache=cache, source_identity=source_identity,
                               cancel_event=cancel_event, drag=self.drag)


@dataclass(frozen=True)
class _CaptureTicket:
    key: object
    generation: int
    capture_signature: str
    source_signature: str
    analysis_signature: str
    source_generation: int
    revision: int


@dataclass(eq=False)
class _QueueEntry:
    """Retain a FIFO position when its ticket is superseded in place."""

    ticket: _CaptureTicket


@dataclass(frozen=True)
class _ActiveCapture:
    ticket: _CaptureTicket
    payload: _Payload
    job: object
    root: object
    owner: CaptureOwner


@dataclass(frozen=True)
class _ActiveAnalysis:
    ticket: _CaptureTicket
    source_epoch: int
    samples: np.ndarray
    future: object
    source: str
    cancel_event: object
    lookup_timing: tuple | None = None


@dataclass
class _PlaybackCapture:
    """One authorized input snapshot for the lifetime of an open playback binding."""

    signature: str
    domain: tuple
    samples: np.ndarray | None


class _AnalysisCache:
    """Bounded immutable CPU intermediates for one editor's latest sources."""

    def __init__(self, byte_limit=48 * 1024 * 1024):
        self.byte_limit = byte_limit
        self.arrays = OrderedDict()
        self.bytes = 0
        self.prepared = None
        self.source_identity = None

    def use_source(self, identity):
        if self.source_identity != identity:
            self.clear()
            self.source_identity = identity

    def get(self, key):
        value = self.arrays.get(key)
        if value is not None:
            self.arrays.move_to_end(key)
        return value

    def put(self, key, value):
        value = np.asarray(value)
        if value.nbytes > self.byte_limit:
            return value
        value.setflags(write=False)
        previous = self.arrays.pop(key, None)
        if previous is not None:
            self.bytes -= previous.nbytes
        self.arrays[key] = value
        self.bytes += value.nbytes
        while self.bytes > self.byte_limit:
            _old_key, removed = self.arrays.popitem(last=False)
            self.bytes -= removed.nbytes
        return value

    def clear(self):
        self.arrays.clear()
        self.bytes = 0


def _capture_domain(route, space, affected_only=False):
    view = route.get("view", {})
    return (route.get("source_signature"), route.get("scene_key"), route.get("object_key"),
            view.get("viewport"), view.get("view_layer"), view.get("engine"), space,
            bool(affected_only) if route.get("stack") else False)


def _check_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError()


def _prepared_grade_chart(settings, pixels, cache, source_identity, grade, cancel_event):
    """Keep the open appearance for pixels untouched by scene RGB Output."""
    if cache is None or source_identity is None:
        return grade.forward_chart(grade._encode(pixels[..., :3]))

    linear_key = ("linear", source_identity, settings.space, settings.linear)
    encoded = cache.get(linear_key)
    if encoded is None:
        _check_cancelled(cancel_event)
        encoded = cache.put(linear_key, grade._encode(pixels[..., :3]))

    warp_key = ("warp", linear_key, settings.warp)
    warped = cache.get(warp_key)
    if warped is None:
        _check_cancelled(cancel_event)
        warped = cache.put(warp_key, apply_warp(encoded, grade.warp))

    tone_key = ("tone", warp_key, settings.tone)
    toned = cache.get(tone_key)
    if toned is None:
        _check_cancelled(cancel_event)
        toned = cache.put(tone_key, grade.tone.apply(warped))

    # Regional saturation is applied before Black and Toning. Its response
    # also depends on both global controls, so key the whole suffix together.
    chart_key = ("open_chart", tone_key, settings.toning, settings.appearance)
    chart = cache.get(chart_key)
    if chart is None:
        _check_cancelled(cancel_event)
        chart = _regional(toned, grade.appearance)
        chart = grade._black(chart)
        chart = grade._toning(chart)
        chart = _saturate(chart, grade.appearance, False)
        chart = cache.put(chart_key, expose(chart, grade.warp))
    return chart


def _prepared_grade_rgb(settings, pixels, cache=None, source_identity=None, grade=None,
                        cancel_event=None):
    """Keep exact opened RGB for inspection and repeated Output edits."""
    if grade is None:
        grade = (prepare_update(settings, cache.prepared)
                 if cache is not None and cache.prepared is not None else prepare(settings))
        if cache is not None:
            cache.prepared = grade
    if cache is None or source_identity is None or grade.identity_grade:
        return grade.forward_rgb(pixels), grade
    key = ("open_rgb", source_identity, settings)
    opened = cache.get(key)
    if opened is None:
        chart = _prepared_grade_chart(settings, pixels, cache, source_identity, grade, cancel_event)
        _check_cancelled(cancel_event)
        opened = cache.put(key, np.concatenate((grade._decode(chart), pixels[..., 3:]), axis=-1))
    return opened, grade


def _select_original(settings, output_settings, samples, cancel):
    """Recover an early press whose trace was coalesced with a newer edit."""
    result = _analyze_pixels(settings, samples, stage="LINEAR", output_settings=output_settings,
                             cancel_event=cancel)
    _check_cancelled(cancel)
    return result.value.white_inputs.select(cancel)


def _analysis_pixels(rgba):
    """Trim empty borders once per capture, preserving neighbors for Gray-Edge."""
    pixels = np.asarray(rgba, dtype=np.float64)
    visible = np.isfinite(pixels).all(axis=-1) & (pixels[..., 3] > 0.)
    rows = np.flatnonzero(visible.any(axis=1))
    if not rows.size:
        # Reducers require a nonempty image even when no sample has mass.
        return np.zeros((1, 1, 4), dtype=np.float64)
    columns = np.flatnonzero(visible.any(axis=0))
    bounds = np.s_[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    return np.where(visible[bounds][..., None], pixels[bounds], 0.)


def _analyze_pixels(settings, rgba, *, stage, final_pixels=False, affected_only=False, muted=False,
                    output_settings=OutputSettings(), cache=None,
                    source_identity=None, cancel_event=None, drag=None):
    """Apply the prepared Grade and derive only the requested plot stage."""
    _check_cancelled(cancel_event)
    if stage not in {"LINEAR", "TONE", "WARP", "OUTPUT"}:
        raise ValueError("Unknown vectorscope analysis stage")
    started = time.perf_counter_ns()
    grade = (prepare_update(settings, cache.prepared)
             if cache is not None and cache.prepared is not None else prepare(settings))
    if cache is not None:
        cache.prepared = grade
    prepared_finished = time.perf_counter_ns()
    normalized_key = None if source_identity is None else ("pixels", source_identity)
    pixels = None if cache is None or normalized_key is None else cache.get(normalized_key)
    if pixels is None:
        pixels = _analysis_pixels(rgba)
        if cache is not None and normalized_key is not None:
            pixels = cache.put(normalized_key, pixels)
    _check_cancelled(cancel_event)
    affected = None
    usage = None
    final_rgb = None
    final_appearance = None
    if final_pixels:
        # A Stack capture already carries its own inspection selector.
        # Unaffected black pixels have undefined xy and drop out naturally.
        final_rgb = pixels
        if affected_only and muted:
            affected = np.zeros(pixels.shape[:2], dtype=bool)
    elif stage in {"TONE", "WARP"} and not grade.identity_grade and not output_settings.clip_negative:
        chart = _prepared_grade_chart(settings, pixels, cache, source_identity, grade, cancel_event)
        _check_cancelled(cancel_event)
        final_rgb, mapped = output_chart(chart, grade, output_settings, tint=stage == "WARP")
        if not np.isfinite(mapped).all():
            raise ValueError("Grade produced nonfinite appearance coordinates")
        final_appearance = np.concatenate((mapped, pixels[..., 3:]), axis=-1)
    else:
        # Identity preserves input RGB exactly. Inspection compares actual
        # channel values, and clipping changes appearance after decoding.
        opened, _ = _prepared_grade_rgb(
            settings, pixels, cache, source_identity, grade, cancel_event,
        )
        _check_cancelled(cancel_event)
        if stage == "OUTPUT":
            final_rgb, usage = scope_output_rgb(opened, output_settings, settings.space)
            if affected_only:
                affected = np.any(final_rgb[..., :3] != opened[..., :3], axis=-1)
        else:
            final_rgb = output_rgb(opened, output_settings, settings.space)
    _check_cancelled(cancel_event)
    if stage in {"TONE", "WARP"} and final_appearance is None:
        final_appearance = grade.appearance_from_rgb(final_rgb)
    transform_finished = time.perf_counter_ns()
    _check_cancelled(cancel_event)
    trace = None
    white_inputs = None
    histogram = None
    distribution = None
    warp = None
    output = None
    timings = [("grade_prepare", started, prepared_finished),
               ("grade_transform", prepared_finished, transform_finished)]
    reduction_started = transform_finished
    if stage == "LINEAR":
        reduction = "result_vectorscope"
        if final_pixels or settings.linear.matrix is not None:
            trace = analysis.analyze(final_rgb, np.eye(3), settings.space)
        else:
            trace, white_inputs = analysis.linear_trace(
                final_rgb, np.eye(3), settings.space, sources=pixels,
            )
    elif stage == "TONE":
        shared_features = appearance_scope.features(final_appearance)
        histogram = tone_scope.histogram(
            final_appearance, settings.tone, shared=shared_features,
        )
        reduction_started = time.perf_counter_ns()
        timings.append(("tone_histogram", transform_finished, reduction_started))
        _check_cancelled(cancel_event)
        reduction = "appearance_distribution"
        distribution = appearance_scope.analyze(
            final_appearance, tone_scope.peak_j(settings.tone), shared=shared_features,
        )
    elif stage == "WARP":
        reduction = "warp_density"
        warp = warp_scope.analyze(final_rgb[..., :3], final_appearance,
                                  settings.space, drag=drag)
    else:
        reduction = "output_chromaticity"
        output = output_scope.analyze(final_rgb, settings.space, affected, usage=usage)
    finished = time.perf_counter_ns()
    timings.append((reduction, reduction_started, finished))
    return _PixelAnalysis(
        _InputAnalysis(trace, histogram, distribution, warp=warp, output=output,
                       white_inputs=white_inputs),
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
    dragging: bool = False
    capture_context: object = None


@dataclass(frozen=True)
class DisplayState:
    rgba: np.ndarray | None
    status: str
    error: str | None
    tone_histogram: np.ndarray | None = None
    appearance: appearance_scope.AppearanceScope | None = None
    appearance_status: str | None = None
    appearance_error: str | None = None
    warp: tuple[np.ndarray, ...] | warp_scope.Preview | None = None
    output: output_scope.OutputScope | None = None
    preview_ticket: _CaptureTicket | None = None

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
    input_identities: frozenset = frozenset()
    static_shader: bool = False

    @property
    def output_only_pointers(self):
        return frozenset(
            pointer for pointer in (self.target_grade_pointer,
                                    self.target_kernel_pointer)
            if pointer is not None
        )


@dataclass(frozen=True)
class _ClosedCapture:
    signature: str
    epoch: int
    frame: tuple
    domain: tuple
    dependencies: frozenset
    watch: _ScopeWatch


class ScopeRuntime:
    """Capture source pixels and derive Grade plots outside the draw callback."""

    def __init__(self, snapshot_scope, working_space, *, grade_settings, create_job,
                 gate=None, upstream_ready=None, clock=time.monotonic,
                 scheduler, consistency_keys=None, resource_ready=None, observe_work=None,
                 analysis_executor=None, output_settings=None, selection_executor=None):
        self.snapshot_scope = snapshot_scope
        self.create_job = create_job
        self.grade_settings = grade_settings
        self.output_settings = output_settings or (lambda node: OutputSettings())
        self.working_space = working_space
        self.gate = gate
        self.upstream_ready = upstream_ready
        self.clock = clock
        if scheduler is None:
            raise TypeError("Gizmo plots require a work scheduler")
        self.coordinator = scheduler
        self.observe_work = observe_work
        self.consistency_keys = consistency_keys
        self.resource_ready = resource_ready
        self.scope_states = {}
        self.scheduler = policy.initial_state().scheduler
        self.queued: dict[object, _QueueEntry] = {}
        self._plot_prerequisites = {}
        self._plot_grades = {}
        self._paused_capture = None
        self.on_display = None
        self.payloads = {}
        self._input_analyses = {}
        self._drag_previews = {}
        self.appearance_plots = {}
        self.playing_scenes = set()
        self._playback_offer = None
        self.playback_inputs = {}
        self.last_captures = {}
        self.closed_captures = {}
        self.samples = OrderedDict()
        self.sample_bytes = 0
        self.analysis_caches = {}
        self.active = None
        self.analysis_active = None
        self.analysis_executor = (ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="vectorscope-analysis",
        ) if analysis_executor is None else analysis_executor)
        self.white = selection.WhiteSelections(self, selection_executor or ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="vectorscope-white",
        ))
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
        state = self.scope_states.get(key)
        if state is not None:
            return state
        return policy.new_appearance() if isinstance(key, _AppearanceKey) else policy.ScopeState()

    def demand(self, key):
        """Snapshot the current request for a worker, cache lookup or diagnostic."""
        scope = self.scope_states.get(key)
        if scope is None or scope.source_generation is None:
            return None
        return _CaptureTicket(
            key, scope.generation, scope.capture_signature,
            scope.capture_signature if isinstance(key, _AppearanceKey) else scope.source_signature,
            scope.analysis_signature, scope.source_generation, scope.revision,
        )

    def _dispatch(self, key, event, *, samples=None, trace=None, capture=None, timings=()):
        previous = self._scope_state(key)
        if isinstance(key, _AppearanceKey):
            state, effects = policy.appearance_step(previous, event)
            self.scope_states[key] = state
            if effects.action == "clear":
                self.appearance_plots.pop(key, None)
            elif effects.action == "publish":
                started = self._clock()
                self.appearance_plots[key] = trace
                if started is not None:
                    readout = policy.appearance_status(state, self._revision(key))
                    self._record_timing("publish", started, self._clock(), self.demand(key),
                                        {"current": readout.status == "current"})
            if self.on_display is not None and (
                    effects.action in ("clear", "publish")
                    or previous.failure_error != state.failure_error):
                self.on_display((key.editor,))
            return effects

        transition = policy.step(policy.State(previous, self.scheduler), event)
        self.scope_states[key] = transition.state.scope
        self.scheduler = transition.state.scheduler
        effects = transition.effects
        if timings:
            ticket = self.demand(key)
            now = self._clock()
            self._record_timing("request", now, now, ticket)
            for stage, started, finished in timings:
                self._record_timing(stage, started, finished, ticket)
        queued_before = self.queued.get(key)
        previous_ticket = None if queued_before is None else queued_before.ticket
        self._apply(key, effects, event, samples=samples, trace=trace, capture=capture)
        queued_after = self.queued.get(key)
        replaced_capture = (
            effects.enqueue and previous_ticket is not None and queued_after is not None
            and previous_ticket.capture_signature != queued_after.ticket.capture_signature
        )
        self._sync_coordinator(
            key, wake=effects.enqueue,
            renew=replaced_capture,
        )
        if self.on_display is not None and (
                effects.publish or effects.retain_preview or effects.clear or previous.failure_error
                != transition.state.scope.failure_error):
            self.on_display((_editor_key(key),))
        return effects

    def _apply(self, key, effects, event, *, samples=None, trace=None, capture=None):
        if effects.release_playback:
            self._release_playback_demand(key, error=self._scope_state(key).failure_error)
        if effects.clear:
            self.white.forget(key, closing=event.kind == "release")
            self._input_analyses.pop(key, None)
            self._drag_previews.pop(key, None)
        if effects.remove_queue:
            self._remove_queued(key, event.ticket_generation)
        if effects.retain_samples and capture is not None:
            self._remember_samples(capture.capture_signature, samples)
            frozen = self.playback_inputs.get(key)
            if frozen is not None and frozen.signature == capture.capture_signature:
                frozen.samples = samples
            else:
                payload = self.payloads.get(key)
                demand = self.demand(key)
                if payload is not None and demand is not None and (
                        demand.capture_signature == capture.capture_signature):
                    self.last_captures[key] = (
                        capture.capture_signature,
                        _capture_domain(payload.route, payload.space, payload.affected_only),
                    )
        if effects.enqueue:
            ticket = self.demand(key)
            if ticket is not None:
                self._enqueue(ticket)
        if effects.publish or effects.retain_preview:
            started = self._clock()
            receipt = capture or self.demand(key)
            if (receipt is None or not isinstance(trace, _InputAnalysis)
                    or effects.retain_preview != (trace.preview is not None)):
                raise RuntimeError("Input publication requires matching analysis and receipt")
            if effects.retain_preview:
                self._drag_previews[key] = (receipt, trace.preview)
                if trace.white_inputs is not None:
                    self.white.retain(receipt, trace.white_inputs)
            else:
                self.white.pending.pop(key, None)
                self._drag_previews.pop(key, None)
                self._input_analyses[key] = (receipt, trace)
                if trace.white_target is not None:
                    self.white.remember(receipt, self.payloads[key], trace.white_target)
            if started is not None:
                readout = policy.status(self._scope_state(key), self._revision(key), True)
                stage = "trace" if trace.white_inputs is not None else "publish"
                self._record_timing(stage, started, self._clock(), receipt,
                                    {"current": readout.status == "current"})
        if effects.start:
            queued = self.queued.get(key)
            if queued is not None and queued.ticket.generation == event.ticket_generation:
                if event.kind == "schedule_cached":
                    self._start(queued.ticket, cached=samples)
                else:
                    self._start(queued.ticket)
        if effects.cancel and self.active is not None:
            ticket = self.active.ticket
            if ticket.key == key and ticket.generation == self._scope_state(key).active_generation:
                self._pause_scheduled(key)
        analysis = self.analysis_active
        if (effects.cancel and analysis is not None and analysis.ticket.key == key
                and analysis.ticket.generation == self._scope_state(key).active_generation):
            analysis.cancel_event.set()
            analysis.future.cancel()

    def _enqueue(self, ticket):
        entry = self.queued.get(ticket.key)
        if entry is None:
            self.queued[ticket.key] = _QueueEntry(ticket)
        else:
            entry.ticket = ticket

    @staticmethod
    def _task_key(key):
        return ("vectorscope_capture", key)

    def focus(self, key):
        self.coordinator.focus(key)

    def _sync_coordinator(self, key, *, wake=False, renew=False, playback_active=None,
                          playback_capture=False):
        key = self._key(key)
        task_key = self._task_key(key)
        task_present = self.coordinator.has(task_key)
        needs_gpu = self._capture_needs_gpu(key)
        prerequisites = self._plot_prerequisites.get(key, ()) if needs_gpu else ()
        configured = (
            task_present
            and tuple(self.coordinator.resources(task_key)) == (("gpu",) if needs_gpu else ())
            and tuple(self.coordinator.prerequisites(task_key)) == tuple(prerequisites)
        )
        scope = self._scope_state(key)
        worker = self.active if self.active is not None else self.analysis_active
        worker_key = None if worker is None else worker.ticket.key
        worker_generation = None if worker is None else worker.ticket.generation
        editor = self.editors.get(key)
        offer = self.demand(key) if playback_capture else None
        cached = (scope.source_generation is not None
                  and self._cached_samples(scope.capture_signature) is not None)
        decision = policy.scheduler_decision(scope, policy.SchedulerEvent(
            "playback_capture" if playback_capture else "reconcile",
            task_present=task_present,
            task_configured=configured,
            renew=renew,
            wake=wake,
            phase_admitted=task_admitted("plot", self.coordinator.phase),
            cached_samples=cached,
            dragging=editor is not None and editor.dragging,
            gpu_required=needs_gpu,
            gpu_reserved="gpu" in self.coordinator.resources(task_key),
            worker_generation=worker_generation,
            ticket_generation=scope.generation if scope.source_generation is not None else None,
            worker_matches=worker_key == key,
            playback_active=playback_active,
            playback_requested=playback_capture,
        ))
        if decision.withdraw_task:
            self.coordinator.withdraw(task_key)
        if decision.register_task:
            self._submit_scheduler_task(key)
        if decision.wake_task:
            self.coordinator.wake(task_key)
        if decision.prioritize_plot is not None:
            self.coordinator.prioritize_plot(task_key, decision.prioritize_plot)
        if decision.set_playback_scope is not None and self.coordinator.has(task_key):
            self.coordinator.mark_playback_scope(task_key, decision.set_playback_scope)
        if decision.dispatch_playback_capture:
            # Only this synchronously dispatched ticket may open a capture
            # after the scene entered playback. The scheduler checks readiness.
            self._playback_offer = offer
            try:
                self.coordinator.dispatch_playback_capture(task_key)
            finally:
                self._playback_offer = None
        return decision

    def _submit_scheduler_task(self, key):
        task_key = self._task_key(key)
        editor_key = _editor_key(key)
        needs_gpu = self._capture_needs_gpu(key)
        prerequisites = self._plot_prerequisites.get(key, ()) if needs_gpu else ()
        self.coordinator.submit(
            task_key,
            "plot",
            lambda: self._advance_scheduled_with_resource(key),
            on_pause=lambda key=key: self._pause_scheduled(key),
            on_error=lambda error, key=key: self._scheduled_error(key, error),
            pause_group="capture",
            ready=lambda key=key: self._task_ready(key),
            collect_plot=lambda: self._collect_cached_analysis(key),
            editor=editor_key,
            prerequisites=prerequisites,
            resources=("gpu",) if needs_gpu else (),
            playback_capture=needs_gpu,
            playback_scope=key in self.playback_inputs,
            playback_scope_active=lambda: (key in self.playback_inputs
                                           and self.analysis_active is not None
                                           and self.analysis_active.ticket.key == key),
        )

    def _capture_needs_gpu(self, key):
        # Withdrawal removes desired pixels before the helper stops. Preserve
        # the active plot's reservation until retirement or analysis handoff.
        if self.active is not None and self.active.ticket.key == key:
            return True
        analysis_active = self.analysis_active
        if analysis_active is not None and analysis_active.ticket.key == key:
            return False
        scope = self.scope_states.get(key)
        return (scope is not None and scope.source_generation is not None
                and self._cached_samples(scope.capture_signature) is None)

    def _advance_scheduled_with_resource(self, key):
        if (self.analysis_active is not None
                and self.analysis_active.ticket.key == key):
            return self._advance_scheduled(key)
        needs_gpu = self.active is not None or self._capture_needs_gpu(key)
        # A new source can replace queued work during CPU analysis, and
        # cached samples may be evicted before the scheduler gives us a turn.
        if needs_gpu and "gpu" not in self.coordinator.resources(self._task_key(key)):
            self._sync_coordinator(key, renew=True)
            return 1 / 60
        if (needs_gpu and self.resource_ready is not None
                and not self.resource_ready()):
            return 1 / 60
        return self._advance_scheduled(key)

    def _task_ready(self, key):
        if self._retirement_blocks_plot(key):
            return False
        task_key = self._task_key(key)
        worker = self.active if self.active is not None else self.analysis_active
        worker_generation = None if worker is None else worker.ticket.generation
        worker_matches = worker is not None and worker.ticket.key == key
        needs_gpu = self._capture_needs_gpu(key)
        scope = self._scope_state(key)
        capture_ready = (
            scope.source_generation is not None and (
                worker_matches or not needs_gpu or self.upstream_ready is None
                or self.upstream_ready(self._plot_grades.get(key, ()))
            )
        )
        return policy.scheduler_decision(self._scope_state(key), policy.SchedulerEvent(
            "ready",
            phase_admitted=task_admitted("plot", self.coordinator.phase),
            gpu_required=needs_gpu,
            gpu_reserved="gpu" in self.coordinator.resources(task_key),
            capture_ready=capture_ready,
            worker_generation=worker_generation,
            ticket_generation=(worker_generation if worker_matches else
                               scope.generation if scope.source_generation is not None else None),
            worker_matches=worker_matches,
            worker_is_analysis=self.analysis_active is not None,
        )).ready

    def _pause_scheduled(self, key):
        active = self.active
        if (active is not None and active.ticket.key == key
                and self._paused_capture is None):
            task_key = self._task_key(key)
            decision = policy.scheduler_decision(
                self._scope_state(key), policy.SchedulerEvent(
                    "pause_capture", ticket_generation=active.ticket.generation,
                    worker_generation=active.ticket.generation,
                    worker_matches=True,
                    gpu_reserved="gpu" in self.coordinator.resources(task_key),
                ),
            )
            if not decision.cancel_capture:
                return
            if decision.register_retirement:
                self._paused_capture = active
            active.owner.pause()
            self._ensure_retirement()

    def _retirement_task_key(self):
        return ("vectorscope_retirement", id(self))

    def _retirement_blocks_plot(self, key):
        return self._paused_capture is not None and (
            self._paused_capture.ticket.key != key
            or self.coordinator.has(self._retirement_task_key())
        )

    def _ensure_retirement(self):
        active = self._paused_capture
        if (active is None or self._shutting_down or self.coordinator.phase == "closed"
                or self.coordinator.has(self._retirement_task_key())):
            return
        try:
            self.coordinator.submit(
                self._retirement_task_key(), "lifecycle",
                lambda: self._retire_paused_capture(active),
                pause_group="capture", resources=("gpu",),
            )
        except Exception:
            # The UI timer retries registration even after the editor closes.
            # An existing plot turn can also retire its own worker meanwhile.
            _LOG.warning("Could not schedule capture retirement", exc_info=True)

    def _scheduled_error(self, key, error):
        if key in self.queued:
            self._unavailable(key, error, self._revision(key))

    def _current_job(self, owner):
        active = self.active
        return active.job if active is not None and active.owner is owner else None

    def _poll_capture(self, active, *, shutdown=False):
        if not active.owner.poll(shutdown=shutdown):
            return False
        self.active = None
        self._paused_capture = None
        if active.root is not None:
            shutil.rmtree(active.root, ignore_errors=True)
        return True

    def _retire_paused_capture(self, active):
        if self._paused_capture is not active or self.active is not active:
            return None
        ticket = active.ticket
        if not self._worker_poll_authorized(ticket):
            return 1 / 60
        if not self._poll_capture(active):
            return 1 / 60
        frozen = self.playback_inputs.get(ticket.key)
        self._dispatch_ticket(
            ticket, "deferred", resume=True, playback_active=frozen is not None,
            cache_available=frozen is not None and frozen.samples is not None,
        )
        return None

    def _advance_scheduled(self, key):
        """Advance one capture phase for the coordinator's task slot."""
        queued = self.queued.get(key)
        active = self.active
        analysis_active = self.analysis_active
        if active is None and analysis_active is None and queued is None:
            return None
        if self._paused_capture is not None:
            if self._retirement_blocks_plot(key):
                return 1 / 60
            self._retire_paused_capture(self._paused_capture)
            return 1 / 60 if self.active is not None or key in self.queued else None
        if analysis_active is not None:
            if analysis_active.ticket.key != key:
                return 1 / 60
            if not self._worker_poll_authorized(analysis_active.ticket):
                return 1 / 60
            self._poll_analysis_once()
            return (1 / 60 if self.analysis_active is not None or key in self.queued
                    else None)
        if active is not None and active.ticket.key != key:
            return 1 / 60
        if active is None:
            ticket = queued.ticket
            self._schedule_ticket(ticket)
        else:
            if not self._worker_poll_authorized(active.ticket):
                return 1 / 60
            self._poll_active_once()
        return (1 / 60 if self.active is not None or self.analysis_active is not None
                or key in self.queued else None)

    def _collect_cached_analysis(self, key):
        """Check a finished analysis only. Capture and dispatch keep their own turns."""
        active = self.analysis_active
        if active is None:
            return
        editor = self.editors.get(key)
        decision = policy.scheduler_decision(self._scope_state(key), policy.SchedulerEvent(
            "collect_cached", worker_matches=active.ticket.key == key,
            worker_generation=active.ticket.generation,
            cached_samples=active.source == "cached", analysis_done=active.future.done(),
            playback_active=(key in self.playback_inputs
                             or editor is not None and editor.frame[0] in self.playing_scenes),
        ))
        if decision.poll_worker:
            self._poll_analysis_once(collect_only=True)

    def dispatch_cached_drag(self, tickets, dragging):
        """Offer only drags observed in this refresh, after all editors reconciled."""
        if (self.observe_work is None or self._shutting_down
                or self.scheduler.busy):
            return False
        offers = {self._task_key(t.key): t for t in tickets
                  if t.key in self.queued and t.capture_signature in self.samples}
        return self.coordinator.dispatch_cached_plot(
            offers, self.observe_work, lambda ticket: self._start_cached_drag(ticket, dragging),
        )

    def _start_cached_drag(self, ticket, dragging):
        key = ticket.key
        held = dragging(key)
        editor = self.editors.get(key)
        queued = self.queued.get(key)
        if (self._shutting_down or editor is None or queued is None or queued.ticket != ticket
                or self._retirement_blocks_plot(key)):
            return None
        # Pin this array for the synchronous handoff. A miss can only go
        # back through ordinary admission with capture prerequisites.
        samples = self.samples.get(ticket.capture_signature)
        with self._observations:
            revision = self.revisions.get(key, 0)
            live_epoch = self.source_epochs.get(key)
        effects = self._dispatch(key, policy.Event(
            "schedule_cached", ticket_generation=ticket.generation,
            capture_signature=ticket.capture_signature, revision=revision,
            ready=live_epoch == self.payloads[key].source_epoch,
            dragging=held and editor.dragging, cache_available=samples is not None,
            playback_active=key in self.playback_inputs or editor.frame[0] in self.playing_scenes,
        ), samples=samples)
        return 1 / 60 if effects.start else None

    def _worker_poll_authorized(self, ticket):
        worker = self.active if self.active is not None else self.analysis_active
        worker_matches = worker is not None and worker.ticket.key == ticket.key
        worker_generation = None if worker is None else worker.ticket.generation
        decision = policy.scheduler_decision(self._scope_state(ticket.key), policy.SchedulerEvent(
            "poll", ticket_generation=ticket.generation,
            worker_generation=worker_generation, worker_matches=worker_matches,
        ))
        return decision.poll_worker

    def _remove_queued(self, key, generation=None):
        queued = self.queued.get(key)
        if queued is None:
            return
        if generation is None or queued.ticket.generation == generation:
            del self.queued[key]

    def _dispatch_ticket(self, ticket, kind, *, samples=None, trace=None, **values):
        if kind == "capture_result":
            frozen = self.playback_inputs.get(ticket.key)
            values["playback_active"] = frozen is not None
            values["cache_available"] = frozen is not None and frozen.samples is not None
        return self._dispatch(
            ticket.key,
            policy.Event(kind, ticket_generation=ticket.generation, **values),
            samples=samples,
            trace=trace,
            capture=ticket,
        )

    def _schedule_ticket(self, ticket):
        editor = self.editors.get(ticket.key)
        frozen = self.playback_inputs.get(ticket.key)
        offer = self._playback_offer
        return self._dispatch(ticket.key, policy.Event(
            "schedule", ticket_generation=ticket.generation,
            playback_active=editor is not None and editor.frame[0] in self.playing_scenes,
            offered_generation=offer.generation if offer is not None and offer.key == ticket.key else None,
            capture_signature=None if frozen is None else frozen.signature,
            cache_available=frozen is not None and frozen.samples is not None,
        ))

    def _remember_samples(self, signature, rgba):
        rgba.setflags(write=False)
        previous = self.samples.pop(signature, None)
        if previous is not None:
            self.sample_bytes -= previous.nbytes
        self.samples[signature] = rgba
        self.sample_bytes += rgba.nbytes
        while (len(self.samples) > CACHE_LIMIT or self.sample_bytes > CACHE_BYTES):
            evicted, removed = self.samples.popitem(last=False)
            self.sample_bytes -= removed.nbytes
            self.white.evict(evicted)
            with self._observations:
                for key, closed in tuple(self.closed_captures.items()):
                    if closed.signature == evicted:
                        del self.closed_captures[key]
            # A cached task has neither capture prerequisites nor a GPU
            # reservation. It cannot reach its advance callback to repair them.
            affected = [key for key, entry in self.queued.items()
                        if entry.ticket.capture_signature == evicted]
            for key in affected:
                self._sync_coordinator(key)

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

    def _admit_playback(self, key, *, can_offer):
        editor = self.editors.get(key)
        if editor is None or editor.frame[0] not in self.playing_scenes:
            return
        ticket = self.demand(key)
        payload = self.payloads.get(key)
        domain = (None if payload is None else
                  _capture_domain(payload.route, payload.space, payload.affected_only))
        previous = self.last_captures.get(key)
        worker = self.analysis_active if self.active is None else self.active
        owner = (worker is not None and worker.ticket.key == key
                 and worker is not self._paused_capture)
        samples = None if ticket is None else self._cached_samples(ticket.capture_signature)
        previous_samples = None if previous is None else self._cached_samples(previous[0])
        decision = policy.playback_admission(
            self._scope_state(key),
            cached=samples is not None,
            worker_generation=worker.ticket.generation if owner else None,
            previous_signature=previous[0] if previous_samples is not None else None,
            domain_matches=previous is not None and previous[1] == domain,
            can_offer=(can_offer and worker is None
                       and threading.current_thread() is self._main_thread),
        )
        if decision.offer_capture:
            self._sync_coordinator(key, playback_capture=True)
            # The synchronous turn may have produced pixels, started a
            # helper, failed readiness or left the task queued.
            return self._admit_playback(key, can_offer=False)
        if decision.release:
            self._release_playback_demand(key, error=decision.error)
        if decision.pin_signature is not None:
            if decision.pin_signature != ticket.capture_signature:
                samples = previous_samples
            elif samples is None and worker is self.analysis_active and owner:
                samples = worker.samples
            self.playback_inputs[key] = _PlaybackCapture(decision.pin_signature, domain, samples)
            self._sync_coordinator(key, playback_active=True)

    def _release_playback_demand(self, key, *, stopped=False, error=None):
        self.playback_inputs.pop(key, None)
        kind = "playback_end" if stopped else "release"
        appearance = _AppearanceKey(key)
        try:
            if error is None:
                self._dispatch(key, policy.Event(kind))
            else:
                self._unavailable(key, error)
        finally:
            if error is None:
                self._dispatch(appearance, policy.AppearanceEvent(kind))
            else:
                self._unavailable(appearance, error)
        self._sync_coordinator(key, playback_active=False)

    def _playback_boundary(self, scene_pointer, begin):
        active = policy.playback_boundary(
            scene_pointer in self.playing_scenes, begin, self._shutting_down,
        )
        if active is None:
            return ()
        if active:
            self.playing_scenes.add(scene_pointer)
        else:
            self.playing_scenes.remove(scene_pointer)
        with self._observations:
            self._forget_closed_scene(scene_pointer)
        keys = tuple(key for key, editor in self.editors.items()
                     if editor.frame[0] == scene_pointer)
        for key in keys:
            try:
                if active:
                    self.white.forget(key)
                    self._admit_playback(key, can_offer=True)
                else:
                    self.last_captures.pop(key, None)
                    batch, _ = invalidation.step(invalidation.new(), invalidation.Event("playback_end"))
                    with self._observations:
                        self._apply_invalidation(key, batch)
                    self._release_playback_demand(key, stopped=True)
            except Exception as error:
                # A host callback for one editor cannot abandon the scene
                # transition or leave another editor with an expired pin.
                decision = policy.playback_admission(self._scope_state(key), error=str(error))
                if decision.release:
                    try:
                        self._release_playback_demand(key, error=decision.error)
                    except Exception:
                        _LOG.exception("Could not report Gizmo playback failure")
        return keys

    def playback_begin(self, scene_pointer):
        return self._playback_boundary(scene_pointer, True)

    def playback_end(self, scene_pointer):
        return self._playback_boundary(scene_pointer, False)

    def has_editor(self, key):
        """Return whether the host still owns an observed editor binding."""
        key = self._key(key)
        with self._observations:
            return key in self.editors

    def observe_editor(self, key, context, node, viewport=None, *, frame, stage,
                       dragging, viewport_for=None, affected_only=False, capture_context=None,
                       held_ring=None):
        """Reconcile one editor's input and appearance demands on the host timer."""
        if self._shutting_down or not task_admitted("plot", self.coordinator.phase):
            return None
        key = self._key(key)
        if capture_context is None:
            def capture_context():
                live_view = viewport if viewport_for is None else viewport_for()
                return nullcontext((context, node, live_view, affected_only))
        editor = _Editor(self._target(node), frame, stage, bool(dragging), capture_context)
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
        source = self._observe(key, context, node, viewport, affected_only, held_ring)

        if not appearance_enabled:
            appearance_state = self._scope_state(appearance)
            if appearance_state.source_generation is not None:
                self._release(appearance)
        elif source is not None:
            try:
                self._observe_appearance(key)
            except Exception as error:
                self._unavailable(appearance, error, appearance_revision)
        else:
            input_state = self._scope_state(key)
            if input_state.failure_error is not None:
                self._unavailable(appearance, input_state.failure_error, appearance_revision)
        self._sync_coordinator(key)
        return self.display_state(key, node, frame=frame, stage=stage)

    def _observe_appearance(self, editor):
        key = _AppearanceKey(editor)
        input_demand = self.demand(editor)
        if input_demand is None:
            return
        revision = self._revision(key)
        # Both Tone plots come from one analysis. Its completed distribution
        # remains usable even after the raw input pixels have been evicted.
        cached = self._cached_input_analysis(input_demand)
        effects = self._dispatch(key, policy.AppearanceEvent(
            "request", capture_signature=input_demand.capture_signature,
            analysis_signature=input_demand.analysis_signature,
            source_generation=input_demand.source_generation,
            analysis_generation=input_demand.generation,
            ready=cached is not None, revision=revision,
        ))
        if effects.action == "evaluate" and cached is not None:
            self._publish_appearance(input_demand, cached)

    def _cached_input_analysis(self, ticket):
        """Return a complete input result only for its exact source receipt."""
        cached = self._input_analyses.get(ticket.key)
        if cached is None:
            return None
        receipt, result = cached
        if not invalidation.reusable(
                receipt.capture_signature == ticket.capture_signature,
                receipt.source_signature == ticket.source_signature,
                receipt.source_generation == ticket.source_generation,
                receipt.analysis_signature == ticket.analysis_signature):
            return None
        return result

    def _publish_appearance(self, input_ticket, analysis_result):
        editor = input_ticket.key
        key = _AppearanceKey(editor)
        appearance_ticket = self.demand(key)
        if analysis_result.appearance is None or appearance_ticket is None:
            return
        generation = policy.appearance_generation(
            self._scope_state(editor), input_ticket.generation, input_ticket.capture_signature,
            input_ticket.source_signature, input_ticket.source_generation,
            input_ticket.analysis_signature,
        )
        if generation is None:
            return
        self._dispatch(key, policy.AppearanceEvent(
            "result", ticket_generation=appearance_ticket.generation,
            capture_signature=input_ticket.capture_signature,
            analysis_signature=input_ticket.analysis_signature,
            source_generation=input_ticket.source_generation,
            analysis_generation=generation,
            revision=appearance_ticket.revision, success=True,
        ), trace=analysis_result.appearance)

    def _observe_inputs(self, key, route, dependencies, watch, selection, space,
                        affected_only, upstream):
        """Install one coherent set of live inputs and mesh baselines."""
        # Notifications use pointers. A new ID may reuse a pointer or the
        # stable name used in a capture route.
        pointers = set()
        identities = set()
        images = set()
        meshes = {}
        needs_meshes = (route["owner_kind"] in {"material", "world"}
                        or route["owner_kind"] == "compositor"
                        and route.get("has_render_layers", False))
        for item in dependencies:
            pointer = int(item.as_pointer())
            if not pointer:
                raise ValueError("Vectorscope input is unavailable")
            pointers.add(pointer)
            identities.add(routes.identity(item))
            kind = str(getattr(getattr(item, "bl_rna", None), "identifier", type(item).__name__))
            if kind == "Image":
                images.add(pointer)
            elif needs_meshes and kind == "Mesh":
                meshes[pointer] = item

        grade = watch.get("target_grade_pointer")
        kernel = watch.get("target_kernel_pointer")
        with self._observations:
            reopening = key in self.closed_captures
        ready = reopening and (self.upstream_ready is None or self.upstream_ready(tuple(upstream)))
        with self._observations:
            previous = self.watches.get(key)
            replace_inputs = invalidation.replace_inputs(
                None if previous is None else previous.input_identities == identities
            )
            previous_meshes = ({} if previous is None or replace_inputs
                               else previous.mesh_witnesses)
            witnesses = {
                pointer: (previous_meshes[pointer] if pointer in previous_meshes
                          else self._mesh_witness(mesh))
                for pointer, mesh in meshes.items()
            }
            scope_watch = _ScopeWatch(
                frozenset(images), witnesses, frozenset(watch.get("input_tree_pointers", ())),
                watch.get("owner_pointer"), watch.get("owner_tree_pointer"),
                bool(watch.get("input_graph_covered", False)),
                bool(watch.get("coverage_invariant", False)),
                route["owner_kind"], bool(route.get("has_render_layers", False)),
                invalidation.output_only(grade, grade in pointers),
                invalidation.output_only(kernel, kernel in pointers),
                frozenset(identities),
                bool(watch.get("static_shader")),
            )
            self.dependencies[key] = frozenset(pointers) | scope_watch.output_only_pointers
            self.watches[key] = scope_watch
            closed = self.closed_captures.pop(key, None)
            if closed is not None:
                frame = self.editors[key].frame
                epoch = invalidation.reopen_epoch(
                    closed.epoch,
                    self._capture_signature(route, selection, closed.epoch, affected_only) == closed.signature,
                    frame == closed.frame and _capture_domain(route, space, affected_only) == closed.domain,
                    self.dependencies[key] == closed.dependencies and scope_watch == closed.watch,
                    closed.signature in self.samples, frame[0] in self.playing_scenes, ready,
                )
                if epoch is not None:
                    self.source_epochs[key] = epoch
            if key not in self.source_epochs or replace_inputs:
                self.source_epochs[key] = next(self.epoch)
            return self.source_epochs[key], replace_inputs

    def _capture_signature(self, route, selection, epoch, affected_only):
        return self._digest((route["capture_signature"], route["source_signature"],
                             selection, epoch, bool(affected_only) if route.get("stack") else False))

    def _observe(self, key, context, node, viewport, affected_only, held_ring=None):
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
            route_finished = self._clock()
            settings = self.grade_settings(
                node, frame=frame, context=context,
                inspect_output=bool(self.editors[key].stage == "OUTPUT"
                                    and affected_only
                                    and not getattr(node, "mute", False)),
            )
            if not isinstance(settings, Settings):
                raise TypeError("Vectorscope Grade callback must return complete Settings")
            output_settings = self.output_settings(node)
            settings_finished = self._clock()
            space = settings.space
            selection = self._selection(node), self._target(node)
            if frozen is not None and policy.playback_domain(
                    _capture_domain(route, space, affected_only) == frozen.domain).release:
                self._release_playback_demand(key)
                return None
            epoch, replace_inputs = self._observe_inputs(
                key, route, dependencies, watch, selection, space, affected_only, upstream,
            )
            if replace_inputs:
                self.last_captures.pop(key, None)
                self._release_playback_demand(key)
                if playing:
                    return None
            source_signature = self._digest((selection, route["source_signature"]))
            capture_signature = (frozen.signature if frozen is not None
                                 else self._capture_signature(route, selection, epoch, affected_only))
            final_pixels = bool(getattr(node, "mute", False) or route.get("capture_output"))
            stage = self.editors[key].stage
            analysis_signature = self._analysis_signature(
                capture_signature, settings, stage=stage, final_pixels=final_pixels,
                affected_only=affected_only, output_settings=output_settings,
            )
            drag = None
            if stage == "WARP":
                drag = self._warp_drag(key, capture_signature, source_signature, playing, held_ring)
                if drag is not None:
                    analysis_signature = self._digest((analysis_signature, drag))
            elif stage == "LINEAR" and playing:
                analysis_signature = self._digest((analysis_signature, "playback"))
            signature_finished = self._clock()
            previous = self.demand(key)
            changed = (previous is None or previous.capture_signature != capture_signature
                       or previous.analysis_signature != analysis_signature
                       or previous.source_signature != source_signature
                       or previous.revision != revision)
            grades = tuple(upstream)
            cached_analysis = None
            if previous is not None and previous.source_signature == source_signature:
                # A drag may return to the published settings while a newer
                # request is still queued or running.
                wanted = (replace(previous, capture_signature=capture_signature,
                                  analysis_signature=analysis_signature)
                          if changed else previous)
                cached_analysis = self._cached_input_analysis(wanted)
            lookup_finished = self._clock()
            if changed:
                payload = _Payload(route, settings, epoch, final_pixels, stage,
                                   affected_only, output_settings, drag)
                timings = ()
                if route_started is not None:
                    timings = (
                        ("route_signature", route_started, route_finished),
                        ("grade_settings", route_finished, settings_finished),
                        ("analysis_signature", settings_finished, signature_finished),
                        ("cache_lookup", signature_finished, lookup_finished),
                    )
                self.payloads[key] = payload
                self._plot_grades[key] = grades
                if self.consistency_keys is not None:
                    self._plot_prerequisites[key] = tuple(self.consistency_keys(grades))
                self._dispatch(key, policy.Event(
                    "request", capture_signature=capture_signature,
                    source_signature=source_signature, analysis_signature=analysis_signature,
                    cache_available=cached_analysis is not None,
                    revision=revision,
                ), trace=cached_analysis, timings=timings)
            return route, upstream
        except Exception as error:
            self._unavailable(key, error, revision)

    def _analysis_signature(self, capture_signature, settings, *, stage, output_settings,
                            final_pixels=False, affected_only=False):
        return self._digest((capture_signature, settings, stage, output_settings,
                             final_pixels, affected_only))

    def _warp_drag(self, key, capture, source, playing, held_ring):
        editor = self.editors[key]
        previous = self._input_analyses.get(key)
        if previous is None:
            return None
        receipt, full = previous
        warmed = (full.complete_for(editor.stage) and receipt.capture_signature == capture
                  and receipt.source_signature == source and capture in self.samples
                  and receipt.source_generation == self._scope_state(key).source_generation)
        return warp_scope.Drag(held_ring) if policy.warp_drag(editor.dragging, warmed, playing) else None

    def _white_drag_receipt(self, key, node, frame):
        demand = self.demand(key)
        payload = self.payloads.get(key)
        if (frame[0] in self.playing_scenes or demand is None
                or not isinstance(payload, _Payload)
                or getattr(node, "mute", False)
                or getattr(node, "pg_use_bake", False)):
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

    def white_work(self, key, press, pending):
        """Match a selector to the current trace or the exact original press."""
        editor, payload = self.editors.get(key), self.payloads.get(key)
        scope = self._scope_state(key)
        if (self._shutting_down or not task_admitted("plot", self.coordinator.phase)
                or editor is None or editor.stage != "LINEAR" or editor.frame[0] in self.playing_scenes
                or payload is None or payload.final_pixels or scope.failure_error is not None
                or self.source_epochs.get(key) != payload.source_epoch):
            return None
        if press is not None:
            ticket = press.ticket
            if (ticket.capture_signature != scope.capture_signature
                    or ticket.source_generation != scope.source_generation
                    or press.payload.source_epoch != payload.source_epoch
                    or press.payload.output_settings != payload.output_settings
                    or press.payload.settings != replace(payload.settings, linear=replace(
                        payload.settings.linear, source_xy=press.payload.settings.linear.source_xy,
                    ))):
                return None

            def matches(other):
                return (other.key == key and other.source_generation == ticket.source_generation
                        and other.analysis_signature == ticket.analysis_signature)

            # If the original search is already running it owns its pixels.
            job = self.white.job
            if job is not None and matches(job.work.ticket):
                return job.work
            if pending is not None and matches(pending.ticket):
                return pending
            active = self.analysis_active
            if active is not None and matches(active.ticket):
                # This analysis will supply the exact arrays without a second transform.
                return None
            if (active is not None and active.ticket.key == key
                    and active.ticket.capture_signature == ticket.capture_signature
                    and active.ticket.source_generation == ticket.source_generation):
                samples = active.samples
            else:
                samples = self._cached_samples(ticket.capture_signature)
            if samples is None:
                return None
            return selection.Work(ticket, partial(
                _select_original, press.payload.settings, press.payload.output_settings, samples,
            ))
        if (pending is None or scope.published_for_demand
                or scope.published_capture_generation != pending.ticket.generation
                or scope.source_generation != pending.ticket.source_generation
                or scope.analysis_signature != pending.ticket.analysis_signature
                or scope.capture_signature != pending.ticket.capture_signature
                or scope.revision != self._revision(key)):
            return None
        return pending

    def publish_white(self, ticket, target, error):
        retained = self._drag_previews.get(ticket.key)
        if retained is None or retained[0] != ticket:
            return
        self._dispatch_ticket(
            ticket, "target_result", success=error is None, error=error,
            capture_signature=ticket.capture_signature, analysis_signature=ticket.analysis_signature,
            revision=self._revision(ticket.key),
            trace=_InputAnalysis(retained[1], None, None, white_target=target),
        )

    def begin_white_drag(self, key, node, *, frame, allow_pending=False):
        key = self._key(key)
        receipt = self._white_drag_receipt(key, node, frame)
        if receipt is None:
            return None
        demand = self.demand(key)
        payload = self.payloads[key]
        status = policy.status(self._scope_state(key), self._revision(key), True).status
        settings = self.grade_settings(node, frame=frame)
        output = self.output_settings(node)
        if (payload.final_pixels or settings.linear.matrix is not None or demand is None
                or demand.analysis_signature != self._analysis_signature(
                    demand.capture_signature, settings, stage="LINEAR",
                    output_settings=output,
                )):
            return None
        if status != "current":
            if (allow_pending and status == "updating" and demand.revision == self._revision(key)
                    and self._scope_state(key).failure_error is None):
                return receipt, selection.Press(demand, payload), settings, output
            return None
        cached = self._cached_input_analysis(demand)
        if cached is None or cached.white_target is None:
            return None
        return receipt, cached.white_target, settings, output

    def white_drag_current(self, receipt, node, *, frame, stage):
        return (stage == "LINEAR"
                and self._white_drag_receipt(receipt.editor, node, frame) == receipt)

    def _drag_preview(self, key, node, editor, payload, stage, context_matches,
                      source_epoch, revision, appearance_revision, held_ring):
        """Inspect a finished Future only. Collection and errors stay with the scheduler."""
        active = self.analysis_active
        if (active is None or editor is None or not isinstance(payload, _Payload)
                or active.ticket.key != key or not active.future.done()
                or active.future.cancelled() or active.cancel_event.is_set()
                or active.future.exception(timeout=0) is not None):
            return None
        value = active.future.result(timeout=0).value
        muted = bool(getattr(node, "mute", False))
        try:
            settings = self.grade_settings(
                node, frame=editor.frame,
                inspect_output=stage == "OUTPUT" and payload.affected_only and not muted,
            )
            settings_match = (settings == payload.settings
                              and self.output_settings(node) == payload.output_settings
                              and muted == bool(payload.route.get("muted")))
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            return None
        coordinator = self.coordinator
        observation = policy.PreviewObservation(
            generation=active.ticket.generation, epoch=active.source_epoch,
            live_epoch=source_epoch, revision=revision, appearance_revision=appearance_revision,
            exact_ticket=active.ticket == self.demand(key),
            context_matches=context_matches and payload.stage == stage,
            settings_match=settings_match, dragging=editor.dragging, cached=active.source == "cached",
            admitted=(not self._shutting_down and self.scheduler.busy
                      and task_admitted("plot", coordinator.phase)
                      and coordinator.has(self._task_key(key))),
            playback=(key in self.playback_inputs or editor.frame[0] in self.playing_scenes
                      or coordinator.playback_analysis_active),
            complete=(value.complete_for(stage, payload.drag)
                      and (not isinstance(payload.drag, warp_scope.Drag) or payload.drag.band == held_ring)),
            tone=stage == "TONE",
        )
        if not policy.preview_allowed(self._scope_state(key), self._scope_state(_AppearanceKey(key)),
                                      observation):
            return None
        return DisplayState(
            value.vectorscope,
            "preview", None, value.tone_histogram, value.appearance,
            "preview" if stage == "TONE" else None, warp=value.warp, output=value.output,
            preview_ticket=active.ticket,
        )

    def display_state(self, key, node, *, frame, stage, draw_drag=False, held_ring=None):
        """Read display receipts against live context without resolving a route."""
        key = self._key(key)
        appearance = _AppearanceKey(key)
        with self._observations:
            editor = self.editors.get(key)
            revision = self.revisions.get(key, 0)
            appearance_revision = self.revisions.get(appearance, 0)
            source_epoch = self.source_epochs.get(key)
        payload = self.payloads.get(key)
        space_matches = (not isinstance(payload, _Payload)
                         or payload.space == self.working_space())
        epoch_matches = not isinstance(payload, _Payload) or payload.source_epoch == source_epoch
        binding_matches = (editor is not None and editor.binding == self._target(node)
                           and editor.stage == stage and editor.frame[0] == frame[0])
        source_valid = editor is not None and frame == editor.frame and space_matches and epoch_matches
        if draw_drag:
            preview = self._drag_preview(key, node, editor, payload, stage,
                                         binding_matches and source_valid, source_epoch,
                                         revision, appearance_revision, held_ring)
            if preview is not None:
                return preview
        tone = stage == "TONE"
        cached_analysis = self._input_analyses.get(key)
        # During a tab change the last complete result can belong to another
        # panel. Never pass its histogram or chromaticity plot to Linear.
        value = None if cached_analysis is None else cached_analysis[1]
        if stage in {"LINEAR", "WARP"}:
            plot = None if value is None else (value.vectorscope if stage == "LINEAR" else value.warp)
            retained = self._drag_previews.get(key)
            if retained is not None:
                receipt, preview = retained
                scope = self._scope_state(key)
                same_source = (source_valid and frame[0] not in self.playing_scenes
                               and receipt.source_generation == scope.source_generation
                               and receipt.capture_signature == scope.capture_signature
                               and receipt.generation == scope.published_capture_generation)
                if stage == "LINEAR" and same_source and isinstance(preview, np.ndarray):
                    plot = preview
                elif (stage == "WARP" and isinstance(preview, warp_scope.Preview)
                      and policy.warp_trace(same_source, held_ring, preview.drag.band)):
                    plot = preview
        elif value is None:
            plot = None
        elif tone:
            plot = value.tone_histogram
        else:
            plot = value.output
        readout = policy.project(
            self._scope_state(key), self._scope_state(appearance),
            binding_matches, source_valid, tone, plot is not None,
            revision, appearance_revision,
        )
        if frame[0] in self.playing_scenes:
            readout = policy.playback_readout(readout)
        if not readout.visible:
            return None
        plot = plot if readout.input_show_plot else None
        if stage == "WARP":
            return DisplayState(None, readout.input_status, readout.input_error, warp=plot)
        if stage == "OUTPUT":
            return DisplayState(None, readout.input_status, readout.input_error, output=plot)
        if readout.appearance_status == "none":
            return DisplayState(plot, readout.input_status, readout.input_error)
        trace = None
        if readout.appearance_show_plot:
            trace = self.appearance_plots.get(appearance)
        return DisplayState(None, readout.input_status, readout.input_error, plot, trace,
                            readout.appearance_status, readout.appearance_error)

    def linear_plot(self, key):
        cached = self._input_analyses.get(key)
        return None if cached is None else cached[1].vectorscope

    def record_draw(self, key, trace, *, current):
        if self.timing is None:
            return
        scope = self._scope_state(key)
        ticket = self.demand(key)
        if ticket is None or ticket.revision != self._revision(key):
            return
        retained = self._drag_previews.get(key)
        if retained is not None and retained[1] is trace:
            producer = retained[0]
            if (producer.generation == scope.published_capture_generation
                    and producer.source_generation == ticket.source_generation
                    and producer.capture_signature == ticket.capture_signature
                    and producer.analysis_signature == ticket.analysis_signature):
                now = self._clock()
                self._record_timing("trace_draw", now, now, ticket,
                                    {"capture_generation": producer.generation})
        elif current and self.linear_plot(key) is trace and scope.published_for_demand:
            now = self._clock()
            self._record_timing("draw", now, now, ticket)

    def _capture_observation(self, ticket, payload):
        """Observe the native occurrence without rewriting the queued input baseline."""
        editor = self.editors.get(ticket.key)
        if editor is None:
            raise PublicationDeferred("Gizmo binding was withdrawn")
        dependencies = []
        upstream = []
        with editor.capture_context() as (context, node, viewport, affected_only):
            selection = self._selection(node), self._target(node)
            # Another editor can inspect this same baked reader. Resolve the
            # native branch now, then compare it with the request's route.
            socket = getattr(node, "inputs", {}).get("Affected Only")
            if socket is not None:
                affected_only = socket.default_value == 1.
            route = routes.describe_vectorscope(
                node, context, viewport, inspect_output=affected_only,
                dependencies=dependencies, upstream_grades=upstream, watch={},
            )
            identities = frozenset(routes.identity(item) for item in dependencies)
            signature = self._capture_signature(route, selection, payload.source_epoch, affected_only)
            ready = self.upstream_ready is None or self.upstream_ready(tuple(upstream))
        with self._observations:
            watch = self.watches.get(ticket.key)
            epoch = self.source_epochs.get(ticket.key)
        observed = policy.CaptureObservation(
            signature, epoch, watch is not None and watch.input_identities == identities, ready,
        )
        return observed, route, identities

    def _admit_read(self, ticket, payload):
        observed, route, identities = self._capture_observation(ticket, payload)
        if not policy.acquire(self._scope_state(ticket.key), ticket.generation,
                              payload.source_epoch, observed):
            raise PublicationDeferred("Gizmo source changed before acquisition")
        return observed, route, identities

    def _accept_pixels(self, ticket, epoch):
        with self._observations:
            live_epoch = self.source_epochs.get(ticket.key)
        frozen = self.playback_inputs.get(ticket.key)
        return policy.accept_pixels(
            self._scope_state(ticket.key), ticket.generation, epoch, live_epoch,
            None if frozen is None else frozen.signature,
        )

    def _start(self, ticket, *, cached=None):
        payload = self.payloads[ticket.key]
        root = None
        try:
            lookup_started = self._clock()
            samples = cached if cached is not None else self._cached_samples(ticket.capture_signature)
            if samples is not None:
                # Before the first analysis in a reopened Shader binding the
                # pixels have no receipt in this source generation. Recheck
                # the live editor after any wait in the scheduler.
                if (ticket.key not in self.last_captures and ticket.key not in self.playback_inputs
                        and payload.route["owner_kind"] in {"material", "world"}):
                    self._admit_read(ticket, payload)
                if not self._accept_pixels(ticket, payload.source_epoch):
                    raise PublicationDeferred("Gizmo samples have been invalidated")
                lookup_finished = self._clock()
                self._begin_analysis(
                    ticket, payload, samples, "cached",
                    lookup_timing=(lookup_started, lookup_finished),
                )
                return
            gate = None if self.gate is None else self.gate()
            with nullcontext() if gate is None else gate.commit():
                before, route, identities = self._admit_read(ticket, payload)
                direct_started = self._clock()
                rgba = capture_loaded_image(route, input_identities=identities)
                direct_finished = self._clock()
                if rgba is None:
                    # Resolving an unloaded Image can reenter Blender. Capture
                    # the snapshot only after a fresh observation in that case.
                    if route["owner_kind"] == "compositor":
                        before, route, _ = self._admit_read(ticket, payload)
                    snapshot_started = self._clock()
                    root, snapshot, images = self.snapshot_scope(route)
                    snapshot_finished = self._clock()
                after, _, _ = self._capture_observation(ticket, payload)
                if not policy.handoff(self._scope_state(ticket.key), ticket.generation,
                                      payload.source_epoch, before, after):
                    raise PublicationDeferred("Gizmo source changed during acquisition")
            if not self._accept_pixels(ticket, payload.source_epoch):
                raise PublicationDeferred("Gizmo capture was superseded")
            if rgba is None:
                inputs = {"snapshot_path": str(snapshot), "images": images,
                          "route": route}
                profile = {} if self.timing is None else {"profile": True}
                job = self.create_job(inputs, operation="vectorscope_capture", **profile)
                self.active = _ActiveCapture(ticket, payload, job, root,
                                             CaptureOwner(self._current_job))
            else:
                rgba = self._validated_samples(rgba)
                self._begin_analysis(ticket, payload, rgba, "direct")
        except PublicationDeferred:
            if root is not None:
                shutil.rmtree(root, ignore_errors=True)
            self._dispatch_ticket(ticket, "deferred", resume=True)
        except Exception as error:
            if root is not None:
                shutil.rmtree(root, ignore_errors=True)
            self._dispatch_ticket(
                ticket, "capture_result", error=str(error),
                revision=self._revision(ticket.key),
            )
        else:
            if rgba is None:
                self._dispatch_ticket(ticket, "started")
                self._record_timing("snapshot", snapshot_started, snapshot_finished, ticket)
            self._record_timing("direct_readback", direct_started, direct_finished, ticket)

    def sync_work(self, *, offer_white=False):
        """Restore tasks for outstanding workers after a scheduler reset."""
        if threading.current_thread() is not self._main_thread:
            raise RuntimeError("Vectorscope observation must run on Blender's main thread")
        self._ensure_retirement()
        worker = self.active if self.active is not None else self.analysis_active
        if worker is not None:
            self._sync_coordinator(worker.ticket.key)
        selecting = self.white.sync(refresh=offer_white)
        return bool(worker is not None or self.queued or selecting)

    def _poll_active_once(self):
        active = self.active
        if not self._worker_poll_authorized(active.ticket):
            return True
        ticket, payload, job = active.ticket, active.payload, active.job
        poll_started = self._clock()
        released = self._poll_capture(active)
        self._record_timing("helper_poll", poll_started, self._clock(), ticket)
        if not released:
            return True
        if not self._accept_pixels(ticket, payload.source_epoch):
            self._dispatch_ticket(ticket, "deferred", resume=True)
            return bool(self.queued)
        worker_result = active.owner.result
        rgba = None
        try:
            if isinstance(worker_result, Exception):
                raise worker_result
            if worker_result is None:
                raise CancelledError("Capture was withdrawn")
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
        if failure is None and rgba is not None:
            if not self._accept_pixels(ticket, payload.source_epoch):
                self._dispatch_ticket(ticket, "deferred", resume=True)
                return bool(self.queued)
            try:
                self._begin_analysis(ticket, payload, rgba, "helper")
            except Exception as error:
                self._dispatch_ticket(
                    ticket, "capture_result", success=False, error=str(error),
                    revision=self._revision(ticket.key),
                )
                return bool(self.queued)
            return bool(self.analysis_active is not None or self.queued)
        self._dispatch_ticket(
            ticket, "capture_result", success=failure is None,
            error=failure, revision=self._revision(ticket.key),
            allow_lagging=False,
            samples=None,
        )
        return bool(self.queued)

    def _begin_analysis(self, ticket, payload, samples, source, *, lookup_timing=None):
        if self.analysis_active is not None:
            raise RuntimeError("Vectorscope analysis worker already has active demand")
        samples.setflags(write=False)
        if self.timing is not None:
            now = self._clock()
            self._record_timing("pixels", now, now, ticket, {"source": source})
        self.white.recapture(ticket, payload, samples)
        cancel_event = threading.Event()
        # The main thread owns the editor map. A delayed worker must not
        # recreate a cache after the editor was released or reset.
        cache = self.analysis_caches.setdefault(ticket.key, _AnalysisCache())
        identity = (ticket.capture_signature, ticket.source_generation, payload.source_epoch)
        cache.use_source(identity)
        future = self.analysis_executor.submit(
            payload.evaluate, samples, cache, identity, cancel_event,
        )
        self.analysis_active = _ActiveAnalysis(
            ticket, payload.source_epoch, samples, future, source, cancel_event, lookup_timing,
        )
        task_key = self._task_key(ticket.key)
        decision = policy.scheduler_decision(self._scope_state(ticket.key),
                                             policy.SchedulerEvent(
            "analysis_started", ticket_generation=ticket.generation,
            worker_generation=ticket.generation, worker_matches=True,
            gpu_reserved="gpu" in self.coordinator.resources(task_key),
        ))
        if decision.release_gpu:
            self.coordinator.release_resources(task_key, ("gpu",))
        if ticket.key in self.white.presses:
            # A cold press can move before the original capture arrives.
            # Use the newly admitted immutable pixels for that press while
            # the plot worker follows the latest edit.
            self.white.sync(admitted=ticket)
        if future.done():
            self._poll_analysis_once()

    def _poll_analysis_once(self, *, collect_only=False):
        if threading.current_thread() is not self._main_thread:
            raise RuntimeError("Vectorscope analysis publication must run on Blender's main thread")
        active = self.analysis_active
        if active is not None and not self._worker_poll_authorized(active.ticket):
            return True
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
            result = analyzed.value
            failure = None
        except CancelledError:
            result = None
            failure = None
        except Exception as error:
            result = None
            failure = str(error)

        if not self._accept_pixels(ticket, active.source_epoch):
            self._dispatch_ticket(ticket, "deferred", resume=True)
            return bool(self.queued)
        if result is not None and result.white_inputs is not None and ticket.key in self.playback_inputs:
            result = replace(result, white_inputs=None)
        effects = self._dispatch_ticket(
            ticket, "capture_result", success=result is not None,
            error=failure, revision=self._revision(ticket.key),
            analysis_signature=ticket.analysis_signature,
            allow_lagging=result is not None,
            provisional=result is not None and result.preview is not None,
            samples=active.samples,
            trace=result,
        )
        if effects.publish and result is not None:
            self._publish_appearance(ticket, result)
        if effects.retain_preview and result.white_inputs is not None:
            self.white.sync(admitted=None if collect_only else ticket)
        return bool(self.analysis_active is not None or self.queued)

    def invalidate(self, _scene=None, changed_ids=(), *, complete=True, geometry_pointers=()):
        """Apply one dependency batch to each observed source and its Tone plots."""
        identifiers = {}
        for value in changed_ids:
            try:
                pointer = int(value.as_pointer())
                kind = str(getattr(getattr(value, "bl_rna", None),
                                   "identifier", type(value).__name__))
            except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                complete = False
                continue
            if pointer:
                identifiers[pointer] = (kind, value)
            else:
                complete = False
        if complete and not identifiers:
            return ()
        affected = []
        with self._observations:
            for key, closed in tuple(self.closed_captures.items()):
                if invalidation.discard_closed(complete, not closed.dependencies.isdisjoint(identifiers)):
                    del self.closed_captures[key]
            for key, dependencies in self.dependencies.items():
                matching = dependencies & identifiers.keys()
                if complete and not matching:
                    continue
                watch = self.watches.get(key)
                batch = invalidation.new()
                if not complete or watch is None:
                    batch, _ = invalidation.step(batch, invalidation.Event("incomplete"))
                if watch is not None:
                    meshes = dict(watch.mesh_witnesses)
                    output_pointers = watch.output_only_pointers
                    for pointer in matching:
                        kind, value = identifiers[pointer]
                        matches = False
                        if pointer in geometry_pointers or kind in {
                                "Curve", "Curves", "PointCloud", "Volume"}:
                            update = "geometry"
                        elif kind == "Mesh":
                            update = "mesh"
                            if pointer in meshes:
                                witness = self._mesh_witness(value)
                                matches = witness is not None and meshes[pointer] == witness
                                meshes[pointer] = witness
                        elif kind == "Image" or pointer in watch.images:
                            update = "image"
                        else:
                            update = "semantic"
                        batch, _ = invalidation.step(batch, invalidation.Event(
                            update, output_only=pointer in output_pointers,
                            shader=watch.owner_kind in {"material", "world"},
                            render_layers=watch.has_render_layers, mesh_matches=matches,
                            input_tree=pointer in watch.input_tree_pointers,
                            owner=pointer in (watch.owner_pointer, watch.owner_tree_pointer),
                            coverage_invariant=watch.coverage_invariant,
                            input_graph_covered=watch.input_graph_covered,
                        ))
                    if meshes != watch.mesh_witnesses:
                        self.watches[key] = replace(watch, mesh_witnesses=meshes)
                if self._apply_invalidation(key, batch):
                    affected.append(key)
        return tuple(dict.fromkeys(_editor_key(key) for key in affected))

    def _apply_invalidation(self, key, batch):
        """Consume one policy decision under the observation lock."""
        editor = self.editors.get(key)
        _, effects = invalidation.step(batch, invalidation.Event(
            "apply", tone=editor is not None and editor.stage == "TONE",
        ))
        if effects.invalidate is None:
            return False
        if effects.invalidate == "pixels":
            self.source_epochs[key] = next(self.epoch)
        self.revisions[key] = self.revisions.get(key, 0) + 1
        if effects.appearance:
            appearance = _AppearanceKey(key)
            self.revisions[appearance] = self.revisions.get(appearance, 0) + 1
        return True

    def _forget_closed_scene(self, scene_pointer):
        for key, closed in tuple(self.closed_captures.items()):
            if closed.frame[0] == scene_pointer:
                del self.closed_captures[key]

    def frame_changed(self, scene_pointer):
        """Invalidate all demands belonging to a scene before frame evaluation."""
        affected = []
        with self._observations:
            self._forget_closed_scene(scene_pointer)
            batch, _ = invalidation.step(invalidation.new(), invalidation.Event(
                "frame", playing=scene_pointer in self.playing_scenes,
            ))
            for key, editor in self.editors.items():
                if editor.frame[0] != scene_pointer:
                    continue
                self._apply_invalidation(key, batch)
                affected.append(_editor_key(key))
        return tuple(dict.fromkeys(affected))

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
            batch, _ = invalidation.step(invalidation.new(), invalidation.Event("settings"))
            for key, editor in self.editors.items():
                if pointer not in editor.binding:
                    continue
                if self._apply_invalidation(key, batch):
                    keys.append(key)
            return tuple(keys)

    def _retain_closed(self, key):
        """Called under the observation lock, before removing the live watch."""
        editor = self.editors.get(key)
        payload = self.payloads.get(key)
        watch = self.watches.get(key)
        if editor is None or payload is None or watch is None:
            return
        scope = self._scope_state(key)
        status = policy.status(scope, self.revisions.get(key, 0),
                               payload.source_epoch == self.source_epochs.get(key))
        if invalidation.retain_on_close(
                watch.owner_kind in {"material", "world"}, status.status == "current",
                scope.capture_signature in self.samples,
                editor.frame[0] in self.playing_scenes or key in self.playback_inputs,
                watch.static_shader and bool(watch.input_identities)
                and all(value is not None for value in watch.mesh_witnesses.values())):
            self.closed_captures[key] = _ClosedCapture(
                scope.capture_signature, payload.source_epoch, editor.frame,
                _capture_domain(payload.route, payload.space, payload.affected_only),
                self.dependencies[key], watch,
            )

    def _forget_observation(self, key, *, release_binding=False, closing=False):
        with self._observations:
            self.closed_captures.pop(key, None)
            if closing:
                self._retain_closed(key)
            self.dependencies.pop(key, None)
            self.watches.pop(key, None)
            self.source_epochs.pop(key, None)
            if release_binding:
                if not isinstance(key, _AppearanceKey):
                    self.editors.pop(key, None)
                self.revisions.pop(key, None)
        self.playback_inputs.pop(key, None)
        self.last_captures.pop(key, None)
        self.payloads.pop(key, None)
        if not isinstance(key, _AppearanceKey):
            self.analysis_caches.pop(key, None)
        self._plot_prerequisites.pop(key, None)
        self._plot_grades.pop(key, None)

    def _withdraw(self, key, kind, **values):
        event = policy.AppearanceEvent if isinstance(key, _AppearanceKey) else policy.Event
        self._dispatch(key, event(kind, **values))

    def _unavailable(self, node_editor_key, error, revision=None):
        key = self._key(node_editor_key)
        current_revision = self._revision(key) if revision is None else revision
        self._forget_observation(key)
        self._withdraw(key, "unavailable", error=str(error), revision=current_revision)

    def observation_failed(self, key, error):
        """Withdraw just the unreadable binding while keeping its editor open for retry."""
        key = self._key(key)
        if self.has_editor(key):
            self._release_playback_demand(key, error=str(error))

    def release(self, node_editor_key, *, closing=False):
        key = self._key(node_editor_key)
        self.release_appearance(key)
        self._release(key, closing=closing)

    def release_appearance(self, node_editor_key):
        editor = self._key(node_editor_key)
        self._release(_AppearanceKey(editor))

    def _release(self, key, *, closing=False):
        self._forget_observation(key, release_binding=True, closing=closing)
        self._withdraw(key, "release")

    def reset(self):
        self.white.reset()
        for key in tuple(self.scope_states):
            self._withdraw(key, "reset")
        self.payloads.clear()
        self.analysis_caches.clear()
        self._plot_prerequisites.clear()
        self._plot_grades.clear()
        self.samples.clear()
        self.playback_inputs.clear()
        self.playing_scenes.clear()
        self.last_captures.clear()
        self.sample_bytes = 0
        with self._observations:
            self.closed_captures.clear()
            self.dependencies.clear()
            self.watches.clear()
            self.source_epochs.clear()
            self.editors.clear()
            self.revisions.clear()

    def begin_shutdown(self):
        """Withdraw all demand before the borrowed job owner is stopped."""
        self._shutting_down = True
        self.reset()

    def finish_shutdown(self):
        """Forget borrowed capture state after its owner has retired jobs."""
        if self.active is not None:
            active = self.active
            if not self._poll_capture(active, shutdown=True):
                raise RuntimeError("Cannot finish scope shutdown before capture retirement")
            self._dispatch_ticket(
                active.ticket, "capture_result",
                allow_lagging=False,
            )
        self.analysis_executor.shutdown(wait=True, cancel_futures=True)
        self.white.executor.shutdown(wait=True, cancel_futures=True)
        if self.analysis_active is not None:
            ticket = self.analysis_active.ticket
            self.analysis_active = None
            self._dispatch_ticket(ticket, "deferred")
        self.analysis_caches.clear()
        self.scope_states.clear()
        self.payloads.clear()
        self.appearance_plots.clear()


__all__ = ("ScopeRuntime",)
