"""In-memory event traces for explicitly recorded Grade work."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from threading import RLock, current_thread
from time import perf_counter_ns


from ..policy.compositor_probe import FRAMES_PER_PHASE, PHASE_COUNT

WARMUP_FRAMES = 5
MEASURED_FRAMES = FRAMES_PER_PHASE - WARMUP_FRAMES
_CONDITIONS = (
    ("live_connected", False, None),
    ("live_isolated", False, "baked"),
    ("baked_connected", True, None),
    ("baked_isolated", True, "live"),
)
PHASES = tuple(
    {
        "pass_index": pass_index,
        "condition": condition,
        "use_bake": use_bake,
        "disconnect_branch": disconnect_branch,
    }
    for pass_index in range(1, 1 + PHASE_COUNT // len(_CONDITIONS))
    for condition, use_bake, disconnect_branch in (
        _CONDITIONS[(position + pass_index - 1) % len(_CONDITIONS)]
        for position in range(len(_CONDITIONS))
    )
)


def phase(index):
    return PHASES[index]


MAX_EVENTS = 100_000
COMPOSITOR_RECORDINGS = frozenset({"compositor_playback", "compositor_branch_probe"})
_active = None
_preparation = ContextVar("grade_timing_preparation", default=(None, None))


class Recording:
    def __init__(self, node_pointer, source, editor_key, environment, *,
                 recording_type="shader_grade_drag", scene_pointer=None, max_events=MAX_EVENTS):
        self.node_pointer = node_pointer
        self.source_id = id(source)
        self.editor_key = editor_key
        self.recording_type = recording_type
        self.scene_pointer = scene_pointer
        self._source = source
        self._environment = environment
        self._start = perf_counter_ns()
        self._max_events = max_events
        self._lock = RLock()
        self._events = []
        self._dropped = 0
        self._preparations = set()
        self._accepted_white = None
        self._waiting_for_draw = None
        self._last_frame_ns = None
        self._compositor_starts = {}
        self._next_compositor_evaluation_id = 1
        self._compositor_context = {}
        self._probe_phase = None
        self._probe_phase_events = []
        self._probe_phase_frame_indices = set()
        self._last_compositor_event_ns = None
        self._stop = None

    def matches_node(self, pointer):
        return pointer == self.node_pointer

    def matches_source(self, source):
        return source is self._source

    def matches_scene(self, pointer):
        return self.scene_pointer is None or pointer == self.scene_pointer

    def accept_white(self, token, source_xy):
        now = perf_counter_ns()
        with self._lock:
            sequence = self._append("white_drag_accept", now, now, {
                "gesture_token": token, "source_xy": source_xy,
            })
            self._accepted_white = None if sequence is None else (sequence, source_xy)

    def track_request(self, node_pointer, source, signature, preparation_signature, source_xy):
        if not self.matches_node(node_pointer) or not self.matches_source(source):
            return
        now = perf_counter_ns()
        with self._lock:
            if len(self._preparations) < self._max_events:
                self._preparations.add(preparation_signature)
            accepted = self._accepted_white
            self._accepted_white = None
            self._append("grade_request", now, now, {
                "signature": signature, "preparation_signature": preparation_signature,
                "acceptance_sequence": (accepted[0] if accepted is not None and accepted[1] == source_xy
                                        else None),
            })

    def tracks_preparation(self, signature):
        with self._lock:
            return signature in self._preparations

    def emit(self, stage, *, start_ns=None, end_ns=None, **fields):
        end = perf_counter_ns() if end_ns is None else end_ns
        start = end if start_ns is None else start_ns
        if (self.recording_type in COMPOSITOR_RECORDINGS
                and start_ns is not None and end_ns is not None):
            fields.setdefault("timed_span", True)
        with self._lock:
            event_fields = ({**self._compositor_context, **fields}
                            if self.recording_type in COMPOSITOR_RECORDINGS else fields)
            self._append(stage, start, end, event_fields)

    @contextmanager
    def measure(self, stage, **fields):
        if self.recording_type not in COMPOSITOR_RECORDINGS:
            yield
            return
        with self._lock:
            context = dict(self._compositor_context)
        started = perf_counter_ns()
        try:
            yield
        finally:
            end = perf_counter_ns()
            with self._lock:
                self._append(stage, started, end, {
                    **context, "timed_span": True, **fields,
                })

    def update_compositor_context(self, **fields):
        with self._lock:
            self._compositor_context = {**self._compositor_context, **fields}

    def frame_tick(self, frame, subframe, *, playback, bake_state, **fields):
        now = perf_counter_ns()
        with self._lock:
            context = {
                "frame": frame, "subframe": subframe, "playback": playback,
                **bake_state, **fields,
            }
            probe_frame_interval_ns = None
            probe_phase = self._probe_phase
            if (probe_phase is not None
                    and probe_phase["start_frame"] <= frame
                    < probe_phase["start_frame"] + probe_phase["frame_count"]):
                sample_index = frame - probe_phase["start_frame"] + 1
                first_observation = sample_index not in self._probe_phase_frame_indices
                self._probe_phase_frame_indices.add(sample_index)
                context.update({
                    "probe_phase_id": probe_phase["phase_id"],
                    "probe_condition": probe_phase["condition"],
                    "probe_pass": probe_phase["pass_index"],
                    "probe_sample_index": sample_index,
                    "probe_warmup_frames": probe_phase["warmup_frames"],
                    "probe_measured_frames": probe_phase["measured_frames"],
                })
                if (first_observation and sample_index > probe_phase["warmup_frames"]
                        and sample_index <= (probe_phase["warmup_frames"]
                                             + probe_phase["measured_frames"])
                        and probe_phase["last_sample_ns"] is not None):
                    probe_frame_interval_ns = now - probe_phase["last_sample_ns"]
                    probe_phase["frame_intervals_ns"].append(probe_frame_interval_ns)
                if first_observation:
                    probe_phase["last_sample_ns"] = now
                context["probe_frame_interval_ns"] = probe_frame_interval_ns
            self._compositor_context = {**self._compositor_context, **context}
            interval = None if self._last_frame_ns is None else now - self._last_frame_ns
            interval_start = (None if self._last_frame_ns is None
                              else self._last_frame_ns - self._start)
            self._append("playback_frame", now, now, {
                "frame_interval_ns": interval, "interval_start_ns": interval_start,
                **context,
            })
            self._last_frame_ns = now

    def playback_boundary(self, stage, frame, subframe, **fields):
        now = perf_counter_ns()
        with self._lock:
            context = {"frame": frame, "subframe": subframe, **fields}
            self._compositor_context = {**self._compositor_context, **context}
            self._append(stage, now, now, self._compositor_context)

    def graph_snapshot(self, snapshot, reason, **context):
        now = perf_counter_ns()
        with self._lock:
            self._compositor_context = {**self._compositor_context, **context}
            self._compositor_context["graph_hash"] = snapshot["graph_hash"]
            self._append("compositor_graph_snapshot", now, now, {
                **self._compositor_context, "reason": reason, **snapshot,
            })

    def graph_updated(self, *, datablock_type, name, update_flags, **fields):
        now = perf_counter_ns()
        with self._lock:
            self._append("compositor_graph_update", now, now, {
                **self._compositor_context,
                "datablock_type": datablock_type, "name": name,
                "update_flags": update_flags, **fields,
            })

    def start_probe_phase(self, *, phase_id, pass_index, condition, use_bake,
                          disconnect_branch, start_frame, frame_count,
                          warmup_frames, measured_frames):
        now = perf_counter_ns()
        with self._lock:
            self._probe_phase = {
                "phase_id": phase_id,
                "pass_index": pass_index,
                "condition": condition,
                "use_bake": use_bake,
                "disconnect_branch": disconnect_branch,
                "start_frame": start_frame,
                "frame_count": frame_count,
                "warmup_frames": warmup_frames,
                "measured_frames": measured_frames,
                "started": now,
                "frame_intervals_ns": [],
                "last_sample_ns": None,
            }
            self._probe_phase_frame_indices = set()
            self._compositor_context.update({
                "probe_phase_id": phase_id,
                "probe_pass": pass_index,
                "probe_condition": condition,
                "probe_use_bake": use_bake,
                "probe_disconnected_branch": disconnect_branch,
                "probe_sample_index": 0,
                "probe_warmup_frames": warmup_frames,
                "probe_measured_frames": measured_frames,
            })
            self._append("probe_phase_started", now, now, {
                **{key: value for key, value in self._compositor_context.items()
                   if key.startswith("probe_")},
                "expected_warmup_frames": warmup_frames,
                "expected_measured_frames": measured_frames,
            })

    def probe_initial_frame(self, frame, subframe):
        now = perf_counter_ns()
        with self._lock:
            if self._probe_phase is None:
                return
            self._probe_phase_frame_indices.add(1)
            self._probe_phase["last_sample_ns"] = now
            self._last_frame_ns = now
            self._compositor_context.update({
                "frame": frame,
                "subframe": subframe,
                "probe_sample_index": 1,
            })
            self._append("probe_sample", now, now, {
                "frame": frame, "subframe": subframe,
                "probe_phase_id": self._probe_phase["phase_id"],
                "probe_condition": self._probe_phase["condition"],
                "probe_pass": self._probe_phase["pass_index"],
                "probe_sample_index": 1,
                "probe_warmup_frames": self._probe_phase["warmup_frames"],
            })

    def finish_probe_phase(self, outcome):
        now = perf_counter_ns()
        with self._lock:
            phase = self._probe_phase
            if phase is None:
                return None
            intervals = sorted(phase["frame_intervals_ns"])
            observed_warmup = sum(
                index <= phase["warmup_frames"]
                for index in self._probe_phase_frame_indices
            )
            observed_measured = sum(
                phase["warmup_frames"] < index
                <= phase["warmup_frames"] + phase["measured_frames"]
                for index in self._probe_phase_frame_indices
            )
            summary = {
                "phase_id": phase["phase_id"],
                "pass_index": phase["pass_index"],
                "condition": phase["condition"],
                "use_bake": phase["use_bake"],
                "disconnect_branch": phase["disconnect_branch"],
                "outcome": outcome,
                "elapsed_ns": now - phase["started"],
                "observed_warmup_frames": observed_warmup,
                "observed_measured_frames": observed_measured,
                "expected_warmup_frames": phase["warmup_frames"],
                "expected_measured_frames": phase["measured_frames"],
                "measured_frame_interval_count": len(intervals),
                "measured_frame_interval_median_ns": (
                    None if not intervals else median(intervals)
                ),
                "measured_frame_interval_p95_ns": (
                    None if not intervals else intervals[ceil(0.95 * len(intervals)) - 1]
                ),
            }
            self._probe_phase_events.append(summary)
            self._append("probe_phase_finished", now, now, summary)
            self._probe_phase = None
            self._compositor_context.update({
                "probe_phase_id": None,
                "probe_pass": None,
                "probe_sample_index": None,
                "probe_condition": None,
                "probe_use_bake": None,
                "probe_disconnected_branch": None,
                "probe_warmup_frames": None,
                "probe_measured_frames": None,
            })
            self._probe_phase_frame_indices = set()
            return summary

    def pending_compositor_evaluations(self):
        with self._lock:
            return sum(len(starts) for starts in self._compositor_starts.values())

    def compositor_graph_hash(self):
        with self._lock:
            return self._compositor_context.get("graph_hash")

    def compositor_quiet_for_ns(self):
        with self._lock:
            if self._last_compositor_event_ns is None:
                return None
            return perf_counter_ns() - self._last_compositor_event_ns

    def compositor_started(self, scene_pointer, **context):
        now = perf_counter_ns()
        with self._lock:
            self._last_compositor_event_ns = now
            self._compositor_context = {**self._compositor_context, **context}
            starts = self._compositor_starts.setdefault(scene_pointer, [])
            ambiguous = bool(starts)
            if ambiguous:
                for item in starts:
                    if item["sequence"] is not None:
                        self._events[item["sequence"] - 1]["ambiguous"] = True
            evaluation_id = self._next_compositor_evaluation_id
            self._next_compositor_evaluation_id += 1
            sequence = self._append("compositor_evaluation_started", now, now, {
                "evaluation_id": evaluation_id, "ambiguous": ambiguous,
                **self._compositor_context,
            })
            starts.append({
                "sequence": sequence, "evaluation_id": evaluation_id,
                "started": now, "context": dict(self._compositor_context),
            })

    def compositor_finished(self, scene_pointer, outcome, **context):
        now = perf_counter_ns()
        with self._lock:
            self._last_compositor_event_ns = now
            self._compositor_context = {**self._compositor_context, **context}
            starts = self._compositor_starts.get(scene_pointer, [])
            if not starts:
                self._append("compositor_evaluation", now, now, {
                    "outcome": outcome, "ambiguous": True,
                    "pair_status": "unmatched_finish",
                })
                return
            started_event = starts.pop(0)
            sequence = started_event["sequence"]
            ambiguous = len(starts) > 0 or (
                sequence is not None and self._events[sequence - 1]["ambiguous"]
            )
            self._append("compositor_evaluation", started_event["started"], now, {
                "evaluation_id": started_event["evaluation_id"],
                "start_event_sequence": started_event["sequence"],
                "start_event_recorded": started_event["sequence"] is not None,
                "outcome": outcome, "ambiguous": ambiguous,
                "pair_status": "overlap" if ambiguous else "paired",
                "start_context": started_event["context"],
                "finish_context": dict(self._compositor_context),
            })
            if not starts:
                self._compositor_starts.pop(scene_pointer, None)

    def _append(self, stage, start, end, fields):
        if self._stop is not None or start < self._start:
            return None
        if len(self._events) >= self._max_events:
            self._dropped += 1
            return None
        sequence = len(self._events) + 1
        self._events.append({"sequence": sequence, "stage": stage,
                             "start_ns": start - self._start, "end_ns": end - self._start,
                             "observer_thread": current_thread().name, **fields})
        return sequence

    def _finish_frame_residuals(self):
        spans = sorted(
            (event["start_ns"], event["end_ns"])
            for event in self._events if event.get("timed_span")
        )
        intervals = []
        for start, end in spans:
            if intervals and start <= intervals[-1][1]:
                intervals[-1] = intervals[-1][0], max(intervals[-1][1], end)
            else:
                intervals.append((start, end))

        interval_index = 0
        for frame in self._events:
            if frame["stage"] != "playback_frame" or frame["interval_start_ns"] is None:
                continue
            left, right = frame["interval_start_ns"], frame["start_ns"]
            busy = 0
            while interval_index < len(intervals) and intervals[interval_index][1] <= left:
                interval_index += 1
            cursor = interval_index
            while cursor < len(intervals) and intervals[cursor][0] < right:
                span_start, span_end = intervals[cursor]
                overlap_start = max(left, span_start)
                overlap_end = min(right, span_end)
                if overlap_end > overlap_start:
                    busy += overlap_end - overlap_start
                cursor += 1
            frame["addon_busy_ns"] = busy
            frame["residual_ns"] = max(0, right - left - busy)

    def _compositor_probe_summary(self):
        phase_values = {}
        evaluation_values = {}
        frame_intervals = {}
        condition_frames = {}
        phase_frames = {}
        observed_samples = set()
        for event in self._events:
            if (event["stage"] == "playback_frame"
                    and event.get("probe_condition") is not None
                    and event.get("probe_sample_index", 0) > event.get("probe_warmup_frames", 0)):
                condition = event["probe_condition"]
                phase_id = event.get("probe_phase_id")
                sample_key = (phase_id, event.get("probe_sample_index"))
                if sample_key in observed_samples:
                    continue
                observed_samples.add(sample_key)
                condition_frames.setdefault(condition, []).append(event)
                if phase_id is not None:
                    phase_frames.setdefault(phase_id, []).append(event)
                if event.get("probe_frame_interval_ns") is not None:
                    frame_intervals.setdefault(condition, []).append(
                        event["probe_frame_interval_ns"]
                    )

        for event in self._events:
            start_context = event.get("start_context", {})
            if (event["stage"] == "compositor_evaluation"
                    and start_context.get("probe_condition") is not None
                    and event.get("pair_status") == "paired"
                    and not event.get("ambiguous") and event.get("outcome") == "completed"
                    and start_context.get("probe_sample_index", 0)
                    > start_context.get("probe_warmup_frames", 0)):
                duration = event["end_ns"] - event["start_ns"]
                condition = start_context["probe_condition"]
                phase_id = start_context.get("probe_phase_id")
                evaluation_values.setdefault(condition, []).append(duration)
                if phase_id is not None:
                    phase_values.setdefault(phase_id, []).append(duration)

        def summarize(values):
            ordered = sorted(values)
            if not ordered:
                return {"count": 0, "median_ns": None, "p95_ns": None}
            return {
                "count": len(ordered),
                "median_ns": median(ordered),
                "p95_ns": ordered[ceil(0.95 * len(ordered)) - 1],
            }

        by_phase = {}
        for phase in self._probe_phase_events:
            phase_id = phase["phase_id"]
            frames = phase_frames.get(phase_id, [])
            by_phase[phase_id] = {
                **phase,
                "measured_playback_frame_count": len(frames),
                "compositor_evaluation": summarize(phase_values.get(phase_id, [])),
                "addon_busy": summarize([
                    event["addon_busy_ns"] for event in frames
                    if event.get("addon_busy_ns") is not None
                ]),
                "residual": summarize([
                    event["residual_ns"] for event in frames
                    if event.get("residual_ns") is not None
                ]),
            }
        by_condition = {}
        all_conditions = {phase["condition"] for phase in self._probe_phase_events}
        all_conditions.update(evaluation_values)
        all_conditions.update(frame_intervals)
        all_conditions.update(condition_frames)
        for condition in sorted(all_conditions):
            frames = condition_frames.get(condition, [])
            by_condition[condition] = {
                "measured_playback_frame_count": len(frames),
                "compositor_evaluation": summarize(evaluation_values.get(condition, [])),
                "measured_frame_interval": summarize(frame_intervals.get(condition, [])),
                "addon_busy": summarize([
                    event["addon_busy_ns"] for event in frames
                    if event.get("addon_busy_ns") is not None
                ]),
                "residual": summarize([
                    event["residual_ns"] for event in frames
                    if event.get("residual_ns") is not None
                ]),
            }
        return {
            "phases": by_phase,
            "conditions": by_condition,
        }

    def publication(self, signature, generation, *, desired_signature, preparation_signature, **fields):
        now = perf_counter_ns()
        with self._lock:
            previous = self._waiting_for_draw
            sequence = self._append("grade_publication", now, now, {
                "signature": signature, "generation": generation,
                "desired_signature": desired_signature, "preparation_signature": preparation_signature,
                "current": signature == desired_signature,
                "superseded_before_draw": None if previous is None else previous[0], **fields,
            })
            self._waiting_for_draw = None if sequence is None else (sequence, signature, generation)

    def viewport_draw(self, *, width, height, shading):
        now = perf_counter_ns()
        with self._lock:
            if self._waiting_for_draw is None:
                return
            sequence, signature, generation = self._waiting_for_draw
            self._append("viewport_draw", now, now, {
                "publication_sequence": sequence, "signature": signature, "generation": generation,
                "width": width, "height": height, "shading": shading,
            })
            self._waiting_for_draw = None

    def stop(self, reason):
        with self._lock:
            if self._stop is not None:
                return self._stop
            if self._probe_phase is not None:
                self.finish_probe_phase(reason)
            stopped = perf_counter_ns()
            for starts in self._compositor_starts.values():
                for item in starts:
                    self._append("compositor_evaluation", item["started"], stopped, {
                        "evaluation_id": item["evaluation_id"],
                        "outcome": "unfinished", "ambiguous": True,
                        "pair_status": "unmatched_start",
                        "start_event_sequence": item["sequence"],
                        "start_context": item["context"],
                        "finish_context": dict(self._compositor_context),
                    })
            self._compositor_starts.clear()
            self._finish_frame_residuals()
            report = {
                "schema_version": 2,
                "recording_type": self.recording_type, "environment": self._environment,
                "stop_reason": reason,
                "clock": "monotonic_ns_since_recording_start",
                "duration_ns": stopped - self._start,
                "dropped_events": self._dropped, "events": self._events,
            }
            if self.recording_type in COMPOSITOR_RECORDINGS:
                report["cadence_measure"] = "frame_change_post callback intervals"
                report["residual_measure"] = (
                    "frame interval minus the union of measured add-on spans"
                )
            if self.recording_type == "compositor_branch_probe":
                report["probe_summary"] = self._compositor_probe_summary()
            self._stop = report
            return self._stop


def active():
    return _active


def start(recording):
    global _active
    if _active is not None:
        raise RuntimeError("A timing recording is already active")
    _active = recording


def stop(reason):
    global _active
    recording = _active
    _active = None
    return None if recording is None else recording.stop(reason)


@contextmanager
def measure(stage, *, scene_pointer=None, **fields):
    recording = active()
    if (recording is None or recording.recording_type not in COMPOSITOR_RECORDINGS
            or scene_pointer is not None and not recording.matches_scene(scene_pointer)):
        yield
        return
    with recording.measure(stage, **fields):
        yield


@contextmanager
def observe_bake_route(node_pointer, call_site):
    recording = active()
    if recording is None or recording.recording_type not in COMPOSITOR_RECORDINGS:
        yield
        return
    with recording.measure("bake_routes_observe", call_site=call_site,
                           selected_node=recording.matches_node(node_pointer)):
        yield


@contextmanager
def preparation(signature):
    session = active()
    if session is None or not session.tracks_preparation(signature):
        yield
        return
    token = _preparation.set((session, signature))
    try:
        yield
    finally:
        _preparation.reset(token)


def current_preparation():
    return _preparation.get()


def write_report(path, report):
    destination = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                prefix=".grade-timing-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
