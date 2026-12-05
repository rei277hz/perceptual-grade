"""In-memory timing events for an explicitly recorded Shader Grade drag."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock, current_thread
from time import perf_counter_ns


MAX_EVENTS = 100_000
_active = None
_preparation = ContextVar("grade_timing_preparation", default=(None, None))


class Recording:
    def __init__(self, node_pointer, source, editor_key, environment, *, max_events=MAX_EVENTS):
        self.node_pointer = node_pointer
        self.source_id = id(source)
        self.editor_key = editor_key
        self._source = source
        self._environment = environment
        self._start = perf_counter_ns()
        self._max_events = max_events
        self._lock = Lock()
        self._events = []
        self._dropped = 0
        self._preparations = set()
        self._accepted_white = None
        self._waiting_for_draw = None
        self._stop = None

    def matches_node(self, pointer):
        return pointer == self.node_pointer

    def matches_source(self, source):
        return source is self._source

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
        with self._lock:
            self._append(stage, start, end, fields)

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
            self._stop = {
                "schema": 1, "environment": self._environment, "stop_reason": reason,
                "clock": "monotonic_ns_since_recording_start",
                "duration_ns": perf_counter_ns() - self._start,
                "dropped_events": self._dropped, "events": self._events,
            }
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
