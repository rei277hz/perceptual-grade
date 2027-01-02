"""Host-thread ownership of the one background white-target selector."""

from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
import logging
import threading
from typing import TYPE_CHECKING

import numpy as np

from .policy import white_selection as policy
from .white_target import WhiteTarget

if TYPE_CHECKING:
    from concurrent.futures import Future
    from .runtime import _CaptureTicket, _Payload


_LOG = logging.getLogger(__name__)
_TASK = ("vectorscope_white",)


@dataclass(frozen=True)
class Work:
    ticket: "_CaptureTicket"
    select: Callable[[threading.Event], WhiteTarget | None]


@dataclass(frozen=True)
class _Previous:
    capture: str
    source_generation: int | None
    source: str
    frame: tuple
    route: str
    space: str
    target: WhiteTarget


@dataclass
class Press:
    """The original input demand survives edits to source xy by this gesture."""

    ticket: "_CaptureTicket"
    payload: "_Payload"
    target: WhiteTarget | None = None


@dataclass(frozen=True)
class _Job:
    work: Work
    generation: int
    cancel: threading.Event
    future: "Future[WhiteTarget | None]"


class WhiteSelections:
    def __init__(self, runtime, executor):
        self.runtime = runtime
        self.executor = executor
        self.states = {}
        self.pending = {}
        self.presses = {}
        self.previous = {}
        self.job = None
        self.controls_held = None

    def _held(self):
        if self.controls_held is not None:
            return self.controls_held()
        return any(editor.dragging for editor in self.runtime.editors.values())

    def _mark(self, stage, ticket):
        if self.runtime.timing is not None:
            now = self.runtime._clock()
            self.runtime._record_timing(stage, now, now, ticket)

    def retain(self, ticket, inputs):
        self.pending[ticket.key] = Work(ticket, inputs.select)

    def remember(self, ticket, payload, target):
        # A handoff can be newer than the last fully published plot. Keep
        # just the sampled colors, never a prior solver or its pointer origin.
        self.previous[ticket.key] = _Previous(
            ticket.capture_signature, ticket.source_generation, ticket.source_signature,
            self.runtime.editors[ticket.key].frame, payload.route["capture_signature"],
            payload.space, target,
        )

    def recapture(self, ticket, payload, samples):
        # Compare once at acquisition. Pointer events never scan the image.
        previous = self.previous.get(ticket.key)
        if previous is None or previous.source_generation is not None:
            return
        cached = self.runtime.samples.get(previous.capture)
        effects = policy.on_recapture(
            previous.source == ticket.source_signature,
            previous.frame == self.runtime.editors[ticket.key].frame,
            previous.route == payload.route["capture_signature"],
            previous.space == payload.space,
            cached is samples or (cached is not None and np.array_equal(cached, samples)),
        )
        if effects.action == "restore":
            self.remember(ticket, payload, previous.target)
        elif effects.action == "discard":
            self.previous.pop(ticket.key)

    def evict(self, capture):
        for key, previous in tuple(self.previous.items()):
            if previous.source_generation is None and previous.capture == capture:
                self.previous.pop(key)

    def previous_target(self, press):
        ticket = press.ticket
        previous = self.previous.get(ticket.key)
        editor = self.runtime.editors.get(ticket.key)
        if previous is None or editor is None or not policy.compatible(
                ticket.capture_signature, ticket.source_generation, press.payload.space,
                previous.frame == editor.frame,
                previous.capture, previous.source_generation, previous.space):
            return None
        return previous.target

    def fallback(self, press):
        key = press.ticket.key
        self.presses[key] = press
        self._dispatch(key, policy.Event("fallback", press.ticket.analysis_signature))
        self._mark("white_fallback", press.ticket)

    def release(self, press):
        key = press.ticket.key
        if self.presses.get(key, press) is press:
            self.presses.pop(key, None)
            self._dispatch(key, policy.Event("release"))

    def forget(self, key, *, closing=False):
        previous = self.previous.get(key)
        if previous is not None:
            effects = policy.on_clear(closing, previous.capture in self.runtime.samples)
            if effects.action == "detach":
                self.previous[key] = replace(previous, source_generation=None)
            elif effects.action == "discard":
                self.previous.pop(key)
        self.pending.pop(key, None)
        self.presses.pop(key, None)
        self._dispatch(key, policy.Event("withdraw"))
        self.states.pop(key, None)

    def reset(self):
        for key in tuple(self.states):
            self.forget(key)
        self.pending.clear()
        self.previous.clear()
        self.sync()

    def _dispatch(self, key, event, *, work=None, target=None, error=None):
        state, effects = policy.step(self.states.get(key, policy.new()), event)
        self.states[key] = state
        if effects.action == "cancel":
            job, self.job = self.job, None
            job.cancel.set()
            job.future.cancel()
            self._mark("white_cancel", job.work.ticket)
        elif effects.action == "start":
            cancel = threading.Event()
            self._mark("white_start" if state.waiting is None else "white_fallback_start", work.ticket)
            try:
                future = self.executor.submit(work.select, cancel)
            except Exception as exc:
                self._complete(work, state.generation, error=str(exc))
            else:
                self.job = _Job(work, state.generation, cancel, future)
        elif effects.action == "adopt":
            self.job = None
            press = self.presses.pop(key)
            press.target = target
            if target is not None:
                self.remember(press.ticket, press.payload, target)
            self._mark("white_adopt" if target is not None else "white_unusable", press.ticket)
            if error is not None:
                _LOG.warning("White drag kept its temporary reference: %s", error)
        elif effects.action == "publish":
            self.job = None
            self._mark("white_result", work.ticket)
            self.runtime.publish_white(work.ticket, target, error)
        return effects

    def _complete(self, work, generation, *, target=None, error=None):
        self._dispatch(work.ticket.key, policy.Event(
            "result", work.ticket.analysis_signature, self._held(), generation=generation,
        ), work=work, target=target, error=error)

    def _poll(self):
        job = self.job
        if job is None or not job.future.done():
            return
        try:
            target = job.future.result(timeout=0)
        except CancelledError:
            self._dispatch(job.work.ticket.key, policy.Event("reconcile"))
        except Exception as exc:
            self._complete(job.work, job.generation, error=str(exc))
        else:
            self._complete(job.work, job.generation, target=target)

    def _candidate(self, key):
        return self.runtime.white_work(key, self.presses.get(key), self.pending.get(key))

    def collect(self, press):
        """Use a finished match on the next move, even before the next timer poll."""
        job = self.job
        if (job is not None and job.work.ticket.key == press.ticket.key
                and self.presses.get(press.ticket.key) is press and job.future.done()):
            self._reconcile(advance=False)

    def _reconcile(self, *, advance, admitted=None):
        held = self._held()
        if self.job is not None:
            ticket = self.job.work.ticket
            work = self._candidate(ticket.key)
            self._dispatch(ticket.key, policy.Event(
                "reconcile", None if work is None else work.ticket.analysis_signature, held,
            ))
            if self.job is not None:
                if advance or held:
                    self._poll()
                if self.job is not None:
                    return self.job.work
                held = self._held()
        # Only an early white gesture needs an exception. The latest trace
        # for each other editor stays available until all controls are up.
        for key in tuple(self.presses if held else self.pending):
            work = self._candidate(key)
            if work is None:
                continue
            # Inline submission belongs only to the plot turn that produced
            # these samples. Other editors wait for a selector turn of their own.
            allowed = advance or admitted is not None and admitted.key == key
            event = policy.Event("reconcile", work.ticket.analysis_signature, held, allowed)
            if not policy.eligible(self.states.get(key, policy.new()), event):
                continue
            if not allowed:
                return work
            self._dispatch(key, event, work=work)
            self._poll()
            if self.job is not None:
                return self.job.work
            advance = False
            admitted = None
        return None

    def _advance(self):
        return 1 / 60 if self._reconcile(advance=True) is not None else None

    def _start_cached(self, ticket):
        # Observing Grade work during admission may have replaced this demand.
        if self.job is not None:
            return None
        work = self._candidate(ticket.key)
        if work is None or work.ticket != ticket:
            return None
        event = policy.Event("reconcile", ticket.analysis_signature, self._held(), admitted=True)
        effects = self._dispatch(ticket.key, event, work=work)
        return 1 / 60 if effects.action == "start" else None

    def sync(self, *, admitted=None, refresh=False):
        scheduler = self.runtime.coordinator
        work = self._reconcile(advance=False, admitted=admitted)
        effects = policy.registration(
            work is not None, scheduler.has(_TASK),
            refresh and self.runtime.observe_work is not None, self.job is not None,
        )
        if effects.action == "register":
            scheduler.submit(_TASK, "plot", self._advance)
        elif effects.action == "withdraw":
            scheduler.withdraw(_TASK)
        if effects.offer:
            # Early presses and released traces can use a cached CPU turn.
            # Keep ordinary polling at its normal priority.
            scheduler.prioritize_plot(_TASK)
            try:
                scheduler.dispatch_cached_plot({_TASK: work.ticket}, self.runtime.observe_work, self._start_cached)
            finally:
                scheduler.prioritize_plot(_TASK, False)
        return work is not None
