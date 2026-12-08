"""Central host-thread scheduling for Grade, plots, Bake, and recovery."""

from dataclasses import dataclass
import logging
import threading
import time
from typing import Optional

from ..policy.scheduler import (
    Event, WorkPriority, admitted, is_task_kind, may_preempt, new, precedes,
    rank, retry_delay_ms, step,
)


_IDLE_INTERVAL = 0.008
_PREVIEW_SERVICE_WINDOW = 0.1
_CORRECTNESS_KINDS = ("render", "lifecycle")
_LOG = logging.getLogger(__name__)


@dataclass
class _Task:
    key: object
    kind: str
    advance: object
    ready: object
    on_pause: object
    on_error: object
    editor: object
    prerequisites: tuple
    pause_group: object
    resources: tuple
    serial: int
    due: float
    image_preview: bool = False
    receipt_ready: object = None
    playback_capture: bool = False
    playback_scope: bool = False
    playback_scope_active: object = None
    attempts: int = 0
    retry_at: Optional[float] = None
    promotion_satisfied: object = None


class WorkScheduler:
    """Choose one host-thread work unit while features retain publication authority."""

    def __init__(self, *, clock=time.monotonic, on_wake=None):
        self._clock = clock
        self._on_wake = on_wake
        self._tasks = {}
        self._serial = 0
        self._state = new()
        self._foreground = None
        self._group_owners = {}
        self._group_last = {}
        self._resource_owners = {}
        self._running = None
        self._selecting = False
        self._preview_turn_key = None
        self._preview_turn_deadline = None
        self._preview_resume_key = None
        self._plot_turn_due = False
        self._scope_turn = None

    @property
    def phase(self):
        return self._state.phase

    @property
    def active(self):
        return None if self._running is None else self._running.key

    def set_phase(self, phase):
        if phase not in {"ready", "starting", "recovering", "changing", "closed"}:
            raise ValueError("Unknown scheduler phase")
        self._state, _effects = step(self._state, Event(phase))
        if phase != "ready":
            self._clear_service_turns()
        self._wake()

    def focus(self, editor):
        self._foreground = editor

    def submit(self, key, kind, advance, *, ready=None, on_pause=None,
               on_error=None, editor=None, prerequisites=(), pause_group=None,
               resources=(), promotion_satisfied=None, image_preview=False, receipt_ready=None,
               playback_capture=False, playback_scope=False, playback_scope_active=None):
        if not is_task_kind(kind):
            raise ValueError("Unknown scheduler task kind")
        if self.phase == "closed":
            raise RuntimeError("Scheduler is closed")
        if not callable(advance):
            raise TypeError("Scheduler task must be callable")
        if image_preview and kind != "consistency":
            raise ValueError("Image preview service requires a consistency task")
        if ((playback_capture or playback_scope or playback_scope_active is not None)
                and kind != "plot"):
            raise ValueError("Playback scope service requires a plot task")
        self._serial += 1
        previous = self._tasks.get(key)
        task = _Task(key, kind, advance, ready, on_pause, on_error, editor,
                     tuple(prerequisites), pause_group, tuple(dict.fromkeys(resources)),
                     self._serial, self._clock(), image_preview=bool(image_preview),
                     receipt_ready=receipt_ready,
                     playback_capture=playback_capture,
                     promotion_satisfied=promotion_satisfied,
                     playback_scope=playback_scope,
                     playback_scope_active=playback_scope_active)
        self._tasks[key] = task
        if previous is not None:
            self._pause(previous)
            if self._scope_turn is previous:
                self._scope_turn = None
            if self._preview_turn_key == key and not task.image_preview:
                self._clear_service_turns()
            current = self._tasks.get(key)
            if current is not task:
                return None if current is None else current.serial
        self._wake()
        return task.serial

    def withdraw(self, key):
        task = self._tasks.pop(key, None)
        if task is not None:
            self._pause(task)
            if self._scope_turn is task:
                self._scope_turn = None
            if self._group_last.get(task.pause_group) == key:
                self._group_last.pop(task.pause_group, None)
            if self._preview_turn_key == key:
                self._finish_preview_turn()
        return task is not None

    def release_resources(self, key, resources):
        """Release resources a running task no longer needs, preserving its priority."""
        task = self._tasks.get(key)
        if task is None:
            return False
        released = set(resources) & set(task.resources)
        if not released:
            return False
        task.resources = tuple(resource for resource in task.resources
                                if resource not in released)
        for resource in released:
            if self._resource_owners.get(resource) is task:
                del self._resource_owners[resource]
        self._wake()
        return True

    def discard_ordinary(self):
        """Withdraw work whose demand will be replaced after lifecycle recovery."""
        for key, task in tuple(self._tasks.items()):
            if task.kind not in _CORRECTNESS_KINDS and self._tasks.get(key) is task:
                self.withdraw(key)

    def wake(self, key):
        task = self._tasks.get(key)
        if task is not None:
            now = self._clock()
            task.due = now if task.retry_at is None else max(now, task.retry_at)
            self._wake()

    def _wake(self):
        if self._on_wake is not None:
            try:
                self._on_wake()
            except Exception:
                _LOG.exception("Could not wake work scheduler")

    def has(self, key):
        return key in self._tasks

    @property
    def playback_analysis_active(self):
        """Hold new ordinary previews until the granted analysis finishes."""
        return self._scope_turn is not None

    def mark_playback_scope(self, key, enabled):
        """Pin a preexisting plot without replacing or pausing its capture."""
        task = self._tasks.get(key)
        if task is not None and task.kind == "plot":
            task.playback_scope = enabled
            if not enabled and self._scope_turn is task:
                self._scope_turn = None

    def has_work(self):
        return bool(self._tasks)

    def yield_preview_to_waiting_task(self):
        """Move the running preview's successor behind other previews."""
        task = self._running
        if (task is None or not task.image_preview or self._tasks.get(task.key) is not task
                or not any(other is not task and other.image_preview
                           for other in self._tasks.values())):
            return False
        self._serial += 1
        task.serial = self._serial
        self._release_group(task)
        if self._preview_turn_key == task.key:
            self._finish_preview_turn()
        return True

    def has_kind(self, kind):
        """Return whether an admitted or queued task has this work class."""
        if not is_task_kind(kind):
            raise ValueError("Unknown scheduler task kind")
        return any(task.kind == kind for task in self._tasks.values())

    def pending(self):
        return tuple(self._tasks)

    def prerequisites(self, key):
        """Return the current dependency keys for a submitted task."""
        task = self._tasks.get(key)
        return () if task is None else task.prerequisites

    def resources(self, key):
        """Return the resources reserved by a submitted task."""
        task = self._tasks.get(key)
        return () if task is None else task.resources

    def is_promoted(self, key):
        """Whether a plot currently promotes this prerequisite key."""
        promoted = self._plot_prerequisites(tuple(self._tasks.values()))
        return key in promoted

    def _release_group(self, task):
        group = task.pause_group
        if group is not None and self._group_owners.get(group) is task:
            del self._group_owners[group]
            return True
        return False

    def _release_resources(self, task):
        released = False
        for resource in task.resources:
            if self._resource_owners.get(resource) is task:
                del self._resource_owners[resource]
                released = True
        return released

    def _pause(self, task):
        released = self._release_group(task)
        released = self._release_resources(task) or released
        if released and task.on_pause is not None:
            try:
                task.on_pause()
            except Exception as error:
                self._report_failure(task, error)

    def _report_failure(self, task, error):
        if task.on_error is None:
            _LOG.error("Scheduled %s work failed", task.kind, exc_info=error)
            return
        try:
            task.on_error(error)
        except Exception:
            _LOG.exception("Could not report failure of scheduled %s work", task.kind)

    def _backoff(self, task, error):
        if self._tasks.get(task.key) is task:
            task.attempts += 1
            task.retry_at = self._clock() + retry_delay_ms(task.attempts) / 1000.0
            task.due = task.retry_at
            self._report_failure(task, error)

    def _priority(self, task, promoted, *, preview_turn=False):
        plot = promoted.get(task.key)
        preview_turn = bool(preview_turn or self._is_preview_turn(task))
        if task.kind == "consistency" and plot is not None:
            return WorkPriority(task.kind, plot.serial, plot.foreground, True,
                                preview_turn)
        foreground = task.editor is not None and task.editor == self._foreground
        return WorkPriority(task.kind, task.serial, foreground,
                            preview_turn=preview_turn)

    def _is_preview_turn(self, task):
        return (
            task.image_preview
            and (task.key == self._preview_turn_key
                 and self._preview_turn_deadline is not None
                 and self._clock() < self._preview_turn_deadline
                 or task.key == self._preview_resume_key)
        )

    def _finish_preview_turn(self):
        key = self._preview_turn_key
        self._preview_turn_key = None
        self._preview_turn_deadline = None
        self._preview_resume_key = None
        if key is not None and any(task.kind == "plot" for task in self._tasks.values()):
            self._plot_turn_due = True

    def _clear_service_turns(self):
        self._preview_turn_key = None
        self._preview_turn_deadline = None
        self._preview_resume_key = None
        self._plot_turn_due = False
        self._scope_turn = None

    def _begin_preview_turn(self, task, now):
        self._preview_turn_key = task.key
        self._preview_turn_deadline = now + _PREVIEW_SERVICE_WINDOW
        self._preview_resume_key = None

    def _best_task(self, candidates, promoted):
        selected = None
        best = None
        for task in candidates:
            if self._tasks.get(task.key) is not task:
                continue
            priority = self._priority(task, promoted)
            if best is None or self._prefer_group_turn(task, selected, priority, best):
                selected, best = task, priority
        return selected, best

    def _plot_prerequisites(self, tasks):
        anchor = None
        pending = ()
        for task in tasks:
            if task.kind != "plot":
                continue
            dependencies = tuple(key for key in task.prerequisites if key in self._tasks)
            if not dependencies:
                continue
            priority = self._priority(task, {})
            if anchor is None or precedes(priority, anchor):
                anchor, pending = priority, dependencies

        promoted = {}
        pending = list(pending)
        while pending:
            key = pending.pop()
            if key in promoted:
                continue
            task = self._tasks.get(key)
            if task is not None:
                if self._promotion_satisfied(task):
                    continue
                promoted[key] = anchor
                pending.extend(task.prerequisites)
        return promoted

    def _promotion_satisfied(self, task):
        if task.promotion_satisfied is None:
            return False
        try:
            return bool(task.promotion_satisfied())
        except Exception as error:
            self._backoff(task, error)
            return False

    def _runnable(self, task, now, *, frame_boundary=False):
        # A frame callback can be the only quiescent publication window.
        # Normal polling delays need not consume it; failed work keeps its backoff.
        if task.due > now and not (frame_boundary and task.retry_at is None):
            return False
        if any(key in self._tasks for key in task.prerequisites):
            return False
        if task.ready is None:
            return True
        try:
            return bool(task.ready())
        except Exception as error:
            self._backoff(task, error)
            return False

    def _ready_receipt(self, task):
        if not task.image_preview or task.receipt_ready is None:
            return False
        try:
            return bool(task.receipt_ready())
        except Exception as error:
            self._backoff(task, error)
            return False

    def _choice(self, now, *, boundary=False):
        tasks = tuple(task for task in self._tasks.values() if admitted(task.kind, self.phase))
        promoted = self._plot_prerequisites(tasks)

        if self._preview_turn_key not in self._tasks:
            self._preview_turn_key = None
            self._preview_turn_deadline = None
            self._preview_resume_key = None

        runnable = tuple(task for task in tasks
                         if (not boundary or task.kind in _CORRECTNESS_KINDS
                             or task.kind == "frame" or task.image_preview)
                         and self._runnable(
                             task, now, frame_boundary=boundary and (
                                 task.kind == "frame" or task.image_preview)))
        critical, priority = self._best_task(
            (task for task in runnable if task.kind in _CORRECTNESS_KINDS), promoted,
        )
        if critical is not None:
            return (None if boundary else critical), priority, promoted

        frame, priority = self._best_task(
            (task for task in runnable if task.kind == "frame"), promoted)
        if frame is not None:
            return frame, priority, promoted

        if self._scope_turn is not None:
            scope = self._scope_turn
            if self._tasks.get(scope.key) is scope and scope.playback_scope:
                if scope in runnable:
                    return scope, self._priority(scope, promoted), promoted
                runnable = tuple(task for task in runnable if self._ready_receipt(task))
            else:
                self._scope_turn = None

        if self._plot_turn_due and not boundary:
            plot, priority = self._best_task(
                (task for task in runnable if task.kind == "plot"), promoted,
            )
            if plot is not None:
                return plot, priority, promoted
            if not any(task.kind == "plot" for task in tasks):
                self._plot_turn_due = False

        resume = self._tasks.get(self._preview_resume_key)
        if resume is not None and resume in runnable:
            return resume, self._priority(resume, promoted, preview_turn=True), promoted

        preview = self._tasks.get(self._preview_turn_key)
        if preview is not None and self._is_preview_turn(preview) and preview in runnable:
            return preview, self._priority(preview, promoted), promoted

        if preview is None:
            preview, _priority = self._best_task(
                (task for task in runnable if task.image_preview), promoted,
            )
            if preview is not None:
                self._begin_preview_turn(preview, now)
                return preview, self._priority(preview, promoted), promoted

        selected = None
        best = None
        for task in runnable:
            if self._tasks.get(task.key) is not task:
                continue
            priority = self._priority(task, promoted)
            owner = self._group_owners.get(task.pause_group)
            if owner is not None and owner is not task:
                if not self._can_pause(task, owner, priority,
                                       self._priority(owner, promoted)):
                    continue
            if any(
                    owner is not task and not self._can_pause(
                        task, owner, priority, self._priority(owner, promoted),
                    )
                    for owner in self._resource_conflicts(task)):
                continue
            if best is None or self._prefer_group_turn(task, selected, priority, best):
                selected, best = task, priority
        return selected, best, promoted

    def _after_advance(self, task, delay):
        now = self._clock()
        if task.kind == "plot":
            if (self._tasks.get(task.key) is task and task.playback_scope
                    and task.playback_scope_active is not None
                    and task.playback_scope_active()):
                self._scope_turn = task
            elif self._scope_turn is task:
                self._scope_turn = None
            if self._plot_turn_due:
                self._plot_turn_due = False
            if self._scope_turn is None and self._preview_turn_key in self._tasks:
                self._preview_resume_key = self._preview_turn_key
            return

        if not task.image_preview:
            return
        current = self._tasks.get(task.key)
        if current is not None and current is not task and current.image_preview:
            if self._preview_resume_key == task.key:
                self._preview_resume_key = None
            if (self._preview_turn_deadline is not None
                    and now >= self._preview_turn_deadline
                    and any(pending.kind == "plot" for pending in self._tasks.values())):
                self._plot_turn_due = True
            return
        if self._preview_resume_key == task.key:
            self._preview_resume_key = None
        if delay is None:
            self._finish_preview_turn()
        elif (self._preview_turn_key == task.key
              and self._preview_turn_deadline is not None
              and now >= self._preview_turn_deadline
              and any(pending.kind == "plot" for pending in self._tasks.values())):
            self._plot_turn_due = True

    def _same_priority_class(self, left, right):
        return (rank(left.kind, left.promoted, left.preview_turn)
                == rank(right.kind, right.promoted, right.preview_turn))

    def _can_pause(self, candidate, owner, candidate_priority, owner_priority):
        if may_preempt(candidate_priority, owner_priority):
            return True
        group = candidate.pause_group
        return (
            group is not None
            and group == owner.pause_group
            and candidate.kind == owner.kind == "consistency"
            and self._same_priority_class(candidate_priority, owner_priority)
            and candidate_priority.promoted == owner_priority.promoted
            and candidate_priority.foreground == owner_priority.foreground
            and self._group_last.get(group) == owner.key
        )

    def _resource_conflicts(self, task):
        owners = {}
        for resource in task.resources:
            owner = self._resource_owners.get(resource)
            if owner is not None and owner is not task:
                owners[id(owner)] = owner
        return tuple(owners.values())

    def _prefer_group_turn(self, candidate, incumbent, candidate_priority,
                           incumbent_priority):
        if precedes(candidate_priority, incumbent_priority):
            return True
        if precedes(incumbent_priority, candidate_priority):
            return False
        if (candidate.pause_group is None
                or candidate.pause_group != incumbent.pause_group
                or candidate_priority.kind != incumbent_priority.kind
                or candidate_priority.promoted != incumbent_priority.promoted
                or candidate_priority.foreground != incumbent_priority.foreground):
            return False
        last = self._group_last.get(candidate.pause_group)
        if candidate.key != last and incumbent.key == last:
            return True
        if candidate.key == last and incumbent.key != last:
            return False
        return False

    def _admission_current(self, task):
        return self._tasks.get(task.key) is task and admitted(task.kind, self.phase)

    def _settle_phase(self, task, delay):
        if self._tasks.get(task.key) is not task:
            return
        if delay is None:
            self._release_group(task)
            self._release_resources(task)
            del self._tasks[task.key]
        else:
            task.retry_at = None
            task.due = self._clock() + max(0.0, float(delay))

    def dispatch_render(self, key) -> bool:
        """Run a submitted render-preflight phase synchronously on the host thread.

        Return whether the preflight entered its callback. The caller owns
        failure delivery and cleanup when the dispatch is denied or raises.
        """
        if (threading.current_thread() is not threading.main_thread()
                or self._running is not None or self._selecting):
            return False
        task = self._tasks.get(key)
        if task is None or task.kind != "render" or not admitted(task.kind, self.phase):
            return False
        self._running = task
        try:
            if any(dependency in self._tasks for dependency in task.prerequisites):
                return False
            if task.ready is not None and not task.ready():
                return False
            if not self._admission_current(task):
                return False
            capture = self._group_owners.get("capture")
            if (capture is not None and capture is not task
                    and may_preempt(self._priority(task, {}), self._priority(capture, {}))):
                self._pause(capture)
            if not self._admission_current(task):
                return False
            self._settle_phase(task, task.advance())
            return True
        except Exception:
            self._settle_phase(task, None)
            raise
        finally:
            self._running = None

    def advance(self):
        """Run one bounded task phase and return the next timer interval."""
        if self._running is not None or self._selecting:
            return _IDLE_INTERVAL
        now = self._clock()
        self._selecting = True
        try:
            task = self._select_after_preemption(now)
        finally:
            self._selecting = False
        if task is None:
            return self._next_delay(now)

        self._run_task(task)
        return self._next_delay(self._clock())

    def _run_task(self, task):
        if self._admission_current(task):
            self._running = task
            if task.pause_group is not None:
                self._group_owners[task.pause_group] = task
            for resource in task.resources:
                self._resource_owners[resource] = task
            try:
                delay = task.advance()
                self._settle_phase(task, delay)
                self._after_advance(task, delay)
            except Exception as error:
                self._pause(task)
                self._backoff(task, error)
            finally:
                if task.pause_group is not None:
                    self._group_last[task.pause_group] = task.key
                self._running = None

    def _can_dispatch_playback(self):
        return (threading.current_thread() is threading.main_thread()
                and self.phase == "ready"
                and self._running is None and not self._selecting)

    def dispatch_playback_capture(self, key):
        """Offer one already queued scope its final pre-playback capture turn."""
        if not self._can_dispatch_playback():
            return False
        self._selecting = True
        try:
            now = self._clock()
            task = self._tasks.get(key)
            if (task is None or not task.playback_capture or not self._runnable(task, now)
                    or self._group_owners.get(task.pause_group) is not None
                    or self._resource_conflicts(task)
                    or any(other.kind in _CORRECTNESS_KINDS
                           and self._runnable(other, now)
                           for other in tuple(self._tasks.values()))):
                return False
        finally:
            self._selecting = False
        if not self._admission_current(task):
            return False
        self._run_task(task)
        return True

    def service_playback_frame(self, frame_key):
        """Reconcile evaluated demand and service one Grade without waiting."""
        for _ in range(2):
            if not self._can_dispatch_playback():
                return
            self._selecting = True
            try:
                task = self._select_after_preemption(self._clock(), boundary=True)
            finally:
                self._selecting = False
            if task is None:
                return
            self._run_task(task)
            if task.key != frame_key or self.has(frame_key):
                return

    def _select_after_preemption(self, now, *, boundary=False):
        while True:
            task, priority, promoted = self._choice(now, boundary=boundary)
            if task is None:
                return None
            owners = (
                (*self._group_owners.values(), *self._resource_owners.values())
                if task.kind in _CORRECTNESS_KINDS
                else (self._group_owners.get(task.pause_group),)
            )
            owners = tuple({id(owner): owner for owner in (
                *owners, *self._resource_conflicts(task),
            ) if owner is not None}.values())
            paused_owner = False
            for owner in owners:
                if (owner is not None and owner is not task
                        and self._can_pause(
                            task, owner, priority, self._priority(owner, promoted))):
                    self._pause(owner)
                    paused_owner = True
                    break
            if paused_owner:
                # A cancellation callback can enqueue retirement or recovery
                # work with a higher class. Re-select before dispatching more.
                continue
            return task

    def _next_delay(self, now):
        due = [task.due for task in self._tasks.values() if admitted(task.kind, self.phase)]
        return None if not due else max(_IDLE_INTERVAL, min(due) - now)

    def close(self):
        self.set_phase("closed")
        self._tasks.clear()
        self._group_owners.clear()
        self._group_last.clear()
        self._resource_owners.clear()
        self._clear_service_turns()
