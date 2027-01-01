"""Central host-thread scheduling for Grade, plots, Bake, and recovery."""

from dataclasses import dataclass
import logging
import threading
import time

from ..policy.application import service
from ..policy.scheduler import (
    Event, Effects, State, WorkPriority, admitted, is_task_kind, new, preempt_effect, precedes,
    allows_cached_start, independent_service, next_retry_attempt, prefer_group_turn, retry_delay_ms,
    service_identity, step,
)


_IDLE_INTERVAL = 0.008
_CORRECTNESS_KINDS = ("render", "lifecycle", "output_retry")
_CRITICAL_KINDS = (*_CORRECTNESS_KINDS, "retirement")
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
    logical_id: int
    due: float
    image_preview: bool = False
    receipt_ready: object = None
    collect_plot: object = None
    playback_capture: bool = False
    playback_scope: bool = False
    playback_scope_active: object = None
    interactive_plot: bool = False
    attempts: int = 0
    in_backoff: bool = False
    promotion_satisfied: object = None


class WorkScheduler:
    """Schedule host work while features retain publication authority."""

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

    @property
    def phase(self):
        return self._state.phase

    @property
    def active(self):
        return None if self._running is None else self._running.key

    def set_phase(self, phase):
        if phase not in {"ready", "starting", "recovering", "changing", "closed"}:
            raise ValueError("Unknown scheduler phase")
        self._state, effects = step(self._state, Event(phase))
        self._apply_effects(effects)
        self._wake()

    def focus(self, editor):
        self._foreground = editor

    def submit(self, key, kind, advance, *, ready=None, on_pause=None,
               on_error=None, editor=None, prerequisites=(), pause_group=None,
               resources=(), promotion_satisfied=None, image_preview=False, receipt_ready=None,
               playback_capture=False, playback_scope=False, playback_scope_active=None,
               collect_plot=None):
        if not is_task_kind(kind):
            raise ValueError("Unknown scheduler task kind")
        if self.phase == "closed":
            raise RuntimeError("Scheduler is closed")
        if not callable(advance):
            raise TypeError("Scheduler task must be callable")
        if image_preview and kind != "consistency":
            raise ValueError("Image preview service requires a consistency task")
        if collect_plot is not None and (kind != "plot" or not callable(collect_plot)):
            raise ValueError("Only a plot may provide a completion callback")
        if ((playback_capture or playback_scope or playback_scope_active is not None)
                and kind != "plot"):
            raise ValueError("Playback scope service requires a plot task")
        self._serial += 1
        previous = self._tasks.get(key)
        logical_id = service_identity(self._serial, None if previous is None else previous.logical_id)
        task = _Task(key, kind, advance, ready, on_pause, on_error, editor,
                     tuple(prerequisites), pause_group, tuple(dict.fromkeys(resources)),
                     self._serial, logical_id, self._clock(), image_preview=bool(image_preview),
                     receipt_ready=receipt_ready, collect_plot=collect_plot,
                     playback_capture=playback_capture,
                     promotion_satisfied=promotion_satisfied,
                     playback_scope=playback_scope,
                     playback_scope_active=playback_scope_active)
        self._tasks[key] = task
        if previous is not None:
            withdraw_service = previous.image_preview and not task.image_preview
            self._state, effects = step(
                self._state, Event(
                    "replace", task_id=previous.serial,
                    service_key=previous.logical_id if withdraw_service else None,
                ),
            )
            self._apply_effects(effects, task=previous)
            current = self._tasks.get(key)
            if current is not task:
                return None if current is None else current.serial
        self._wake()
        return task.serial

    def withdraw(self, key):
        task = self._tasks.get(key)
        if task is not None:
            self._state, effects = step(
                self._state, Event("withdraw", service_key=task.logical_id,
                                   task_id=task.serial),
            )
            self._apply_effects(effects, task=task)
        return task is not None

    def _apply_effects(self, effects: Effects, *, task=None, error=None):
        """Apply one authorization to its exact submission, even during replacement."""
        action = effects.action
        if action == "clear_tasks":
            self._tasks.clear()
            self._group_owners.clear()
            self._group_last.clear()
            self._resource_owners.clear()
            return
        if task is None or effects.task_id != task.serial:
            return

        # A pause callback may submit another task under the same key.
        if action in ("remove_and_pause", "remove_and_release"):
            if self._tasks.get(task.key) is task:
                del self._tasks[task.key]
        if action in ("pause", "remove_and_pause", "pause_and_report"):
            pause_error = self._pause(task)
            if pause_error is not None:
                self._state, failure_effects = step(
                    self._state, Event("pause_failed", task_id=task.serial),
                )
                self._apply_effects(failure_effects, task=task, error=pause_error)
        if action == "remove_and_pause":
            if self._group_last.get(task.pause_group) == task.key:
                self._group_last.pop(task.pause_group, None)
        elif action in ("report", "pause_and_report"):
            self._report_failure(task, error)
        elif action == "remove_and_release":
            self._release_group(task)
            self._release_resources(task)
        elif action == "release_resource":
            self._release_resource(task, effects.resource)
        elif action == "yield_preview":
            self._release_group(task)
            self._serial += 1
            task.serial = self._serial

    def _owner_effect(self, task, owner, priority, promoted):
        owner_priority = self._priority(owner, promoted)
        same_group = (task.pause_group is not None
                      and task.pause_group == owner.pause_group)
        return preempt_effect(
            priority, owner_priority, same_group,
            self._group_last.get(task.pause_group) == owner.key,
            owner_id=owner.serial,
        )

    def release_resources(self, key, resources):
        """Release resources a running task no longer needs, preserving its priority."""
        task = self._tasks.get(key)
        if task is None:
            return False
        released = set(resources) & set(task.resources)
        if not released:
            return False
        authorized = False
        for resource in released:
            self._state, effects = step(
                self._state, Event("release", task_id=task.serial, resource=resource),
            )
            authorized = authorized or effects.action == "release_resource"
            self._apply_effects(effects, task=task)
        if not authorized:
            return False
        self._wake()
        return True

    def discard_ordinary(self):
        """Withdraw work whose demand will be replaced after lifecycle recovery."""
        for key, task in tuple(self._tasks.items()):
            if task.kind not in _CRITICAL_KINDS and self._tasks.get(key) is task:
                self.withdraw(key)

    def wake(self, key):
        task = self._tasks.get(key)
        if task is not None:
            now = self._clock()
            task.due = max(now, task.due) if task.in_backoff else now
            self._wake()

    def prioritize_plot(self, key, enabled=True):
        """Update the interactive flag only for an eligible cached plot task."""
        task = self._tasks.get(key)
        if task is None or task.kind != "plot":
            return False
        if enabled and (task.resources or task.playback_capture):
            return False
        task.interactive_plot = bool(enabled)
        self._wake()
        return True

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
        return self._state.playback_scope_id is not None

    def mark_playback_scope(self, key, enabled):
        """Pin a preexisting plot without replacing or pausing its capture."""
        task = self._tasks.get(key)
        if task is not None and task.kind == "plot":
            task.playback_scope = enabled
            if not enabled:
                self._state, _effects = step(
                    self._state, Event("unpin", task_id=task.serial),
                )

    def has_work(self):
        return bool(self._tasks)

    def yield_preview_to_waiting_task(self):
        """Move the running preview's successor behind other previews."""
        task = self._running
        if task is None or not task.image_preview or self._tasks.get(task.key) is not task:
            return False
        self._state, effects = step(self._state, Event(
            "yield_preview", task_id=task.serial,
            another_preview=any(other is not task and other.image_preview
                                for other in self._tasks.values()),
            plot_pending=any(item.kind == "plot" for item in self._tasks.values()),
        ))
        self._apply_effects(effects, task=task)
        return effects.action == "yield_preview"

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

    def _release_resource(self, task, resource):
        if resource not in task.resources:
            return False
        task.resources = tuple(item for item in task.resources if item != resource)
        if self._resource_owners.get(resource) is task:
            del self._resource_owners[resource]
        return True

    def _pause(self, task):
        released = self._release_group(task)
        released = self._release_resources(task) or released
        if released and task.on_pause is not None:
            try:
                task.on_pause()
            except Exception as error:
                return error
        return None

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
            task.attempts = next_retry_attempt(task.attempts)
            task.in_backoff = True
            task.due = self._clock() + retry_delay_ms(task.attempts) / 1000.0
            self._state, effects = step(
                self._state, Event("failed", task_id=task.serial),
            )
            self._apply_effects(effects, task=task, error=error)

    def _priority(self, task, promoted):
        plot = promoted.get(task.key)
        active_preview = (
            self._state.preview_key == task.logical_id
            and (self._state.owed == "preview"
                 or self._state.preview_deadline_ns is not None
                 and int(self._clock() * 1_000_000_000) < self._state.preview_deadline_ns)
        )
        if task.kind == "consistency" and plot is not None:
            return WorkPriority(task.kind, plot.order, plot.foreground, True,
                                active_preview)
        foreground = task.editor is not None and task.editor == self._foreground
        return WorkPriority(task.kind, task.serial, foreground,
                            preview_turn=active_preview)

    def _best_task(self, candidates, promoted, *, check_conflicts=False):
        selected = None
        best = None
        for task in candidates:
            if self._tasks.get(task.key) is not task:
                continue
            priority = self._priority(task, promoted)
            if check_conflicts:
                owner = self._group_owners.get(task.pause_group)
                if (owner is not None and owner is not task
                        and self._owner_effect(task, owner, priority, promoted).action != "pause"):
                    continue
                if any(
                        owner is not task and self._owner_effect(
                            task, owner, priority, promoted,
                        ).action != "pause"
                        for owner in self._resource_conflicts(task)):
                    continue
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
        if task.due > now and (task.in_backoff or not frame_boundary):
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

    def _task_for_serial(self, serial):
        if serial is None:
            return None
        return next((task for task in self._tasks.values() if task.serial == serial), None)

    def _matches_dispatch_kind(self, task, kind, mode):
        if kind == "critical":
            return task.kind in _CRITICAL_KINDS
        if kind == "frame":
            return task.kind == "frame"
        if kind == "playback":
            return ((mode == "playback_capture" and task.playback_capture)
                    or (task.playback_scope
                        and task.serial == self._state.playback_scope_id))
        if kind == "receipt":
            return task.image_preview and task.receipt_ready is not None
        if kind == "plot":
            return task.kind == "plot"
        if kind == "preview":
            return task.image_preview
        return kind == "fallback"

    def _independent(self, task):
        return (independent_service(
            task.kind, task.image_preview, task.collect_plot is not None,
            bool(task.resources), bool(task.prerequisites),
            task.playback_scope or task.playback_capture,
        ) and self._group_owners.get(task.pause_group, task) is task)

    def _critical_barrier(self, *, cached_start=False, served=None):
        return next((t.serial for t in self._tasks.values()
                     if t.kind in _CORRECTNESS_KINDS and t is not served
                     and not (cached_start and allows_cached_start(t.kind, t.in_backoff))), None)

    def _choice(self, now, *, boundary=False, mode="ordinary",
                playback_capture_id=None, observation_failed=False, cached_start=False):
        independent = mode == "alongside_retirement"
        tasks = tuple(task for task in self._tasks.values()
                      if admitted(task.kind, self.phase) and service(
                          self.phase, observation_failed, task.kind in _CRITICAL_KINDS)
                      and (not independent or self._independent(task))
                      and not (cached_start and allows_cached_start(task.kind, task.in_backoff)))
        promoted = self._plot_prerequisites(tasks)
        runnable = tuple(task for task in tasks
                         if (not boundary or task.kind in _CRITICAL_KINDS
                             or task.kind == "frame" or task.image_preview
                             or task.serial == self._state.playback_scope_id)
                         and self._runnable(
                             task, now, frame_boundary=boundary and (
                                 task.kind == "frame" or task.image_preview)))
        critical, priority = self._best_task(
            (task for task in runnable if task.kind in _CRITICAL_KINDS),
            promoted, check_conflicts=True,
        )
        frame, priority = self._best_task(
            (task for task in runnable if task.kind == "frame"), promoted,
            check_conflicts=True,
        )
        pinned = self._task_for_serial(self._state.playback_scope_id)
        playback = (pinned if pinned in runnable and pinned.playback_scope else None)
        receipt, _priority = self._best_task(
            (task for task in runnable if self._ready_receipt(task)), promoted,
            check_conflicts=True,
        )
        plot, _priority = self._best_task(
            (task for task in runnable if task.kind == "plot"), promoted,
            check_conflicts=True,
        )
        interactive, _priority = self._best_task(
            (task for task in runnable if task.kind == "plot" and task.interactive_plot),
            promoted, check_conflicts=True,
        )
        preview, _priority = self._best_task(
            (task for task in runnable if task.image_preview), promoted,
            check_conflicts=True,
        )
        fallback, _priority = self._best_task(runnable, promoted, check_conflicts=True)
        playback_capture = self._task_for_serial(playback_capture_id)
        if (playback_capture is None or playback_capture not in runnable
                or not playback_capture.playback_capture):
            playback_capture = None
        critical_id = None if critical is None else critical.serial
        if independent:
            # Check the live queue after readiness callbacks, including work
            # that arrived during the poll and tasks waiting for their retry.
            critical_id = self._critical_barrier(cached_start=cached_start)
            frame = next((t for t in self._tasks.values() if t.kind == "frame"), None)
        transition = step(self._state, Event(
            "select", mode=mode, boundary=boundary,
            now_ns=int(now * 1_000_000_000),
            critical_id=critical_id,
            frame_id=None if frame is None else frame.serial,
            playback_id=None if playback is None else playback.serial,
            receipt_id=None if receipt is None else receipt.serial,
            playback_capture_id=(None if playback_capture is None
                                 else playback_capture.serial),
            plot_id=None if plot is None else plot.serial,
            interactive_plot_id=None if interactive is None else interactive.serial,
            preview_id=None if preview is None else preview.serial,
            fallback_kind=None if fallback is None else fallback.kind,
            fallback_id=None if fallback is None else fallback.serial,
        ))
        self._state = transition[0]
        selected = (self._task_for_serial(transition[1].task_id)
                    if transition[1].action == "dispatch" else None)
        if (selected is None or independent and not self._independent(selected)
                or not self._matches_dispatch_kind(
                    selected, transition[1].dispatch_kind, mode,
                )):
            return None, None, promoted, None
        # Keep the exact runnable submission across the host callback.
        offered = None
        if ((transition[1].dispatch_kind == "preview" or selected.kind == "output_retry")
                and not boundary and not observation_failed
                and plot is not None and plot.collect_plot is not None
                and not (plot.resources or plot.prerequisites or plot.playback_capture
                         or plot.playback_scope)):
            offered = plot
        return selected, self._priority(selected, promoted), promoted, offered

    def _after_advance(self, task, offered, *, served_drag=False):
        now = self._clock()
        if (task.kind == "plot" and task.playback_scope
                and task.playback_scope_active is not None
                and task.playback_scope_active()
                and self._tasks.get(task.key) is task):
            self._state, _effects = step(
                self._state, Event("pin", task_id=task.serial),
            )
        elif task.serial == self._state.playback_scope_id:
            self._state, _effects = step(
                self._state, Event("unpin", task_id=task.serial),
            )

        if (offered is not None and self._admission_current(offered)
                and (not self._independent(offered) or not self._runnable(offered, self._clock()))):
            offered = None
        preview = next((item for item in self._tasks.values() if item.image_preview), None)
        interactive = any(item.kind == "plot" and item.interactive_plot
                          for item in self._tasks.values())
        if task.image_preview or task.kind in ("plot", "output_retry"):
            current = None if offered is None else self._tasks.get(offered.key)
            pending = () if current is None else self._tasks.values()
            self._state, effects = step(self._state, Event(
                "served", task_kind="preview" if task.image_preview else task.kind,
                plot_id=None if offered is None else offered.serial,
                task_id=None if current is None else current.serial,
                critical_id=self._critical_barrier(served=task),
                frame_id=next((t.serial for t in pending if t.kind == "frame"), None),
                service_key=(task.logical_id if task.image_preview
                             else None if preview is None else preview.logical_id),
                now_ns=int(now * 1_000_000_000),
                plot_pending=any(item.kind == "plot" for item in self._tasks.values()),
                preview_continues=(
                    preview is not None and task.image_preview
                    and preview.logical_id == task.logical_id
                ),
                interactive=served_drag or task.interactive_plot or interactive,
            ))
            return effects
        return Effects()

    def _resource_conflicts(self, task):
        owners = {}
        for resource in task.resources:
            owner = self._resource_owners.get(resource)
            if owner is not None and owner is not task:
                owners[id(owner)] = owner
        return tuple(owners.values())

    def _prefer_group_turn(self, candidate, incumbent, candidate_priority,
                           incumbent_priority):
        group = candidate.pause_group
        return prefer_group_turn(
            candidate_priority, incumbent_priority,
            same_group=(group is not None and group == incumbent.pause_group),
            last_candidate=self._group_last.get(group) == candidate.key,
            last_incumbent=self._group_last.get(group) == incumbent.key,
        )

    def _admission_current(self, task):
        return self._tasks.get(task.key) is task and admitted(task.kind, self.phase)

    def _settle_phase(self, task, delay):
        self._state, effects = step(
            self._state, Event("settle", task_id=task.serial, completed=delay is None),
        )
        if effects.action == "remove_and_release":
            self._apply_effects(effects, task=task)
        elif delay is not None and self._tasks.get(task.key) is task:
            task.in_backoff = False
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
        transition = step(self._state, Event("select", mode="render", render_id=task.serial))
        self._state = transition[0]
        if transition[1] != Effects("dispatch", task.serial, "critical"):
            return False
        self._running = task
        try:
            if any(dependency in self._tasks for dependency in task.prerequisites):
                return False
            if task.ready is not None and not task.ready():
                return False
            if not self._admission_current(task):
                return False
            conflicts = tuple({id(owner): owner for owner in (
                *self._group_owners.values(),
                *self._resource_owners.values(),
            ) if owner is not None and owner is not task}.values())
            effects = tuple(
                self._owner_effect(task, owner, self._priority(task, {}), {})
                for owner in conflicts
            )
            if any(effect != Effects("pause", owner.serial) for owner, effect in zip(conflicts, effects)):
                return False
            for owner, effect in zip(conflicts, effects):
                self._apply_effects(effect, task=owner)
                if not self._admission_current(task):
                    return False
            if not self._admission_current(task):
                return False
            self._settle_phase(task, task.advance())
            return True
        except Exception:
            self._settle_phase(task, None)
            raise
        finally:
            self._running = None

    def advance(self, *, observation_failed=False):
        """Run one service turn, optionally preceded by an independent writer poll."""
        if self._running is not None or self._selecting:
            return _IDLE_INTERVAL
        now = self._clock()
        self._selecting = True
        try:
            task, offered = self._select_after_preemption(now, observation_failed=observation_failed)
        finally:
            self._selecting = False
        if task is None:
            return self._next_delay(now)

        effects = self._run_task(task, offered)
        if (task.kind == "retirement" and effects is not None
                and not observation_failed and self.phase == "ready"):
            # Even the final poll must leave time to collect an already drawn
            # plot before the next edit. A pending writer keeps the GPU.
            writer = self._tasks.get(task.key)
            self._selecting = True
            try:
                other, _, _, offered = self._choice(self._clock(), mode="alongside_retirement")
            finally:
                self._selecting = False
            if other is not None and self._tasks.get(task.key) is writer:
                effects = self._run_task(other, offered)
        if offered is not None and effects == Effects("check_plot", offered.serial):
            self._collect_plot(offered)
        return self._next_delay(self._clock())

    def _collect_plot(self, task):
        # A completion can publish and reconcile its own registration, but
        # cannot acquire resources, preempt another owner or run task.advance.
        if (threading.current_thread() is not threading.main_thread()
                or not self._admission_current(task) or not self._independent(task)):
            return
        self._running = task
        try:
            task.collect_plot()
        except Exception as error:
            self._backoff(task, error)
        finally:
            self._running = None

    def _run_task(self, task, offered=None):
        if self._admission_current(task):
            self._running = task
            if task.pause_group is not None:
                self._group_owners[task.pause_group] = task
            for resource in task.resources:
                self._resource_owners[resource] = task
            try:
                delay = task.advance()
                if task.kind in ("retirement", "output_retry") and not self._admission_current(task):
                    # Withdrawal or replacement during a poll is different
                    # from a successful close settled by this submission.
                    return None
                self._settle_phase(task, delay)
                return self._after_advance(task, offered)
            except Exception as error:
                self._backoff(task, error)
            finally:
                if task.pause_group is not None:
                    self._group_last[task.pause_group] = task.key
                self._running = None
        return None

    def _can_dispatch_direct(self):
        return (threading.current_thread() is threading.main_thread()
                and self.phase == "ready"
                and self._running is None and not self._selecting)

    def dispatch_cached_plot(self, offers, observe_work, start):
        """Offer one cached start after editor refresh, without preempting anyone."""
        if not offers or not self._can_dispatch_direct():
            return False
        self._selecting = True
        try:
            offered = {key: self._tasks.get(key) for key in offers}
            # This is a separate host callback. Render and recovery requests
            # can arrive since the ordinary timer last observed them.
            try:
                observe_work()
            except Exception:
                _LOG.exception("Could not observe Grade work before cached plot dispatch")
                return False
            mode = "alongside_retirement" if self.has_kind("retirement") else "ordinary"
            task, _, _, _ = self._choice(self._clock(), mode=mode, cached_start=True)
            if task is None or task.kind != "plot" or task.key not in offered:
                return False
            original = offered[task.key]
            pending = self._tasks.values()
            self._state, effect = step(self._state, Event(
                "cached_plot", plot_id=None if original is None else original.serial,
                task_id=task.serial if self._admission_current(task) else None,
                critical_id=self._critical_barrier(cached_start=True),
                frame_id=next((t.serial for t in pending if t.kind == "frame"), None),
                interactive=task.interactive_plot,
            ))
            if (effect != Effects("dispatch", task.serial, "cached_plot")
                    or task.resources or task.prerequisites or task.playback_capture
                    or task.playback_scope or task.due > self._clock()
                    or self._group_owners.get(task.pause_group, task) is not task):
                return False
        finally:
            self._selecting = False

        self._running = task
        try:
            delay = start(offers[task.key])
            if delay is None:
                return False
            # Starting analysis consumes the queued ticket and can clear
            # interactive_plot. Charge its turn even if it already finished.
            if self._admission_current(task) and task.pause_group is not None:
                self._group_owners[task.pause_group] = task
                self._group_last[task.pause_group] = task.key
            self._settle_phase(task, delay)
            self._after_advance(task, None, served_drag=True)
            return True
        except Exception as error:
            self._backoff(task, error)
            return False
        finally:
            self._running = None

    def dispatch_playback_capture(self, key):
        """Offer one already queued scope its final pre-playback capture turn."""
        if not self._can_dispatch_direct():
            return False
        self._selecting = True
        try:
            now = self._clock()
            task = self._tasks.get(key)
            if task is None or not task.playback_capture or not self._runnable(task, now):
                return False
            if (self._group_owners.get(task.pause_group) is not None
                    or self._resource_conflicts(task)):
                return False
            selected, _priority, _promoted, _offered = self._choice(
                now, mode="playback_capture", playback_capture_id=task.serial,
            )
            if selected is not task:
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
            if not self._can_dispatch_direct():
                return
            self._selecting = True
            try:
                task, _offered = self._select_after_preemption(self._clock(), boundary=True)
            finally:
                self._selecting = False
            if task is None:
                return
            self._run_task(task)
            if task.key != frame_key or self.has(frame_key):
                return

    def _select_after_preemption(self, now, *, boundary=False, observation_failed=False):
        while True:
            task, priority, promoted, offered = self._choice(
                now, boundary=boundary, observation_failed=observation_failed)
            if task is None:
                return None, None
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
                if owner is not None and owner is not task:
                    effects = self._owner_effect(task, owner, priority, promoted)
                else:
                    effects = Effects()
                if effects.action == "pause":
                    if effects.task_id != owner.serial:
                        return None, None
                    self._apply_effects(effects, task=owner)
                    paused_owner = True
                    break
            if paused_owner:
                # A cancellation callback can enqueue retirement or recovery
                # work with a higher class. Re-select before dispatching more.
                continue
            return task, offered

    def _next_delay(self, now):
        due = [task.due for task in self._tasks.values() if admitted(task.kind, self.phase)]
        return None if not due else max(_IDLE_INTERVAL, min(due) - now)

    def close(self):
        self.set_phase("closed")
