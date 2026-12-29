"""Apply lifecycle policy effects to Blender file and undo transitions."""

# pg-book: technical-report/en#grade-policy.resources

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional

from ..policy import lifecycle as policy
from .publication import PublicationDeferred


@dataclass(frozen=True, eq=False)
class _Recovery:
    generation: int
    node_pointers: Optional[frozenset[int]]


@dataclass(frozen=True)
class Changes:
    """Transient Blender observations, consumed only within one admission."""

    refresh: tuple = ()
    removed: tuple = ()

    def __bool__(self):
        return bool(self.refresh or self.removed)


class LifecycleCoordinator:
    def __init__(self, set_phase=None):
        self._state = policy.new()
        self._recovery = None
        self._set_phase = set_phase

    @property
    def changing(self):
        return self._state.phase in ("changing", "invalidating")

    @property
    def generation(self):
        return self._state.generation

    @property
    def reset_pending(self):
        return self._state.phase != "ready"

    def admits(self, recovery, pointer=None):
        return policy.admits(
            self._state, recovery is None,
            recovery is not None and self._recovery is recovery
            and recovery.generation == self._state.generation,
            recovery is not None and (pointer is None or recovery.node_pointers is None
                                      or pointer in recovery.node_pointers),
        )

    def require(self, recovery):
        if not self.admits(recovery):
            raise PublicationDeferred("Grade lifecycle recovery was superseded")

    def _step(self, kind, generation, **facts):
        active = self._recovery
        scope = None if active is None else (
            "global" if active.node_pointers is None else "render")
        self._state, effects = policy.step(
            self._state, policy.Event(kind, generation, scope, **facts))
        if effects.action in ("cleanup", "reset"):
            self._recovery = None
        if effects.scheduler_phase is not None and self._set_phase is not None:
            self._set_phase(effects.scheduler_phase)
        return effects

    def begin(self, operations):
        """Fence first, then clean up as long as this generation still owns the IDs."""
        generation = self._state.generation
        effects = self._step("begin", generation)
        failures = []
        if effects.action == "cleanup":
            for operation in operations:
                if self._state.generation != generation + 1:
                    break
                try:
                    operation()
                except Exception as error:
                    failures.append(error)
        return tuple(failures)

    def _invalidate(self, invalidate, generation):
        try:
            invalidate()
        except Exception as error:
            print("Perceptual Grade preflight invalidation failed:", error)
            return self._step("invalidation_failed", generation)
        return self._step("invalidated", generation)

    def finish(self, invalidate):
        generation = self._state.generation
        if self._step("finish", generation).action == "invalidate":
            self._invalidate(invalidate, generation)

    def reset(self):
        """Clear the fence after successful extension teardown."""
        self._step("reset", self._state.generation)

    @contextmanager
    def _permit(self, generation, node_pointers):
        recovery = _Recovery(generation, node_pointers)
        self._recovery = recovery
        try:
            yield recovery
        finally:
            if self._recovery is recovery:
                self._recovery = None

    @contextmanager
    def render_recovery(self, node_pointers):
        """Admit the exact render's nodes without completing global recovery."""
        if not self.reset_pending:
            yield None
            return
        generation = self._state.generation
        pointers = frozenset(node_pointers)
        if self._step("render", generation).action != "permit":
            raise PublicationDeferred("Grade lifecycle recovery is unavailable")
        with self._permit(generation, pointers) as recovery:
            yield recovery

    def _repair(self, recovery, commit, inventory, observe, refresh, publish, pending, bake):
        """Keep host mutations inside the gate. Reopen only after a clean exit."""
        generation = recovery.generation
        with commit():
            self.require(recovery)
            effects = self._step("released", generation)
            if effects.action == "inventory":
                complete = inventory(recovery)
                self.require(recovery)
                effects = self._step("inventoried", generation, inventory_complete=complete is True)
            if effects.action == "inspect":
                changes, _ = observe(recovery, verify=False)
                self.require(recovery)
                effects = self._step("inspected", generation, drift=bool(changes),
                                     inventory_complete=changes is not None)
            if effects.action == "publish":
                changes = publish(recovery)
                self.require(recovery)
                effects = self._step("published", generation, drift=bool(changes),
                                     pending=pending())
            if effects.action == "bake":
                bake()
                self.require(recovery)
                changes, current = observe(recovery, verify=True)
                self.require(recovery)
                if changes or changes is None:
                    effects = self._step("verified", generation, drift=bool(changes),
                                         inventory_complete=changes is not None)
            if effects.action == "refresh":
                refresh(changes, recovery)
        self.require(recovery)
        if effects.action == "bake":
            return self._step("verified", generation, current=current, pending=pending(),
                              inventory_complete=changes is not None)
        return effects

    def reconcile(self, *, invalidate, release, commit, inventory, observe, refresh,
                  publish, pending, bake, fail_closed):
        """Consume one recovery turn, including at most one source publication."""
        generation = self._state.generation
        effects = self._step("tick", generation)
        if effects.action == "invalidate":
            effects = self._invalidate(invalidate, generation)
            if self._state.generation == generation and effects.retry_ms is None:
                effects = self._step("tick", generation)
        if effects.action == "release":
            with self._permit(generation, None) as recovery:
                failure = None
                try:
                    release()
                    self.require(recovery)
                    effects = self._repair(
                        recovery, commit, inventory, observe, refresh, publish, pending, bake)
                except PublicationDeferred:
                    effects = self._step("deferred", generation)
                except Exception as error:
                    effects = self._step("failed", generation)
                    failure = error
                if effects.action == "fail_closed":
                    if failure is None:
                        failure = RuntimeError("Grade recovery could not verify every live output")
                    # The repair writer has already exited, or release failed
                    # before it was acquired. Never borrow that old admission.
                    try:
                        with commit():
                            self.require(recovery)
                            fail_closed(failure, recovery)
                    except PublicationDeferred:
                        effects = self._step("deferred", generation)
        delay = policy.next_delay_ms(self._state, generation, effects.retry_ms)
        return None if delay is None else delay / 1000
