"""Plain compositor binding and completion facts shared with native callbacks."""

from collections import deque
from dataclasses import dataclass
import threading

from .policy import compositor as policy


@dataclass(frozen=True)
class MembershipEffects:
    rollback: dict
    reevaluate_scenes: set


class CompositorReceipts:
    def __init__(self):
        self._lock = threading.Lock()
        self._bindings = {}
        self._completed = {}
        self._pending = deque()
        self._serial = policy.new().serial

    def _apply_locked(self, events):
        """Apply one transaction of distinct pairs under a common serial."""
        rollback = {}
        reevaluate = set()
        serial = self._serial
        for (scene, node), event in events.items():
            current = policy.State(self._serial, self._bindings.get(scene, {}).get(node))
            after, effects = policy.step(current, event)
            if after == current:
                continue
            serial = after.serial
            if event.kind != "restore":
                rollback[scene, node] = policy.Event(
                    "restore", revision=serial, previous=current.generation)
            if after.generation is None:
                bindings = self._bindings.get(scene)
                if bindings is not None:
                    bindings.pop(node, None)
                    if not bindings:
                        del self._bindings[scene]
            else:
                self._bindings.setdefault(scene, {})[node] = after.generation
            if effects.reevaluate:
                reevaluate.add(scene)
        self._serial = serial
        return MembershipEffects(rollback, reevaluate)

    def bind(self, nodes_by_scene, *, baked_nodes=()):
        """Bind live outputs under a fresh generation and withdraw baked outputs."""
        events = {
            (scene, node): policy.Event("publish")
            for scene, nodes in nodes_by_scene.items() for node in nodes
        }
        with self._lock:
            if baked_nodes:
                for scene, bindings in self._bindings.items():
                    for node in baked_nodes:
                        if node in bindings:
                            events[scene, node] = policy.Event("publish", live=False)
            return self._apply_locked(events).rollback

    def reconcile(self, nodes_by_scene, *, complete=True):
        """An incomplete scan cannot establish either presence or absence."""
        desired = {
            (scene, node)
            for scene, nodes in nodes_by_scene.items()
            for node in nodes
        }
        with self._lock:
            current = {
                (scene, node)
                for scene, bindings in self._bindings.items()
                for node in bindings
            }
            return self._apply_locked({
                pair: policy.Event("membership", live=pair in desired, complete=complete)
                for pair in current | desired
            })

    def restore(self, rollback):
        with self._lock:
            self._apply_locked(rollback)

    def snapshot(self, scene):
        with self._lock:
            return dict(self._bindings.get(scene, {}))

    def completed(self, receipt):
        """Queue plain terminal receipts from any thread."""
        if receipt is None:
            return
        with self._lock:
            self._pending.append((receipt.identity, receipt.epoch,
                                  receipt.snapshot, receipt.successful))

    def collect(self):
        """Accept later successful snapshots on the main-thread adapter tick."""
        with self._lock:
            while self._pending:
                scene, epoch, snapshot, successful = self._pending.popleft()
                previous = self._completed.get(scene)
                if policy.accept_completion(None if previous is None else previous[0],
                                            epoch, successful):
                    self._completed[scene] = epoch, dict(snapshot)

    def awaiting(self, node, scenes, *, complete=True):
        """Current binding differs from the last completed visible snapshot."""
        pending = policy.awaiting(complete)
        with self._lock:
            for scene in scenes:
                generation = self._bindings.get(scene, {}).get(node)
                completed = self._completed.get(scene)
                sampled = None if completed is None else completed[1].get(node)
                pending = policy.awaiting(complete, pending, True, generation, sampled)
        return pending

    def node_identities(self):
        with self._lock:
            return frozenset(node for bindings in self._bindings.values() for node in bindings)

    def known(self, node):
        with self._lock:
            return any(node in bindings for bindings in self._bindings.values())

    def forget(self, node):
        with self._lock:
            # Invalidate rollback of a withdrawal even if already unbound.
            self._serial += 1
            for scene, bindings in tuple(self._bindings.items()):
                bindings.pop(node, None)
                if not bindings:
                    del self._bindings[scene]
            for _epoch, snapshot in self._completed.values():
                snapshot.pop(node, None)
            self._pending = deque(
                (scene, epoch, tuple((identity, generation) for identity, generation in snapshot
                                     if identity != node), successful)
                for scene, epoch, snapshot, successful in self._pending)

    def reset(self):
        with self._lock:
            self._serial += 1
            self._bindings.clear()
            self._completed.clear()
            self._pending.clear()
