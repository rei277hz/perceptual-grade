"""Foreground request coordinator for serialized native bake jobs."""

# pg-book: technical-report/en#grade-policy.bake

from collections import deque
from concurrent.futures import CancelledError
from contextlib import nullcontext
import shutil
from time import monotonic
from uuid import uuid4

from ...runtime.capture_helper import CaptureOwner
from ...runtime.publication import PublicationDeferred
from .policy import bake as bake_policy


def _error_message(error):
    # RNA exceptions can format a removed Blender object on demand.
    try:
        return str(error)
    except Exception:
        return type(error).__name__


class BakeManager:
    """Own accepted requests until their helper work and callbacks retire.

    ``current_signature(node, route)`` must return the current effective bake
    signature or ``None`` when it cannot be established. ``publish_callback``
    is called only after the policy authorizes publication and has the legacy
    shape ``(entry, result, error)``. It writes pixels and metadata, retaining
    its own rollback snapshot, but must leave Use Bake disabled. Activation is
    a separate ``activate_callback(entry, result)`` authorized only by the
    policy's ``activate`` effect. A rollback callback receives
    ``(entry, result, error)`` and acknowledges restoration with True. Otherwise
    ``contain_callback(entry, error)`` must report image invalidation, complete
    inventory and successful reader blocking. Only containment may be retried.
    ``publication_context()`` optionally supplies a host admission scope for
    publication, activation and rollback. A deferred scope preserves the ready
    result until a later poll; callbacks must not enter a second admission.
    Snapshot acquisition uses the same gate. Synchronous requests already own
    admission. The scheduled path acquires it when serving the checking phase.
    Both paths call snapshot_observation on each side of the native freeze.
    """

    def __init__(self, *, freeze_snapshot, create_job):
        self.freeze_snapshot = freeze_snapshot
        self.create_job = create_job
        self.queue = deque()
        self.publication_queue = deque()
        self.active = None
        self.jobs = {}
        self.closed = False
        self._served_publication = False

    @staticmethod
    def _node_key(node):
        try:
            pointer = int(node.as_pointer())
            if pointer:
                return pointer
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            pass
        return id(node)

    @staticmethod
    def _notify_failure(entry, error):
        callback = entry.get("failure_callback")
        if callback is None:
            return
        try:
            callback(entry, error)
        except Exception as callback_error:
            entry.setdefault("callback_errors", []).append(callback_error)

    @staticmethod
    def _observe_signature(entry):
        try:
            value = entry["current_signature"](entry["node"], entry["route"])
            return (value if isinstance(value, str) and value else None), None
        except Exception as error:
            return None, error

    @staticmethod
    def _resolve_signature(entry):
        return BakeManager._observe_signature(entry)[0]

    def recoveries(self):
        return tuple(entry for entry in self.jobs.values()
                     if entry["state"].phase in {"restoring", "containing", "containment_pending"})

    def _event(self, entry, event):
        entry["state"], effects = bake_policy.step(entry["state"], event)
        return effects

    def request(self, node, route, publish_callback, current_signature, *,
                snapshot_observation, destination_key=None,
                activate_callback=None, rollback_callback=None,
                failure_callback=None, publication_context=None,
                prepare_kernels=None, defer_snapshot=False,
                contain_callback=None, retire_callback=None):
        if self.closed:
            raise RuntimeError("Bake manager is closed")
        if not all(map(callable, (publish_callback, current_signature, snapshot_observation))):
            raise TypeError("Bake publication, signature and snapshot observations are required")
        if defer_snapshot and not callable(prepare_kernels):
            raise TypeError("Deferred Bake requires a Grade preparation callback")
        if publication_context is not None and not callable(publication_context):
            raise TypeError("Bake publication context must be a context-manager factory")
        node_key = self._node_key(node)
        if not bake_policy.can_enqueue(len(self.jobs), node_key in self.jobs):
            raise RuntimeError("Bake queue is full or this node already has a request")
        route = dict(route)
        signature = route.get("request_signature")
        if not isinstance(signature, str) or not signature:
            raise ValueError("Bake request requires a nonempty signature")

        entry = {
            "node": node, "node_key": node_key, "route": route,
            "started": monotonic(), "request_id": uuid4().hex,
            "inputs": None, "root": None, "publish_callback": publish_callback,
            "activate_callback": activate_callback, "rollback_callback": rollback_callback,
            "failure_callback": failure_callback, "current_signature": current_signature,
            "contain_callback": contain_callback,
            "retire_callback": retire_callback,
            "publication_context": publication_context, "prepare_kernels": prepare_kernels,
            "snapshot_observation": snapshot_observation, "destination_key": destination_key,
            "state": bake_policy.new(),
        }
        # Reserve the identity before calling any reentrant native operation.
        effects = self._event(entry, bake_policy.Event("request", signature))
        if effects.action != "enqueue":
            raise RuntimeError("Bake policy rejected the request")
        self.jobs[node_key] = entry
        try:
            if (current_signature(node, route) != signature
                    or self.jobs.get(node_key) is not entry):
                raise RuntimeError("Bake inputs changed before the request was accepted")
            if not defer_snapshot:
                self._event(entry, bake_policy.Event(
                    "prepared", current_signature=signature, successful=True,
                ))
                if self._freeze(entry).action != "retain":
                    raise RuntimeError("Bake inputs or kernels changed while freezing the snapshot")
        except BaseException:
            if self.jobs.get(node_key) is entry:
                if entry["state"].phase == "terminal":
                    self._retire(entry)
                else:
                    self._withdraw(entry, "close")
            raise
        self.queue.append(entry)
        return entry

    def _observe_snapshot(self, entry, kind):
        if self.jobs.get(entry["node_key"]) is not entry:
            return bake_policy.Effects()
        signature, verified = entry["snapshot_observation"](entry["node"], entry["route"])
        return self._event(entry, bake_policy.Event(
            kind, current_signature=signature, kernels_verified=verified is True,
        ))

    def _freeze(self, entry):
        effects = self._observe_snapshot(entry, "freeze")
        if effects.action != "freeze":
            return effects
        root, snapshot, images = self.freeze_snapshot(entry["route"])
        try:
            effects = self._observe_snapshot(entry, "frozen")
            if effects.action == "retain":
                entry["inputs"] = {
                    "snapshot_path": str(snapshot),
                    "artifact_dir": str(root), "images": images,
                    "route": entry["route"],
                }
                entry["root"] = root
                root = None
            return effects
        finally:
            # The request does not own an artifact until the post-freeze
            # observation accepts it. A nested withdrawal can already have
            # retired the entry (and installed a replacement for its key).
            self._remove_files(root)

    def invalidate(self, node, signature):
        """Withdraw stale demand; active helper ownership lasts until terminal."""
        return self._withdraw(self.jobs.get(self._node_key(node)), "invalidate", signature)

    def withdraw(self, node_key):
        """Withdraw a disposed node by its accepted key, without touching RNA."""
        return self._withdraw(self.jobs.get(node_key), "invalidate")

    def _withdraw(self, entry, kind, signature=None):
        if entry is None:
            return False
        effects = self._event(entry, bake_policy.Event(
            kind,
            current_signature=signature,
        ))
        if effects.action == "cancel":
            self._cancel_job(entry)
            return True
        if effects.action == "discard":
            self._retire(entry)
            return True
        return False

    def _current_job(self, owner):
        entry = self.active
        if entry is not None and entry.get("capture") is owner:
            return entry["job"]
        return None

    @staticmethod
    def _cancel_job(entry):
        owner = entry.get("capture")
        return owner is not None and owner.pause()

    def _remove_files(self, root):
        if root is not None:
            shutil.rmtree(root, ignore_errors=True)

    def _retire(self, entry):
        # After file load an entry can still hold invalid Blender RNA. Even
        # formatting deque.remove's missing-entry error would dereference it.
        for queue in (self.queue, self.publication_queue):
            for index, queued in enumerate(queue):
                if queued is entry:
                    del queue[index]
                    break
        if self.jobs.get(entry["node_key"]) is entry:
            self.jobs.pop(entry["node_key"], None)
            callback = entry.get("retire_callback")
            if callback is not None:
                callback(entry)
        self._remove_files(entry["root"])

    def _failure(self, entry, error):
        self._notify_failure(entry, error)
        self._retire(entry)

    def _publish(self, entry, result):
        signature = self._resolve_signature(entry)
        if signature != entry["route"]["request_signature"]:
            self._withdraw(entry, "invalidate", signature)
            return False
        factory = entry.get("publication_context")
        try:
            scope = nullcontext() if factory is None else factory()
            with scope:
                self._publish_admitted(entry, result)
        except PublicationDeferred as error:
            if self._event(entry, bake_policy.Event("deferred")).action == "queue_publication":
                return True
            self._notify_failure(entry, error)
        except Exception as error:
            effects = self._event(entry, bake_policy.Event(
                "phase_failed", error=_error_message(error)))
            if effects.action == "retire":
                self._failure(entry, error)
            else:
                # An exception after mutation cannot authorize retirement.
                self._notify_failure(entry, error)
        return False

    def _publish_admitted(self, entry, result):
        """Consume the complete publication transaction within host admission."""
        effects = self._event(entry, bake_policy.Event(
            "publish",
            current_signature=self._resolve_signature(entry),
        ))
        if effects.action == "discard":
            self._retire(entry)
            return
        if effects.action != "publish":
            raise RuntimeError("Bake policy did not authorize image publication")
        publication_error = None
        try:
            if entry["publish_callback"](entry, result, None) is False:
                raise RuntimeError("Bake image publication did not commit")
        except Exception as error:
            publication_error = error
        signature, observation_error = self._observe_signature(entry)
        publication_error = publication_error or observation_error
        effects = self._event(entry, bake_policy.Event(
            "published", current_signature=signature,
            successful=publication_error is None,
            error=None if publication_error is None else _error_message(publication_error),
        ))
        if effects.action == "activate":
            try:
                callback = entry["activate_callback"]
                if callback is not None and callback(entry, result) is False:
                    raise RuntimeError("Bake activation did not commit")
            except Exception as error:
                publication_error = error
            signature, observation_error = self._observe_signature(entry)
            publication_error = publication_error or observation_error
            effects = self._event(entry, bake_policy.Event(
                "activated", current_signature=signature,
                successful=publication_error is None,
                error=None if publication_error is None else _error_message(publication_error),
            ))
        if effects.action == "rollback":
            error = publication_error or RuntimeError(
                effects.error or "Bake inputs changed during publication")
            self._rollback(entry, result, error)
        elif effects.action == "retire":
            self._retire(entry)

    def _rollback(self, entry, result, error):
        callback = entry.get("rollback_callback")
        try:
            restored = callback is not None and callback(entry, result, error) is True
        except Exception as rollback_error:
            error = RuntimeError(
                f"{_error_message(error)}. Restoration failed: {_error_message(rollback_error)}")
            restored = False
        effects = self._event(entry, bake_policy.Event("restored", successful=restored))
        if effects.action == "retire":
            self._failure(entry, error)
        elif effects.action == "contain":
            # Later edits make replaying these pixels unsafe.
            entry.pop("bake_snapshot", None)
            entry["recovery_error"] = "Bake image recovery required: " + _error_message(error)
            self._notify_failure(entry, RuntimeError(entry["recovery_error"]))
            self._contain(entry)

    def _contain(self, entry):
        try:
            invalid, complete, blocked = entry["contain_callback"](
                entry, RuntimeError(entry["recovery_error"]))
        except Exception:
            invalid = complete = blocked = False
        effects = self._event(entry, bake_policy.Event(
            "contained", image_invalid=invalid is True,
            inventory_complete=complete is True, readers_blocked=blocked is True,
        ))
        if effects.action == "retire":
            self._retire(entry)
        elif effects.action == "retry":
            self.publication_queue.append(entry)

    def _retry_containment(self, entry):
        factory = entry.get("publication_context")
        try:
            with nullcontext() if factory is None else factory():
                effects = self._event(entry, bake_policy.Event("retry_containment"))
                if effects.action == "contain":
                    self._contain(entry)
        except Exception:
            # Host admission failed. Do not inspect the obsolete request, its
            # source node or its signature to decide whether recovery is due.
            if entry["state"].phase == "containment_pending":
                self.publication_queue.append(entry)
            else:
                raise

    def _retry_publications(self, *, one=False):
        count = min(1, len(self.publication_queue)) if one else len(self.publication_queue)
        for _ in range(count):
            if not self.publication_queue:
                return
            entry = self.publication_queue.popleft()
            if self.jobs.get(entry["node_key"]) is not entry:
                continue
            if entry["state"].phase == "containment_pending":
                self._retry_containment(entry)
            elif self._publish(entry, entry["result"]):
                self.publication_queue.append(entry)

    def cancel_all(self):
        """Withdraw all accepted work while retaining active helper ownership."""
        self._withdraw_all("invalidate")

    def reset_recoveries(self):
        """Detach obsolete graph transactions when Blender replaces the ID set."""
        for entry in tuple(self.jobs.values()):
            self._withdraw(entry, "reset")

    def _withdraw_all(self, event_kind):
        for entry in tuple(self.jobs.values()):
            self._withdraw(entry, event_kind)

    def _eligible(self, entry):
        # Job iteration retains acceptance order even when the work queue
        # rotates. Never let a later writer bypass a conflicting request.
        destination = entry["destination_key"]
        inputs = entry["route"].get("source_revisions")
        for previous in self.jobs.values():
            if previous is entry:
                return True
            other = previous["destination_key"]
            sources = previous["route"].get("source_revisions")
            if not bake_policy.can_overtake(
                    inputs is not None and sources is not None,
                    destination is not None and destination == other,
                    any(source == other for source, _, _ in inputs or ()),
                    any(source == destination for source, _, _ in sources or ())):
                return False
        return False

    def _snapshot_turn(self, entry, action):
        try:
            if action == "prepare":
                ready = entry["prepare_kernels"](entry["node"], entry["route"])
                if self.jobs.get(entry["node_key"]) is not entry:
                    return
                effects = self._event(entry, bake_policy.Event(
                    "prepared", current_signature=self._resolve_signature(entry),
                    successful=ready is True,
                ))
            else:
                factory = entry["publication_context"]
                with nullcontext() if factory is None else factory():
                    effects = self._freeze(entry)
        except PublicationDeferred:
            effects = self._event(entry, bake_policy.Event("deferred"))
        except Exception as error:
            effects = self._event(entry, bake_policy.Event(
                "phase_failed", error=_error_message(error),
            ))
        if self.jobs.get(entry["node_key"]) is not entry:
            return
        if effects.action in ("requeue", "retain"):
            self.queue.append(entry)
        elif effects.action == "discard":
            self._retire(entry)
        elif effects.action == "retire":
            self._failure(entry, RuntimeError(effects.error or "Bake snapshot failed"))

    def _start_next(self):
        for _ in range(len(self.queue)):
            if self.active is not None or not self.queue or self.closed:
                return
            entry = self.queue.popleft()
            if self.jobs.get(entry["node_key"]) is not entry:
                continue
            if not self._eligible(entry):
                self.queue.append(entry)
                continue
            effects = self._event(entry, bake_policy.Event(
                "advance", current_signature=self._resolve_signature(entry),
            ))
            if effects.action == "discard":
                self._retire(entry)
                continue
            if effects.action in ("prepare", "inspect"):
                self._snapshot_turn(entry, effects.action)
                return
            if effects.action != "start":
                continue
            self.active = entry
            try:
                entry["job"] = self.create_job(entry["inputs"])
                entry["capture"] = CaptureOwner(self._current_job)
            except Exception as error:
                self.active = None
                effects = self._event(entry, bake_policy.Event(
                    "completed", successful=False, error=_error_message(error),
                ))
                if effects.action == "retire":
                    self._failure(entry, error)
                elif effects.action == "discard":
                    self._retire(entry)
            else:
                if self._event(entry, bake_policy.Event("submitted")).action == "cancel":
                    self._cancel_job(entry)
            return

    def _finish_active(self, entry, *, shutdown=False):
        owner = entry["capture"]
        if not owner.poll(accept_result=entry["state"].phase == "pausing", shutdown=shutdown):
            return
        self.active = None
        del entry["capture"]
        entry["job"] = None
        result = owner.result
        if entry["state"].phase == "cancelling":
            effects = self._event(entry, bake_policy.Event("cancelled"))
            if effects.action == "retire":
                self._retire(entry)
            return
        if result is None or isinstance(result, CancelledError):
            phase = entry["state"].phase
            effects = self._event(entry, bake_policy.Event(
                "cancelled" if phase in {"pausing", "cancelling"} else "completed",
                current_signature=self._resolve_signature(entry) if phase == "pausing" else None,
                error=None if result is None else _error_message(result),
            ))
            if effects.action == "requeue":
                # The helper has no durable phase artifact for Bake. Retain
                # the immutable request and restart it after cancellation
                # physically retires the current helper operation.
                try:
                    (entry["root"] / "bake.exr").unlink(missing_ok=True)
                except OSError as error:
                    effects = self._event(entry, bake_policy.Event(
                        "phase_failed", error=_error_message(error)))
                    if effects.action == "retire":
                        self._failure(entry, error)
                    return
                self.queue.append(entry)
            elif effects.action in {"retire", "discard"}:
                self._retire(entry)
            return
        if isinstance(result, BaseException):
            signature = self._resolve_signature(entry)
            effects = self._event(entry, bake_policy.Event(
                "completed",
                current_signature=signature, successful=False, error=_error_message(result),
            ))
            if effects.action == "retire":
                self._failure(entry, result)
            elif effects.action == "discard":
                self._retire(entry)
            return

        receipt_matches = (
            isinstance(result, dict)
            and result.get("request_signature") == entry["route"]["request_signature"]
        )
        signature = self._resolve_signature(entry)
        effects = self._event(entry, bake_policy.Event(
            "completed",
            current_signature=signature if receipt_matches else None,
            successful=receipt_matches,
            error=None if receipt_matches else "Bake helper returned a mismatched receipt",
        ))
        if effects.action == "discard":
            self._retire(entry)
            return
        if effects.action == "queue_publication":
            entry["result"] = result
            self.publication_queue.append(entry)
            return
        if effects.action == "retire":
            self._failure(entry, RuntimeError(effects.error or "Bake helper failed"))

    def pause(self):
        """Cooperatively withdraw the active helper operation for plot work."""
        entry = self.active
        if entry is None:
            return False
        effects = self._event(entry, bake_policy.Event("pause"))
        return self._cancel_job(entry) if effects.action == "cancel" else False

    def cancellation_retry(self):
        if self.closed or self.active is None:
            return None
        owner = self.active.get("capture")
        return owner if owner is not None and owner.needs_cancel_retry() else None

    def retry_cancellation(self, owner):
        # This task runs even while another feature owns the capture lane.
        # Its admission never permits servicing a publication or a successor.
        if owner is not None and self.cancellation_retry() is owner:
            self._finish_active(self.active)

    def poll(self, *, one_phase=False):
        if self.closed:
            return bool(self.jobs)
        if one_phase:
            turn = bake_policy.next_turn(
                self.active is not None or bool(self.queue),
                bool(self.publication_queue), self._served_publication,
            )
            self._served_publication = turn == "publish"
            if turn == "publish":
                self._retry_publications(one=True)
                return bool(self.jobs)
        if self.active is None:
            self._start_next()
            if one_phase:
                return bool(self.jobs)
        if self.active is not None:
            self._finish_active(self.active)
        if not one_phase and self.publication_queue:
            self._retry_publications()
        return bool(self.jobs)

    def begin_shutdown(self):
        """Stop accepting requests and withdraw work before the helper closes."""
        if not self.closed:
            self.closed = True
            self._withdraw_all("close")
        # The application retries this shutdown phase before scheduler teardown.
        self._retry_publications()
        if self.recoveries():
            raise RuntimeError("Bake reader containment is still pending")

    def finish_shutdown(self):
        """Release the remaining snapshot after the capture helper has retired."""
        if not self.closed:
            raise RuntimeError("Bake shutdown has not started")
        if self.recoveries():
            raise RuntimeError("Bake reader containment is still pending")
        if self.active is not None:
            self._finish_active(self.active, shutdown=True)
            if self.active is not None:
                raise RuntimeError("Bake capture job has not retired")
        for entry in tuple(self.jobs.values()):
            effects = self._event(entry, bake_policy.Event(
                "cancelled",
            ))
            if effects.action == "retire":
                self._retire(entry)
        self.queue.clear()
        self.publication_queue.clear()


__all__ = ("BakeManager",)
