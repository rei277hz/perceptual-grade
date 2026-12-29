"""Blender-facing Bake orchestration, receipts, and image publication."""

# pg-book: technical-report/en#grade-policy.bake

import json
from pathlib import Path
import threading
from uuid import uuid4

import numpy as np

from . import graph as bake_graph, routes as bake_routes
from .freshness import BakeReceipt, BakeSources, source_key
from .manager import BakeManager
from .policy import bake as bake_policy
from ...runtime.image_publication import ImageSnapshot, write_metadata
from ...runtime.publication import PublicationDeferred


BAKE_SCHEMA = 2
BAKE_IMAGE_SCHEMA = "_pg_bake_schema"
BAKE_SOURCE_VERIFICATION = "_pg_bake_source_verification"
BAKE_SOURCE_VERIFICATION_VERSION = 1
BAKE_DOMAIN = "_pg_bake_domain"
BAKE_SIGNATURE = "_pg_bake_signature"
BAKE_OPERATION = "_pg_bake_operation"
BAKE_WIDTH = "_pg_bake_width"
BAKE_HEIGHT = "_pg_bake_height"
BAKE_ERROR = "_pg_bake_error"
BAKE_CONTEXT = "_pg_bake_context"
BAKE_NODE_SIGNATURE = "_pg_bake_node_receipt"


class BakeController:
    def __init__(self, bpy, *, gate, nodes, prepare_kernels, wrapper,
                 ensure_wrapper, synchronize_output, live_error, fail_output,
                 block_nodes, timer_callback, reader_inventory=None,
                 verify_kernels=None, verify_blocked=None, verify_reader=None,
                 lifecycle_generation=lambda: 0):
        self.bpy = bpy
        self.gate = gate
        self.nodes = nodes
        self.reader_inventory = reader_inventory
        self.prepare_kernels = prepare_kernels
        self.verify_kernels = verify_kernels
        self.verify_blocked = verify_blocked
        self.verify_reader = verify_reader
        self.lifecycle_generation = lifecycle_generation
        self.wrapper = wrapper
        self.ensure_wrapper = ensure_wrapper
        self.synchronize_output = synchronize_output
        self.live_error = live_error
        self.fail_output = fail_output
        self.block_nodes = block_nodes
        self.timer_callback = timer_callback
        self.timer_router = None
        self.scheduler = None
        self._scheduler_jobs_key = ("bake", "jobs")
        self._scheduler_retry_key = ("bake", "cancel_retry")
        self._scheduler_reconcile_prefix = ("bake", "consistency")
        self.manager = None
        self.sources = BakeSources()
        self.mode_updates = set()
        self.image_updates = set()
        self.pending_invalidations = set()
        self.pending_reconciliations = set()

    def start(self, *, freeze_snapshot, create_job):
        if self.manager is None:
            self.manager = BakeManager(freeze_snapshot=freeze_snapshot, create_job=create_job)

    def set_timer_router(self, timer_router):
        self.timer_router = timer_router

    def set_scheduler(self, scheduler):
        """Attach the shared admission scheduler for foreground Bake work."""
        previous = self.scheduler
        if previous is not None and previous is not scheduler:
            previous.withdraw(self._scheduler_jobs_key)
            previous.withdraw(self._scheduler_retry_key)
            for pointer in tuple(self.pending_invalidations | self.pending_reconciliations):
                previous.withdraw(self._reconcile_task_key(pointer))
        self.scheduler = scheduler
        if scheduler is not None and self.manager is not None:
            self.ensure_timer()

    def _reconcile_task_key(self, pointer):
        return (*self._scheduler_reconcile_prefix, pointer)

    def begin_shutdown(self):
        if self.manager is not None:
            self.manager.begin_shutdown()

    def finish_shutdown(self):
        if self.manager is not None:
            self.manager.finish_shutdown()

    def stop_timer(self):
        if self.timer_router is not None:
            self.timer_router.unregister_timer("bake", self.timer_callback)
        if self.scheduler is not None:
            self.scheduler.withdraw(self._scheduler_jobs_key)
            self.scheduler.withdraw(self._scheduler_retry_key)
            for pointer in tuple(self.pending_invalidations | self.pending_reconciliations):
                self.scheduler.withdraw(self._reconcile_task_key(pointer))
        self.manager = None

    def busy(self, node):
        return self.manager is not None and node.as_pointer() in self.manager.jobs

    def cancel(self, node):
        if self.manager is not None:
            pointer = node.as_pointer()
            self.manager.withdraw(pointer)
            self._update_jobs_schedule()

    def withdraw_all(self):
        if self.manager is not None:
            self.manager.cancel_all()

    def forget(self, pointer):
        self.sources.forget(pointer)
        self.sources.forget(("request", pointer))
        self.pending_invalidations.discard(pointer)
        self.pending_reconciliations.discard(pointer)
        if self.manager is not None:
            self.manager.withdraw(pointer)
        if self.scheduler is not None:
            self.scheduler.withdraw(self._reconcile_task_key(pointer))
            self._update_jobs_schedule()

    def clear(self):
        if self.manager is not None:
            self.manager.reset_recoveries()
        if self.scheduler is not None:
            self.scheduler.withdraw(self._scheduler_jobs_key)
            for pointer in self.pending_invalidations | self.pending_reconciliations:
                self.scheduler.withdraw(self._reconcile_task_key(pointer))
        self.sources.clear()
        self.pending_invalidations.clear()
        self.pending_reconciliations.clear()

    def require_contained(self, nodes=None):
        if self.manager is None:
            return
        pending = self.manager.recoveries()
        if not pending:
            return
        if nodes is None or any(self._reads_image(node, entry["bake_image"])
                                for node in nodes for entry in pending):
            raise RuntimeError("Bake image recovery is incomplete")

    def _quarantined(self, image):
        if self.manager is None or image is None:
            return False
        return any(entry["state"].phase in {"containing", "containment_pending"}
                   and entry.get("bake_image") == image for entry in self.manager.recoveries())

    def image_poll(self, _node, image):
        if image is None:
            return True
        try:
            return (not self._quarantined(image)
                    and image.library is None and image.get(BAKE_IMAGE_SCHEMA) == BAKE_SCHEMA
                    and image.source in {"FILE", "GENERATED"} and image.is_float
                    and image.packed_file is not None and not image.is_dirty
                    and image.get(BAKE_DOMAIN) in {"EMPTY", "IMAGE", "UV", "COMPOSITOR"})
        except (AttributeError, ReferenceError, RuntimeError):
            return False

    def ensure_timer(self):
        """Keep the foreground bake queue alive after an idle timer retires."""
        if self.manager is None:
            return
        if self.scheduler is not None:
            self._update_jobs_schedule()
            self._schedule_reconciliations()
            return
        try:
            if self.timer_router is not None:
                self.timer_router.ensure_timer(
                    "bake", self.timer_callback, first_interval=0.02,
                    persistent=True,
                )
        except (AttributeError, RuntimeError, TypeError):
            return

    def _update_jobs_schedule(self):
        scheduler = self.scheduler
        if scheduler is None:
            return
        key = self._scheduler_jobs_key
        manager = self.manager
        if manager is None or manager.closed or not manager.jobs:
            scheduler.withdraw(key)
        elif not scheduler.has(key):
            scheduler.submit(
                key, "bake", self._scheduler_jobs_advance,
                on_pause=self._scheduler_pause, pause_group="capture",
                on_error=self._scheduler_jobs_error,
            )
        else:
            scheduler.wake(key)

    def _scheduler_jobs_advance(self):
        manager = self.manager
        if manager is None or manager.closed or not manager.jobs:
            return None
        manager.poll(one_phase=True)
        self._release_request_sources(manager)
        return 0.02 if manager.jobs else None

    def _scheduler_pause(self):
        if self.manager is None:
            return
        self.manager.pause()
        owner = self.manager.cancellation_retry()
        if owner is not None and self.scheduler is not None and self.scheduler.phase != "closed":
            # A replacement plot can be queued behind this very job on the
            # shared helper. Its capture turn cannot also drive our retry.
            self.scheduler.submit(
                self._scheduler_retry_key, "lifecycle",
                lambda: self._retry_capture_cancellation(owner), pause_group="capture",
            )

    def _retry_capture_cancellation(self, owner):
        manager = self.manager
        if manager is None or manager.cancellation_retry() is not owner:
            return None
        manager.retry_cancellation(owner)
        self._release_request_sources(manager)
        return 0.02 if manager.cancellation_retry() is owner else None

    def _scheduler_jobs_error(self, error):
        manager = self.manager
        entry = None if manager is None else manager.active
        if entry is not None:
            self._report_failure(entry, error)
            self._scheduler_pause()

    def _schedule_reconciliations(self):
        scheduler = self.scheduler
        if scheduler is None or scheduler.phase not in {"ready", "recovering"}:
            return
        targets = self.pending_invalidations | self.pending_reconciliations
        for pointer in targets:
            key = self._reconcile_task_key(pointer)
            if not scheduler.has(key):
                kind = "lifecycle" if scheduler.phase == "recovering" else "consistency"
                scheduler.submit(
                    key, kind,
                    lambda pointer=pointer: self._scheduler_reconcile_advance(pointer),
                    on_error=lambda error, pointer=pointer: self._scheduler_reconcile_error(
                        pointer, error),
                )

    def _scheduler_reconcile_error(self, pointer, error):
        node = next((candidate for candidate in self.nodes()
                     if bake_routes.is_bake_target(candidate)
                     and candidate.as_pointer() == pointer), None)
        if node is not None:
            node[BAKE_ERROR] = str(error)

    def _scheduler_reconcile_advance(self, pointer):
        if pointer not in self.pending_invalidations and pointer not in self.pending_reconciliations:
            return None
        generation = self.lifecycle_generation()
        try:
            nodes = {node.as_pointer(): node for node in self.nodes()
                     if bake_routes.is_bake_target(node)}
        except PublicationDeferred:
            # Only a complete inventory can retire a missing reader.
            return 0.02
        if generation != self.lifecycle_generation():
            return None
        node = nodes.get(pointer)
        if node is None:
            self.pending_invalidations.discard(pointer)
            self.pending_reconciliations.discard(pointer)
            return None
        gate = self.gate()
        if gate is None:
            return 0.02
        try:
            with gate.graph_commit():
                if generation != self.lifecycle_generation():
                    return None
                self.reconcile_in_scope(
                    (node,), inventory={pointer: node}, scoped=True,
                    retry_errors=True,
                )
        except PublicationDeferred:
            if not bake_policy.reader_retry(generation == self.lifecycle_generation(), False, False):
                return None
            self.pending_reconciliations.add(pointer)
            return 0.02
        except Exception as error:
            if not bake_policy.reader_retry(generation == self.lifecycle_generation(), False, False):
                return None
            self.pending_reconciliations.add(pointer)
            self.fail_output(node, str(error))
            raise
        pending = (pointer in self.pending_invalidations
                   or pointer in self.pending_reconciliations)
        return (0.02 if bake_policy.reader_retry(generation == self.lifecycle_generation(),
                                                 pending, True) else None)

    def _release_request_sources(self, manager):
        for key in tuple(self.sources.bindings):
            if (isinstance(key, tuple) and len(key) == 2
                    and key[0] == "request" and key[1] not in manager.jobs):
                self.sources.forget(key)

    def image_valid(self, node):
        image = getattr(node, "pg_bake_image", None)
        return not self._quarantined(image) and bake_graph.image_valid(node, image)

    def set_mode(self, node, enabled, *, reconcile=True, admitted=False):
        policy = bake_policy.output_policy(
            bool(enabled), self.image_valid(node),
            self.live_error(node),
        )
        enabled = policy.mode == "baked"
        pointer = node.as_pointer()
        self.mode_updates.add(pointer)
        try:
            node.pg_use_bake = enabled
            if admitted and bool(node.pg_use_bake) != enabled:
                raise RuntimeError("Bake reader rejected its output selection")
        finally:
            self.mode_updates.discard(pointer)
        if not reconcile:
            return enabled
        try:
            with self.gate().graph_commit():
                self.synchronize_output(node, use_bake=enabled)
        except PublicationDeferred:
            if admitted:
                raise
            self.pending_reconciliations.add(pointer)
            self.ensure_timer()
        return enabled

    def receipt_signature(self, node):
        receipt = BakeReceipt.decode(node.get(BAKE_NODE_SIGNATURE))
        return None if receipt is None else receipt.signature

    def write_receipt(self, node, signature, backend_signature=None,
                      source_invalidated=False):
        encoded = None if signature is None else BakeReceipt(
            signature, backend_signature, source_invalidated,
        ).encode()
        write_metadata(((node, BAKE_NODE_SIGNATURE, encoded),))
        if node.get(BAKE_NODE_SIGNATURE) != encoded:
            raise RuntimeError("Could not verify Bake source receipt")

    def _image_metadata(self, image, route, result):
        return (
            (image, BAKE_IMAGE_SCHEMA, BAKE_SCHEMA),
            (image, BAKE_SOURCE_VERIFICATION, BAKE_SOURCE_VERIFICATION_VERSION),
            (image, BAKE_DOMAIN, str(route.get("domain", "COMPOSITOR"))),
            (image, BAKE_SIGNATURE, route["receipt_signature"]),
            (image, BAKE_OPERATION, str(uuid4().hex)),
            (image, BAKE_WIDTH, int(result["width"])),
            (image, BAKE_HEIGHT, int(result["height"])),
            (image, "_pg_bake_uv_map", route.get("uv_map")),
            (image, "_pg_bake_interpolation", "Linear"),
            (image, "_pg_bake_extension", "REPEAT"),
        )

    def _set_image(self, node, image):
        """Set a transaction-owned binding without treating it as a user bind."""
        pointer = node.as_pointer()
        self.image_updates.add(pointer)
        try:
            node.pg_bake_image = image
        finally:
            self.image_updates.discard(pointer)

    def _reads_image(self, node, image):
        if not bake_routes.is_bake_target(node):
            return False
        if node.pg_bake_image == image:
            return True
        # A failure between unbinding the ID and synchronizing the private
        # wrapper can leave a native image reader connected.
        wrapper = self.wrapper(node)
        return wrapper is not None and any(
            item.get(bake_graph.READER) and item.image == image for item in wrapper.nodes
        )

    def _readers(self, image, *, fallback=()):
        """Return every identifiable reader even if part of the scan failed."""
        try:
            if self.reader_inventory is None:
                nodes, errors = tuple(self.nodes()), ()
            else:
                nodes, errors = self.reader_inventory()
        except Exception as error:
            nodes, errors = (), (error,)
        readers = {}
        complete = not errors
        for candidates in (nodes, fallback):
            for candidate in candidates:
                try:
                    if self._reads_image(candidate, image):
                        readers[candidate.as_pointer()] = candidate
                except Exception:
                    complete = False
            if complete:
                break
        return tuple(readers.values()), complete

    def _require_readers(self, image, node):
        readers, complete = self._readers(image)
        if (not complete or node not in readers
                or any(reader.pg_bake_image != image for reader in readers)):
            raise RuntimeError("Could not inventory all Bake Image readers")
        return readers

    def _same_generation(self, entry):
        return entry["bake_generation"] == self.lifecycle_generation()

    @staticmethod
    def _same_operation(entry):
        return entry["bake_image"].get(BAKE_OPERATION) in entry["bake_operations"]

    def _require_owner(self, entry, reader, expected_image):
        current = self._same_generation(entry)
        if not bake_policy.reader_owned(
                current, current and reader.pg_bake_image == expected_image,
                current and self._same_operation(entry)):
            raise RuntimeError("Bake reader or Image was replaced during publication")

    def _require_original_readers(self, entry):
        """Never replay a saved Image over a changed set of readers."""
        if not self._same_generation(entry):
            raise RuntimeError("Bake publication was superseded")
        image = entry["bake_image"]
        readers, complete = self._readers(image)
        expected = ({entry["node_key"]} if entry["bake_created_image"] else
                    {reader.as_pointer() for reader, _, _ in entry["bake_reader_snapshots"]})
        current = {reader.as_pointer() for reader in readers if reader.pg_bake_image == image}
        if not bake_policy.restoration_allowed(
                self._same_generation(entry), self._same_operation(entry), complete,
                expected == current and len(readers) == len(current)):
            raise RuntimeError("Bake Image operation or reader inventory changed")
        return readers

    @staticmethod
    def _write_verified(entries):
        write_metadata(entries)
        if any(owner.get(key) != value for owner, key, value in entries):
            raise RuntimeError("Could not verify restored Bake metadata")

    def _verify_readers(self, entry, expected):
        image = entry["bake_image"]
        for reader in self._require_original_readers(entry):
            self._require_owner(entry, reader, image)
            selected, receipt = expected[reader.as_pointer()]
            if not bake_policy.reader_verified(
                    reader.get(BAKE_NODE_SIGNATURE) == receipt,
                    bool(reader.pg_use_bake) == selected, self.verify_reader(reader)):
                raise RuntimeError("Could not verify Bake reader receipt or output")
        self._require_original_readers(entry)

    @staticmethod
    def _invalidate_image(image):
        write_metadata(((image, BAKE_IMAGE_SCHEMA, None),))
        if image.get(BAKE_IMAGE_SCHEMA) is not None:
            raise RuntimeError("Bake Image validity could not be revoked")

    @staticmethod
    def _publish_metadata(image, entries):
        # A packed buffer alone never makes a partially replaced image valid.
        metadata = tuple(item for item in entries if item[1] != BAKE_IMAGE_SCHEMA)
        schema, = (item for item in entries if item[1] == BAKE_IMAGE_SCHEMA)
        write_metadata(metadata)
        image.update()
        packed_clean = image.packed_file is not None and not image.is_dirty
        verified = all(owner.get(key) == value for owner, key, value in metadata)
        if not bake_policy.publish_image_validity(packed_clean, verified):
            raise RuntimeError("Bake Image packing or metadata verification failed")
        write_metadata((schema,))
        if image.get(BAKE_IMAGE_SCHEMA) != schema[2]:
            raise RuntimeError("Bake Image schema publication failed")

    def _commit_metadata(self, entry, entries):
        # A failed metadata write can leave either of this transaction's
        # operation IDs installed. No third ID authorizes restoration.
        operation, = (value for _, key, value in entries if key == BAKE_OPERATION)
        entry["bake_operations"] = (*entry["bake_operations"], operation)
        self._publish_metadata(entry["bake_image"], entries)
        entry["bake_operations"] = (operation,)

    def _verify_image_snapshot(self, image, snapshot, size):
        if (image.packed_file is None or image.is_dirty or tuple(image.size) != size
                or image.colorspace_settings.name != snapshot.colorspace
                or image.alpha_mode != snapshot.alpha_mode
                or getattr(image, "use_half_precision", None) != snapshot.half_precision
                or any(owner.get(key) != value for owner, key, value in snapshot.metadata)):
            raise RuntimeError("Restored Bake Image changed during reader activation")

    def _restore_tracking(self, entry):
        node = entry["node"]
        pointer = entry["node_key"]
        baseline = entry["bake_binding"]
        if baseline is None:
            self.sources.forget(pointer)
        else:
            self.sources.bind_snapshot(pointer, baseline)
        if entry["bake_pending_invalidation"]:
            self.pending_invalidations.add(pointer)
        if bake_policy.restored_source_stale(
                None if baseline is None else self.sources.matches(baseline),
                pointer in self.pending_invalidations):
            self._persist_source_change(node)

    def _publish(self, entry, result, error):
        """Consume the bake publish effect inside the manager's admitted scope."""
        node = entry["node"]
        publish_failed = False
        try:
            if error is not None:
                raise error
            entry["bake_generation"] = self.lifecycle_generation()
            route = entry["route"]
            path = Path(result["path"]).resolve()
            if not path.is_relative_to(entry["root"].resolve()):
                raise RuntimeError("Bake artifact is outside its request directory")
            if not path.is_file():
                raise RuntimeError("Bake artifact is unavailable")
            width, height = int(result["width"]), int(result["height"])
            if min(width, height) < 1 or width * height * 16 > bake_routes.MAX_PIXEL_BYTES:
                raise RuntimeError("Bake artifact dimensions exceed the pixel budget")
            source = self.bpy.data.images.load(str(path), check_existing=False)
            created = False
            image = None
            source.colorspace_settings.name = "Non-Color"
            source.alpha_mode = "CHANNEL_PACKED"
            if tuple(source.size) != (width, height) or source.channels != 4 or not source.is_float:
                raise RuntimeError("Bake artifact is not the expected float RGBA image")
            values = np.empty(width * height * 4, dtype=np.float32)
            source.pixels.foreach_get(values)
            if not np.isfinite(values).all():
                raise RuntimeError("Bake artifact contains nonfinite pixels")
            image = node.pg_bake_image
            created = image is None
            if (not self._same_generation(entry)
                    or (None if created else source_key(image)) != entry["destination_key"]):
                raise RuntimeError("Bake destination changed during publication")
            if not created and (self._quarantined(image) or not bake_graph.image_allowed(node, image)):
                raise RuntimeError("Bake destination is not a managed float Image")
            if not created:
                readers = self._require_readers(image, node)
                entry["bake_reader_snapshots"] = tuple(
                    (reader, bool(reader.pg_use_bake), reader.get(BAKE_NODE_SIGNATURE))
                    for reader in readers
                )
            entry["bake_binding"] = self.sources.bindings.get(entry["node_key"])
            entry["bake_pending_invalidation"] = entry["node_key"] in self.pending_invalidations
            entry["bake_receipt_snapshot"] = tuple(
                (node, key, node.get(key)) for key in (BAKE_NODE_SIGNATURE, BAKE_CONTEXT)
            )
            if created:
                image = self.bpy.data.images.new(
                    "Perceptual Grade Bake", width, height, alpha=True, float_buffer=True,
                )
            entry["bake_image"] = image
            entry["bake_created_image"] = created
            entry["bake_operations"] = (image.get(BAKE_OPERATION),)
            if created:
                entry["destination_key"] = source_key(image)
            if not created:
                for reader, selected, _receipt in entry["bake_reader_snapshots"]:
                    if selected:
                        self._require_owner(entry, reader, image)
                        self.set_mode(reader, False, admitted=True)
                self._require_original_readers(entry)
            metadata = self._image_metadata(image, route, result)
            entry["bake_old_size"] = tuple(image.size)
            entry["bake_snapshot"] = None if created else ImageSnapshot.capture(image, metadata)
            if not created:
                self._invalidate_image(image)
            # Changing interpretation can reload the packed buffer at its old size.
            if image.colorspace_settings.name != "Non-Color":
                image.colorspace_settings.name = "Non-Color"
            if image.alpha_mode != "CHANNEL_PACKED":
                image.alpha_mode = "CHANNEL_PACKED"
            if getattr(image, "use_half_precision", False):
                image.use_half_precision = False
            if tuple(image.size) != (width, height):
                image.scale(width, height)
            image.pixels.foreach_set(values)
            image.update()
            image.pack()
            self._require_owner(entry, node, None if created else image)
            self._commit_metadata(entry, metadata)
            if created:
                self._require_owner(entry, node, None)
                self._set_image(node, image)
            self._require_original_readers(entry)
        except Exception:
            publish_failed = True
            raise
        finally:
            if "source" in locals() and source is not None:
                try:
                    self.bpy.data.images.remove(source, do_unlink=True)
                except Exception:
                    if not publish_failed:
                        raise

    def _activate(self, entry, _result):
        node = entry["node"]
        route = entry["route"]
        image = getattr(node, "pg_bake_image", None)
        if (image is None or image != entry["bake_image"]
                or image.get(BAKE_SIGNATURE) != route["receipt_signature"]):
            raise RuntimeError("Bake Image changed before activation")
        self._require_original_readers(entry)
        if self.wrapper(node) is None:
            self.ensure_wrapper(node)
        self._require_owner(entry, node, image)
        context = json.dumps(self._context(route), separators=(",", ":"))
        self._write_verified(((node, BAKE_CONTEXT, context),))
        backend = bake_routes.backend_signature(route)
        self.write_receipt(node, route["receipt_signature"], backend)
        entry["bake_pending_invalidation"] |= entry["node_key"] in self.pending_invalidations
        self._remember_observation(node)
        self._require_owner(entry, node, image)
        self.set_mode(node, True, admitted=True)
        self._write_verified(((node, BAKE_ERROR, None),))
        self._tag_readers(entry, changed=True)
        expected = {entry["node_key"]: (True, BakeReceipt(route["receipt_signature"], backend).encode())}
        for reader, selected, _receipt in entry.get("bake_reader_snapshots", ()):
            if reader != node:
                self._require_owner(entry, reader, image)
                expected[reader.as_pointer()] = selected, reader.get(BAKE_NODE_SIGNATURE)
                if selected:
                    self.set_mode(reader, True, admitted=True)
        self.ensure_timer()
        self._verify_readers(entry, expected)
        if node.get(BAKE_CONTEXT) != context or not self.image_valid(node):
            raise RuntimeError("Bake output could not be activated")

    def _tag_readers(self, entry, *, changed):
        image = entry["bake_image"]
        readers = self._require_original_readers(entry)
        if changed:
            self.mark_sources((image,))
        for reader in readers:
            self._require_owner(entry, reader, image)
            if changed and reader != entry["node"]:
                self._persist_source_change(reader)
            self.synchronize_output(reader, use_bake=reader.pg_use_bake)
            reader.id_data.update_tag()
            if reader.node_tree is not None:
                reader.node_tree.update_tag()

    def _rollback(self, entry, _result, _error):
        """Restore once within the original admission and acknowledge success."""
        image = entry.get("bake_image")
        if image is None:
            return True
        if not self._same_generation(entry) or not self._same_operation(entry):
            raise RuntimeError("Bake Image operation was superseded")
        node = entry["node"]
        if entry["bake_created_image"]:
            # A new image can acquire another reader before activation fails.
            # Revoke its durable validity even if it cannot be removed.
            self._invalidate_image(image)
            if node.pg_bake_image == image:
                self._require_owner(entry, node, image)
                self._set_image(node, None)
                self._require_owner(entry, node, None)
                self.set_mode(node, False, admitted=True)
                self._require_owner(entry, node, None)
                self._write_verified(entry["bake_receipt_snapshot"])
                self._restore_tracking(entry)
            readers, complete = self._readers(image)
            if not bake_policy.restoration_allowed(
                    self._same_generation(entry), self._same_operation(entry),
                    complete, not readers):
                raise RuntimeError("Could not release all readers of the failed Bake Image")
            if image.users == 0:
                self.bpy.data.images.remove(image, do_unlink=True)
            return True

        self._require_original_readers(entry)
        snapshot = entry.get("bake_snapshot")
        if snapshot is not None:
            self._invalidate_image(image)
            snapshot.restore_properties(image)
            old_size = entry["bake_old_size"]
            if tuple(image.size) != old_size:
                image.scale(*old_size)
            self._require_original_readers(entry)
            image.pixels.foreach_set(snapshot.pixels)
            image.update()
            image.pack()
            self._require_original_readers(entry)
            self._commit_metadata(entry, snapshot.metadata)
        self._require_owner(entry, node, image)
        self._write_verified(entry["bake_receipt_snapshot"])
        expected = {}
        for reader, selected, receipt in entry["bake_reader_snapshots"]:
            self._require_owner(entry, reader, image)
            if reader != node:
                self._write_verified(((reader, BAKE_NODE_SIGNATURE, receipt),))
            expected[reader.as_pointer()] = selected, receipt
        self._require_owner(entry, node, image)
        self._restore_tracking(entry)
        # Restoration may have marked the previous receipt as invalidated.
        expected[entry["node_key"]] = expected[entry["node_key"]][0], node.get(BAKE_NODE_SIGNATURE)
        if snapshot is not None:
            self._tag_readers(entry, changed=False)
        for reader, selected, _receipt in entry["bake_reader_snapshots"]:
            self._require_owner(entry, reader, image)
            self.set_mode(reader, selected, admitted=True)
        self._verify_readers(entry, expected)
        if any(owner.get(key) != value for owner, key, value in entry["bake_receipt_snapshot"]
               if key == BAKE_CONTEXT):
            raise RuntimeError("Restored Bake context changed during reader activation")
        if snapshot is not None:
            self._verify_image_snapshot(image, snapshot, old_size)
        return True

    @staticmethod
    def _image_invalid(image):
        try:
            return image.get(BAKE_IMAGE_SCHEMA) is None
        except ReferenceError:
            return True
        except Exception:
            return False

    def _contain(self, entry, error):
        """Revoke validity and verify every live reader after protective writes."""
        image = entry["bake_image"]
        if not self._same_generation(entry):
            return False, False, False
        try:
            if self._same_operation(entry):
                self._invalidate_image(image)
        except Exception:
            # A failed revocation must not suppress independent reader protection.
            pass
        previous = (reader for reader, _, _ in entry.get("bake_reader_snapshots", ()))
        readers, complete = self._readers(image, fallback=(entry["node"], *previous))
        blocked = True
        for reader in readers:
            try:
                if not self._same_generation(entry):
                    return False, False, False
                if not self._reads_image(reader, image):
                    continue
                failures = self.block_nodes((reader,), error)
                if failures is None or failures:
                    blocked = False
            except Exception:
                blocked = False
        # A callback may have attached a new reader, revived an earlier one,
        # or republished the schema while protecting a different reader.
        current, final_complete = self._readers(image)
        try:
            verified = all(self.verify_blocked(reader) for reader in current)
        except Exception:
            verified = False
        return (
            self._image_invalid(image), complete and final_complete,
            bake_policy.containment_verified(blocked, self._same_generation(entry), verified),
        )

    def tick(self):
        manager = self.manager
        if manager is None:
            return None
        keep_observing = False
        reconcile_failed = False
        try:
            pending = manager.poll()
        except Exception as error:
            print("Perceptual Grade Bake failed:", error)
            pending = bool(manager.jobs or manager.queue or manager.active
                           or manager.publication_queue)
        try:
            targets = {node.as_pointer(): node for node in self.nodes()
                       if bake_routes.is_bake_target(node)}
            self.pending_reconciliations.intersection_update(targets)
            receipt_keys = {pointer for pointer, node in targets.items()
                            if self.receipt_signature(node) is not None}
            keep_observing = bool(receipt_keys)
            tracked_nodes = tuple(
                node for pointer, node in targets.items()
                if (pointer in receipt_keys or pointer in manager.jobs
                    or pointer in self.pending_reconciliations)
            )
            if tracked_nodes or self.pending_invalidations:
                self.reconcile(tracked_nodes, inventory=targets)
        except Exception as error:
            print("Perceptual Grade Bake reconciliation failed:", error)
            reconcile_failed = True
        try:
            for key in tuple(self.sources.bindings):
                if isinstance(key, tuple) and key[1] not in manager.jobs:
                    self.sources.forget(key)
        except Exception as error:
            print("Perceptual Grade Bake source cleanup failed:", error)
            reconcile_failed = True
        if (pending or reconcile_failed
                or self.pending_reconciliations or self.pending_invalidations):
            return 0.02
        return 0.5 if keep_observing else None

    def _report_failure(self, entry, error):
        try:
            node = entry["node"]
            node[BAKE_ERROR] = str(error)
        except (AttributeError, ReferenceError, RuntimeError):
            return

    def current_signature(self, node, route, *, upstream_grades=None):
        key = ("request", node.as_pointer())
        baseline = route["source_revisions"]
        if self.sources.bindings.get(key) != baseline or not self.sources.matches(baseline):
            return None
        dependencies = []
        current = bake_routes.observe(
            node, route, dependencies=dependencies, upstream_grades=upstream_grades,
            call_site="bake_current_signature",
        )["route"]
        if (current is None or self.sources.bindings.get(key) != baseline
                or self.sources.changed(key, dependencies)):
            return None
        return current["request_signature"]

    def _observe_snapshot(self, node, route, *, prepare=False):
        # Resolve the actual readers again. The same route digest can be
        # produced by new Blender nodes with the same name and settings.
        upstream = []
        signature = self.current_signature(node, route, upstream_grades=upstream)
        if signature != route["request_signature"]:
            return None, False
        operation = self.prepare_kernels if prepare else self.verify_kernels
        return signature, operation(node, upstream)

    def _remember_observation(self, node):
        dependencies = []
        bake_routes.preview(node, self.stored_context(node), dependencies=dependencies)
        self.sources.bind(node.as_pointer(), dependencies)
        self.pending_invalidations.discard(node.as_pointer())

    def observed_signature(self, node, context, *, track_sources=False):
        dependencies = []
        observation = bake_routes.observe(
            node, context, dependencies=dependencies,
            call_site="bake_observed_signature",
        )
        route = observation["route"]
        if route is None:
            return None
        if track_sources:
            pointer = node.as_pointer()
            if self.sources.source_changed(
                    pointer, dependencies,
                    same_route=route["receipt_signature"] == self.receipt_signature(node)):
                self._persist_source_change(node)
                self.sources.bind(pointer, dependencies)
            elif pointer not in self.sources.bindings:
                self.sources.bind(pointer, dependencies)
        return route["receipt_signature"]

    def _route(self, node, context, dependencies, upstream_grades):
        context = context or self.stored_context(node)
        route = bake_routes.describe(node, context, dependencies=dependencies,
                                     upstream_grades=upstream_grades)
        if route.get("width") is None or route.get("height") is None:
            route["width"] = int(node.pg_bake_width)
            route["height"] = int(node.pg_bake_height)
        route["source_revisions"] = self.sources.snapshot(dependencies)
        return route

    def _context(self, route):
        return {key: route[key] for key in (
            "scene", "owner_kind", "owner_name", "group_path", "object_name",
            "scene_key", "owner_key", "object_key", "root_key", "effect_name",
        ) if key in route}

    def stored_context(self, node):
        value = node.get(BAKE_CONTEXT)
        if not value:
            return None
        try:
            context = json.loads(value)
            if isinstance(context, dict):
                context["group_path"] = tuple(context.get("group_path") or ())
                return context
        except (TypeError, ValueError):
            return None
        return None

    def request(self, node, context):
        if self.manager is None:
            raise RuntimeError("Bake manager is unavailable")
        if self._quarantined(node.pg_bake_image):
            raise RuntimeError("Bake Image recovery is incomplete")
        pointer = node.as_pointer()
        if pointer in self.manager.jobs:
            raise RuntimeError("This node already has a Bake request")
        generation = self.lifecycle_generation()
        destination = node.pg_bake_image

        def observe(owner, accepted):
            if generation != self.lifecycle_generation():
                return None
            entry = self.manager.jobs.get(pointer)
            if entry is None or entry["route"] is not accepted:
                return None
            signature = self.current_signature(owner, accepted)
            if generation != self.lifecycle_generation() or self.manager.jobs.get(pointer) is not entry:
                return None
            image = owner.pg_bake_image
            if (None if image is None else source_key(image)) != entry["destination_key"]:
                return None
            return signature

        def inspect(owner, accepted, *, prepare=False):
            if generation != self.lifecycle_generation() or owner.pg_bake_image != destination:
                return None, False
            result = self._observe_snapshot(owner, accepted, prepare=prepare)
            if generation != self.lifecycle_generation() or owner.pg_bake_image != destination:
                return None, False
            return result

        dependencies = []
        upstream_grades = []
        with self.gate().commit():
            if self.scheduler is None:
                self.reconcile()
            route = self._route(node, context, dependencies, upstream_grades)
        # Scheduler-owned requests defer Grade preparation and snapshotting to
        # the admitted Bake task. Legacy callers retain synchronous validation.
        if self.scheduler is None:
            self.prepare_kernels(node, upstream_grades)
        with self.gate().commit():
            if generation != self.lifecycle_generation() or node.pg_bake_image != destination:
                raise RuntimeError("Bake owner changed during admission")
            if self.wrapper(node) is None:
                self.ensure_wrapper(node)
            write_metadata(((node, BAKE_ERROR, None),))
            request_key = ("request", pointer)
            self.sources.bind_snapshot(request_key, route["source_revisions"])
            try:
                self.manager.request(
                    node, route, self._publish, observe,
                    snapshot_observation=inspect,
                    destination_key=None if destination is None else source_key(destination),
                    activate_callback=self._activate,
                    rollback_callback=self._rollback,
                    contain_callback=self._contain,
                    failure_callback=self._report_failure,
                    publication_context=self.gate().commit,
                    prepare_kernels=lambda owner, accepted: inspect(owner, accepted, prepare=True)[1],
                    defer_snapshot=self.scheduler is not None,
                )
            except BaseException:
                if pointer not in self.manager.jobs:
                    self.sources.forget(request_key)
                raise
        self.ensure_timer()

    def image_changed(self, node, _context):
        pointer = node.as_pointer()
        if pointer in self.mode_updates or pointer in self.image_updates:
            return
        self.set_mode(node, False)
        self.sources.forget(pointer)
        self.pending_invalidations.discard(pointer)
        self.write_receipt(node, None)
        image = getattr(node, "pg_bake_image", None)
        if image is not None and self.image_valid(node):
            try:
                observation = bake_routes.observe(
                    node, self.stored_context(node), call_site="bake_image_changed",
                )
                route = observation.get("route")
                effects = bake_policy.binding_policy(
                    None if route is None else route.get("receipt_signature"),
                    self.image_valid(node),
                    route is not None and (route.get("domain") == "UV")
                    == (image.get(BAKE_DOMAIN) == "UV"),
                )
                if effects.receipt_signature is not None:
                    self.write_receipt(node, effects.receipt_signature,
                                        bake_routes.backend_signature(route))
                    node[BAKE_CONTEXT] = json.dumps(self._context(route), separators=(",", ":"))
                    self._remember_observation(node)
            except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                pass
        if self.manager is not None:
            self.manager.invalidate(node, None)

    def toggle_available(self, node, _context=None):
        return bake_policy.bake_toggle_available(
            self.image_valid(node),
            self.live_error(node),
        )

    def warning(self, node, observation):
        if not self.image_valid(node):
            return None
        receipt = BakeReceipt.decode(node.get(BAKE_NODE_SIGNATURE))
        if receipt is None:
            return "status.bake_stale_unverified"
        if receipt.source_invalidated or node.as_pointer() in self.pending_invalidations:
            return "status.bake_stale_source"
        route = observation["route"]
        if route is None:
            return "status.bake_stale_route"
        image = node.pg_bake_image
        if (route.get("canvas_size") is not None
                and tuple(image.size) != tuple(route["canvas_size"])):
            return "status.bake_stale_canvas_size"
        if route["receipt_signature"] == receipt.signature:
            return None
        if (receipt.backend_signature is not None
                and receipt.backend_signature != bake_routes.backend_signature(route)):
            return "status.bake_stale_engine"
        return "status.bake_stale_inputs"

    def use_changed(self, node, _context):
        if node.as_pointer() in self.mode_updates:
            return
        try:
            if node.pg_use_bake:
                if not self.toggle_available(node):
                    raise RuntimeError("Bound Bake Image is unavailable or Grade output has failed")
                self.set_mode(node, True)
                self.ensure_timer()
            else:
                self.set_mode(node, False)
        except Exception as error:
            node[BAKE_ERROR] = str(error)
            self.set_mode(node, False)

    def dimension_changed(self, node, _context):
        if node.as_pointer() in self.mode_updates:
            return
        if self.manager is not None:
            try:
                self.manager.invalidate(node, None)
            except Exception:
                self.set_mode(node, False)
        if (getattr(node, "pg_use_bake", False)
                or self.receipt_signature(node) is not None):
            if self.scheduler is None:
                self.reconcile((node,))
            else:
                self.queue_reconcile((node,))
        self.ensure_timer()

    def invalidate(self, node):
        if not bake_routes.is_bake_target(node):
            return
        if (not getattr(node, "pg_use_bake", False)
                and self.receipt_signature(node) is None
                and (self.manager is None
                     or node.as_pointer() not in self.manager.jobs)
                and node.as_pointer() not in self.pending_reconciliations):
            return
        if self.scheduler is None:
            self.reconcile((node,))
        else:
            self.queue_reconcile((node,))

    def mark_sources(self, dependencies, *, complete=True):
        affected = self.sources.invalidate(dependencies, complete=complete)
        self.pending_invalidations.update(key for key in affected if isinstance(key, int))
        if affected:
            self.ensure_timer()
        return {key[1] if isinstance(key, tuple) else key for key in affected}

    def _persist_source_change(self, node):
        receipt = BakeReceipt.decode(node.get(BAKE_NODE_SIGNATURE))
        if bake_policy.persist_source_invalidation(
                receipt is not None, receipt is not None and not receipt.source_invalidated):
            self.write_receipt(node, receipt.signature, receipt.backend_signature, True)

    def invalidate_source(self, image):
        """Notify the add-on after a script changes an Image's pixel buffer."""
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Bake source invalidation requires Blender's main thread")
        if not isinstance(image, self.bpy.types.Image):
            raise TypeError("Bake source invalidation requires a Blender Image")
        affected = self.mark_sources((image,))
        if affected:
            nodes = tuple(node for node in self.nodes()
                          if node.as_pointer() in affected)
            for node in nodes:
                self._persist_source_change(node)
                self.sources.forget(node.as_pointer())
            self.pending_invalidations.difference_update(affected)
            if self.scheduler is None:
                self.reconcile(nodes)
            else:
                self.queue_reconcile(nodes)
        return len(affected)

    def reconcile(self, nodes=None, *, inventory=None):
        gate = self.gate()
        if gate is None:
            return
        candidates = tuple(self.nodes()) if nodes is None else tuple(nodes)
        try:
            with gate.graph_commit():
                self.reconcile_in_scope(candidates, inventory=inventory)
        except PublicationDeferred:
            self.pending_reconciliations.update(
                node.as_pointer() for node in candidates
                if bake_routes.is_bake_target(node)
            )
            self.ensure_timer()

    def queue_reconcile(self, nodes):
        if self.scheduler is None:
            return self.reconcile(nodes)
        self.pending_reconciliations.update(
            node.as_pointer() for node in nodes if bake_routes.is_bake_target(node)
        )
        self.ensure_timer()

    def flush_source_invalidations(self):
        """Persist pending provenance before Blender serializes receipts."""
        if not self.pending_invalidations:
            return
        inventory = {node.as_pointer(): node for node in self.nodes()
                     if bake_routes.is_bake_target(node)}
        for pointer in tuple(self.pending_invalidations):
            node = inventory.get(pointer)
            if node is not None:
                self._persist_source_change(node)
                self.sources.forget(pointer)
                self.pending_reconciliations.add(pointer)
            self.pending_invalidations.discard(pointer)
        self.ensure_timer()

    def reconcile_in_scope(self, nodes, *, inventory=None, scoped=False,
                           retry_errors=False):
        selected = {node.as_pointer(): node for node in nodes
                    if bake_routes.is_bake_target(node)}
        if self.pending_invalidations:
            if scoped:
                inventory = selected
                pending = tuple(self.pending_invalidations & selected.keys())
            else:
                pending = tuple(self.pending_invalidations)
            if inventory is None:
                inventory = {node.as_pointer(): node for node in self.nodes()
                             if bake_routes.is_bake_target(node)}
            for pointer in pending:
                node = inventory.get(pointer)
                if node is not None:
                    self._persist_source_change(node)
                    self.sources.forget(pointer)
                    selected[pointer] = node
                self.pending_invalidations.discard(pointer)

        for pointer, node in selected.items():
            # Consume only the work this pass observed. A native callback may
            # request another turn for the same pointer during synchronization.
            self.pending_reconciliations.discard(pointer)
            using_bake = bool(node.pg_use_bake)
            job = None if self.manager is None else self.manager.jobs.get(pointer)
            has_receipt = self.receipt_signature(node) is not None
            if has_receipt:
                self.observed_signature(node, self.stored_context(node), track_sources=True)
            if job is not None:
                self.manager.invalidate(node, self.manager._resolve_signature(job))
            try:
                if not (using_bake or job is not None or has_receipt):
                    self.synchronize_output(node, use_bake=False)
                else:
                    output = bake_policy.output_policy(
                        using_bake, self.image_valid(node), self.live_error(node),
                    )
                    enabled = output.mode == "baked"
                    if enabled != using_bake:
                        self.set_mode(node, enabled, reconcile=False)
                    if output.mode == "error":
                        node[BAKE_ERROR] = output.error
                        self.fail_output(node, output.error)
                    else:
                        self.synchronize_output(node, use_bake=enabled)
            except PublicationDeferred:
                self.pending_reconciliations.add(pointer)
                raise
            except Exception as error:
                if retry_errors:
                    raise
                self.fail_output(node, str(error))
