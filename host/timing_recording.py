"""Blender controls and host callbacks for Grade timing recordings."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
from time import monotonic_ns, perf_counter_ns
from traceback import format_exc

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, StringProperty
import gpu

from .. import localization
from ..features.vectorscope import editor, ui as scope_ui
from ..runtime import timing_recording
from ..runtime import compositor_probe
from ..runtime.publication import PublicationDeferred
from ..policy import compositor_probe as probe_policy
from ..runtime.compositor_effects import compositor_occurrences


_grade = None
_pending = None
_draw_handle = None
_restore_observers = ()
_callbacks = None
_probe_controller = None


def _shader_editor(context):
    return (context.area is not None and context.area.type == "NODE_EDITOR"
            and context.space_data.tree_type == "ShaderNodeTree")


def _compositor_editor(context):
    return (context.area is not None and context.area.type == "NODE_EDITOR"
            and context.space_data.tree_type == "CompositorNodeTree")


def _selected_grade(context):
    shader = _shader_editor(context)
    compositor = _compositor_editor(context)
    if (_grade is None or not (shader or compositor)
            or _grade._lifecycle.reset_pending):
        return None
    node = editor.selected(context.space_data)
    if (not _grade._is_grade_node(node) or node.mute
            or shader and getattr(node, "pg_use_bake", False)
            or _grade._is_shared_grade_node(node) and node.pg_grade is None
            or compositor and node.id_data.bl_idname != "CompositorNodeTree"):
        return None
    return node


def _viewport_draw(recording, binding):
    context = bpy.context
    if timing_recording.active() is not recording:
        return
    if (context.window is not None and context.area is not None and context.region is not None
            and (context.window.as_pointer(), context.area.as_pointer(), context.region.as_pointer())
            == binding):
        shading = context.space_data.shading.type
        if shading in {"MATERIAL", "RENDERED"}:
            recording.viewport_draw(width=context.region.width, height=context.region.height,
                                    shading=shading)


def _environment(context, area, region):
    cpu_count = os.cpu_count()
    if hasattr(os, "sched_getaffinity"):
        cpu_count = len(os.sched_getaffinity(0))
    return {
        "blender_version": bpy.app.version_string,
        "blender_build": bpy.app.build_hash.decode("ascii", errors="replace"),
        "os": platform.system(), "architecture": platform.machine(), "logical_cpus": cpu_count,
        "gpu_backend": gpu.platform.backend_type_get(), "gpu_vendor": gpu.platform.vendor_get(),
        "gpu_renderer": gpu.platform.renderer_get(), "gpu_version": gpu.platform.version_get(),
        "viewport": {"width": region.width, "height": region.height,
                     "shading": area.spaces.active.shading.type},
        "ui_scale": context.preferences.system.ui_scale,
        "render_engine": context.scene.render.engine,
        "working_space": _grade._working_space(),
    }


def _compositor_environment(context):
    cpu_count = os.cpu_count()
    if hasattr(os, "sched_getaffinity"):
        cpu_count = len(os.sched_getaffinity(0))
    scene = context.scene
    render = scene.render
    return {
        "blender_version": bpy.app.version_string,
        "blender_build": bpy.app.build_hash.decode("ascii", errors="replace"),
        "os": platform.system(), "architecture": platform.machine(), "logical_cpus": cpu_count,
        "gpu_backend": gpu.platform.backend_type_get(), "gpu_vendor": gpu.platform.vendor_get(),
        "gpu_renderer": gpu.platform.renderer_get(), "gpu_version": gpu.platform.version_get(),
        "node_editor": {"width": context.area.width, "height": context.area.height,
                        "show_backdrop": bool(context.space_data.show_backdrop)},
        "ui_scale": context.preferences.system.ui_scale,
        **_compositor_render_state(scene),
        "frame_range": {
            "start": scene.frame_start, "end": scene.frame_end,
            "use_preview_range": bool(scene.use_preview_range),
            "preview_start": scene.frame_preview_start,
            "preview_end": scene.frame_preview_end,
        },
        "working_space": _grade._working_space(),
    }


def _compositor_render_state(scene):
    render = scene.render
    return {
        "render_engine": render.engine,
        "compositor_device": getattr(render, "compositor_device", None),
        "compositor_precision": getattr(render, "compositor_precision", None),
        "use_compositing": bool(getattr(render, "use_compositing", True)),
        "resolution": {"width": render.resolution_x, "height": render.resolution_y,
                       "percentage": render.resolution_percentage},
        "frame_rate": {"fps": render.fps, "fps_base": render.fps_base},
    }


def _compositor_bake_state(node):
    tree = getattr(node, "node_tree", None)
    wrapper = _grade._bake_wrapper(node)
    image = getattr(node, "pg_bake_image", None)
    selector = (_grade.bake_graph.marked(wrapper, _grade.bake_graph.SELECTOR)
                if wrapper is not None else None)
    reader = (_grade.bake_graph.marked(wrapper, _grade.bake_graph.READER)
              if wrapper is not None else None)
    switch = selector.inputs.get("Switch") if selector is not None else None
    return {
        "bake_supported": (_grade._is_shared_grade_node(node)
                            or _grade._is_stack_node(node)),
        "use_bake": bool(getattr(node, "pg_use_bake", False)),
        "bake_image_valid": _grade._bake.image_valid(node),
        "bake_image_size": (tuple(int(value) for value in image.size)
                            if image is not None else None),
        "wrapper_present": wrapper is not None,
        "node_tree_present": tree is not None,
        "wrapper_switch_on": (bool(switch.default_value)
                               if switch is not None else None),
        "wrapper_reader_matches_bake_image": (reader.image == image
                                                if reader is not None else None),
        "bake_image_name": getattr(image, "name", None),
        "bake_image_filepath": getattr(image, "filepath_raw", None),
        "bake_image_metadata": (None if image is None else {
            key: image.get(key)
            for key in (
                "_pg_bake_schema", "_pg_bake_domain",
                "_pg_bake_operation", "_pg_bake_width",
                "_pg_bake_height", "_pg_bake_signature",
                "_pg_bake_source_verification",
            ) if image.get(key) is not None
        }),
    }


def _image_snapshot(image):
    if image is None:
        return None
    packed = getattr(image, "packed_file", None)
    return {
        "name": image.name,
        "filepath": getattr(image, "filepath_raw", None),
        "source": getattr(image, "source", None),
        "size": tuple(int(value) for value in image.size),
        "channels": getattr(image, "channels", None),
        "is_float": bool(getattr(image, "is_float", False)),
        "is_dirty": bool(getattr(image, "is_dirty", False)),
        "packed": packed is not None,
        "colorspace": getattr(getattr(image, "colorspace_settings", None), "name", None),
        "alpha_mode": getattr(image, "alpha_mode", None),
        "frame_duration": getattr(image, "frame_duration", None),
        "frame_start": getattr(image, "frame_start", None),
        "frame_offset": getattr(image, "frame_offset", None),
        "use_auto_refresh": getattr(image, "use_auto_refresh", None),
        "bake_metadata": {
            key: image.get(key)
            for key in (
                "_pg_bake_schema", "_pg_bake_domain",
                "_pg_bake_operation", "_pg_bake_width",
                "_pg_bake_height", "_pg_bake_signature",
                "_pg_bake_source_verification",
            ) if image.get(key) is not None
        },
    }


def _tree_snapshot(tree, path, visited):
    pointer = tree.as_pointer()
    if pointer in visited:
        return {"path": path, "name": tree.name, "cycle": True}
    visited.add(pointer)

    def socket_value(socket):
        value = getattr(socket, "default_value", None)
        if isinstance(value, (bool, int, float, str)) or value is None:
            return value
        try:
            return [float(component) for component in value]
        except (TypeError, ValueError):
            return str(value)

    def node_value(node, name):
        value = getattr(node, name, None)
        if isinstance(value, (bool, int, float, str)) or value is None:
            return value
        if hasattr(value, "name"):
            return value.name
        try:
            return [float(component) for component in value]
        except (TypeError, ValueError):
            return str(value)

    nodes = []
    for node in tree.nodes:
        item = {
            "name": node.name,
            "label": node.label,
            "type": node.bl_idname,
            "mute": bool(getattr(node, "mute", False)),
            "hide": bool(getattr(node, "hide", False)),
            "enabled": getattr(node, "enabled", None),
            "dimensions": [float(value) for value in getattr(node, "dimensions", ())],
            "inputs": {
                socket.name: socket_value(socket)
                for socket in node.inputs if hasattr(socket, "default_value")
            },
            "settings": {
                name: node_value(node, name)
                for name in (
                    "operation", "blend_type", "interpolation", "extension",
                    "projection", "filter_type", "use_alpha", "use_clamp",
                    "precision", "factor_mode", "data_type", "mode",
                ) if hasattr(node, name)
            },
        }
        for marker in (
                _grade.bake_graph.WRAPPER, _grade.bake_graph.LIVE,
                _grade.bake_graph.READER, _grade.bake_graph.SELECTOR):
            value = node.get(marker)
            if value is not None:
                item["bake_role"] = {"marker": marker, "value": value}
                break
        image = getattr(node, "image", None)
        if image is not None:
            item["image"] = _image_snapshot(image)
        group = getattr(node, "node_tree", None)
        if group is not None:
            item["group"] = _tree_snapshot(group, f"{path}/{node.name}", visited)
        nodes.append(item)
    links = sorted((
        link.from_node.name, link.from_socket.name,
        link.to_node.name, link.to_socket.name,
    ) for link in tree.links if link.is_valid and not link.is_muted)
    visited.remove(pointer)
    return {
        "path": path,
        "name": tree.name,
        "type": tree.bl_idname,
        "active_output": next((node.name for node in tree.nodes
                                if getattr(node, "is_active_output", False)), None),
        "nodes": nodes,
        "links": links,
    }


def _compositor_graph_snapshot(scene, *, mode="preview"):
    trees = []
    for effect, root in compositor_occurrences(scene, mode=mode):
        tree = _tree_snapshot(root, effect.name if effect is not None else "scene", set())
        if effect is not None:
            tree["effect"] = {
                "name": effect.name,
                "enabled_for_preview": getattr(effect, "enable_for_preview", None),
                "enabled_for_render": getattr(effect, "enable_for_render", None),
            }
        trees.append(tree)
    encoded = json.dumps(trees, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {"graph_hash": hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
            "trees": trees}


def _compositor_graph_ids(scene, *, mode=None):
    trees = set()
    images = set()

    def visit(tree):
        if tree is None:
            return
        pointer = tree.as_pointer()
        if pointer in trees:
            return
        trees.add(pointer)
        for node in tree.nodes:
            image = getattr(node, "image", None)
            if image is not None:
                images.add(image.as_pointer())
            visit(getattr(node, "node_tree", None))

    for _effect, root in compositor_occurrences(scene, mode=mode):
        visit(root)
    return trees, images


class _CompositorBranchProbe:
    QUIET_INTERVAL_NS = 250_000_000

    def __init__(self, context, node, recording):
        self.window = context.window
        self.area = context.area
        self.region = next((region for region in context.area.regions
                            if region.type == "WINDOW"), None)
        self.scene = context.scene
        self.node = node
        self.recording = recording
        self.state = probe_policy.new()
        self.original_frame = int(self.scene.frame_current)
        self.original_subframe = float(self.scene.frame_subframe)
        self.original_range = (
            int(self.scene.frame_start), int(self.scene.frame_end),
            bool(self.scene.use_preview_range), int(self.scene.frame_preview_start),
            int(self.scene.frame_preview_end),
        )
        self.original_use_bake = bool(node.pg_use_bake)
        self.wrapper = _grade._bake_wrapper(node)
        self.selector = _grade.bake_graph.marked(self.wrapper, _grade.bake_graph.SELECTOR)
        self.live = _grade.bake_graph.marked(self.wrapper, _grade.bake_graph.LIVE)
        self.reader = _grade.bake_graph.marked(self.wrapper, _grade.bake_graph.READER)
        self.tree = self.wrapper
        self.off_socket = self.selector.inputs["Off"]
        self.on_socket = self.selector.inputs["On"]
        self.live_socket = self.live.outputs["Color"]
        self.reader_socket = self.reader.outputs["Image"]
        self.branch_links = (
            (self.live_socket, self.off_socket),
            (self.reader_socket, self.on_socket),
        )
        self.original_links = tuple(
            (source, target) for source, target in self.branch_links
            if any(link.from_socket == source and link.to_socket == target
                   for link in self.tree.links)
        )
        # The recording can lag the requested phase until link reset is admitted.
        self.current_phase_index = None
        self.current_graph_hash = None
        self.wrapper_lease = None
        self.wait_started_ns = 0
        self.playback_requested = False
        self.finished = False
        self._effects = []
        self.timer = self.tick

    @property
    def current_phase(self):
        index = self.current_phase_index
        return None if index is None else compositor_probe.phase(index)

    def start(self):
        self._transition("start")
        # A blocked load_pre must keep a consumer for post-load cleanup.
        _callbacks.ensure_timer("timing_recording", self.timer, first_interval=0.05,
                                persistent=True)

    def frame_context(self, scene):
        phase = self.current_phase
        if phase is None or scene.as_pointer() != self.scene.as_pointer():
            return {}
        frame_index = int(scene.frame_current) - self.original_frame + 1
        return {
            "probe_phase_id": self.current_phase_index + 1,
            "probe_condition": phase["condition"],
            "probe_pass": phase["pass_index"],
            "probe_sample_index": max(0, min(frame_index, compositor_probe.FRAMES_PER_PHASE)),
            "probe_warmup_frames": compositor_probe.WARMUP_FRAMES,
            "probe_measured_frames": compositor_probe.MEASURED_FRAMES,
            "probe_use_bake": phase["use_bake"],
            "probe_disconnected_branch": phase["disconnect_branch"],
        }

    def _transition(self, name, **facts):
        self.state, effect = probe_policy.step(self.state, probe_policy.Event(name, **facts))
        if name in {"cancel", "failure", "displaced", "retry_finalize"}:
            self._effects.clear()
        if effect.action is not None:
            self._effects.append(effect.action)

    def _scene_displaced(self):
        try:
            return not self.recording.matches_scene(self.scene.as_pointer())
        except ReferenceError:
            return True

    def _wrapper_displaced(self):
        try:
            return (not self.recording.matches_node(self.node.as_pointer())
                    or self.node.node_tree != self.wrapper)
        except ReferenceError:
            return True

    def after_lifecycle_change(self, *, replaced_file=False):
        if self.state.status in {"complete", "displaced"}:
            self._transition("retry_finalize")
        elif replaced_file or self._scene_displaced():
            # A successful load replaces all Main data. Do not inspect the old RNA.
            self._transition("displaced", displaced=True, reason=self.state.reason)
        else:
            # Failed loads and in-place undo may preserve the original scene.
            # Its frame and range still require a verified restoration.
            return
        self._consume_effects(forced=True)

    def _is_playing(self):
        try:
            return bool(self.window.screen.is_animation_playing)
        except (AttributeError, ReferenceError, RuntimeError):
            return False

    def _toggle_playback(self):
        if self.region is None:
            raise RuntimeError("The compositor editor no longer has a window region")
        with bpy.context.temp_override(window=self.window, area=self.area, region=self.region):
            bpy.ops.screen.animation_play()

    def _restore_links(self):
        for branch, pair in zip(("live", "baked"), self.branch_links):
            if pair in self.original_links:
                self._connect_input(branch)
            else:
                self._remove_inactive_input(branch)

    def _links_match(self, expected):
        return all(
            tuple(link.from_socket for link in self.tree.links if link.to_socket == target)
            == ((source,) if (source, target) in expected else ())
            for source, target in self.branch_links
        )

    def _mode_matches(self, use_bake):
        return (bool(self.node.pg_use_bake) == use_bake
                and bool(self.selector.inputs["Switch"].default_value) == use_bake
                and _grade._effective_output_bound(self.node))

    def _preview_includes_wrapper(self):
        trees, _images = _compositor_graph_ids(self.scene, mode="preview")
        return self.wrapper.as_pointer() in trees

    def _connect_input(self, branch):
        source, target = self.branch_links[0 if branch == "live" else 1]
        incoming = tuple(link for link in self.tree.links if link.to_socket == target)
        if any(link.from_socket != source for link in incoming):
            raise RuntimeError(f"Cannot connect the {branch} wrapper input safely")
        if not incoming:
            self.tree.links.new(source, target)

    def _release_wrapper_lease(self):
        if self.wrapper_lease is not None:
            _grade._release_compositor_probe_wrapper_lease(self.wrapper_lease)
            self.wrapper_lease = None

    def _remove_inactive_input(self, branch):
        target = self.off_socket if branch == "live" else self.on_socket
        expected_source = self.live_socket if branch == "live" else self.reader_socket
        incoming = tuple(link for link in self.tree.links if link.to_socket == target)
        if len(incoming) > 1 or (incoming and incoming[0].from_socket != expected_source):
            raise RuntimeError(f"Cannot isolate the {branch} wrapper input safely")
        if incoming:
            self.tree.links.remove(incoming[0])

    def _configure_phase(self, action):
        if self.recording.pending_compositor_evaluations():
            return None
        if action != "reset_links" and not self._compositor_is_quiet():
            return None
        with _grade._grade_resources.gate.graph_commit():
            if self._wrapper_displaced() or not self._preview_includes_wrapper():
                raise RuntimeError("The compositor preview no longer includes this probe's wrapper")
            if action == "reset_links":
                if self.current_phase_index != self.state.phase_index:
                    if self.current_phase_index is not None:
                        self.recording.finish_probe_phase("completed")
                    self.current_phase_index = self.state.phase_index
                # Until the selector switches, disconnecting its active input
                # would invalidate the wrapper and cause Grade to replace it.
                self._connect_input("live")
                self._connect_input("baked")
                if not self._links_match(self.branch_links):
                    raise RuntimeError("The compositor probe could not reset both inputs")
                self._release_wrapper_lease()
                self._grade_request_evaluation()
                return "links"
            if action == "select_mode":
                _grade._bake.set_mode(self.node, self.current_phase["use_bake"], admitted=True)
                self._grade_request_evaluation()
                return "selected"
            if action == "connect_branch":
                branch = self.current_phase["disconnect_branch"]
                if not self._mode_matches(self.current_phase["use_bake"]):
                    raise RuntimeError("Probe mode changed during setup")
                if branch is not None:
                    self._connect_input("baked" if branch == "live" else "live")
                    self._remove_inactive_input(branch)
                else:
                    self._connect_input("live")
                    self._connect_input("baked")
                self.wrapper_lease = _grade._acquire_compositor_probe_wrapper_lease(
                    self.node, self.tree)
                self._grade_request_evaluation()
                return "connected"
            self._set_range()
            return "configured"

    def _set_range(self):
        frame_start = self.original_frame
        frame_end = frame_start + compositor_probe.FRAMES_PER_PHASE - 1
        self.scene.frame_start = frame_start
        self.scene.frame_end = frame_end
        self.scene.use_preview_range = False
        self.scene.frame_set(frame_start)
        phase = self.current_phase
        self.recording.start_probe_phase(
            phase_id=self.current_phase_index + 1,
            pass_index=phase["pass_index"],
            condition=phase["condition"],
            use_bake=phase["use_bake"],
            disconnect_branch=phase["disconnect_branch"],
            start_frame=frame_start,
            frame_count=compositor_probe.FRAMES_PER_PHASE,
            warmup_frames=compositor_probe.WARMUP_FRAMES,
            measured_frames=compositor_probe.MEASURED_FRAMES,
        )
        self.recording.probe_initial_frame(frame_start, 0.0)
        snapshot = _compositor_graph_snapshot(self.scene)
        self.current_graph_hash = snapshot["graph_hash"]
        self.recording.graph_snapshot(
            snapshot, "probe_phase",
            frame=frame_start, subframe=0.0, playback=False,
            **_compositor_bake_state(self.node),
            **self.frame_context(self.scene),
        )
        self.recording.update_compositor_context(
            frame=frame_start, subframe=0.0, playback=False,
            **_compositor_bake_state(self.node), graph_hash=self.current_graph_hash,
            **self.frame_context(self.scene),
        )
        self.wait_started_ns = monotonic_ns()
        self.playback_requested = False

    def _grade_request_evaluation(self):
        snapshot = _compositor_graph_snapshot(self.scene)
        self.recording.graph_snapshot(
            snapshot, "probe_graph_change",
            frame=int(self.scene.frame_current),
            subframe=float(self.scene.frame_subframe), playback=False,
            **_compositor_bake_state(self.node), **self.frame_context(self.scene),
        )
        self.current_graph_hash = snapshot["graph_hash"]
        _grade._request_compositor_evaluation(self.scene)
        self.wait_started_ns = monotonic_ns()

    def _compositor_is_quiet(self):
        if self.recording.pending_compositor_evaluations():
            return False
        quiet_for = self.recording.compositor_quiet_for_ns()
        if quiet_for is None:
            quiet_for = monotonic_ns() - self.wait_started_ns
        return quiet_for >= self.QUIET_INTERVAL_NS

    def _start_playback(self):
        if not self._compositor_is_quiet():
            return False
        # A frame change can run arbitrary handlers after the setup receipts.
        expected = tuple(pair for branch, pair in zip(("live", "baked"), self.branch_links)
                         if branch != self.current_phase["disconnect_branch"])
        if self._wrapper_displaced() or not self._preview_includes_wrapper():
            raise RuntimeError("Compositor probe wrapper changed before playback")
        if not self._mode_matches(self.current_phase["use_bake"]):
            raise RuntimeError("Compositor probe mode changed before playback")
        if not self._links_match(expected):
            raise RuntimeError("Compositor probe branch links changed before playback")
        self._toggle_playback()
        self.playback_requested = True
        self.wait_started_ns = monotonic_ns()
        return True

    def playback_started(self, scene):
        if (self.finished or scene.as_pointer() != self.scene.as_pointer()
                or self.state.status != "starting"):
            return
        self._transition("playback_started")

    def frame_observed(self, scene):
        if (self.finished or scene.as_pointer() != self.scene.as_pointer()
                or self.state.status != "running"):
            return
        frame_index = int(scene.frame_current) - self.original_frame + 1
        if frame_index <= self.state.frames_seen:
            return
        for _ in range(min(frame_index, compositor_probe.FRAMES_PER_PHASE)
                        - self.state.frames_seen):
            self._transition("frame")

    def playback_stopped(self, scene):
        if self.finished or scene.as_pointer() != self.scene.as_pointer():
            return
        if self.state.status == "stopping":
            self._transition("playback_stopped")
        elif self.state.status in {"starting", "running"}:
            self._transition("playback_stopped", reason="playback_stopped_early")
        self.wait_started_ns = monotonic_ns()

    def graph_changed(self, graph_hash):
        if (self.state.status in {"running", "starting"}
                and self.current_graph_hash is not None
                and graph_hash != self.current_graph_hash):
            self.request_cancel("external_graph_change")

    def request_cancel(self, reason="user"):
        if self.finished or self.state.status in {"complete", "displaced"}:
            return
        try:
            self.recording.emit("probe_cancel_requested", reason=reason,
                                phase_index=self.state.phase_index)
        except Exception:
            pass
        self._transition("cancel", reason=reason)
        self.wait_started_ns = monotonic_ns()

    def _restore(self):
        with _grade._grade_resources.gate.graph_commit():
            if not self._wrapper_displaced():
                self._connect_input("live")
                self._connect_input("baked")
                _grade._bake.set_mode(self.node, self.original_use_bake, admitted=True)
                if not self._wrapper_displaced() and self._mode_matches(self.original_use_bake):
                    self._restore_links()
            scene = self.scene
            (scene.frame_start, scene.frame_end, scene.use_preview_range,
             scene.frame_preview_start, scene.frame_preview_end) = self.original_range
            scene.frame_set(self.original_frame, subframe=self.original_subframe)
            restored = (scene.frame_start, scene.frame_end, scene.use_preview_range,
                        scene.frame_preview_start, scene.frame_preview_end)
            frame_matches = (restored == self.original_range
                             and scene.frame_current == self.original_frame
                             and abs(scene.frame_subframe - self.original_subframe) < 1e-6)
            stopped = not self._is_playing()
            if self._wrapper_displaced():
                if not (frame_matches and stopped):
                    raise RuntimeError("Could not restore the probe's scene after wrapper replacement")
                return "displaced"
            action = probe_policy.restore_action(
                self._links_match(self.original_links), self._mode_matches(self.original_use_bake),
                frame_matches, stopped)
            if action != "release":
                raise RuntimeError("Could not verify the original compositor probe state")
            if self._preview_includes_wrapper():
                _grade._request_compositor_evaluation(scene)
            self._release_wrapper_lease()
        return "restored"

    def _finalize(self, *, forced, displaced):
        global _probe_controller
        reason = self.state.reason or ("owner_displaced" if displaced else "probe_complete")
        _detach_observers()
        _callbacks.unregister_timer("timing_recording", self.timer)
        # Once the timer has been removed, cleanup has no further consumer.
        try:
            self.recording.emit("compositor_probe_finished", reason=reason,
                                phases_completed=len(self.recording._probe_phase_events),
                                forced_cleanup=forced, owner_displaced=displaced)
        except Exception as error:
            print("Perceptual Grade probe completion could not be recorded:", error)
        try:
            _finish_recording(reason)
        finally:
            self.finished = True
            _probe_controller = None

    def force_cleanup(self, reason, *, lifecycle=False):
        """Synchronous teardown consumes the same stop, drain and restore effects."""
        if self.finished:
            return
        if self.state.status in {"complete", "displaced"}:
            self._transition("retry_finalize")
        else:
            self._transition("cancel", reason=reason)
        self._consume_effects(forced=True)
        if self.state.status == "stopping" and not self._is_playing():
            self._transition("playback_stopped")
        if self.state.status == "draining":
            self._transition("drain", pending_evaluations=self.recording.pending_compositor_evaluations())
        self._consume_effects(forced=True)
        if not self.finished and not lifecycle:
            raise RuntimeError("Compositor probe still owns pending scene restoration")

    def _fail(self, error):
        try:
            self.recording.emit("probe_error", error_type=type(error).__name__,
                                error=str(error), traceback=format_exc(),
                                phase_index=self.state.phase_index)
        except Exception:
            pass
        finally:
            if self.state.status in {"complete", "displaced"}:
                self._transition("retry_finalize")
            else:
                self._transition("failure", reason="probe_error")
            self.wait_started_ns = monotonic_ns()

    def tick(self):
        if self.finished:
            return None
        try:
            if self.state.status not in {"complete", "displaced"}:
                if self._scene_displaced():
                    self._transition("displaced", displaced=True, reason="scene_replaced")
                elif self.state.reason is None and self._wrapper_displaced():
                    self.request_cancel("wrapper_replaced")
            self._consume_effects()
            if self.finished:
                return None
            if self.state.status == "starting":
                if self._is_playing():
                    self.playback_started(self.scene)
                elif (self.playback_requested
                      and monotonic_ns() - self.wait_started_ns > 2_000_000_000):
                    self._transition("failure", reason="playback_start_timeout")
            elif self.state.status == "running":
                if self.scene.frame_current >= (self.original_frame
                                                 + compositor_probe.FRAMES_PER_PHASE - 1):
                    while self.state.status == "running":
                        self._transition("frame")
                elif not self._is_playing():
                    self._transition("playback_stopped", reason="playback_stopped_early")
            elif self.state.status == "stopping":
                if not self._is_playing():
                    self._transition("playback_stopped")
                    self.wait_started_ns = monotonic_ns()
            elif self.state.status == "draining":
                if not self._compositor_is_quiet():
                    return 0.05
                self._transition("drain", pending_evaluations=0)
            self._consume_effects()
            return None if self.finished else 0.05
        except Exception as error:
            self._fail(error)
            return 0.05

    def _consume_effects(self, *, forced=False):
        while self._effects and not self.finished:
            effect = self._effects.pop(0)
            try:
                if effect in ("reset_links", "select_mode", "connect_branch", "set_range"):
                    prior = self.state
                    try:
                        receipt = self._configure_phase(effect)
                    except PublicationDeferred:
                        receipt = None
                    if prior is not self.state:
                        return
                    if receipt is None:
                        self._effects.insert(0, effect)
                        return
                    self._transition(receipt)
                elif effect == "start_playback":
                    if not self._start_playback():
                        self._effects.insert(0, effect)
                        return
                elif effect == "stop_playback":
                    if self._is_playing():
                        self._toggle_playback()
                    else:
                        self._transition("playback_stopped")
                elif effect == "restore":
                    reason = self.state.reason or "probe_complete"
                    errors = []
                    if self.recording.pending_compositor_evaluations():
                        self._effects.insert(0, effect)
                        return
                    try:
                        self.recording.finish_probe_phase(
                            "completed" if reason == "probe_complete" else reason,
                        )
                    except Exception as error:
                        errors.append(f"finish phase: {error}")
                    restored = False
                    try:
                        if self._restore() == "displaced":
                            self._transition("displaced", reason="wrapper_replaced", displaced=True)
                            continue
                        restored = True
                    except PublicationDeferred:
                        self._effects.insert(0, effect)
                        return
                    except Exception as error:
                        errors.append(f"restore scene state: {error}")
                    snapshot = None
                    try:
                        snapshot = _compositor_graph_snapshot(self.scene)
                    except Exception as error:
                        errors.append(f"snapshot restored graph: {error}")
                    try:
                        self.recording.emit("probe_restoration", reason=reason,
                                            errors=errors,
                                            restored_frame=self.scene.frame_current)
                        if snapshot is not None:
                            self.recording.graph_snapshot(
                                snapshot, "probe_restore",
                                frame=int(self.scene.frame_current),
                                subframe=float(self.scene.frame_subframe), playback=False,
                                **_compositor_bake_state(self.node),
                            )
                    except Exception as error:
                        errors.append(f"record restoration: {error}")
                    if not restored:
                        self._transition("restore_failed", reason="probe_restoration_failed")
                        return
                    self._transition("restored")
                elif effect in {"finalize", "discard"}:
                    if effect == "discard":
                        self._release_wrapper_lease()
                    self._finalize(forced=forced, displaced=effect == "discard")
            except Exception as error:
                self._fail(error)
                return


def _start_recording(context, node, area, region):
    global _draw_handle, _restore_observers
    key = editor.key(context.window, context.area)
    source = _grade._source_for(node, _grade._working_space())
    recording = timing_recording.Recording(node.as_pointer(), source, key,
                                            _environment(context, area, region))
    preparation = _grade._preparation_runtime
    scope = scope_ui._runtime
    old_preparation = preparation.on_event
    old_scope = scope.timing

    def observe_preparation(stage, **fields):
        selected_source = fields.get("source_id")
        signature = fields.get("signature")
        if (selected_source == recording.source_id or selected_source is None
                and fields.get("lane") == "grade" and recording.tracks_preparation(signature)):
            # Host identities and arbitrary exception text are local to Blender.
            details = {name: value for name, value in fields.items()
                       if name not in {"source_id", "subscription_id", "error"}}
            if "error" in fields:
                details["failed"] = fields["error"] is not None
            recording.emit(stage, **details)
        if old_preparation is not None:
            old_preparation(stage, **fields)

    def observe_scope(stage, start, end, ticket, details):
        observed_editor = scope.editors.get(ticket.key)
        if (ticket.key == recording.editor_key and details.get("clock", "host") == "host"
                and observed_editor is not None and observed_editor.binding == grade_binding):
            recording.emit(
                f"scope_{stage}", start_ns=start, end_ns=end,
                capture_generation=details.get("capture_generation", ticket.generation),
                source_generation=ticket.source_generation, analysis_signature=ticket.analysis_signature,
                **{name: details[name] for name in ("capture_width", "capture_height", "current")
                   if name in details},
            )
        if old_scope is not None:
            old_scope(stage, start, end, ticket, details)

    grade_binding = editor.binding(node)
    binding = (context.window.as_pointer(), area.as_pointer(), region.as_pointer())
    _draw_handle = bpy.types.SpaceView3D.draw_handler_add(
        _viewport_draw, (recording, binding), "WINDOW", "POST_PIXEL",
    )
    _restore_observers = ((preparation, "on_event", observe_preparation, old_preparation),
                          (scope, "timing", observe_scope, old_scope))
    timing_recording.start(recording)
    preparation.on_event = observe_preparation
    scope.timing = observe_scope


def _start_compositor_recording(context, node, *, recording_type="compositor_playback"):
    global _restore_observers
    key = editor.key(context.window, context.area)
    source = _grade._source_for(node, _grade._working_space())
    environment = _compositor_environment(context)
    environment["target_node_type"] = node.bl_idname
    environment["target_node"] = {
        "name": node.name,
        "label": node.label,
        "node_tree": getattr(getattr(node, "id_data", None), "name", None),
    }
    environment["bake_state"] = _compositor_bake_state(node)
    initial_graph = _compositor_graph_snapshot(context.scene)
    environment["initial_graph_hash"] = initial_graph["graph_hash"]
    recording = timing_recording.Recording(
        node.as_pointer(), source, key, environment,
        recording_type=recording_type, scene_pointer=context.scene.as_pointer(),
    )
    preparation = _grade._preparation_runtime
    old_preparation = preparation.on_event
    last_render_state = [json.dumps(_compositor_render_state(context.scene), sort_keys=True)]
    graph_ids = [_compositor_graph_ids(context.scene, mode="preview")]
    root_ids = [
        {root.as_pointer() for _effect, root in compositor_occurrences(
            context.scene, mode="preview",
        )}
    ]
    effect_ids = [
        {effect.as_pointer() for effect, _root in compositor_occurrences(
            context.scene, mode="preview",
        ) if effect is not None}
    ]

    def observe_preparation(stage, **fields):
        selected_source = fields.get("source_id")
        signature = fields.get("signature")
        if (selected_source == recording.source_id or selected_source is None
                and fields.get("lane") == "grade" and recording.tracks_preparation(signature)):
            details = {name: value for name, value in fields.items()
                       if name not in {"source_id", "subscription_id", "error"}}
            if "error" in fields:
                details["failed"] = fields["error"] is not None
            recording.emit(stage, **details)
        if old_preparation is not None:
            old_preparation(stage, **fields)

    def observe_frame(scene, *_args):
        if timing_recording.active() is not recording:
            return
        try:
            if not recording.matches_scene(scene.as_pointer()):
                return
            with recording.measure("bake_state_snapshot"):
                bake_state = _compositor_bake_state(node)
            probe_context = (_probe_controller.frame_context(scene)
                             if _probe_controller is not None else {})
            recording.frame_tick(
                int(scene.frame_current), float(scene.frame_subframe),
                playback=scene.as_pointer() in _grade._playback_sessions,
                bake_state=bake_state,
                **probe_context,
                graph_hash=recording.compositor_graph_hash(),
                **_compositor_render_state(scene),
            )
            if _probe_controller is not None:
                _probe_controller.frame_observed(scene)
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            return

    def playback_begin(scene, *_args):
        scene = scene or getattr(bpy.context, "scene", None)
        if scene is not None and recording.matches_scene(scene.as_pointer()):
            recording.playback_boundary("playback_started", int(scene.frame_current),
                                        float(scene.frame_subframe),
                                        **(_probe_controller.frame_context(scene)
                                           if _probe_controller is not None else {}))
            if _probe_controller is not None:
                _probe_controller.playback_started(scene)

    def playback_end(scene, *_args):
        scene = scene or getattr(bpy.context, "scene", None)
        if scene is not None and recording.matches_scene(scene.as_pointer()):
            recording.playback_boundary("playback_stopped", int(scene.frame_current),
                                        float(scene.frame_subframe),
                                        **(_probe_controller.frame_context(scene)
                                           if _probe_controller is not None else {}))
            if _probe_controller is not None:
                _probe_controller.playback_stopped(scene)

    def compositor_pre(scene, *_args):
        if scene is not None and recording.matches_scene(scene.as_pointer()):
            recording.compositor_started(scene.as_pointer())

    def compositor_post(scene, *_args):
        if scene is not None and recording.matches_scene(scene.as_pointer()):
            recording.compositor_finished(scene.as_pointer(), "completed")

    def compositor_cancel(scene, *_args):
        if scene is not None and recording.matches_scene(scene.as_pointer()):
            recording.compositor_finished(scene.as_pointer(), "cancelled")

    def observe_graph_updates(scene, depsgraph=None):
        if (scene is None or not recording.matches_scene(scene.as_pointer())
                or depsgraph is None):
            return
        started_ns = perf_counter_ns()
        updates_seen = 0
        relevant = []
        scene_updated = False
        updated_tree_ids = set()
        updated_image_ids = set()
        updated_effect_ids = set()
        root_set_changed = False
        snapshot_taken = False
        graph_changed = False
        error = None
        try:
            for update in depsgraph.updates:
                updates_seen += 1
                try:
                    datablock = update.id
                    pointer = datablock.as_pointer()
                    is_scene = pointer == scene.as_pointer()
                    is_tree = pointer in graph_ids[0][0]
                    is_image = pointer in graph_ids[0][1]
                    is_effect = pointer in effect_ids[0]
                    if not (is_tree or is_image or is_effect or is_scene):
                        continue
                    relevant.append({
                        "datablock_type": (getattr(datablock, "bl_idname", None)
                                            or datablock.bl_rna.identifier),
                        "name": datablock.name,
                        "pointer": pointer,
                        "datablock": datablock,
                        "is_tree": is_tree,
                        "is_image": is_image,
                        "is_effect": is_effect,
                        "is_scene": is_scene,
                        "update_flags": {
                            flag: getattr(update, flag, None)
                            for flag in ("is_updated", "is_updated_geometry",
                                         "is_updated_transform")
                            if hasattr(update, flag)
                        },
                    })
                    scene_updated = scene_updated or is_scene
                    if is_tree:
                        updated_tree_ids.add(pointer)
                    if is_image:
                        updated_image_ids.add(pointer)
                    if is_effect:
                        updated_effect_ids.add(pointer)
                except (AttributeError, ReferenceError, RuntimeError, TypeError):
                    continue
            if scene_updated:
                with timing_recording.measure(
                        "compositor_root_scan", scene_pointer=recording.scene_pointer):
                    current_occurrences = tuple(
                        compositor_occurrences(scene, mode="preview")
                    )
                    current_root_ids = {
                        root.as_pointer() for _effect, root in current_occurrences
                    }
                    current_effect_ids = {
                        effect.as_pointer() for effect, _root in current_occurrences
                        if effect is not None
                    }
                root_set_changed = (current_root_ids != root_ids[0]
                                    or current_effect_ids != effect_ids[0])
                if root_set_changed:
                    root_ids[0] = current_root_ids
                    effect_ids[0] = current_effect_ids
                    with timing_recording.measure(
                            "compositor_graph_id_refresh",
                            scene_pointer=recording.scene_pointer):
                        graph_ids[0] = _compositor_graph_ids(scene, mode="preview")
                render_state = _compositor_render_state(scene)
                render_json = json.dumps(render_state, sort_keys=True)
                if render_json != last_render_state[0]:
                    recording.emit("compositor_render_settings", **render_state)
                    recording.update_compositor_context(**render_state)
                    last_render_state[0] = render_json
            if updated_tree_ids or updated_effect_ids or root_set_changed:
                snapshot_taken = True
                with timing_recording.measure(
                        "compositor_graph_snapshot",
                        scene_pointer=recording.scene_pointer):
                    snapshot = _compositor_graph_snapshot(scene)
                current_hash = recording.compositor_graph_hash()
                graph_changed = snapshot["graph_hash"] != current_hash
                if updated_tree_ids:
                    with timing_recording.measure(
                            "compositor_graph_id_refresh",
                            scene_pointer=recording.scene_pointer):
                        graph_ids[0] = _compositor_graph_ids(scene, mode="preview")
                for update in relevant:
                    if update["is_tree"] or update["is_effect"]:
                        recording.graph_updated(
                            datablock_type=update["datablock_type"],
                            name=update["name"],
                            update_flags=update["update_flags"],
                            graph_hash=snapshot["graph_hash"],
                            graph_changed=graph_changed,
                        )
                if graph_changed:
                    recording.graph_snapshot(
                        snapshot, "depsgraph_update",
                        frame=int(scene.frame_current),
                        subframe=float(scene.frame_subframe),
                        playback=scene.as_pointer() in _grade._playback_sessions,
                        **_compositor_bake_state(node),
                        **_compositor_render_state(scene),
                    )
                    recording.update_compositor_context(
                        frame=int(scene.frame_current),
                        subframe=float(scene.frame_subframe),
                        playback=scene.as_pointer() in _grade._playback_sessions,
                        **_compositor_bake_state(node),
                        compositor_device=getattr(scene.render, "compositor_device", None),
                        compositor_precision=getattr(scene.render, "compositor_precision", None),
                    )
                    if _probe_controller is not None:
                        _probe_controller.graph_changed(snapshot["graph_hash"])
            for update in relevant:
                if update["is_image"]:
                    image = update["datablock"]
                    with timing_recording.measure(
                            "compositor_image_snapshot",
                            scene_pointer=recording.scene_pointer):
                        image_state = _image_snapshot(image)
                    recording.emit("compositor_image_updated", name=update["name"],
                                   image=image_state,
                                   graph_hash=recording.compositor_graph_hash())
                    recording.graph_updated(
                        datablock_type=update["datablock_type"],
                        name=update["name"],
                        update_flags=update["update_flags"],
                        graph_hash=recording.compositor_graph_hash(),
                        graph_changed=graph_changed,
                    )
                if update["is_scene"]:
                    recording.graph_updated(
                        datablock_type=update["datablock_type"],
                        name=update["name"],
                        update_flags=update["update_flags"],
                        graph_hash=recording.compositor_graph_hash(),
                        graph_changed=False,
                    )
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError) as failure:
            error = type(failure).__name__
        finally:
            recording.emit(
                "compositor_depsgraph_observer",
                call_site="depsgraph_update_post",
                start_ns=started_ns,
                end_ns=perf_counter_ns(),
                frame=int(scene.frame_current),
                subframe=float(scene.frame_subframe),
                playback=scene.as_pointer() in _grade._playback_sessions,
                updates_seen=updates_seen,
                relevant_updates=len(relevant),
                node_tree_updates=len(updated_tree_ids),
                image_updates=len(updated_image_ids),
                compositor_effect_updates=len(updated_effect_ids),
                scene_updated=scene_updated,
                compositor_roots_changed=root_set_changed,
                graph_snapshot_taken=snapshot_taken,
                graph_changed=graph_changed,
                error=error,
                **(_probe_controller.frame_context(scene)
                   if _probe_controller is not None else {}),
            )

    handlers = (
        (bpy.app.handlers.frame_change_post, observe_frame),
        (bpy.app.handlers.animation_playback_pre, playback_begin),
        (bpy.app.handlers.animation_playback_post, playback_end),
        (bpy.app.handlers.composite_pre, compositor_pre),
        (bpy.app.handlers.composite_post, compositor_post),
        (bpy.app.handlers.composite_cancel, compositor_cancel),
        (bpy.app.handlers.depsgraph_update_post, observe_graph_updates),
    )
    recording.graph_snapshot(
        initial_graph, "recording_start",
        frame=int(context.scene.frame_current),
        subframe=float(context.scene.frame_subframe), playback=False,
        **_compositor_bake_state(node), **_compositor_render_state(context.scene),
    )
    recording.update_compositor_context(
        frame=int(context.scene.frame_current),
        subframe=float(context.scene.frame_subframe),
        playback=context.scene.as_pointer() in _grade._playback_sessions,
        **_compositor_bake_state(node),
        graph_hash=initial_graph["graph_hash"],
        **_compositor_render_state(context.scene),
    )
    recording.playback_boundary("recording_started", int(context.scene.frame_current),
                                float(context.scene.frame_subframe))
    timing_recording.start(recording)
    preparation.on_event = observe_preparation
    _restore_observers = ((preparation, "on_event", observe_preparation, old_preparation),)
    try:
        _callbacks.register_handlers("timing_observers", handlers)
    except Exception:
        _stop_recording("registration_failed")
        raise
    return recording


def _stop_recording(reason, *, lifecycle=False):
    if _probe_controller is not None:
        _probe_controller.force_cleanup(reason, lifecycle=lifecycle)
        return
    _detach_observers()
    _finish_recording(reason)


def _finish_recording(reason):
    global _pending
    report = timing_recording.stop(reason)
    if report is not None:
        _pending = report


def _detach_observers():
    global _draw_handle, _restore_observers
    for owner, attr, observer, previous in _restore_observers:
        if getattr(owner, attr) is observer:
            setattr(owner, attr, previous)
    _restore_observers = ()
    errors = _callbacks.unregister_handlers("timing_observers") if _callbacks is not None else ()
    if _draw_handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handle, "WINDOW")
        _draw_handle = None
    if errors:
        raise ExceptionGroup("Timing observer teardown failed", list(errors))


def _pick_file(operator, context):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    operator.filepath = str(Path.home() / f"perceptual-grade-timing-{stamp}.json")
    context.window_manager.fileselect_add(operator)
    return {"RUNNING_MODAL"}


def _save(operator, context):
    global _pending
    if _pending is None or not operator.filepath:
        return {"CANCELLED"}
    path = Path(bpy.path.ensure_ext(bpy.path.abspath(operator.filepath), ".json"))
    try:
        timing_recording.write_report(path, _pending)
    except (OSError, ValueError, TypeError):
        operator.report({"ERROR"}, localization.tr("timing.save_failed"))
        return {"CANCELLED"}
    _pending = None
    if context.area is not None:
        context.area.tag_redraw()
    operator.report({"INFO"}, localization.tr("timing.saved"))
    return {"FINISHED"}


class PG_OT_start_timing_recording(bpy.types.Operator):
    bl_idname = "perceptual_grade.start_timing_recording"
    bl_label = localization.native("timing.start")
    bl_translation_context = localization.CONTEXT

    @classmethod
    def poll(cls, context):
        return (timing_recording.active() is None and _pending is None
                and not bpy.app.background and context.window is not None
                and _selected_grade(context) is not None)

    def execute(self, context):
        node = _selected_grade(context)
        if _compositor_editor(context):
            _start_compositor_recording(context, node)
        else:
            target = scope_ui.recording_viewport(context.window)
            if target is None or target[0].spaces.active.shading.type not in {"MATERIAL", "RENDERED"}:
                self.report({"ERROR"}, localization.tr("timing.preview_required"))
                return {"CANCELLED"}
            _start_recording(context, node, *target)
        context.area.tag_redraw()
        return {"FINISHED"}


def _probe_node_available(context, node):
    if (node is None or not _grade._is_output_node(node)
            or not (_grade._is_shared_grade_node(node) or _grade._is_stack_node(node))
            or not _grade._node_kernel_current(node)
            or not _grade._bake.image_valid(node)
            or not _grade._bake.toggle_available(node)
            or timing_recording.active() is not None or _pending is not None
            or _grade._grade_resources.gate.blocked()):
        return False
    wrapper = _grade._bake_wrapper(node)
    if wrapper is None or not _grade.bake_graph.structure_valid(wrapper):
        return False
    preview_tree_ids, _image_ids = _compositor_graph_ids(context.scene, mode="preview")
    if wrapper.as_pointer() not in preview_tree_ids:
        return False
    selector = _grade.bake_graph.marked(wrapper, _grade.bake_graph.SELECTOR)
    live = _grade.bake_graph.marked(wrapper, _grade.bake_graph.LIVE)
    reader = _grade.bake_graph.marked(wrapper, _grade.bake_graph.READER)
    if selector is None or live is None or reader is None:
        return False
    selected_name = "On" if node.pg_use_bake else "Off"
    inactive_name = "Off" if node.pg_use_bake else "On"
    selected_source = (reader.outputs.get("Image") if node.pg_use_bake
                       else live.outputs.get("Color"))
    selected_target = selector.inputs.get(selected_name)
    inactive_target = selector.inputs.get(inactive_name)
    if selected_source is None or selected_target is None or inactive_target is None:
        return False
    selected_links = tuple(link for link in wrapper.links
                           if link.to_socket == selected_target)
    inactive_links = tuple(link for link in wrapper.links
                           if link.to_socket == inactive_target)
    if (len(selected_links) != 1 or selected_links[0].from_socket != selected_source
            or len(inactive_links) > 1):
        return False
    if inactive_links:
        inactive_source = (live.outputs.get("Color") if node.pg_use_bake
                           else reader.outputs.get("Image"))
        return inactive_links[0].from_socket == inactive_source
    return True


class PG_OT_start_compositor_probe(bpy.types.Operator):
    bl_idname = "perceptual_grade.start_compositor_probe"
    bl_label = localization.native("timing.probe_start")
    bl_translation_context = localization.CONTEXT

    @classmethod
    def poll(cls, context):
        if not _compositor_editor(context) or context.window is None:
            return False
        screen = context.window.screen
        if screen is not None and screen.is_animation_playing:
            return False
        return _probe_node_available(context, _selected_grade(context))

    def execute(self, context):
        global _probe_controller
        node = _selected_grade(context)
        if not _probe_node_available(context, node):
            self.report({"ERROR"}, localization.tr("timing.probe_unavailable"))
            return {"CANCELLED"}
        try:
            recording = _start_compositor_recording(
                context, node, recording_type="compositor_branch_probe",
            )
            _probe_controller = _CompositorBranchProbe(context, node, recording)
            _probe_controller.start()
        except Exception as error:
            if timing_recording.active() is not None:
                _stop_recording("probe_start_failed")
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        context.area.tag_redraw()
        return {"FINISHED"}


class PG_OT_cancel_compositor_probe(bpy.types.Operator):
    bl_idname = "perceptual_grade.cancel_compositor_probe"
    bl_label = localization.native("timing.probe_cancel")
    bl_translation_context = localization.CONTEXT

    @classmethod
    def poll(cls, _context):
        return _probe_controller is not None

    def execute(self, context):
        if _probe_controller is None:
            return {"CANCELLED"}
        _probe_controller.request_cancel("user")
        if context.area is not None:
            context.area.tag_redraw()
        return {"FINISHED"}


class PG_OT_stop_save_timing_recording(bpy.types.Operator):
    bl_idname = "perceptual_grade.stop_save_timing_recording"
    bl_label = localization.native("timing.stop_save")
    bl_translation_context = localization.CONTEXT

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    check_existing: BoolProperty(default=True, options={"HIDDEN"})

    @classmethod
    def poll(cls, _context):
        return timing_recording.active() is not None or _pending is not None

    def invoke(self, context, _event):
        if _probe_controller is not None:
            _probe_controller.request_cancel("user")
            return {"CANCELLED"}
        _stop_recording("user")
        return _pick_file(self, context)

    def execute(self, context):
        if _probe_controller is not None:
            _probe_controller.request_cancel("user")
            return {"CANCELLED"}
        _stop_recording("user")
        return _save(self, context)


class PG_OT_save_timing_recording(bpy.types.Operator):
    bl_idname = "perceptual_grade.save_timing_recording"
    bl_label = localization.native("timing.save")
    bl_translation_context = localization.CONTEXT

    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    check_existing: BoolProperty(default=True, options={"HIDDEN"})

    @classmethod
    def poll(cls, _context):
        return _pending is not None

    def invoke(self, context, _event):
        return _pick_file(self, context)

    def execute(self, context):
        return _save(self, context)


class PG_PT_timing_recording(bpy.types.Panel):
    bl_idname = "PG_PT_timing_recording"
    bl_label = localization.native("timing.panel")
    bl_translation_context = localization.CONTEXT
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return ((_shader_editor(context) or _compositor_editor(context))
                and (_selected_grade(context) is not None
                     or timing_recording.active() is not None or _pending is not None))

    def draw(self, _context):
        self.layout.operator_context = "INVOKE_DEFAULT"
        if timing_recording.active() is not None:
            if _probe_controller is not None:
                label = "timing.probe_running"
            else:
                label = ("timing.recording_compositor"
                         if timing_recording.active().recording_type == "compositor_playback"
                         else "timing.recording")
            self.layout.label(text=localization.tr(label), icon="REC")
            if _probe_controller is not None:
                self.layout.operator(PG_OT_cancel_compositor_probe.bl_idname)
            else:
                self.layout.operator(PG_OT_stop_save_timing_recording.bl_idname)
        elif _pending is not None:
            self.layout.operator(PG_OT_save_timing_recording.bl_idname)
        else:
            self.layout.operator(PG_OT_start_timing_recording.bl_idname)
            node = _selected_grade(_context)
            if _compositor_editor(_context) and _probe_node_available(_context, node):
                self.layout.operator(PG_OT_start_compositor_probe.bl_idname)


_CLASSES = (PG_OT_start_timing_recording, PG_OT_start_compositor_probe,
            PG_OT_cancel_compositor_probe, PG_OT_stop_save_timing_recording,
            PG_OT_save_timing_recording, PG_PT_timing_recording)


@persistent
def _load_pre(_filepath):
    _stop_recording("file_load", lifecycle=True)


@persistent
def _load_post(_filepath):
    if _probe_controller is not None:
        _probe_controller.after_lifecycle_change(replaced_file=True)


@persistent
def _undo_redo_pre(*_args):
    if _probe_controller is not None:
        _stop_recording("undo_redo", lifecycle=True)


@persistent
def _check_probe_owner(*_args):
    if _probe_controller is not None:
        _probe_controller.after_lifecycle_change()


def register(grade, callbacks):
    global _grade, _callbacks
    _grade = grade
    _callbacks = callbacks
    for cls in _CLASSES:
        if not cls.is_registered:
            bpy.utils.register_class(cls)
    callbacks.register_handlers("timing_recording", (
        (bpy.app.handlers.load_pre, _load_pre),
        (bpy.app.handlers.load_post, _load_post),
        (bpy.app.handlers.load_post_fail, _check_probe_owner),
        (bpy.app.handlers.undo_pre, _undo_redo_pre),
        (bpy.app.handlers.redo_pre, _undo_redo_pre),
        (bpy.app.handlers.undo_post, _check_probe_owner),
        (bpy.app.handlers.redo_post, _check_probe_owner),
    ))


def unregister(callbacks):
    global _grade
    _stop_recording("extension_disabled")
    errors = callbacks.unregister_handlers("timing_recording")
    for cls in reversed(_CLASSES):
        if cls.is_registered:
            bpy.utils.unregister_class(cls)
    _grade = None
    if errors:
        raise ExceptionGroup("Timing recording handler teardown failed", list(errors))
