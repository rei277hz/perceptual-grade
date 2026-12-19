"""Guarded Grade nodes and their shared six-stage settings UI."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from itertools import count
import hashlib
import json
import math
import threading
from uuid import uuid4

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from ...color_core import chroma_slope
from ...kernel import (
    LinearSettings,
    AdaptanceSettings,
    AppearanceSettings,
    OutputSettings,
    Warp6Settings,
    Settings,
    ToneSettings,
    ANCHOR_DEGREES,
    FIELD_RANGES,
    project as project_warp,
    prepare_linear,
    project_source_white,
    project_source_white_component,
)
from ...kernel.warp6 import project_pair as project_warp_pair
from ...kernel.node_templates import (
    FALLBACK_KERNEL,
    instantiate_grade,
    instantiate_fallback,
    instantiate_stack,
    validate_fallback_instance,
    grade_parameter_bindings_valid,
    validate_grade_template,
    validate_stack_instance,
)
from ...kernel.grade_bindings import (
    PARAMETER_IMAGE, PARAMETER_BANK_BINDINGS,
    PARAMETER_ACTIVE_BANK, PARAMETER_GENERATION, PARAMETER_SELECTOR,
    PARAMETER_ROLE,
)
from ...kernel.grade_parameters import (
    PARAMETER_SCHEMA, PARAMETER_ROLES, PARAMETER_ROLE_SHAPES,
    prepare_parameters, parameter_bank_images, parameter_bank_pair_images,
    bind_parameter_bank,
)
from ...kernel.grade_parameters import (
    PARAMETER_CONTENT_SIGNATURE, parameter_content_signature,
    parameter_image_matches, parameter_bundle_receipt_matches,
    set_parameter_bundle_signature,
)
from .stack.lut_gpu import PreparedStack as _PreparedStack
from .stack.lut_helper import StackHelperBackend
from ...kernel.lut import STACK_COMPOSITION_SCHEMA, STACK_INVERSE_SCHEMA
from ...kernel.settings import D65, SPACES, StackEntrySettings, split_stack_entries, stack_directions
from ...kernel.tone_ui import (
    BLACK_COMPRESSION_LIMITS, TONE_DEFAULTS, TONE_FIELDS,
    TONE_LEVEL_FIELDS, TONE_LIMITS, TONE_PEAKS, clamp_tone_anchor,
)
from ...kernel.grade_ui import (
    GRADE_DEFAULTS as _GRADE_UI_DEFAULTS,
    APPEARANCE_FIELDS as _APPEARANCE_FIELDS,
    GRADE_FIELDS as _ALL_GRADE_FIELDS,
    OUTPUT_FIELDS as _OUTPUT_FIELDS, OUTPUT_DEFAULTS, OUTPUT_INPUTS,
    WARP_ANCHOR_FIELDS as _WARP_ANCHOR_FIELDS,
    ADAPTANCE_FIELDS as _ADAPTANCE_FIELDS,
)
from ...kernel.settings import APPEARANCE_LIMITS, OUTPUT_LIMITS
from .policy import node as node_policy
from ..interaction import runtime as gesture_policy
from ...runtime import timing_recording
from ...runtime.preparation import PreparationCoordinatorError, PreparationRuntime
from .preparation import GradePreparer
from . import preparation_polling
from .resources import (
    GradeResources, SIGNATURE as PARAMETER_SIGNATURE, OWNER as PARAMETER_OWNER,
    OWNER_NODE as PARAMETER_OWNER_NODE,
    ensure_node_uuid, NODE_UUID,
)
from ...runtime.publication import PublicationDeferred
from ...runtime.compositor_effects import compositor_occurrences
from .compositor_receipts import CompositorReceipts
from ...runtime.resource_lifecycle import run_resource_lifecycle
from .conversion import NodeAnimationConversion
from .stack_observations import grade_is_referenced, stack_changed
from ...runtime.shader_scene import shader_scene_inventory
from ...runtime.image_publication import (
    pack_image_for_save, write_metadata,
)
from ...runtime.capture_snapshot import freeze_snapshot
from ...runtime.lifecycle import LifecycleCoordinator
from .publisher import GradePublicationOperations, publish_grade_parameters
from ..bake import controller as bake_controller, graph as bake_graph, routes as bake_routes
from ..vectorscope import ui as vectorscope_ui
from ..vectorscope import warp_geometry
from ..vectorscope.runtime import ScopeRuntime
from ... import localization


SHADER_TREE = "ShaderNodeTree"
COMPOSITOR_TREE = "CompositorNodeTree"
NODE_TYPES = {
    SHADER_TREE: "PGShaderGrade",
    COMPOSITOR_TREE: "PGCompositorGrade",
}
PER_NODE_NODE_TYPES = {
    SHADER_TREE: "PGShaderGradePerNode",
    COMPOSITOR_TREE: "PGCompositorGradePerNode",
}
GRADE_NODE_TYPES = (*NODE_TYPES.values(), *PER_NODE_NODE_TYPES.values())
STACK_NODE_TYPES = {
    SHADER_TREE: "PGShaderGradeStack",
    COMPOSITOR_TREE: "PGCompositorGradeStack",
}
MENU_TYPES = (
    bpy.types.NODE_MT_category_shader_color,
    bpy.types.NODE_MT_category_compositor_color,
)

_syncing = set()
_registered_classes = []
_registered_menus = []
_host_callbacks = None
_scheduler = None
_reconciling = False
_last_working_space = None
_node_stores = {}
_grade_consumers = {}
_stack_entry_owners = {}
_indexed_node_grades = {}
_indexed_node_entries = {}
_output_registry_ready = False
_lifecycle_displaced_kernels = None
_lifecycle = LifecycleCoordinator()
_lifecycle_inventory_ready = False
_LIFECYCLE_TASK = ("grade", "recover")
_STARTUP_TASK = ("grade", "startup")
_RENDER_TASK = ("grade", "render-preflight")
_FRAME_TASK = ("grade", "frame")
_preparation_runtime = None
_grade_preparer = None
_grade_resources = None
_shutdown_admission = None
_restoring_capture_sources = False
_preparation_sources = {}
_scheduled_preparations = {}
_gesture_state = gesture_policy.new()
_gesture_node_serial = count(1)
_gesture_nodes = {}
_gesture_invocations = {}
_gesture_keyframe_baselines = {}
_color_gestures = {}
_sidebar_warp_gestures = {}
_compositor_receipts = CompositorReceipts()
_frame_change_active = False
_frame_reconcile_scenes = {}
_compositor_probe_wrapper_leases = {}
_playback_sessions = {}
_playback_serial = count(1)
_KERNEL_SCHEMA = 27
_KERNEL_KIND = "_perceptual_grade_kernel"
_KERNEL_SIGNATURE = "_perceptual_grade_signature"
_KERNEL_QUALITY = "_perceptual_grade_quality"
_STACK_INVERSE_APPROXIMATE_VERTICES = "_perceptual_grade_inverse_approximate_vertices"
_STACK_INVERSE_MAX_RESIDUAL = "_perceptual_grade_inverse_max_residual"
_IDENTITY_KERNEL_KIND = "_perceptual_grade_identity_kernel"
_ERROR_KERNEL_KIND = "_perceptual_grade_error_kernel"
_NODE_ERROR = "_perceptual_grade_kernel_error"
_NODE_ERROR_REASON = "_perceptual_grade_kernel_error_reason"
_NODE_PENDING = "_perceptual_grade_kernel_pending"
_NODE_ANIMATION_ERROR = "_perceptual_grade_animation_error"
_CONVERSION_BACKUP = "_perceptual_grade_conversion_backup"
_render_validated_scenes = set()
_LINEAR_FIELDS = (
    "exposure",
    "source_x",
    "source_y",
    "cr_balance",
    "yb_balance",
    "cr_spread",
    "yb_spread",
    "cr_heading",
    "yb_heading",
)
_LINEAR_DEFAULTS = {
    "exposure": 0.0,
    "source_x": D65[0],
    "source_y": D65[1],
    "cr_balance": 0.0,
    "yb_balance": 0.0,
    "cr_spread": 0.0,
    "yb_spread": 0.0,
    "cr_heading": 0.0,
    "yb_heading": 0.0,
}

_TONE_FIELDS = TONE_FIELDS
_ANIMATABLE_TONE_FIELDS = tuple(name for name in _TONE_FIELDS if name != "peak_nits")
_GIZMO_TONE_FIELDS = (*TONE_LEVEL_FIELDS, "fit")
_ADAPTANCE_TONES = ("shadows", "midtones", "white", "highlights")
_WARP_GESTURE_PAIRS = {
    tuple(f"warp_{field}_{anchor}" for field in pair)
    for anchor in range(6)
    for pair in (("radial_spread", "radial_hue_offset"),
                 ("perpendicular_spread", "perpendicular_hue_offset"))
}
_ADAPTANCE_GESTURE_PAIRS = {
    (f"adaptance_a_{tone}", f"adaptance_b_{tone}") for tone in range(len(_ADAPTANCE_TONES))
}
_WARP_SHAPE_FIELDS = {
    f"warp_{field}_{anchor}": (field, anchor)
    for field in FIELD_RANGES if field != "exposure_stops"
    for anchor in range(len(ANCHOR_DEGREES))
}
_GIZMO_COLOR_FIELDS = (_WARP_GESTURE_PAIRS | _ADAPTANCE_GESTURE_PAIRS
                       | {(name,) for name in ("warp_neutral_protection", *_WARP_ANCHOR_FIELDS,
                                                *_APPEARANCE_FIELDS)})
_GRADE_FIELDS = _ALL_GRADE_FIELDS
_GRADE_DEFAULTS = _GRADE_UI_DEFAULTS
_ANIMATABLE_GRADE_FIELDS = _GRADE_FIELDS


def _is_grade_node(node):
    return getattr(node, "bl_idname", None) in GRADE_NODE_TYPES


def _is_per_node_grade_node(node):
    return getattr(node, "bl_idname", None) in PER_NODE_NODE_TYPES.values()


def _is_shared_grade_node(node):
    return getattr(node, "bl_idname", None) in NODE_TYPES.values()


def _is_stack_node(node):
    return getattr(node, "bl_idname", None) in STACK_NODE_TYPES.values()


def _is_output_node(node):
    return _is_grade_node(node) or _is_stack_node(node)



def _live_kernel(node):
    return bake_graph.live_tree(getattr(node, "node_tree", None))


def _kernel_for_node(node):
    return _live_kernel(node) if bake_graph.eligible(node) else getattr(node, "node_tree", None)


# pg-book: technical-report/en#grade-policy.bake
def _bake_wrapper(node):
    tree = getattr(node, "node_tree", None)
    return tree if tree is not None and tree.get(bake_graph.WRAPPER) else None


def _compositor_probe_wrapper_lease_valid(node, wrapper):
    try:
        lease = _compositor_probe_wrapper_leases.get(node.as_pointer())
        if (lease is None or wrapper is None
                or wrapper.as_pointer() != lease["wrapper_pointer"]
                or node.node_tree.as_pointer() != lease["wrapper_pointer"]):
            return False
        selector = bake_graph.marked(wrapper, bake_graph.SELECTOR)
        if selector is None or selector.as_pointer() != lease["selector_pointer"]:
            return False
        node_pointers = tuple(sorted(item.as_pointer() for item in wrapper.nodes))
        if node_pointers != lease["node_pointers"]:
            return False
        links = frozenset((link.from_socket.as_pointer(), link.to_socket.as_pointer())
                          for link in wrapper.links if link.is_valid and not link.is_muted)
        return links == lease["links_without_isolated_input"]
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def _acquire_compositor_probe_wrapper_lease(node, wrapper, input_name):
    if (wrapper is None or node.node_tree != wrapper
            or wrapper.bl_idname != COMPOSITOR_TREE
            or not bake_graph.structure_valid(wrapper)):
        raise RuntimeError("Cannot lease an invalid compositor bake wrapper")
    selector = bake_graph.marked(wrapper, bake_graph.SELECTOR)
    source = bake_graph.marked(wrapper, bake_graph.LIVE if input_name == "Off"
                               else bake_graph.READER)
    output_name = "Color" if input_name == "Off" else "Image"
    source_socket = source.outputs.get(output_name)
    target_socket = selector.inputs.get(input_name)
    incoming = tuple(link for link in wrapper.links if link.to_socket == target_socket)
    if (source_socket is None or target_socket is None or len(incoming) > 1
            or incoming and incoming[0].from_socket != source_socket):
        raise RuntimeError("Cannot lease an unexpected compositor wrapper input")
    node_pointer = node.as_pointer()
    wrapper_pointer = wrapper.as_pointer()
    lease = {
        "wrapper_pointer": wrapper_pointer,
        "selector_pointer": selector.as_pointer(),
        "node_pointers": tuple(sorted(item.as_pointer() for item in wrapper.nodes)),
        "links_without_isolated_input": frozenset(
            (link.from_socket.as_pointer(), link.to_socket.as_pointer())
            for link in wrapper.links
            if link.is_valid and not link.is_muted and link.to_socket != target_socket
        ),
    }
    if node_pointer in _compositor_probe_wrapper_leases:
        raise RuntimeError("Compositor bake wrapper is already leased by a probe")
    _compositor_probe_wrapper_leases[node_pointer] = lease
    return node_pointer, wrapper_pointer


def _release_compositor_probe_wrapper_lease(token):
    if token is None:
        return
    node_pointer, wrapper_pointer = token
    lease = _compositor_probe_wrapper_leases.get(node_pointer)
    if lease is not None and lease["wrapper_pointer"] == wrapper_pointer:
        _compositor_probe_wrapper_leases.pop(node_pointer, None)


def _ensure_bake_wrapper(node):
    wrapper = _bake_wrapper(node)
    if (wrapper is not None and (bake_graph.structure_valid(wrapper)
                                 or _compositor_probe_wrapper_lease_valid(node, wrapper))):
        return wrapper
    kernel = _live_kernel(node)
    if kernel is None:
        raise RuntimeError("Grade output is not ready for baking")
    replacement = bake_graph.build(node, kernel, retire=_retire_template_resource)
    try:
        _replace_node_kernel(node, replacement)
    except BaseException:
        _retire_template_resource("group", replacement)
        raise
    if wrapper is not None:
        _retire_kernels((wrapper,))
    return replacement


def _inspecting(node):
    record = _node_stores.get(node.as_pointer())
    return record is not None and record["state"].affected_only


def _showing_bake(node):
    return bool(getattr(node, "pg_use_bake", False)) and not _inspecting(node)


def _synchronize_bake_output(node, *, use_bake):
    use_bake = use_bake and not _inspecting(node)
    tree = getattr(node, "node_tree", None)
    wrapper_present = bool(tree is not None and tree.get(bake_graph.WRAPPER))
    if use_bake or wrapper_present:
        _ensure_bake_wrapper(node)
        selection_changed = bake_graph.synchronize(node, use_bake=use_bake)
        if node.id_data.bl_idname == COMPOSITOR_TREE:
            pointer = node.as_pointer()
            record = _node_stores.get(pointer)
            if record is None:
                return
            if use_bake:
                known = _compositor_receipts.known(pointer)
                if known:
                    _forget_compositor_node(pointer)
                if known or selection_changed:
                    _refresh_compositor_presentation(record)
            elif (record["state"].applied_signature is not None
                  and (selection_changed or not _compositor_receipts.known(pointer))):
                # A Viewer evaluation of the baked reader cannot acknowledge
                # the live output when that reader is switched off again.
                _publish_compositor_binding(record)
            elif selection_changed:
                _refresh_compositor_presentation(record)


def _bake_live_error(node):
    record = _node_stores.get(node.as_pointer())
    return None if record is None else record["state"].error


def _fail_bake_output(node, error):
    record = _record_for(node)
    _dispatch(node, node_policy.Event(
        "installation_result", record["state"].desired_signature, str(error)))


def _bake_tick():
    if _bake.manager is not None and _bake.manager.closed:
        return 0.1
    if _lifecycle.reset_pending:
        return 0.02
    return _bake.tick()


def invalidate_source(image):
    vectorscope_ui.invalidate(None, (image,))
    return _bake.invalidate_source(image)


@contextmanager
def _restore_capture_sources(*, update_view_layer=True):
    """Drain reconstruction updates before arming capture source watches."""
    global _restoring_capture_sources
    previous = _restoring_capture_sources
    _restoring_capture_sources = True
    try:
        yield
        if update_view_layer:
            bpy.context.view_layer.update()
    finally:
        _restoring_capture_sources = previous


def _prepare_bake_kernels(node, upstream_grades):
    """Require every native Grade kernel captured by the route to be current."""
    _end_all_inspections()
    candidates = tuple({candidate.as_pointer(): candidate
                        for candidate in (node, *upstream_grades)}.values())
    if _scheduler is not None:
        for candidate in candidates:
            if error := _bake_live_error(candidate):
                raise RuntimeError(error)
        return not _consistency_keys(candidates)
    failures = _refresh_nodes(candidates)
    if failures:
        raise RuntimeError("Bake requires current Grade kernels: "
                           + "; ".join(str(error) for _nodes, error in failures))
    failures = _drain_preparations(candidates)
    if failures:
        raise RuntimeError("Bake Grade preparation failed: "
                           + "; ".join(str(error) for _nodes, error in failures))
    for candidate in candidates:
        record = _node_stores.get(candidate.as_pointer())
        if record is None:
            raise RuntimeError("Bake source Grade has no preparation record")
        state = record["state"]
        kernel = _kernel_for_node(candidate)
        if (state.error is not None or state.applied_quality != "full"
                or state.applied_signature != state.desired_signature
                or not _output_bound(candidate)
                or not _kernel_is_current(kernel, candidate.id_data.bl_idname,
                                          state.desired_signature, "full",
                                          stack=_is_stack_node(candidate))):
            raise RuntimeError("Bake source Grade kernel is not current")
    return True

def _draw_bake_controls(node, context, layout):
    if not (_is_shared_grade_node(node) or _is_stack_node(node)):
        return
    if hasattr(layout, "separator"):
        layout.separator()
    layout.context_pointer_set("pg_bake_node", node)
    box = layout.box()
    box.label(text=localization.tr("label.bake"), icon="RENDER_STILL")
    image_row = box.row(align=True)
    image_row.prop(node, "pg_bake_image", text="")
    image_row.operator(PG_OT_unlink_bake_image.bl_idname, text="", icon="X")
    status = bake_routes.observe(node, context, call_site="node_ui_status")
    if status["state"] == "ready":
        route = status["route"]
        box.label(text=localization.tr("status.bake_route") + ": " + str(route["domain"]))
        if route["domain"] == "UV" and node.pg_bake_image is None:
            dimensions = box.row(align=True)
            dimensions.prop(node, "pg_bake_width")
            dimensions.prop(node, "pg_bake_height")
    else:
        box.label(text=str(status["detail"]), icon="ERROR")
    row = box.row(align=True)
    busy = _bake.busy(node)
    action = row.row(align=True)
    action.enabled = busy or status["state"] == "ready"
    op = action.operator("perceptual_grade.bake", text=localization.tr("label.bake"),
                      icon="CANCEL" if busy else "RENDER_STILL")
    op.node_pointer = str(node.as_pointer())
    op.tree_pointer = str(node.id_data.as_pointer())
    op.cancel = busy
    toggle = row.row(align=True)
    toggle.enabled = _bake.toggle_available(node)
    toggle.prop(node, "pg_use_bake", toggle=True)
    if _bake.image_valid(node):
        if node.pg_bake_image.get(bake_controller.BAKE_SOURCE_VERIFICATION) != bake_controller.BAKE_SOURCE_VERIFICATION_VERSION:
            box.label(text=localization.tr("status.bake_legacy_source_unverified"), icon="INFO")
        stored_context = _bake.stored_context(node)
        freshness = status
        if stored_context is not None and stored_context != context:
            freshness = bake_routes.observe(
                node, stored_context, call_site="node_ui_freshness",
            )
        warning = _bake.warning(node, freshness)
        if warning is not None:
            box.label(text=localization.tr(warning), icon="INFO")
    if node.get(bake_controller.BAKE_ERROR):
        box.label(text=str(node.get(bake_controller.BAKE_ERROR)), icon="ERROR")


def _bake_node_from_context(context, node_pointer="", tree_pointer=""):
    node = getattr(context, "pg_bake_node", None)
    if bake_routes.is_bake_target(node):
        return node
    try:
        node_key = int(node_pointer)
        tree_key = int(tree_pointer)
    except (TypeError, ValueError):
        node_key = tree_key = 0
    for candidate in _all_grade_nodes():
        try:
            if (candidate.as_pointer() == node_key
                    and candidate.id_data.as_pointer() == tree_key):
                return candidate
        except (AttributeError, ReferenceError, RuntimeError):
            continue
    node = _node_from_context(context)
    return node if bake_routes.is_bake_target(node) else None


def _holder(settings):
    try:
        if _is_per_node_grade_node(settings):
            return settings
        owner = settings.id_data
        if getattr(owner, "bl_idname", None) == PGGradeData.bl_idname:
            return owner
        if _is_shared_grade_node(owner):
            return owner
        pointer = settings.as_pointer()
        for node in getattr(owner, "nodes", ()):
            if not _is_grade_node(node):
                continue
            for name in ("pg_linear", "pg_tone", "pg_settings"):
                controls = getattr(node, name, None)
                if controls is not None and controls.as_pointer() == pointer:
                    return node
    except (AttributeError, ReferenceError, RuntimeError, ValueError):
        return None
    return None


def _linear_controls(owner):
    return owner if _is_per_node_grade_node(owner) else owner.pg_linear


def _tone_controls(owner):
    return owner if _is_per_node_grade_node(owner) else owner.pg_tone


def _grade_controls(owner):
    return owner if _is_per_node_grade_node(owner) else owner.pg_settings


def _warp_settings(settings):
    anchors = {
        field: tuple(float(getattr(settings, f"warp_{field}_{anchor}"))
                     for anchor in range(6))
        for field in FIELD_RANGES
    }
    # Files and keyframes authored with the former one-stop range can
    # supply out-of-range values. Bound the evaluated snapshot only.
    low, high = FIELD_RANGES["exposure_stops"]
    anchors["exposure_stops"] = tuple(
        min(high, max(low, value)) if math.isfinite(value) else value
        for value in anchors["exposure_stops"]
    )
    return Warp6Settings(
        **anchors,
        neutral_protection=_rna_bounded_float(settings.warp_neutral_protection, (.05, 1.)),
    )


def _property_values(settings, names):
    return tuple((name, getattr(settings, name) if settings.is_property_set(name) else None)
                 for name in names)


def _write_properties(settings, writes):
    """Apply one RNA transaction, preserving unset properties on rollback."""
    previous = _property_values(settings, (name for name, _ in writes))
    changes = [(name, value) for (name, value), (_, old) in zip(writes, previous)
               if value != old]
    if not changes:
        return False

    def assign(items):
        for name, value in items:
            if value is None:
                settings.property_unset(name)
            else:
                setattr(settings, name, value)

    with _suspend(settings):
        try:
            assign(changes)
        except (AttributeError, ReferenceError, RuntimeError, ValueError):
            assign(previous)
            raise
    return True


@dataclass(frozen=True)
class _WarpOrigin:
    warp: Warp6Settings
    authored: tuple[tuple[str, float | None], ...]

    @classmethod
    def capture(cls, settings):
        return cls(project_warp(_warp_settings(settings)),
                   _property_values(settings, _WARP_SHAPE_FIELDS))

    def writes(self, projected):
        if projected == self.warp:
            return self.authored
        writes = []
        for name, prior in self.authored:
            field, index = _WARP_SHAPE_FIELDS[name]
            value = projected.field(field)[index]
            # Compensation that unwinds to an unset shape default releases it.
            writes.append((name, None if value == 0. and prior is None else value))
        return tuple(writes)


def _warp_authoring_transform(field, anchor):
    name = f"warp_{field}_{anchor}"

    def transform(settings, value, prior, is_set):
        if settings.as_pointer() in _syncing or _frame_change_active:
            return value
        gesture = _sidebar_warp_for(settings, name)
        # RNA's set transform runs before Blender stores the requested scalar.
        # This also supplies a correct starting grade for a typed or scripted edit.
        origin = gesture.origin if gesture is not None else _WarpOrigin.capture(settings)
        projected = project_warp(origin.warp, active_field=field, active_index=anchor,
                                 requested=value)
        writes = origin.writes(projected)
        _write_properties(settings, tuple(item for item in writes if item[0] != name))
        active = dict(writes)[name]
        return 0. if active is None else active

    def update(settings, context):
        if settings.as_pointer() in _syncing or _frame_change_active:
            return
        gesture = _sidebar_warp_for(settings, name)
        if gesture is not None:
            # Blender has just materialized the edited property. Returning to
            # an unset starting value must also restore its native unset state.
            original = dict(gesture.origin.authored)[name]
            if original is None and getattr(settings, name) == 0.:
                with _suspend(settings):
                    settings.property_unset(name)
        _grade_settings_changed(settings, context)

    return {"set_transform": transform, "update": update}


@contextmanager
def _suspend(settings):
    pointer = settings.as_pointer()
    already_syncing = pointer in _syncing
    _syncing.add(pointer)
    try:
        yield
    finally:
        if not already_syncing:
            _syncing.discard(pointer)


def _copy_linear(source, target):
    with _suspend(target):
        for name in _LINEAR_FIELDS:
            setattr(target, name, getattr(source, name))


def _reset_linear(settings):
    with _suspend(settings):
        for name in _LINEAR_FIELDS:
            if settings.is_property_set(name):
                settings.property_unset(name)


def _copy_tone(source, target):
    with _suspend(target):
        for name in _TONE_FIELDS:
            setattr(target, name, getattr(source, name))


def _reset_tone(settings):
    with _suspend(settings):
        for name in _TONE_FIELDS:
            if settings.is_property_set(name):
                settings.property_unset(name)


def _copy_grade_controls(source, target):
    with _suspend(target):
        for name in _GRADE_FIELDS:
            setattr(target, name, getattr(source, name))


def _reset_grade_controls(settings, fields=_GRADE_FIELDS):
    with _suspend(settings):
        for name in fields:
            if settings.is_property_set(name):
                settings.property_unset(name)


def _make_grade(source=None):
    grade = bpy.data.node_groups.new(
        localization.tr("node.grade.title"), PGGradeData.bl_idname
    )
    try:
        if source is not None:
            if _is_shared_grade_node(source):
                source = source.pg_grade
            if source is None:
                return grade
            _copy_linear(_linear_controls(source), grade.pg_linear)
            _copy_tone(_tone_controls(source), grade.pg_tone)
            _copy_grade_controls(_grade_controls(source), grade.pg_settings)
    except BaseException:
        if grade.users == 0:
            bpy.data.node_groups.remove(grade)
        raise
    return grade


def _animated_values_for_node(node):
    if not _is_per_node_grade_node(node):
        return ()
    return tuple((name, float(getattr(node, name)))
                 for name in (*_LINEAR_FIELDS, *_ANIMATABLE_TONE_FIELDS,
                              *_ANIMATABLE_GRADE_FIELDS))


def _insert_node_keyframes(node, fields, frame):
    failures = []
    for data_path in fields:
        try:
            inserted = node.keyframe_insert(data_path=data_path, frame=frame)
            if not inserted:
                failures.append(RuntimeError("Blender rejected a Per-Node Grade keyframe"))
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError) as error:
            failures.append(error)
    if failures:
        raise ExceptionGroup("Could not insert Auto Key Per-Node Grade values", failures)


def _working_space():
    colorspace = getattr(bpy.data, "colorspace", None)
    if colorspace is None:
        return "Linear Rec.709"
    interop = getattr(colorspace, "working_space_interop_id", "")
    names = {
        "lin_rec709_scene": "Linear Rec.709",
        "lin_rec2020_scene": "Linear Rec.2020",
        "lin_ap1_scene": "ACEScg",
    }
    name = names.get(interop, getattr(colorspace, "working_space", "Linear Rec.709"))
    if name not in SPACES:
        raise ValueError("Unsupported Blender working color space: " + str(name))
    return name


def _linear_settings(settings):
    return LinearSettings(
        exposure=settings.exposure,
        source_xy=(_rna_bounded_float(settings.source_x, (D65[0],)),
                   _rna_bounded_float(settings.source_y, (D65[1],))),
        balance=(-settings.cr_balance, -settings.yb_balance),
        spread=(settings.cr_spread, settings.yb_spread),
        heading=(settings.cr_heading, settings.yb_heading),
    )


def _linear_owner_for_node(node):
    if _is_shared_grade_node(node):
        return node.pg_grade
    return node if _is_per_node_grade_node(node) else None


def _peak_owner_for_node(node):
    if _is_stack_node(node):
        return _stack_active_grade(node)
    return _linear_owner_for_node(node)


def _scope_linear_settings(node):
    owner = _linear_owner_for_node(node)
    if owner is None:
        raise ValueError("Select a Grade datablock to use the vectorscope")
    return _linear_settings(_linear_controls(owner))


def _scope_tone_settings(node):
    owner = _linear_owner_for_node(node)
    if owner is None:
        raise ValueError("Select a Grade datablock to use the Tone Gizmo")
    return _tone_settings(_tone_controls(owner))


def _scope_grade_settings(node, frame=None, context=None, inspect_output=False):
    """Return complete settings for the selected Grade node."""
    del frame, context
    if _is_stack_node(node):
        return Settings(space=_working_space())
    if not _is_grade_node(node):
        raise ValueError("Select a Grade node to use the Vectorscope")
    space = _working_space()
    owner = _linear_owner_for_node(node)
    if inspect_output and owner is not None:
        return _grade_settings(owner, space)
    if node.mute or getattr(node, "pg_use_bake", False):
        # The capture already contains the displayed pixels. The selected
        # peak sets the scope axes even when the editable Grade is bypassed.
        tone = (ToneSettings() if owner is None else
                ToneSettings(peak_nits=int(_tone_controls(owner).peak_nits)))
        return Settings(space=space, tone=tone)
    return Settings(space=space) if owner is None else _grade_settings(owner, space)


def _scope_output_settings(node):
    return _working_space(), _output_settings(node), _inspecting(node)


def _set_inspection(node, key=None):
    record = _node_stores.get(node.as_pointer())
    if record is None or _lifecycle.reset_pending:
        return
    failures = _dispatch(node, node_policy.Event("inspection", affected_only=key is not None))
    if failures:
        raise ExceptionGroup("Grade inspection failed", list(failures))
    if record["state"].affected_only:
        record["inspection_editor"] = key


def _end_inspection(key):
    for record in tuple(_node_stores.values()):
        if record.get("inspection_editor") == key:
            _set_inspection(record["node"])


def _end_all_inspections():
    failures = []
    for record in tuple(_node_stores.values()):
        if record["state"].affected_only:
            try:
                _set_inspection(record["node"])
            except ReferenceError:
                continue
            except Exception as error:
                failures.append(error)
    if failures:
        raise ExceptionGroup("Could not restore Grade output", failures)


def _toggle_output(key, node, control):
    if control == "limit_to_gamut":
        node.limit_to_gamut = not node.limit_to_gamut
        _push_gesture_undo(key[0])
    elif control == "affected_only":
        if _inspecting(node):
            _set_inspection(node)
        elif not node.mute:
            _end_inspection(key)
            _set_inspection(node, key)
    else:
        raise ValueError("Unknown Output control")


def _scope_appearance_settings(node):
    _owner, settings = _grade_settings_for_node(node)
    if settings is None:
        return AppearanceSettings()
    return _nonlinear_settings(settings)[2]


def _scope_warp_settings(node):
    """Return the projected Warp settings used by the Warp Gizmo."""
    _owner, settings = _grade_settings_for_node(node)
    if settings is None:
        return Warp6Settings()
    return _nonlinear_settings(settings)[0]


def _scope_warp_origin(node):
    owner, settings = _grade_settings_for_node(node)
    if owner is None:
        raise ValueError("Select a Grade datablock to use the Warp Gizmo")
    return _WarpOrigin.capture(settings)


def _scope_adaptance_settings(node):
    """Return the authoritative Adaptance settings used by the Warp Gizmo."""
    _owner, settings = _grade_settings_for_node(node)
    if settings is None:
        return AdaptanceSettings()
    return _nonlinear_settings(settings)[1]


def _kernel_signature(tree_type, settings, working_space):
    if isinstance(settings, Settings):
        return _signature(tree_type, _snapshot_values(settings), working_space)
    owner = _holder(settings)
    snapshot = (_grade_settings(owner, working_space) if owner is not None
                else Settings(linear=_linear_settings(settings), space=working_space))
    return _signature(tree_type, _snapshot_values(snapshot), working_space)


def _signature(kind, values, working_space):
    payload = json.dumps(
        (_KERNEL_SCHEMA, kind, working_space, values),
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _tone_input_nits(settings):
    # RNA stores binary32 controls; recover exact declared defaults and endpoints.
    return tuple(_rna_bounded_float(getattr(settings, name), (TONE_DEFAULTS[name], *limits))
                 for name, limits in zip(TONE_LEVEL_FIELDS, TONE_LIMITS))


def _tone_settings(settings):
    return ToneSettings(
        input_nits=_tone_input_nits(settings), fit=settings.fit, peak_nits=int(settings.peak_nits),
        black_compression_nits=settings.black_compression_nits,
    )


def _rna_bounded_float(value, limits):
    """Recover the declared limit from its binary32 RNA representation."""
    value = float(value)
    for boundary in limits:
        if value == float(np.float32(boundary)):
            return boundary
    return value


def _output_settings(settings):
    return OutputSettings(settings.limit_to_gamut, **{
        name: _rna_bounded_float(getattr(settings, name), (OUTPUT_DEFAULTS[name], *limits))
        for name, limits in OUTPUT_LIMITS.items()
    })


def _nonlinear_settings(settings):
    # F-curves evaluate scalar channels independently. Project the complete
    # frame once all channels have arrived, without rewriting the animation.
    warp = project_warp(_warp_settings(settings))
    targets = tuple(tuple(float(getattr(settings, f"adaptance_{axis}_{row}"))
                        for axis in ("a", "b")) for row in range(4))
    adaptance = AdaptanceSettings(targets=targets)
    appearance = AppearanceSettings(**{
        name: _rna_bounded_float(getattr(settings, name), (_GRADE_DEFAULTS[name], *limits))
        for name, limits in APPEARANCE_LIMITS.items()
    })
    return warp, adaptance, appearance


def _raw_grade_settings(owner, working_space):
    warp, adaptance, appearance = _nonlinear_settings(_grade_controls(owner))
    return Settings(linear=_linear_settings(_linear_controls(owner)),
                    tone=_tone_settings(_tone_controls(owner)), warp=warp,
                    adaptance=adaptance, appearance=appearance,
                    space=working_space)


def _grade_settings(owner, working_space):
    return _raw_grade_settings(owner, working_space)


def _snapshot_values(settings):
    if isinstance(settings, LinearSettings):
        settings = Settings(linear=settings)
    linear = settings.linear
    tone = settings.tone
    warp, adaptance, appearance = settings.warp, settings.adaptance, settings.appearance
    return tuple(float(value).hex() for value in (
        linear.exposure, *linear.source_xy,
        -linear.balance[0], -linear.balance[1],
        *linear.spread, *linear.heading,
        *tone.input_nits, tone.fit, tone.reference_nits, tone.peak_nits,
        tone.black_compression_nits,
        *warp.exposure_stops,
        *(value for row in warp.radial_spread for value in (row,)),
        *(value for row in warp.radial_hue_offset for value in (row,)),
        *(value for row in warp.perpendicular_spread for value in (row,)),
        *(value for row in warp.perpendicular_hue_offset for value in (row,)),
        warp.neutral_protection,
        *(value for pair in adaptance.targets for value in pair),
        *(getattr(appearance, name) for name in APPEARANCE_LIMITS),
    ))


def _preparation_signature(values, working_space):
    return _signature("grade-preparation", values, working_space)


def _retire_template_resource(kind, resource):
    """Retire an unpublished template candidate through resource effects."""
    def observe():
        try:
            return {"live": bool(resource.as_pointer()), "owned": True,
                    "users": resource.users, "protected": resource.use_fake_user}
        except ReferenceError:
            return {"live": False}

    def remove():
        collection = bpy.data.images if kind == "image" else bpy.data.node_groups
        collection.remove(resource, do_unlink=False)

    failures = run_resource_lifecycle({
        "observe": observe, "evict": lambda: None, "recheck": observe,
        "remove": remove,
    })
    if failures:
        raise ExceptionGroup("Could not retire template candidate", list(failures))


def _kernel(tree_type, prepared, working_space, signature, parameter_images=None,
            active_bank=0, generation=0):
    built = instantiate_grade(
        prepared, tree_type, parameter_images=parameter_images,
        active_bank=active_bank, generation=generation, retire=_retire_template_resource,
    )
    tree = built.tree
    try:
        tree[_KERNEL_KIND] = _KERNEL_SCHEMA
        tree["_perceptual_grade_grade_kernel"] = True
        tree[_KERNEL_SIGNATURE] = signature
        tree[_KERNEL_QUALITY] = "full"
        tree["_perceptual_grade_tree_type"] = tree_type
        tree["_perceptual_grade_working_space"] = working_space
        for image in built.images:
            if image not in built.borrowed_images:
                image["_perceptual_grade_image"] = signature
    except BaseException:
        built.dispose(unlink=True)
        raise
    return tree


def _stack_signature(entries, working_space, backend="GPU"):
    settings, directions = split_stack_entries(entries)
    return _stack_settings_signature(settings, working_space, directions, backend)


def _stack_settings_signature(settings, working_space, directions, backend="GPU"):
    if backend not in {"GPU", "CPU"}:
        raise ValueError("Grade Stack solver must be GPU or CPU")
    directions = stack_directions(len(settings), directions or None)
    values = tuple(_snapshot_values(item) for item in settings)
    payload = (STACK_COMPOSITION_SCHEMA, backend, values)
    if "INVERSE" in directions:
        payload += (STACK_INVERSE_SCHEMA, directions)
    return _signature("forward-stack", payload, working_space)


def _stack_kernel(tree_type, prepared, signature, quality):
    built = instantiate_stack(prepared, tree_type, retire=_retire_template_resource)
    tree = built.tree
    try:
        tree.name = localization.tr("datablock.stack")
        tree[_KERNEL_KIND] = _KERNEL_SCHEMA
        tree["_perceptual_grade_stack_kernel"] = True
        tree[_KERNEL_SIGNATURE] = signature
        tree[_KERNEL_QUALITY] = quality
        tree["_perceptual_grade_tree_type"] = tree_type
        tree["_perceptual_grade_working_space"] = prepared.space
        tree["_perceptual_grade_lut_signature"] = prepared.cube.signature
        if "INVERSE" in prepared.directions:
            diagnostics = prepared.diagnostics
            tree[_STACK_INVERSE_APPROXIMATE_VERTICES] = diagnostics["inverse_approximate_vertices"]
            tree[_STACK_INVERSE_MAX_RESIDUAL] = diagnostics["inverse_max_residual"]
        for image in built.images:
            image["_perceptual_grade_stack_image"] = signature
    except BaseException:
        built.dispose(unlink=True)
        raise
    return tree


def _fallback_kernel(mode, tree_type, *, vector=False):
    built = instantiate_fallback(
        mode, tree_type, vector=vector, retire=_retire_template_resource,
    )
    try:
        tree = built.tree
        tree["_perceptual_grade_tree_type"] = tree_type
        if mode == "pending":
            tree[_IDENTITY_KERNEL_KIND] = _KERNEL_SCHEMA
        else:
            tree[_ERROR_KERNEL_KIND] = _KERNEL_SCHEMA
        return built
    except BaseException:
        built.dispose(unlink=True)
        raise


# pg-book: technical-report/en#grade-policy.resources
def _retain_fallback_kernel(tree):
    failures = run_resource_lifecycle(_resource_retirement_operations(tree))
    if failures:
        raise ExceptionGroup("Could not retain fallback kernel", list(failures))


def _acquire_fallback_kernel(mode, tree_type, *, vector=False, preferred=None):
    """Find or append a validated fallback and retain it for undo history."""
    candidates = ([preferred] if preferred is not None else [])
    candidates.extend(tree for tree in bpy.data.node_groups if tree is not preferred)
    for tree in candidates:
        if getattr(tree, "bl_idname", None) != tree_type:
            continue
        if not validate_fallback_instance(tree, mode, vector=vector):
            continue
        tree[_IDENTITY_KERNEL_KIND if mode == "pending" else _ERROR_KERNEL_KIND] = _KERNEL_SCHEMA
        tree["_perceptual_grade_tree_type"] = tree_type
        _retain_fallback_kernel(tree)
        return tree

    built = _fallback_kernel(mode, tree_type, vector=vector)
    tree = built.tree
    try:
        if not validate_fallback_instance(tree, mode, vector=vector):
            raise RuntimeError("Appended fallback failed its structure receipt")
        tree["_perceptual_grade_tree_type"] = tree_type
        tree[_IDENTITY_KERNEL_KIND if mode == "pending" else _ERROR_KERNEL_KIND] = _KERNEL_SCHEMA
        _retain_fallback_kernel(tree)
    except BaseException:
        built.dispose(unlink=True)
        raise
    built.tree = None
    built.images = ()
    built.helper_groups = ()
    return tree


def _settings_for_node(node, working_space=None):
    working_space = working_space or _working_space()
    if _is_stack_node(node):
        return tuple(
            StackEntrySettings(_grade_settings(entry.grade, working_space), entry.direction)
            for entry in node.pg_stack_entries
            if entry.enabled and entry.grade is not None
        )
    if _is_shared_grade_node(node) and node.pg_grade is not None:
        return _grade_settings(node.pg_grade, working_space)
    return _grade_settings(node, working_space)


def _kernel_is_current(kernel, tree_type, signature, quality="full", stack=None,
                       *, validate_graph=True):
    try:
        if tree_type in (SHADER_TREE, COMPOSITOR_TREE):
            kernel = bake_graph.live_tree(kernel)
        if kernel is None or kernel.get(_KERNEL_KIND) != _KERNEL_SCHEMA:
            return False
        if (kernel.get("_perceptual_grade_tree_type") != tree_type
                or kernel.get(_KERNEL_SIGNATURE) != signature
                or kernel.get(_KERNEL_QUALITY, "full") != quality):
            return False
        is_stack_kernel = bool(kernel.get("_perceptual_grade_stack_kernel"))
        if stack is not None and is_stack_kernel != stack:
            return False
        if is_stack_kernel:
            # Stack topology and its packed atlas are derived assets.  A
            # matching policy signature alone must not adopt a damaged or
            # legacy graph as current.
            return validate_stack_instance(kernel, deep=validate_graph)
        if not is_stack_kernel:
            if validate_graph:
                valid = _parameter_kernel_valid(kernel)
            else:
                valid = _parameter_kernel_receipt_current(kernel)
            if not valid:
                return False
            active = kernel.get(PARAMETER_ACTIVE_BANK)
            image = kernel.get(PARAMETER_BANK_BINDINGS[active])
            if (kernel.get(PARAMETER_SIGNATURE) is None
                    or kernel.get(PARAMETER_SIGNATURE) != image.get(PARAMETER_SIGNATURE)):
                return False
        return True
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def _kernel_error_text(node):
    return localization.tr("error.output_magenta") if node.get(_NODE_ERROR) else ""


def _animation_error_text(node):
    return localization.tr("error.autokey_failed") if node.get(_NODE_ANIMATION_ERROR) else ""


_LEGACY_PENDING_MESSAGES = {
    "Updating - waiting for compositor result": "status.waiting_compositor",
    "Updating - showing last-good result": "status.showing_last_good",
    "Preparing Grade - showing identity preview": "status.preparing_identity",
}


def _pending_message(node):
    pending = node.get(_NODE_PENDING)
    if not pending:
        # A native reader can delay reconciliation past the frame's first draw.
        if (_frame_reconcile_scenes and _is_per_node_grade_node(node)
                and not node.get(_NODE_ERROR)
                and not _showing_bake(node)):
            record = _node_stores.get(node.as_pointer())
            if (record is not None and record["state"].applied_signature is not None
                    and record["state"].applied_signature != _settings_signature_for(node)):
                return localization.tr("status.showing_last_good")
        return None
    if isinstance(pending, str) and pending in localization.CATALOGS["en"]:
        message_id = pending
    else:
        legacy = _LEGACY_PENDING_MESSAGES.get(pending) if isinstance(pending, str) else None
        message_id = legacy or "status.updating"
    return localization.tr(message_id)


def _draw_node_status(node, layout):
    pending = _pending_message(node)
    if pending:
        layout.label(text=pending, icon="TIME")
    if node.get(_NODE_ERROR):
        layout.label(text=_kernel_error_text(node), icon="ERROR")
    if node.get(_NODE_ANIMATION_ERROR):
        layout.label(text=_animation_error_text(node), icon="ERROR")


def _visible_compositor_scenes(scenes):
    """Scenes with a visible Viewer/backdrop or an observed evaluation."""
    if not scenes:
        return ()
    expected = set()
    if _grade_resources is not None:
        evaluation = _grade_resources.gate.current_compositor()
        if evaluation is not None and evaluation[0] in scenes:
            expected.add(evaluation[0])
    for manager in tuple(bpy.data.window_managers):
        for window in tuple(manager.windows):
            try:
                scene = window.scene.as_pointer()
                if scene not in scenes:
                    continue
                for area in tuple(window.screen.areas):
                    space = area.spaces.active
                    backdrop = (area.type == "NODE_EDITOR"
                                and space.tree_type == COMPOSITOR_TREE
                                and space.show_backdrop)
                    image = getattr(space, "image", None) if area.type == "IMAGE_EDITOR" else None
                    viewer = image is not None and image.type == "COMPOSITING"
                    if backdrop or viewer:
                        expected.add(scene)
                        break
            except (AttributeError, ReferenceError, RuntimeError):
                continue
    return tuple(expected)


def _compositor_output_pending(node, expected_scenes=None):
    try:
        if node.id_data.bl_idname != COMPOSITOR_TREE:
            return False
        pointer = node.as_pointer()
        record = _node_stores.get(pointer)
        if record is None:
            return False
        if expected_scenes is None:
            expected_scenes = _visible_compositor_scenes(_compositor_scene_bindings((record,)))
        return _compositor_receipts.awaiting(pointer, expected_scenes)
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def _refresh_compositor_presentation(record, expected_scenes=None):
    """Consume presentation authorization without rebuilding a Grade graph."""
    state, effects = node_policy.step(record["state"], node_policy.Event("presentation"))
    record["state"] = state
    if effects.output_mode is not None:
        _apply_output_presentation(record["node"], effects.output_mode, effects.error,
                                   expected_scenes)


def _record_compositor_bindings(records):
    """Record successful bindings only after their version is activated."""
    live_records = []
    baked_nodes = []
    for record in records:
        node = record["node"]
        if node.id_data.bl_idname != COMPOSITOR_TREE:
            continue
        pointer = node.as_pointer()
        if _showing_bake(node):
            baked_nodes.append(pointer)
        else:
            live_records.append(record)
    nodes_by_scene = {
        identity: nodes
        for identity, (_scene, nodes) in _compositor_scene_bindings(live_records).items()
    }
    # Resolve every RNA identity before changing the plain map, then return
    # rollback facts before the caller dispatches fallible presentation work.
    if not nodes_by_scene and not baked_nodes:
        return {}
    return _compositor_receipts.bind(nodes_by_scene, baked_nodes=baked_nodes)


def _publish_compositor_binding(record):
    with _grade_resources.gate.graph_commit():
        previous = _record_compositor_bindings((record,))
        if not previous:
            return
        try:
            _refresh_compositor_presentation(record)
            _tag_compositor_outputs((record,))
        except Exception as error:
            _compositor_receipts.restore(previous)
            failures = _fail_installation((record,), None, error)
            if failures:
                raise ExceptionGroup(
                    "Could not deliver compositor output", [error, *failures],
                ) from error
            raise


def _restore_compositor_bindings(previous):
    _compositor_receipts.restore(previous)
    failures = []
    for pointer in {pointer for _scene, pointer in previous}:
        record = _node_stores.get(pointer)
        if record is not None:
            try:
                _refresh_compositor_presentation(record)
            except Exception as error:
                failures.append(error)
    if failures:
        raise RuntimeError("Could not restore Grade compositor presentation: "
                           + "; ".join(str(error) for error in failures)) from failures[0]


def _forget_compositor_node(pointer):
    _compositor_receipts.forget(pointer)


def _reset_compositor_receipts():
    _compositor_receipts.reset()


def _live_compositor_records():
    live = {}
    for pointer, record in tuple(_node_stores.items()):
        node = record["node"]
        try:
            if (record["state"].applied_signature is None
                    or node.id_data.bl_idname != COMPOSITOR_TREE
                    or _showing_bake(node)):
                continue
            tree = _bake_wrapper(node)
            selector = bake_graph.marked(tree, bake_graph.SELECTOR)
            if tree is not None and (selector is None or selector.inputs["Switch"].default_value):
                continue
            live[pointer] = record
        except (AttributeError, KeyError, ReferenceError, RuntimeError):
            continue
    return live


def _consume_compositor_membership(effects, scenes):
    attached = effects.reevaluate_scenes
    if not attached:
        return
    try:
        with _grade_resources.gate.graph_commit():
            for identity in attached:
                _request_compositor_evaluation(scenes[identity][0])
    except Exception as error:
        # Keep detachments. An evaluation racing a failed or deferred request
        # cannot acknowledge the fresh generation assigned by the retry.
        additions = {pair: None for pair, old in effects.previous.items() if old is None}
        _compositor_receipts.restore(additions)
        if not isinstance(error, PublicationDeferred):
            print("Perceptual Grade compositor scene reconciliation failed:", error)


def _collect_compositor_receipts():
    if _lifecycle.reset_pending or threading.current_thread() is not threading.main_thread():
        return
    _compositor_receipts.collect()
    live = _live_compositor_records()
    scenes = _compositor_scene_bindings(live.values())
    effects = _compositor_receipts.reconcile({
        identity: nodes for identity, (_scene, nodes) in scenes.items()
    })
    _consume_compositor_membership(effects, scenes)
    # Reconcile visibility changes too: a hidden Viewer must not leave the
    # node permanently marked Updating when no evaluation is expected.
    visible = {}
    for identity in _visible_compositor_scenes(scenes):
        for pointer in scenes[identity][1]:
            visible.setdefault(pointer, []).append(identity)
    for pointer in live.keys() | {node for _scene, node in effects.previous}:
        record = _node_stores.get(pointer)
        if record is not None:
            try:
                _refresh_compositor_presentation(record, visible.get(pointer, ()))
            except (AttributeError, ReferenceError, RuntimeError) as error:
                print("Perceptual Grade compositor presentation failed:", error)


def _apply_output_presentation(node, mode, error, expected_scenes=None):
    using_bake = _showing_bake(node)
    awaiting_compositor = (mode == "current" and not using_bake
                           and _compositor_output_pending(node, expected_scenes))
    values = {}
    if mode == "error":
        print("Perceptual Grade output failed:", error)
        values[_NODE_ERROR] = True
    elif using_bake:
        if mode != "current":
            values[_NODE_PENDING] = "status.updating"
    elif awaiting_compositor:
        values[_NODE_PENDING] = "status.waiting_compositor"
    elif mode != "current":
        values[_NODE_PENDING] = (
            "status.showing_last_good" if mode == "preview"
            else "status.preparing_identity"
        )
    for key in (_NODE_ERROR, _NODE_PENDING, _NODE_ERROR_REASON):
        if key in values:
            if node.get(key) != values[key]:
                node[key] = values[key]
        elif key in node:
            del node[key]
    custom = mode != "current" or awaiting_compositor
    if node.use_custom_color != custom:
        node.use_custom_color = custom
    if custom:
        color = (0.65, 0.04, 0.04) if mode == "error" else (0.65, 0.32, 0.04)
        if any(abs(a-b) > 1e-6 for a, b in zip(node.color, color)):
            node.color = color


def _socket_default_value(socket):
    value = socket.default_value
    if not isinstance(value, (str, bytes)) and hasattr(value, "__len__"):
        return tuple(value)
    return value


def _kernel_snapshot(node):
    tree = node.id_data
    tree_links = tuple(tree.links)

    # A kernel swap recreates the Grade sockets. Its neighbors retain their
    # sockets, and their display names need not be unique.
    def socket_key(socket):
        return socket.name if socket.node == node else socket

    links = tuple(
        (socket_key(link.from_socket), socket_key(link.to_socket), link.is_muted)
        for link in tree_links
        if link.from_node == node or link.to_node == node
    )
    multi_input_groups = {}
    for link in tree_links:
        if link.from_node != node or not getattr(link.to_socket, "is_multi_input", False):
            continue
        target_socket = link.to_socket
        if target_socket.as_pointer() in multi_input_groups:
            continue
        incoming = [
            (index, candidate)
            for index, candidate in enumerate(tree_links)
            if candidate.to_socket == target_socket
        ]
        incoming.sort(key=lambda item: (
            getattr(item[1], "multi_input_sort_id", item[0]), item[0]
        ))
        multi_input_groups[target_socket.as_pointer()] = (
            target_socket,
            tuple((socket_key(candidate.from_socket), candidate.is_muted)
                  for _index, candidate in incoming),
        )
    return {
        "kernel": node.node_tree,
        "values": tuple(
            (socket.name, _socket_default_value(socket))
            for socket in node.inputs if hasattr(socket, "default_value")
            and socket.name != "Affected Only" and socket.name not in OUTPUT_INPUTS.values()
        ),
        "links": links,
        "multi_input_groups": multi_input_groups,
    }


def _restore_kernel_snapshot(node, kernel, snapshot):
    node.node_tree = kernel
    _restore_node_connections(node, snapshot)
    if node.node_tree != kernel:
        raise RuntimeError("Kernel replacement did not select the requested group")


def _restore_node_connections(node, snapshot):
    tree = node.id_data

    def resolve(key, grade_sockets):
        return grade_sockets[key] if isinstance(key, str) else key

    expected_links = tuple(
        (resolve(output, node.outputs), resolve(input_, node.inputs), muted)
        for output, input_, muted in snapshot["links"]
    )
    multi_input_groups = {
        pointer: (target, tuple((resolve(output, node.outputs), muted)
                                for output, muted in sources))
        for pointer, (target, sources) in snapshot["multi_input_groups"].items()
    }
    for link in tuple(tree.links):
        touches_node = link.from_node == node or link.to_node == node
        touches_multi_input = link.to_socket.as_pointer() in multi_input_groups
        if touches_node or touches_multi_input:
            tree.links.remove(link)

    for name, value in snapshot["values"]:
        socket = node.inputs.get(name)
        if socket is None:
            raise RuntimeError("Kernel replacement lost input socket " + name)
        if hasattr(socket, "default_value"):
            socket.default_value = value

    for target_socket, sources in multi_input_groups.values():
        for source_socket, muted in sources:
            tree.links.new(source_socket, target_socket).is_muted = muted

    for source_socket, target_socket, muted in expected_links:
        if target_socket.as_pointer() not in multi_input_groups:
            tree.links.new(source_socket, target_socket).is_muted = muted

    actual_values = tuple(
        (name, _socket_default_value(node.inputs[name]))
        for name, _value in snapshot["values"]
    )
    if actual_values != snapshot["values"]:
        raise RuntimeError("Kernel replacement did not preserve input values")
    expected_link_states = sorted((source.as_pointer(), target.as_pointer(), muted)
                                  for source, target, muted in expected_links)
    actual_link_states = sorted(
        (link.from_socket.as_pointer(), link.to_socket.as_pointer(), link.is_muted)
        for link in tree.links
        if link.from_node == node or link.to_node == node
    )
    if actual_link_states != expected_link_states:
        raise RuntimeError("Kernel replacement did not preserve node link state")
    for target_socket, sources in multi_input_groups.values():
        actual_sources = [
            (index, link)
            for index, link in enumerate(tree.links)
            if link.to_socket == target_socket
        ]
        actual_sources.sort(key=lambda item: (
            getattr(item[1], "multi_input_sort_id", item[0]), item[0]
        ))
        actual_states = tuple((link.from_socket.as_pointer(), link.is_muted)
                              for _index, link in actual_sources)
        expected_states = tuple((source.as_pointer(), muted) for source, muted in sources)
        if actual_states != expected_states:
            raise RuntimeError("Kernel replacement changed multi-input link state")


def _replace_node_kernel(node, kernel, *, emergency=False):
    snapshot = _kernel_snapshot(node)
    previous = snapshot["kernel"]
    if previous == kernel:
        return _live_kernel(node) if bake_graph.eligible(node) else previous
    previous_live = bake_graph.live_tree(previous) if bake_graph.eligible(node) else previous
    candidate = kernel
    if not emergency and bake_graph.eligible(node) and not (
            getattr(kernel, "get", lambda *_args: False)(bake_graph.WRAPPER)):
        if previous is not None and previous.get(bake_graph.WRAPPER):
            if bake_graph.structure_valid(previous):
                try:
                    bake_graph.replace_live(node, kernel)
                    bake_graph.synchronize(node, use_bake=_showing_bake(node))
                except Exception:
                    bake_graph.replace_live(node, previous_live)
                    raise
                return previous_live
            candidate = bake_graph.build(node, kernel, retire=_retire_template_resource)
        elif node.inputs.get("Vector") is not None:
            # Emergency output preserves the baked sampler's public Vector
            # socket. Recreate the ordinary wrapper when recovery succeeds.
            candidate = bake_graph.build(node, kernel, retire=_retire_template_resource)
        # Keep ordinary Grade publication compatible with the existing direct
        # kernel contract. The private wrapper is installed lazily when a
        # node actually enters baked mode.
    try:
        _restore_kernel_snapshot(node, candidate, snapshot)
        if bake_graph.eligible(node) and candidate.get(bake_graph.WRAPPER):
            bake_graph.synchronize(node, use_bake=_showing_bake(node))
            # Lazy wrapper installation can recreate sockets outside a Grade
            # request or publication. Reapply this reader's inspection policy.
            _reconcile_inspection(node)
    except Exception as replacement_error:
        try:
            _restore_kernel_snapshot(node, previous, snapshot)
        except Exception as rollback_error:
            raise RuntimeError(
                "Kernel replacement failed and graph rollback failed: "
                + str(rollback_error)
            ) from replacement_error
        if candidate is not kernel:
            _retire_template_resource("group", candidate)
        raise
    if candidate is not kernel:
        _retire_kernels((previous,))
    return previous_live


def _apply_output_kernel(node, mode):
    if mode not in {"pending", "error"}:
        return
    if mode == "error" and _kernel_for_node(node) is not None:
        current = _kernel_for_node(node)
        if current.get(_ERROR_KERNEL_KIND) == _KERNEL_SCHEMA and validate_fallback_instance(
                current, mode, vector=node.inputs.get("Vector") is not None):
            return
    # A pending live child can be replaced inside a selected bake wrapper.
    # A kernel failure must expose the emergency output even with Use Bake on.
    keep_bake = (mode == "pending" and getattr(node, "pg_use_bake", False)
                 and _bake.toggle_available(node))
    if not keep_bake and bake_graph.eligible(node):
        _bake.set_mode(node, False, reconcile=False)
    kernel = _acquire_fallback_kernel(
        mode, node.id_data.bl_idname,
        vector=not keep_bake and node.inputs.get("Vector") is not None,
        preferred=_kernel_for_node(node) if keep_bake else node.node_tree,
    )
    _replace_node_kernel(node, kernel, emergency=not keep_bake)


def _output_bound(node):
    """Compare the native reader with the node's authoritative float32 RNA."""
    try:
        return all((socket := node.inputs.get(name)) is not None
                   and socket.hide and not socket.is_linked
                   and socket.default_value == float(getattr(node, field))
                   for field, name in OUTPUT_INPUTS.items())
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def _apply_output_binding(node, effects):
    if effects.dispose or effects.output_mode is None:
        return
    # Pending/error groups never consume Output. Hide their interface even
    # when bad inputs on a previous kernel caused the failure.
    live = effects.output_mode in {"current", "preview"}
    changed = False
    for field, name in OUTPUT_INPUTS.items():
        socket = node.inputs.get(name)
        if socket is None or socket.is_linked:
            if live:
                raise RuntimeError(f"Missing or linked private Grade input: {name}")
            continue
        if not socket.hide:
            socket.hide = True
        if live and socket.default_value != float(getattr(node, field)):
            socket.default_value = float(getattr(node, field))
            changed = True
    if live and not _output_bound(node):
        raise RuntimeError("Could not synchronize Grade Output")
    if changed and node.id_data.bl_idname == COMPOSITOR_TREE:
        record = _node_stores.get(node.as_pointer())
        if record is not None:
            _record_compositor_bindings((record,))
            _tag_compositor_outputs((record,))


def _apply_inspection_effect(node, effects):
    """The outer input belongs to this node, even for shared Grade readers."""
    enabled = effects.affected_only
    if enabled is None:
        return
    record = _node_stores.get(node.as_pointer())
    if effects.dispose and record is None:
        return
    if record is not None and not enabled:
        record.pop("inspection_editor", None)
    socket = node.inputs.get("Affected Only")
    if socket is None:
        if enabled:
            raise RuntimeError("Grade kernel has no inspection input")
        return
    if socket.is_linked:
        raise RuntimeError("The private Grade inspection input cannot be linked")
    if not socket.hide:
        socket.hide = True
    changed = socket.default_value != float(enabled)
    if changed:
        socket.default_value = float(enabled)
    if effects.dispose:
        return
    if _bake_wrapper(node) is not None and getattr(node, "pg_use_bake", False):
        changed |= bake_graph.synchronize(node, use_bake=not enabled)
    if changed:
        # The selector changes this reader's trace before the next scope poll.
        vectorscope_ui.appearance_changed(node)
    if (changed and record is not None and record["state"].applied_signature is not None
            and node.id_data.bl_idname == COMPOSITOR_TREE):
        _record_compositor_bindings((record,))
        _tag_compositor_outputs((record,))


def _reconcile_inspection(node, *, copied=False):
    record = None if copied else _node_stores.get(node.as_pointer())
    state = node_policy.new() if record is None else record["state"]
    _, effects = node_policy.step(
        state, node_policy.Event("inspection", affected_only=state.affected_only))
    _apply_output_binding(node, effects)
    _apply_inspection_effect(node, effects)


def _apply_output_effect(node, effects, *, retire=True):
    if effects.output_mode is None:
        return
    failures = []
    previous = getattr(node, "node_tree", None)
    previous_live = bake_graph.live_tree(previous)
    for operation, args in (
        (_apply_output_kernel, (node, effects.output_mode)),
        (_apply_output_binding, (node, effects)),
        (_apply_inspection_effect, (node, effects)),
        (_apply_output_presentation, (node, effects.output_mode, effects.error)),
    ):
        try:
            operation(*args)
        except Exception as failure:
            failures.append(failure)
    current = getattr(node, "node_tree", None)
    if retire and previous != current:
        failures.extend(_retire_kernels((previous,)))
    elif retire and previous_live != bake_graph.live_tree(current):
        failures.extend(_retire_kernels((previous_live,)))
    if failures:
        if len(failures) == 1:
            raise failures[0]
        raise ExceptionGroup("Could not apply Grade output policy", failures)


def _source_for(node, working_space):
    if _is_stack_node(node):
        key = ("stack-node", node.as_pointer(), working_space)
        return _preparation_sources.setdefault(key, object())
    grade = node.pg_grade if _is_shared_grade_node(node) else None
    owner = ("grade", grade.as_pointer()) if grade is not None else ("node", node.as_pointer())
    key = (*owner, working_space)
    return _preparation_sources.setdefault(key, object())


def _release_source(source):
    if source is None or any(record.get("source") is source for record in _node_stores.values()):
        return
    for key, token in tuple(_preparation_sources.items()):
        if token is source:
            del _preparation_sources[key]
    _scheduled_preparations.pop(source, None)
    preparation_polling.release_source(
        source, _preparation_runtime, _scheduler,
    )
    if _grade_resources is not None:
        _grade_resources.forget(source)


def _kernel_belongs_to_node(node, kernel):
    if _is_stack_node(node):
        return True
    kernel = bake_graph.live_tree(kernel)
    if kernel is None:
        return False
    return _grade_resources.belongs_to(node, kernel)


def _record_for(node, desired_signature=None, source=None):
    pointer = node.as_pointer()
    _index_output_node(node)
    record = _node_stores.get(pointer)
    if record is not None and (source is None or record.get("source") is source):
        record["node"] = node
        return record
    previous_state = record["state"] if record is not None else None
    gesture_active = _gesture_is_active(pointer)
    if record is not None:
        del _node_stores[pointer]
        _forget_compositor_node(pointer)
        _release_source(record.get("source"))

    applied_signature = None
    applied_quality = None
    kernel = _kernel_for_node(node)
    kernel_quality = kernel.get(_KERNEL_QUALITY, "full") if kernel is not None else "full"
    belongs = kernel is not None and _kernel_belongs_to_node(node, kernel)
    # Adoption validates the persisted graph before recording it as applied.
    if belongs and previous_state is not None \
            and previous_state.error is None \
            and previous_state.applied_signature is not None \
            and _kernel_is_current(
                kernel, node.id_data.bl_idname, previous_state.applied_signature,
                previous_state.applied_quality or "full", stack=_is_stack_node(node)):
        applied_signature = previous_state.applied_signature
        applied_quality = previous_state.applied_quality or "full"
    elif (belongs and desired_signature is not None and _kernel_is_current(
            kernel, node.id_data.bl_idname, desired_signature,
            kernel_quality, stack=_is_stack_node(node))):
        applied_signature = desired_signature
        applied_quality = kernel_quality
    elif (_lifecycle_displaced_kernels is not None and belongs
          and desired_signature is not None and not _is_stack_node(node)):
        # After undo the evaluated frame may already differ from the restored
        # bank. Keep the validated reader tree attached as a preview while
        # publication stages the new frame into its inactive bank.
        previous_signature = kernel.get(_KERNEL_SIGNATURE)
        if previous_signature is not None and _kernel_is_current(
                kernel, node.id_data.bl_idname, previous_signature,
                kernel_quality, stack=False):
            applied_signature = previous_signature
            applied_quality = kernel_quality
    stack_entries = _stack_entry_observations(node) if _is_stack_node(node) else ()
    state = node_policy.new(
        desired_signature=desired_signature,
        applied_signature=applied_signature,
        applied_quality=applied_quality,
        gesture_active=gesture_active,
    )
    record = {"node": node, "state": state, "source": source,
              "stack": _is_stack_node(node),
              "stack_entries": stack_entries,
              "stack_backend": node.pg_stack_backend if _is_stack_node(node) else None}
    _node_stores[pointer] = record
    return record


def _ensure_timer():
    if _scheduler is not None:
        return
    if (_preparation_runtime is not None
            and (_preparation_runtime.pending or (_grade_resources is not None and _grade_resources.pending))
            and not _timer_registered(_preparation_tick)):
        _register_host_timer(_preparation_tick, first_interval=0.0)


# pg-book: technical-report/en#grade-policy.node-output
def _consume_effects(node, effects, preparation=None, record=None, defer_build=False,
                     *, recovery=None):
    if effects.dispose:
        failures = []
        for operation, args in ((_apply_inspection_effect, (node, effects)),
                                (_apply_node_disposal, (node,))):
            try:
                operation(*args)
            except Exception as error:
                failures.append(error)
        return tuple(failures)
    failures = []
    try:
        _apply_output_effect(node, effects)
    except Exception as error:
        failures.append(error)
        if effects.error is None and record is not None:
            if not _lifecycle.admits(
                    recovery, node.as_pointer() if recovery is not None else None):
                return tuple(failures)
            record["state"], failed_effects = node_policy.step(
                record["state"], node_policy.Event(
                    "installation_result", None, str(error)))
            try:
                _apply_output_effect(node, failed_effects)
            except Exception as fallback_error:
                failures.append(fallback_error)
            return tuple(failures)

    pointer = node.as_pointer() if recovery is not None else None
    if effects.rebuild:
        if not _lifecycle.admits(recovery, pointer):
            return tuple(failures)
        _bake.invalidate(node)
        failures.extend(error for _, error in _refresh_nodes((node,), recovery=recovery))

    if effects.prepare_signature is not None:
        if not _lifecycle.admits(recovery, pointer):
            return tuple(failures)
        try:
            if preparation is None or _preparation_runtime is None:
                raise RuntimeError("Grade preparation inputs or runtime are unavailable")
            source, signature, settings, working_space, lane, progressive, backend = preparation
            if signature != effects.prepare_signature:
                raise RuntimeError("Preparation effect does not match its snapshot")
            payload = settings if lane == "grade" else (settings, working_space, backend)
            request = (signature, payload, lane, progressive, record.get("playback_session"))
            if _scheduler is not None and recovery is None:
                _schedule_preparation(source, request)
            else:
                _scheduled_preparations.pop(source, None)
                _submit_preparation(source, request)
            if _grade_resources is not None:
                key = (source, lane)
                queued = _grade_resources.pending.get(key)
                if queued is not None and queued.error is not None:
                    del _grade_resources.pending[key]
            _ensure_timer()
        except Exception as error:
            failures.extend(_dispatch(node, node_policy.Event(
                "preparation_result", error=str(error),
                preparation_signature=effects.prepare_signature), recovery=recovery))
            failures.append(error)

    if effects.build_signature is not None and not defer_build:
        if not _lifecycle.admits(recovery, pointer):
            return tuple(failures)
        failures.extend(_fail_installation(
            (record or _record_for(node),), effects.build_signature,
            RuntimeError("Prepared Grade data is unavailable"), recovery=recovery))
    return tuple(failures)


def _dispatch_transition(node, record, event, preparation=None, defer_build=False,
                         *, transition=None, recovery=None):
    if transition is None:
        transition = node_policy.step(record["state"], event)
    record["state"], effects = transition
    failures = _consume_effects(node, effects, preparation, record, defer_build=defer_build,
                                recovery=recovery)
    return effects, failures


def _dispatch(node, event, preparation=None, *, recovery=None):
    global _reconciling
    if not _lifecycle.admits(recovery, node.as_pointer() if recovery is not None else None):
        return ()
    desired_signature = event.signature if event.kind == "request" else None
    if event.kind == "dispose":
        # A free callback can also arrive for a node that never initialized.
        # Do not inspect its derived kernel or create a new subscription.
        record = _node_stores.get(node.as_pointer())
        if record is None:
            record = {"state": node_policy.new()}
    else:
        record = _record_for(node, desired_signature)
    previous_reconciling = _reconciling
    _reconciling = True
    try:
        _effects, failures = _dispatch_transition(node, record, event, preparation,
                                                  recovery=recovery)
        return failures
    finally:
        _reconciling = previous_reconciling


def _request_node(node, working_space, snapshots=None, *, frame_scene=None, recovery=None):
    if not _lifecycle.admits(recovery, node.as_pointer() if recovery is not None else None):
        return ()
    if _is_shared_grade_node(node) and node.pg_grade is None:
        _reset_linear(node.pg_linear)
        _reset_tone(node.pg_tone)
        _reset_grade_controls(node.pg_settings)
    source = _source_for(node, working_space)
    snapshot = None if snapshots is None else snapshots.get(source)
    if snapshot is None:
        snapshot = _settings_for_node(node, working_space)
        if snapshots is not None:
            snapshots[source] = snapshot
    if _is_stack_node(node):
        snapshot = tuple(snapshot)
        backend = node.pg_stack_backend
        signature = preparation_signature = _stack_signature(snapshot, working_space, backend)
        lane = "lut"
    else:
        backend = None
        values = _snapshot_values(snapshot)
        signature = _signature(node.id_data.bl_idname, values, working_space)
        preparation_signature = _preparation_signature(values, working_space)
        lane = "grade"
        recording = timing_recording.active()
        if recording is not None:
            recording.track_request(node.as_pointer(), source, signature, preparation_signature,
                                    snapshot.linear.source_xy)
    record = _record_for(node, signature, source)
    if _is_per_node_grade_node(node):
        if frame_scene is not None:
            record["playback_session"] = _playback_sessions.get(frame_scene)
        elif record.get("playback_session") not in _playback_sessions.values():
            record.pop("playback_session", None)
    state = record["state"]
    failures = []
    needs_compositor_adoption = (
        node.id_data.bl_idname == COMPOSITOR_TREE and not _showing_bake(node)
        and state.applied_signature is not None
        and not _compositor_receipts.known(node.as_pointer())
    )
    current = True
    if state.applied_signature is not None:
        current = _kernel_is_current(
            _kernel_for_node(node), node.id_data.bl_idname, state.applied_signature,
            state.applied_quality or "full", stack=_is_stack_node(node),
            validate_graph=needs_compositor_adoption,
        )
    if needs_compositor_adoption and current:
        # Loaded/undone graphs can already satisfy demand and skip publication.
        adopt = record["stack"]
        if not adopt:
            resource = _grade_resources.resource(node, working_space)
            live_kernel = _kernel_for_node(node)
            adopt = (resource.generation is not None
                     and tuple(live_kernel.get(key) for key in PARAMETER_BANK_BINDINGS)
                     == resource.banks
                     and live_kernel.get(PARAMETER_ACTIVE_BANK) == resource.active_bank)
        if adopt:
            try:
                _publish_compositor_binding(record)
            except PublicationDeferred:
                # The compositor membership tick retries the unbound output.
                pass
    if not current:
        failures.extend(_dispatch(node, node_policy.Event(
            "installation_result", None, "Installed Grade kernel is missing or stale"),
            recovery=recovery))
    failures.extend(_dispatch(
        node, node_policy.Event(
            "request", signature,
            preparation_signature=preparation_signature,
        ),
        (source, preparation_signature, snapshot, working_space, lane,
         lane == "lut" and bool(state.gesture_active), backend),
        recovery=recovery,
    ))
    if ((getattr(node, "pg_use_bake", False)
         or _bake.receipt_signature(node) is not None)
            and recovery is None
            and (_scheduler is None or _scheduler.phase != "starting")):
        _bake.queue_reconcile((node,))
    return tuple(failures)


def _publication_signature(record, prepared):
    if record["stack"]:
        if not isinstance(prepared, _PreparedStack):
            raise TypeError("LUT preparation returned an invalid Stack result")
        return _stack_settings_signature(
            prepared.settings, prepared.space, prepared.directions, prepared.backend,
        )
    prepared_settings = Settings(
        linear=prepared.linear.settings,
        tone=prepared.tone.settings,
        warp=prepared.warp,
        adaptance=prepared.adaptance,
        appearance=prepared.appearance,
        space=prepared.space,
    )
    return _signature(
        record["node"].id_data.bl_idname,
        _snapshot_values(prepared_settings),
        prepared.space,
    )


def _playback_preview(record, session):
    return (session is not None and record.get("playback_session") == session
            and session in _playback_sessions.values())


def _publication_records(source, lane):
    records = []
    for pointer, record in tuple(_node_stores.items()):
        if record.get("source") is not source or lane != ("lut" if record["stack"] else "grade"):
            continue
        try:
            if record["node"].as_pointer() == pointer:
                records.append(record)
        except ReferenceError:
            continue
    return tuple(records)


def _stack_backend_for_source(source):
    records = _publication_records(source, "lut")
    return records[0]["node"].pg_stack_backend if records else "GPU"


def _handle_preparation_result(source, preparation_signature, prepared, error,
                               quality="full", lane="grade", admitted=False,
                               playback_session=None, *, recovery=None):
    global _reconciling
    transitions = []
    for record in _publication_records(source, lane):
        if not _lifecycle.admits(recovery, record["node"].as_pointer()):
            continue
        state = record["state"]
        current = preparation_signature == state.desired_preparation_signature
        playback_preview = _playback_preview(record, playback_session)
        if not current and (error is not None or not (state.gesture_active or playback_preview)):
            continue
        signature = None
        failure = error
        if failure is None:
            try:
                signature = _publication_signature(record, prepared)
            except Exception as invalid_preparation:
                if not current:
                    continue
                failure = invalid_preparation
        event = node_policy.Event(
            "preparation_result", signature, None if failure is None else str(failure),
            quality=quality, preparation_signature=preparation_signature,
            playback_preview=playback_preview,
        )
        transition = node_policy.step(state, event)
        if failure is not None or transition[1].build_signature is not None:
            transitions.append((record, event, transition, failure))

    # A deferred bank build must leave both the receipt and node state intact.
    if lane == "grade" and any(effects.build_signature is not None
                               for _, _, (_, effects), _ in transitions):
        if not _grade_resources.gate.retirement_allowed():
            raise PublicationDeferred("Grade bank publication requires quiescent readers")

    failures = []
    authorized_builds = {}
    previous_reconciling = _reconciling
    _reconciling = True
    try:
        for record, event, transition, failure in transitions:
            node = record["node"]
            if not _lifecycle.admits(recovery, node.as_pointer()):
                raise PublicationDeferred("Grade publication recovery was superseded")
            if failure is not None:
                failures.append(((node,), failure))
            if failure is None and transition[0] is record["state"]:
                effects, transition_failures = transition[1], ()
            else:
                effects, transition_failures = _dispatch_transition(
                    node, record, event, defer_build=True, transition=transition, recovery=recovery,
                )
            failures.extend(((node,), error) for error in transition_failures)
            if not transition_failures and effects.build_signature is not None:
                build_quality = effects.build_quality
                authorized_builds.setdefault(
                    (effects.build_signature, build_quality), []
                ).append(record)
        grade_records = []
        for (signature, build_quality), records in authorized_builds.items():
            if records[0]["stack"]:
                failures.extend(_build_and_install(
                    signature, tuple(records), prepared, build_quality, recovery=recovery
                ))
            else:
                grade_records.extend(records)
        if grade_records:
            failures.extend(_publish_grade_parameters(
                source, tuple(grade_records), prepared, admitted=admitted,
                playback_session=playback_session, recovery=recovery))
    finally:
        _reconciling = previous_reconciling
    return tuple(failures)


def _write_grade_parameters(image, pixels):
    """Populate an unpublished candidate; published image bytes are immutable."""
    image.pixels.foreach_set(pixels.ravel())
    image.update()


def _pack_grade_parameters(image):
    # Blender checks dirty images before save_pre runs. Keep this small derived
    # snapshot packed before any reader can be rebound to it.
    image.pack()


def _invalidate_grade_parameters(image):
    image.update_tag()


def _compositor_preview_roots(scene, trees):
    seen = set()
    for _, root in compositor_occurrences(scene, mode="preview"):
        pointer = root.as_pointer()
        if pointer in seen:
            continue
        seen.add(pointer)
        owners = tuple(key for key, tree in trees.items()
                       if root == tree or root.contains_tree(tree))
        if owners:
            yield root, owners


def _compositor_scene_bindings(records):
    trees = {}
    owners = {}
    for record in records:
        try:
            node = record["node"]
            tree = node.id_data
            if tree.bl_idname == COMPOSITOR_TREE:
                pointer = tree.as_pointer()
                trees[pointer] = tree
                owners.setdefault(pointer, []).append(node.as_pointer())
        except (AttributeError, ReferenceError, RuntimeError):
            continue
    scenes = {}
    if not owners:
        return scenes
    for scene in tuple(bpy.data.scenes):
        try:
            nodes = tuple(dict.fromkeys(
                node for _, keys in _compositor_preview_roots(scene, trees)
                for key in keys for node in owners[key]
            ))
            if nodes:
                scenes[scene.as_pointer()] = scene, nodes
        except (AttributeError, ReferenceError, RuntimeError):
            continue
    return scenes


def _request_compositor_evaluation(scene):
    # ID.update_tag() does not request ID_RECALC_COMPOSITOR. Reassert the
    # scene's preview through an RNA setter without changing its active effect.
    for effect, root in compositor_occurrences(scene, mode="preview"):
        if effect is None:
            scene.compositing_node_group = root
        else:
            # This setter requests ID_RECALC_COMPOSITOR without rebuilding
            # relations or replacing the effect's input properties.
            effect.enable_for_preview = effect.enable_for_preview
        scene.update_tag()
        break


def _tag_compositor_outputs(records):
    """Invalidate compositor graphs that consume successfully published Grades."""
    owners = {}
    kernels = {}
    for record in records:
        try:
            node = record["node"]
            tree = node.id_data
            if tree.bl_idname != COMPOSITOR_TREE:
                continue
            tree_pointer = tree.as_pointer()
            if tree_pointer:
                owners[tree_pointer] = tree
            kernel = node.node_tree
            for candidate in (kernel, bake_graph.live_tree(kernel)):
                if candidate is not None:
                    kernel_pointer = candidate.as_pointer()
                    if kernel_pointer:
                        kernels[kernel_pointer] = candidate
        except (AttributeError, ReferenceError, RuntimeError):
            continue
    if not owners:
        return

    tagged_trees = set()

    def tag_tree(tree):
        pointer = tree.as_pointer()
        if pointer and pointer not in tagged_trees:
            tree.update_tag()
            tagged_trees.add(pointer)

    for tree in owners.values():
        tag_tree(tree)
    for kernel in kernels.values():
        tag_tree(kernel)

    scenes = {}
    roots = {}
    for scene in tuple(bpy.data.scenes):
        try:
            for root, _ in _compositor_preview_roots(scene, owners):
                scenes[scene.as_pointer()] = scene
                roots[root.as_pointer()] = root
        except (AttributeError, ReferenceError, RuntimeError):
            continue
    for root in roots.values():
        tag_tree(root)
    for scene in scenes.values():
        _request_compositor_evaluation(scene)

    tagged_areas = set()
    for screen in tuple(bpy.data.screens):
        try:
            areas = tuple(screen.areas)
        except (AttributeError, ReferenceError, RuntimeError):
            continue
        for area in areas:
            try:
                if area.type not in {"NODE_EDITOR", "IMAGE_EDITOR"}:
                    continue
                pointer = area.as_pointer()
                if pointer and pointer not in tagged_areas:
                    area.tag_redraw()
                    tagged_areas.add(pointer)
            except (AttributeError, ReferenceError, RuntimeError):
                continue


def _parameter_selector_node(kernel):
    selectors = tuple(node for node in kernel.nodes if node.get(PARAMETER_SELECTOR))
    if len(selectors) != 1:
        raise RuntimeError("Grade kernel must contain exactly one parameter selector")
    return selectors[0]


def _read_parameter_selector(kernel):
    selector = _parameter_selector_node(kernel)
    if kernel.bl_idname == SHADER_TREE:
        value = float(selector.outputs["Value"].default_value)
        if value not in (0., 1.):
            raise RuntimeError("Shader Grade selector is not a bank index")
        return int(value)
    if kernel.bl_idname == COMPOSITOR_TREE:
        if (selector.bl_idname != "ShaderNodeMath" or selector.operation != "ADD"
                or any(socket.is_linked for socket in selector.inputs)
                or float(selector.inputs[1].default_value) != 0.0):
            raise RuntimeError("Compositor Grade selector has an invalid scalar source")
        value = float(selector.inputs[0].default_value)
        if value not in (0., 1.):
            raise RuntimeError("Compositor Grade selector is not a bank index")
        return int(value)
    raise RuntimeError("Grade selector belongs to an unsupported tree")


def _set_parameter_selector(kernel, bank):
    selector = _parameter_selector_node(kernel)
    if kernel.bl_idname == SHADER_TREE:
        selector.outputs["Value"].default_value = float(bank)
    elif kernel.bl_idname == COMPOSITOR_TREE:
        selector.inputs[0].default_value = float(bank)
    else:
        raise RuntimeError("Grade selector belongs to an unsupported tree")


def _publish_grade_parameters(source, authorized_records, prepared, *, admitted,
                              playback_session=None, recovery=None):
    operations = GradePublicationOperations(
        bpy=bpy,
        lifecycle=_lifecycle,
        node_stores=_node_stores,
        resources=_grade_resources,
        all_grade_nodes=_all_grade_nodes,
        kernel_for_node=_kernel_for_node,
        snapshot_values=_snapshot_values,
        preparation_signature=_preparation_signature,
        signature=_signature,
        parameter_image_content_matches=_parameter_image_content_matches,
        parameter_role_receipt_matches=_parameter_role_receipt_matches,
        write_grade_parameters=_write_grade_parameters,
        pack_grade_parameters=_pack_grade_parameters,
        parameter_kernel_structure_valid=_parameter_kernel_structure_valid,
        build_kernel=_kernel,
        set_parameter_selector=_set_parameter_selector,
        read_parameter_selector=_read_parameter_selector,
        replace_node_kernel=_replace_node_kernel,
        dispatch=_dispatch,
        playback_preview=_playback_preview,
        tag_compositor_outputs=_tag_compositor_outputs,
        invalidate_grade_parameters=_invalidate_grade_parameters,
        record_compositor_bindings=_record_compositor_bindings,
        restore_compositor_bindings=_restore_compositor_bindings,
        fail_installation=_fail_installation,
        publication_failure=_publication_failure,
        retire_kernels=_retire_kernels,
        remove_parameter_image=_remove_parameter_image,
        kernel_signature_key=_KERNEL_SIGNATURE,
    )
    return publish_grade_parameters(
        operations, source, authorized_records, prepared,
        admitted=admitted, playback_session=playback_session, recovery=recovery,
    )


def _packed_parameter_kernel_banks(kernel):
    active = kernel.get(PARAMETER_ACTIVE_BANK)
    generation = kernel.get(PARAMETER_GENERATION)
    if (type(active) is not int or active not in (0, 1)
            or type(generation) is not int or generation < 0):
        return None
    banks = tuple(kernel.get(key) for key in PARAMETER_BANK_BINDINGS)
    role_bundles = parameter_bank_pair_images(banks)
    if (role_bundles is None
            or any(image.is_dirty or image.packed_file is None
                   for bundle in role_bundles for image in bundle.values())):
        return None
    return active, role_bundles


def _parameter_kernel_receipt_current(kernel):
    """Check cached publication receipts without traversing a graph or image buffer."""
    try:
        if kernel.get("_perceptual_grade_complete") is not True:
            return False
        validated = _packed_parameter_kernel_banks(kernel)
        if validated is None:
            return False
        active, role_bundles = validated
        signature = kernel.get(PARAMETER_SIGNATURE)
        return (signature is not None
                and signature == role_bundles[active]["parameter"].get(PARAMETER_SIGNATURE))
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return False


def _parameter_kernel_structure_valid(kernel):
    try:
        if (kernel is None or kernel.get(_KERNEL_KIND) != _KERNEL_SCHEMA
                or not kernel.get("_perceptual_grade_complete")):
            return False
        validated = _packed_parameter_kernel_banks(kernel)
        if validated is None:
            return False
        active, role_bundles = validated
        return grade_parameter_bindings_valid(kernel, active, role_bundles)
    except (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError):
        return False


def _parameter_kernel_valid(kernel):
    if not _parameter_kernel_structure_valid(kernel):
        return False
    try:
        if not validate_grade_template(kernel):
            return False
        active = kernel.get(PARAMETER_ACTIVE_BANK)
        image = kernel.get(PARAMETER_BANK_BINDINGS[active])
        return _parameter_image_content_matches(image)
    except (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError):
        return False


def _parameter_image_content_matches(image, *, on_readback=None):
    if on_readback is None:
        return parameter_image_matches(image)
    return parameter_image_matches(image, on_readback=on_readback)


def _parameter_role_receipt_matches(image, role, content_signature):
    try:
        height, width, _channels = PARAMETER_ROLE_SHAPES[role]
        receipt = image.get(PARAMETER_CONTENT_SIGNATURE)
        return (image.as_pointer() != 0
                and image.get(PARAMETER_IMAGE) == PARAMETER_SCHEMA
                and image.get(PARAMETER_ROLE) == role
                and tuple(image.size) == (width, height)
                and not image.is_dirty and image.packed_file is not None
                and receipt is not None
                and receipt == content_signature)
    except (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError):
        return False


def _remove_parameter_image(image):
    bpy.data.images.remove(image, do_unlink=False)


def _build_and_install(signature, authorized_records, prepared, quality="full",
                       *, recovery=None):
    global _reconciling
    users = tuple(record for record in authorized_records
                  if _node_stores.get(record["node"].as_pointer()) is record
                  and _lifecycle.admits(recovery, record["node"].as_pointer()))
    if not users:
        return ()
    tree_type = users[0]["node"].id_data.bl_idname
    stack = users[0]["stack"]
    kernel = next((_kernel_for_node(record["node"]) for record in tuple(_node_stores.values())
                   if record["stack"] == stack and _kernel_is_current(
                       _kernel_for_node(record["node"]), tree_type, signature, quality,
                       stack=stack)), None)
    built_kernel = False
    previous_reconciling = _reconciling
    _reconciling = True
    try:
        if kernel is None:
            try:
                kernel = (_stack_kernel(tree_type, prepared, signature, quality) if stack
                          else _kernel(tree_type, prepared, prepared.space, signature))
                built_kernel = True
            except Exception as error:
                return _publication_failure(users, error, recovery=recovery)
        failures = []
        compositor_records = []
        compositor_before = {}
        for record in users:
            node = record["node"]
            if not _lifecycle.admits(recovery, node.as_pointer()):
                raise PublicationDeferred("Grade installation recovery was superseded")
            previous_bindings = {}
            try:
                previous = _replace_node_kernel(node, kernel)
                if stack:
                    previous_bindings = _record_compositor_bindings((record,))
            except Exception as error:
                failures.extend(_publication_failure((record,), error, recovery=recovery))
                continue
            if previous != kernel:
                _retire_kernels((previous,))
            event_kind = ("recovery_result" if record["state"].error is not None
                          else "installation_result")
            delivery_failures = _dispatch(node, node_policy.Event(
                event_kind, signature, quality=quality), recovery=recovery)
            failures.extend(((node,), error) for error in delivery_failures)
            if previous_bindings:
                if delivery_failures:
                    _compositor_receipts.restore(previous_bindings)
                elif not _showing_bake(node):
                    compositor_records.append(record)
                    compositor_before.update(previous_bindings)
        if compositor_records:
            try:
                _tag_compositor_outputs(compositor_records)
            except Exception as error:
                _compositor_receipts.restore(compositor_before)
                failures.extend(_publication_failure(compositor_records, error, recovery=recovery))
        return tuple(failures)
    finally:
        if built_kernel:
            try:
                if kernel.users == 0:
                    _retire_kernels((kernel,))
            except (AttributeError, ReferenceError, RuntimeError):
                pass
        _reconciling = previous_reconciling


def _fail_installation(users, signature, error, quality="full", *, recovery=None):
    failures = []
    for record in users:
        failures.extend(_dispatch(record["node"], node_policy.Event(
            "installation_result", signature, str(error), quality=quality), recovery=recovery))
    return tuple(failures)


def _queue_preparation_completions(completions):
    if _grade_resources is not None:
        recording = timing_recording.active()
        for publication in completions:
            _grade_resources.pending[(publication.source, publication.lane)] = publication
            if recording is not None and recording.matches_source(publication.source):
                recording.emit("grade_receipt", preparation_signature=publication.signature,
                               quality=publication.quality, success=publication.error is None)


def _publication_failure(records, error, *, recovery=None):
    nodes = tuple(record["node"] for record in records
                  if _lifecycle.admits(recovery, record["node"].as_pointer()))
    return ((nodes, error), *_block_nodes(nodes, error, recovery=recovery))


def _publish_pending_preparations(*, drain=False, sources=None, recovery=None):
    """Consume mailboxes only inside an admitted publication/preflight scope."""
    if not _lifecycle.admits(recovery):
        raise PublicationDeferred("Grade lifecycle reconciliation is pending")
    failures = []
    # One complete source per foreground turn, with no settling delay or rate cap.
    pending = _grade_resources.pending
    keys = tuple(key for key in pending if sources is None or key[0] in sources)
    deferred = None
    for key in keys:
        publication = pending.get(key)
        if publication is None:
            continue
        terminal_error = None
        try:
            failures.extend(_handle_preparation_result(
                publication.source, publication.signature, publication.prepared,
                publication.error, publication.quality, publication.lane,
                True, None if drain else publication.playback_session,
                recovery=recovery,
            ))
        except PublicationDeferred as error:
            recording = timing_recording.active()
            if recording is not None and recording.matches_source(publication.source):
                recording.emit("grade_publication_deferred", preparation_signature=publication.signature,
                               reason=str(error))
            if drain:
                raise
            deferred = error
            continue
        except Exception as error:
            terminal_error = error
        # Processing can withdraw or replace this source.
        if pending.get(key) is publication:
            del pending[key]
        if terminal_error is not None:
            failures.extend(_publication_failure(
                _publication_records(*key), terminal_error, recovery=recovery))
        if not drain:
            return tuple(failures)
    if deferred is not None:
        raise deferred
    return tuple(failures)


def _handle_preparation_completions(completions, sources=None, *, recovery=None):
    if not _lifecycle.admits(recovery):
        return ()
    _queue_preparation_completions(completions)
    if _grade_resources is None or not _grade_resources.pending:
        return ()
    entered_publication_scope = False
    try:
        with _grade_resources.gate.commit():
            entered_publication_scope = True
            # A frame may have advanced under a compositor lease. Observe its
            # evaluated settings before judging an earlier completed kernel.
            if _frame_change_active:
                return ()
            if _frame_reconcile_scenes:
                _reconcile_pending_frames_in_scope()
                if _frame_reconcile_scenes:
                    return ()
            return _publish_pending_preparations(sources=sources, recovery=recovery)
    except PublicationDeferred as error:
        recording = timing_recording.active()
        if recording is not None and not entered_publication_scope:
            for (source, _lane), publication in _grade_resources.pending.items():
                if recording.matches_source(source) and (sources is None or source in sources):
                    recording.emit("grade_publication_deferred", preparation_signature=publication.signature,
                                   reason=str(error))
    return ()


def _preparation_tick():
    runtime = _preparation_runtime
    if runtime is None:
        return None
    if _lifecycle.reset_pending:
        return 0.02
    for source in tuple(_scheduled_preparations):
        _start_scheduled_preparation(source)
    try:
        runtime.pump_main_thread()
        if runtime.failure is None:
            for _nodes, error in _handle_preparation_completions(
                    runtime.collect()):
                print("Perceptual Grade asynchronous publication failed:", error)
    except PreparationCoordinatorError:
        # The coordinator can fail between the observation and collect().
        pass
    except Exception as error:
        print("Perceptual Grade preparation polling failed:", error)
        if runtime.failure is None and _grade_resources is not None:
            try:
                with _grade_resources.gate.commit():
                    _block_nodes(tuple(_all_grade_nodes()), error)
            except PublicationDeferred:
                return 0.02
    failure = runtime.pending_failure
    if failure is not None and _grade_resources is not None:
        try:
            with _grade_resources.gate.commit():
                _grade_resources.pending.clear()
                failures = _block_nodes(tuple(_all_grade_nodes()), failure)
                runtime.acknowledge_failure()
        except PublicationDeferred:
            return 0.02
        print("Perceptual Grade asynchronous preparation failed:", failure)
        for _nodes, error in failures:
            print("Perceptual Grade failure output failed:", error)
    pending = runtime.pending or bool(_grade_resources and _grade_resources.pending)
    if not pending:
        return None
    if _grade_resources is not None and _grade_resources.gate.blocked():
        return 0.02
    return 0.0


def _consistency_task_key(source):
    return preparation_polling.consistency_task_key(source)


def _node_kernel_current(node):
    try:
        record = _node_stores.get(node.as_pointer())
        if record is None:
            return False
        state = record["state"]
        current_signature = _settings_signature_for(node)
        return (node_policy.output_allowed(state)
                and _output_bound(node)
                and state.desired_signature == current_signature
                and _kernel_is_current(
                    _kernel_for_node(node), node.id_data.bl_idname,
                    state.desired_signature, "full", stack=record["stack"],
                    validate_graph=False,
                ))
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return False


def _submit_preparation(source, request):
    signature, payload, lane, progressive, playback_session = request
    recording = timing_recording.active()
    if recording is not None and recording.matches_source(source):
        recording.emit("grade_submitted", preparation_signature=signature)
    _preparation_runtime.request(
        source, signature, payload, lane=lane, progressive=progressive,
        playback_session=playback_session,
    )


def _start_scheduled_preparation(source):
    request = _scheduled_preparations.pop(source, None)
    if request is not None:
        _submit_preparation(source, request)


def _advance_preparation(source, lane):
    runtime = _preparation_runtime
    records = _publication_records(source, lane)
    key = (source, lane)
    if (source not in _scheduled_preparations and not runtime.pending_for(source)
            and key not in _grade_resources.pending
            and any(not _node_kernel_current(record["node"]) for record in records)):
        failures = _refresh_nodes(tuple(record["node"] for record in records))
        if failures:
            raise failures[-1][1]
    if lane == "lut":
        _start_scheduled_preparation(source)
        runtime.pump_main_thread(
            (source,), preempt=_scheduler.is_promoted(_consistency_task_key(source)))
    completions = runtime.collect((source,))
    had_receipt = bool(completions) or key in _grade_resources.pending
    failures = _handle_preparation_completions(completions, (source,))
    if failures:
        raise failures[-1][1]
    if lane == "grade" and not _frame_reconcile_scenes and not _frame_change_active:
        # Keep the replaceable successor on the host until the previous job's
        # receipt has settled. The coordinator never queues an older successor.
        if (source in _scheduled_preparations and not runtime.pending_for(source)
                and key not in _grade_resources.pending):
            if all(_node_kernel_current(record["node"]) for record in records):
                _scheduled_preparations.pop(source, None)
            elif (had_receipt and _scheduled_preparations[source][4] is not None
                  and _scheduler.yield_preview_to_waiting_task()):
                return 0.01
            elif not _scheduler.playback_analysis_active and not runtime.lane_busy(lane):
                _start_scheduled_preparation(source)
    if (source in _scheduled_preparations or runtime.pending_for(source)
            or key in _grade_resources.pending):
        return 0.01
    if any(not _node_kernel_current(record["node"])
           for record in _publication_records(source, lane)):
        raise RuntimeError("Grade preparation retired without a current kernel")
    return None


def _retry_preparation(source, lane, error):
    records = _publication_records(source, lane)
    for record in records:
        node = record["node"]
        if not _node_kernel_current(node):
            if record["state"].error is None:
                _block_nodes((node,), error)
            _refresh_nodes((node,))


def _schedule_preparation(source, request):
    recording = timing_recording.active()
    if recording is not None and recording.matches_source(source):
        previous = _scheduled_preparations.get(source)
        recording.emit("grade_scheduled", preparation_signature=request[0],
                       replaced_preparation_signature=None if previous is None else previous[0])
    _scheduled_preparations[source] = request
    lane = request[2]
    _ensure_consistency_task(source, lane)


def _preparation_turn_ready(source, lane):
    # Receipt delivery must remain runnable even while the lane is occupied.
    return (lane != "grade" or source not in _scheduled_preparations
            or _preparation_runtime.pending_for(source)
            or (source, lane) in _grade_resources.pending
            or not _preparation_runtime.lane_busy(lane)
            or _preparation_runtime.failure is not None)


def _ensure_consistency_task(source, lane):
    key = _consistency_task_key(source)
    prerequisites = (
        _consistency_keys(_stack_grade_users(source)) if lane == "lut" else ()
    )
    resources = ("gpu",) if lane == "lut" and _stack_backend_for_source(source) == "GPU" else ()
    if (not _scheduler.has(key)
            or _scheduler.prerequisites(key) != prerequisites
            or _scheduler.resources(key) != resources):
        _scheduler.submit(
            key, "consistency", lambda: _advance_preparation(source, lane),
            ready=lambda: _preparation_turn_ready(source, lane),
            on_pause=(
                lambda: _preparation_runtime.request_yield(source)
                if lane == "lut" else None
            ),
            on_error=lambda error: _retry_preparation(source, lane, error),
            pause_group="stack-preparation" if lane in {"grade", "lut"} else None,
            resources=resources,
            prerequisites=prerequisites,
            promotion_satisfied=(
                lambda: _stack_preview_current(source) if lane == "lut" else False
            ),
            image_preview=lane == "grade",
            receipt_ready=(lambda: (_preparation_runtime.has_receipt_for(source)
                                    or (source, lane) in _grade_resources.pending)
                           ) if lane == "grade" else None,
        )
    _scheduler.wake(key)


def _stack_preview_current(source):
    records = _publication_records(source, "lut")
    if not records:
        return False
    for record in records:
        node = record["node"]
        state = record["state"]
        quality = state.applied_quality
        try:
            if (state.error is not None
                    or quality not in ("preview", "full")
                    or not _output_bound(node)
                    or state.desired_signature != _settings_signature_for(node)
                    or state.applied_signature != state.desired_signature
                    or not _kernel_is_current(
                        _kernel_for_node(node), node.id_data.bl_idname,
                        state.desired_signature, quality, stack=True,
                        validate_graph=False,
                    )):
                return False
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            return False
    return True


def _consistency_keys(nodes):
    keys = {}
    for node in nodes:
        record = _node_stores.get(node.as_pointer())
        signature = _settings_signature_for(node)
        if (record is not None and record["state"].desired_signature == signature
                and _node_kernel_current(node)):
            continue
        space = _working_space()
        source = _source_for(node, space)
        record = _record_for(node, signature, source)
        key = _consistency_task_key(source)
        _ensure_consistency_task(source, "lut" if record["stack"] else "grade")
        keys[key] = None
    return tuple(keys)


def _stack_grade_users(source):
    """Find direct outputs that must publish before a referencing Stack."""
    users = {}
    for record in _publication_records(source, "lut"):
        node = record["node"]
        try:
            entries = tuple(
                entry for entry in node.pg_stack_entries
                if entry.enabled and entry.grade is not None
            )
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            continue
        for entry in entries:
            grade = entry.grade
            try:
                consumers = _indexed_consumers(grade.as_pointer())
            except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                continue
            for consumer in consumers:
                try:
                    if (_is_shared_grade_node(consumer)
                            and consumer.pg_grade == grade):
                        users[consumer.as_pointer()] = consumer
                except (AttributeError, ReferenceError, RuntimeError, TypeError):
                    continue
    return tuple(users.values())


def _resource_retirement_operations(resource, *, image=False):
    def observe():
        try:
            if resource is None or resource.as_pointer() == 0:
                return {"live": False}
            fallback = any(resource.get(marker) is not None for marker in (
                FALLBACK_KERNEL, _IDENTITY_KERNEL_KIND, _ERROR_KERNEL_KIND,
            ))
            owned = (bool(resource.get("_perceptual_grade_stack_image")
                          or resource.get("_perceptual_grade_image")) if image
                     else (resource.get(_KERNEL_KIND) is not None
                           or fallback
                           or resource.get(_IDENTITY_KERNEL_KIND) is not None
                           or resource.get(_ERROR_KERNEL_KIND) is not None
                           or bool(resource.get(bake_graph.WRAPPER))))
            protected = resource.use_fake_user
            if image:
                parameter_image = resource.get(PARAMETER_IMAGE) is not None
                if _grade_resources is None:
                    protected = protected or parameter_image
                else:
                    protected = (protected or _grade_resources.protected(resource)
                                 or (parameter_image
                                     and not _grade_resources.gate.retirement_allowed()))
            return {"live": True, "owned": owned, "users": resource.users,
                    "protected": protected, "retain_for_undo": not image and fallback}
        except ReferenceError:
            return {"live": False}

    def evict():
        if _grade_resources is not None:
            if image:
                _grade_resources.retire_image(resource)
            else:
                _grade_resources.retire(resource)

    def remove():
        collection = bpy.data.images if image else bpy.data.node_groups
        child = bake_graph.live_tree(resource) if not image and resource.get(bake_graph.WRAPPER) else None
        collection.remove(resource, do_unlink=False)
        if child is not None:
            errors = run_resource_lifecycle(_resource_retirement_operations(child))
            if errors:
                raise ExceptionGroup("Bake live kernel retirement failed", list(errors))

    def retain():
        # Undo memfiles retain raw ID references without contributing to users.
        # Keep old fallback identities even after replacement or node deletion.
        resource.use_fake_user = True

    return {"observe": observe, "retain": retain, "evict": evict,
            "recheck": observe, "remove": remove}


def _retire_kernels(kernels):
    if _lifecycle_displaced_kernels is not None:
        for kernel in kernels:
            if kernel is not None:
                _lifecycle_displaced_kernels[id(kernel)] = kernel
        return ()
    failures = []
    seen = set()
    for kernel in kernels:
        if kernel is None:
            continue
        # Object identity remains usable after Blender invalidates its RNA wrapper.
        identity = id(kernel)
        if identity in seen:
            continue
        seen.add(identity)
        errors = run_resource_lifecycle(_resource_retirement_operations(kernel))
        failures.extend(errors)
        for error in errors:
            print("Perceptual Grade kernel retirement failed:", error)
    failures.extend(_retire_images())
    return tuple(failures)


def _retire_images():
    failures = []
    if _grade_resources is not None:
        failures.extend(_grade_resources.reclaim_all(_remove_parameter_image))
    for image in tuple(bpy.data.images):
        errors = run_resource_lifecycle(_resource_retirement_operations(image, image=True))
        failures.extend(errors)
        for error in errors:
            print("Perceptual Grade image retirement failed:", error)
    return tuple(failures)


def _refresh_nodes(nodes, working_space=None, *, defer_failure_mutations=False,
                   frame_scene=None, recovery=None):
    if not _lifecycle.admits(recovery):
        return ()
    nodes = tuple(node for node in nodes if _is_output_node(node)
                  and (recovery is None or _lifecycle.admits(recovery, node.as_pointer())))
    if not nodes:
        return ()

    try:
        working_space = working_space or _working_space()
    except Exception as error:
        if defer_failure_mutations:
            return tuple(((node,), error) for node in nodes)
        return _block_nodes(nodes, error, recovery=recovery)
    failures = []
    snapshots = {}
    for node in nodes:
        try:
            errors = _request_node(node, working_space, snapshots,
                                   frame_scene=frame_scene, recovery=recovery)
            failures.extend(((node,), error) for error in errors)
        except Exception as error:
            if defer_failure_mutations:
                failures.append(((node,), error))
            else:
                failures.extend(_block_nodes((node,), error, recovery=recovery))
    return tuple(failures)


def _block_nodes(nodes, error, *, during_reset=False, recovery=None):
    failures = []
    message = f"{type(error).__name__}: {error}"[:240]
    for node in nodes:
        try:
            if recovery is not None and not _lifecycle.admits(recovery, node.as_pointer()):
                continue
            if during_reset:
                # Blender may still be replacing IDs. Apply the output policy
                # without reusing or recreating runtime records.
                _state, effects = node_policy.step(node_policy.new(), node_policy.Event(
                    "installation_result", error=message))
                _apply_output_effect(node, effects, retire=False)
            else:
                errors = _dispatch(node, node_policy.Event("installation_result", error=message),
                                   recovery=recovery)
                failures.extend(((node,), failure) for failure in errors)
        except Exception as failure:
            failures.append(((node,), failure))
    return tuple(failures)


def _forget_node(node):
    try:
        pointer = node.as_pointer()
    except (AttributeError, ReferenceError, RuntimeError):
        return
    _forget_node_pointer(pointer)


def _forget_node_pointer(pointer):
    _bake.forget(pointer)
    record = _node_stores.pop(pointer, None)
    _unindex_output_node(pointer)
    _forget_compositor_node(pointer)
    if record is not None:
        _release_source(record.get("source"))


def _finalize_conversion_source(pointer, kernel, record=None):
    def fence():
        failures = []
        for operation in (
                lambda: _forget_node_pointer(pointer),
                lambda: _forget_gesture_pointer(pointer)):
            try:
                operation()
            except Exception as error:
                failures.append(error)
        source = None if record is None else record.get("source")
        if source is not None:
            try:
                _release_source(source)
            except Exception as error:
                failures.append(error)
        if failures:
            raise ExceptionGroup("Grade conversion disposal fence failed", failures)

    try:
        return _run_node_disposal_lifecycle(kernel, fence, lambda: None)
    except Exception as error:
        return (error,)


def _apply_node_disposal(node):
    """Consume disposal once, retiring cache entries before Blender data."""
    pointer = node.as_pointer()
    kernel = node.node_tree

    def fence():
        # Subscription identity is gone before cancellation/gesture callbacks run.
        _forget_node(node)
        _forget_gesture_node(node)

    def detach():
        _syncing.add(pointer)
        try:
            if _is_shared_grade_node(node):
                node.pg_grade = None
            node.node_tree = None
        finally:
            _syncing.discard(pointer)

    failures = _run_node_disposal_lifecycle(kernel, fence, detach)
    if failures:
        raise ExceptionGroup("Grade resource disposal failed", list(failures))


def _run_node_disposal_lifecycle(kernel, fence, detach):
    operations = _resource_retirement_operations(kernel)
    evict = operations["evict"]

    def evict_if_live():
        try:
            if kernel is None or kernel.as_pointer() == 0:
                return
        except (AttributeError, ReferenceError, RuntimeError):
            return
        evict()

    operations.update(fence=fence, detach=detach, evict=evict_if_live)
    failures = list(run_resource_lifecycle(operations, disposal=True))
    if failures:
        try:
            if kernel is not None and kernel.as_pointer() != 0:
                failures.extend(run_resource_lifecycle(
                    _resource_retirement_operations(kernel),
                ))
        except (AttributeError, ReferenceError, RuntimeError):
            pass
    if not failures:
        failures.extend(_retire_images())
    return tuple(failures)


def _dispose_node(node):
    _cancel_stale_color_gestures(node, removed=True)
    failures = _dispatch(node, node_policy.Event("dispose"))
    if failures:
        raise RuntimeError("Could not dispose Grade resources: "
                           + "; ".join(map(str, failures))) from failures[0]


def _invalidate_node_stores():
    global _lifecycle_displaced_kernels, _lifecycle_inventory_ready
    _lifecycle_inventory_ready = False
    if _lifecycle_displaced_kernels is None:
        _lifecycle_displaced_kernels = {}
    _frame_reconcile_scenes.clear()
    _playback_sessions.clear()
    _render_validated_scenes.clear()
    _bake.clear()
    if _grade_resources is not None:
        _grade_resources.gate.invalidate_render_preflights()
        _grade_resources.invalidate()
    sources = tuple(_preparation_sources.values())
    _node_stores.clear()
    _clear_output_registry()
    _preparation_sources.clear()
    _scheduled_preparations.clear()
    if _preparation_runtime is not None:
        for source in sources:
            _preparation_runtime.forget(source)
    _reset_compositor_receipts()


def _reset_node_stores():
    global _shutdown_admission
    quiescence_epoch = None
    if _grade_resources is not None:
        gate = _grade_resources.gate
        if (_shutdown_admission is not None
                and _shutdown_admission[0] is gate
                and gate.quiescent_since(_shutdown_admission[1])):
            quiescence_epoch = _shutdown_admission[1]
        else:
            quiescence_epoch = gate.reset()
            if _shutdown_admission is not None:
                _shutdown_admission = (gate, quiescence_epoch)
    failures = _lifecycle.begin((_invalidate_node_stores,))
    if failures:
        raise ExceptionGroup("Could not reset Grade node stores", failures)
    if _grade_resources is not None:
        _grade_resources.clear(quiescence_epoch=quiescence_epoch)
    _retire_displaced_lifecycle_kernels()
    _lifecycle.reset()


def _retire_displaced_lifecycle_kernels():
    global _lifecycle_displaced_kernels
    displaced = _lifecycle_displaced_kernels
    _lifecycle_displaced_kernels = None
    if displaced:
        _retire_kernels(displaced.values())


def _replace_kernel(node):
    if _gesture_is_armed(node.as_pointer()):
        return
    failures = _refresh_nodes((node,))
    if failures:
        _failed_nodes, error = failures[-1]
        print("Perceptual Grade kernel repair failed:", error)


def _stack_entry_observations(node):
    return tuple(
        (entry.grade.as_pointer(), entry.direction)
        for entry in node.pg_stack_entries
        if entry.enabled and entry.grade is not None
    )


def _consumer_grade_ids(node):
    if _is_shared_grade_node(node):
        grade = node.pg_grade
        return (grade.as_pointer(),) if grade is not None else ()
    if _is_stack_node(node):
        return tuple(
            entry.grade.as_pointer()
            for entry in node.pg_stack_entries
            if entry.enabled and entry.grade is not None
        )
    return ()


def _clear_output_registry():
    global _output_registry_ready
    _grade_consumers.clear()
    _stack_entry_owners.clear()
    _indexed_node_grades.clear()
    _indexed_node_entries.clear()
    _output_registry_ready = False


def _unindex_output_node(pointer):
    node_grades = _indexed_node_grades.pop(pointer, ())
    for grade_pointer in node_grades:
        consumers = _grade_consumers.get(grade_pointer)
        if consumers is None:
            continue
        consumers.pop(pointer, None)
        if not consumers:
            _grade_consumers.pop(grade_pointer, None)
    for entry_pointer in _indexed_node_entries.pop(pointer, ()):
        owner = _stack_entry_owners.get(entry_pointer)
        if owner is not None and owner[0] == pointer:
            _stack_entry_owners.pop(entry_pointer, None)


def _index_output_node(node):
    """Maintain the derived Grade-consumer and stack-entry owner indexes."""
    global _output_registry_ready
    try:
        if not _is_output_node(node):
            return True
        pointer = node.as_pointer()
        if not pointer:
            return True
        _unindex_output_node(pointer)
        grades = tuple(grade_pointer for grade_pointer in _consumer_grade_ids(node)
                       if grade_pointer)
        _indexed_node_grades[pointer] = grades
        for grade_pointer in grades:
            _grade_consumers.setdefault(grade_pointer, {})[pointer] = node
        entries = ()
        if _is_stack_node(node):
            entries = tuple(entry.as_pointer() for entry in node.pg_stack_entries
                            if entry.as_pointer())
            for entry_pointer in entries:
                _stack_entry_owners[entry_pointer] = (pointer, node)
        _indexed_node_entries[pointer] = entries
        return True
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        # RNA objects can disappear while Blender is editing or undoing a tree.
        # The next lifecycle reconciliation rebuilds the complete index.
        _output_registry_ready = False
        return False


def _rebuild_output_registry():
    global _output_registry_ready
    _clear_output_registry()
    complete = True
    for node in tuple(_all_grade_nodes()):
        complete = _index_output_node(node) and complete
    _output_registry_ready = complete


def _indexed_consumers(grade_pointer):
    if not _output_registry_ready:
        _rebuild_output_registry()
    if not _output_registry_ready:
        consumers = {}
        for node in _all_grade_nodes():
            try:
                if grade_pointer in _consumer_grade_ids(node):
                    _index_output_node(node)
                    consumers[node.as_pointer()] = node
            except (AttributeError, ReferenceError, RuntimeError,
                    TypeError, ValueError):
                continue
        return tuple(consumers.values())
    consumers = _grade_consumers.get(grade_pointer, {})
    live = []
    for pointer, node in tuple(consumers.items()):
        try:
            if node.as_pointer() != pointer or not _is_output_node(node):
                _unindex_output_node(pointer)
                continue
            grades = _consumer_grade_ids(node)
            if tuple(grades) != _indexed_node_grades.get(pointer, ()):
                _index_output_node(node)
                if grade_pointer not in _indexed_node_grades.get(pointer, ()):
                    continue
            if grade_pointer in _indexed_node_grades.get(pointer, ()):
                live.append(node)
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            _unindex_output_node(pointer)
    return tuple(live)


def _stack_owner(entry):
    try:
        pointer = entry.as_pointer()
    except (AttributeError, ReferenceError, RuntimeError):
        return None
    indexed = _stack_entry_owners.get(pointer)
    owner = indexed[1] if indexed is not None else None
    if owner is not None:
        try:
            if (owner.as_pointer() == indexed[0] and _is_stack_node(owner)
                    and any(item.as_pointer() == pointer
                            for item in owner.pg_stack_entries)):
                return owner
        except (AttributeError, ReferenceError, RuntimeError):
            pass
        _stack_entry_owners.pop(pointer, None)
    try:
        tree = getattr(entry, "id_data", None)
        for candidate in tuple(getattr(tree, "nodes", ())):
            if not _is_stack_node(candidate):
                continue
            if any(item.as_pointer() == pointer
                   for item in candidate.pg_stack_entries):
                _index_output_node(candidate)
                return candidate
    except (AttributeError, ReferenceError, RuntimeError, TypeError):
        pass
    _rebuild_output_registry()
    indexed = _stack_entry_owners.get(pointer)
    return indexed[1] if indexed is not None else None


def _stack_changed(entry, _context):
    node = _stack_owner(entry)
    if node is not None:
        _refresh_stack_policy(node)


def _output_changed(node, _context):
    if node.as_pointer() in _syncing or _lifecycle.reset_pending:
        return
    _cancel_stale_color_gestures(node)
    vectorscope_ui.appearance_changed(node)
    if _is_stack_node(node) or _is_shared_grade_node(node):
        _bake.invalidate(node)
    record = _node_stores.get(node.as_pointer())
    if record is None or record["state"].desired_signature is None:
        _replace_kernel(node)
        return
    failures = _dispatch(node, node_policy.Event("presentation"))
    if failures:
        print("Perceptual Grade Output update failed:", failures[-1])


def _stack_backend_changed(node, _context):
    if (_is_stack_node(node) and node.as_pointer() not in _syncing
            and not _lifecycle.reset_pending):
        _refresh_stack_policy(node)


def _refresh_stack_policy(node):
    _index_output_node(node)
    _cancel_stale_color_gestures(node)
    failures = _dispatch_stack_replacement(node)
    if failures:
        print("Perceptual Grade Stack update failed:", failures[-1])


def _dispatch_stack_replacement(node):
    if _lifecycle.reset_pending:
        return ()
    had_record = node.as_pointer() in _node_stores
    record = _record_for(node)
    entries = _stack_entry_observations(node)
    backend = node.pg_stack_backend
    changed = (not had_record
               or stack_changed(record["stack_entries"], entries)
               or record.get("stack_backend", "GPU") != backend)
    record["stack_entries"] = entries
    record["stack_backend"] = backend
    if changed and not _frame_change_active:
        vectorscope_ui.appearance_changed(node)
    return _dispatch(node, node_policy.Event("stack_replace", stack_changed=changed))


def _stack_focus_changed(node, _context):
    if _is_stack_node(node):
        node.id_data.nodes.active = node
        _cancel_stale_color_gestures(node)


def _gesture_related_nodes(node):
    related = {node.as_pointer(): node}
    if _is_per_node_grade_node(node):
        return tuple(related.values())
    grade = node.pg_grade if _is_shared_grade_node(node) else _stack_active_grade(node)
    if grade is None:
        return tuple(related.values())
    grade_pointer = grade.as_pointer()
    for candidate in _indexed_consumers(grade_pointer):
        try:
            if _is_shared_grade_node(candidate) and candidate.pg_grade == grade:
                related[candidate.as_pointer()] = candidate
            elif _is_stack_node(candidate) and any(
                    item.enabled and item.grade == grade
                    for item in candidate.pg_stack_entries):
                related[candidate.as_pointer()] = candidate
        except (AttributeError, ReferenceError, RuntimeError):
            continue
    return tuple(related.values())


def _gesture_is_armed(pointer):
    identity = _gesture_identity_for_pointer(pointer)
    return identity is not None and gesture_policy.armed_for(_gesture_state, identity)


def _gesture_is_active(pointer):
    identity = _gesture_identity_for_pointer(pointer)
    return identity is not None and gesture_policy.active_for(_gesture_state, identity)


def _gesture_identity_for_pointer(pointer):
    for identity, node in _gesture_nodes.items():
        try:
            if node.as_pointer() == pointer:
                return identity
        except (AttributeError, ReferenceError, RuntimeError):
            continue
    return None


def _gesture_identity(node):
    identity = _gesture_identity_for_pointer(node.as_pointer())
    if identity is None:
        identity = next(_gesture_node_serial)
        _gesture_nodes[identity] = node
    return identity


def _gesture_node(identity):
    node = _gesture_nodes.get(identity)
    try:
        return node if node is not None and node.as_pointer() and _is_output_node(node) else None
    except (AttributeError, ReferenceError, RuntimeError):
        return None


def _gesture_token(window_key):
    return gesture_policy.current_gesture(_gesture_state, window_key)


def _gesture_phase(window_key):
    return gesture_policy.gesture_phase(_gesture_state, window_key)


def _gesture_observer_token(window_key):
    return gesture_policy.current_observer(_gesture_state, window_key)


def _gesture_observations(window_key):
    observed = []
    for target in gesture_policy.gesture_targets(_gesture_state, window_key):
        node = _gesture_node(target.node_id)
        if node is not None:
            observed.append(gesture_policy.Target(target.node_id, _gesture_signature_for(node)))
    return tuple(observed)


def _capture_gesture_keyframe_baseline(targets, fields=None):
    values = {}
    for target in targets:
        node = _gesture_node(target.node_id)
        if node is None or not _is_per_node_grade_node(node):
            continue
        values[target.node_id] = (dict(_animated_values_for_node(node)) if fields is None
                                  else {name: float(getattr(node, name)) for name in fields})
    return values


def _keyframe_gesture(token, frame):
    baseline = _gesture_keyframe_baselines.pop(token, None)
    if baseline is None or frame is None:
        return
    for identity, fields in baseline.items():
        node = _gesture_node(identity)
        if node is None or not _is_per_node_grade_node(node):
            continue
        changed = []
        for field, before in fields.items():
            current = float(getattr(node, field))
            if current != before:
                changed.append(field)
        try:
            _insert_node_keyframes(node, changed, frame)
            if _NODE_ANIMATION_ERROR in node:
                del node[_NODE_ANIMATION_ERROR]
        except Exception as error:
            node[_NODE_ANIMATION_ERROR] = True
            print("Perceptual Grade Auto Key failed:", error)


def _gesture_target_at(window, x, y):
    """Resolve a sidebar press in the window-level modal event context."""
    if window is None:
        return None
    for area in window.screen.areas:
        if area.type != "NODE_EDITOR":
            continue
        space = area.spaces.active
        if not space.show_region_ui:
            continue
        for region in area.regions:
            if (region.type == "UI" and region.width > 1 and region.height > 1
                    and region.x <= x < region.x + region.width
                    and region.y <= y < region.y + region.height):
                tree = space.edit_tree
                active = getattr(getattr(tree, "nodes", None), "active", None)
                return active if _is_output_node(active) else None
    return None


def _live_gesture_targets(targets):
    live = []
    for target in targets:
        try:
            if target.as_pointer() and _is_output_node(target):
                live.append(target)
        except (AttributeError, ReferenceError, RuntimeError):
            continue
    return tuple(live)


def _forget_gesture_node(node):
    """Consume node disposal without ending gestures on surviving users."""
    _forget_gesture_pointer(node.as_pointer())


def _forget_gesture_pointer(pointer):
    identity = _gesture_identity_for_pointer(pointer)
    if identity is not None:
        _dispatch_gesture(gesture_policy.Event("node_disposed", node_id=identity))


def _settings_signature_for(node):
    try:
        space = _working_space()
        settings = _settings_for_node(node, space)
        if _is_stack_node(node):
            return _stack_signature(settings, space, node.pg_stack_backend)
        return _signature(
            node.id_data.bl_idname,
            _snapshot_values(settings),
            space,
        )
    except (AttributeError, ReferenceError, RuntimeError, ValueError):
        return None


def _gesture_signature_for(node):
    """Use the authoritative Grade snapshot as the gesture signature."""
    signature = _settings_signature_for(node)
    if signature is None:
        return None
    return _signature("gesture", (signature, tuple(getattr(node, name) for name in _OUTPUT_FIELDS)),
                      _working_space())


def _press_gesture(window_key, node, position, scene, *, observer=None, fields=None,
                   related_nodes=None):
    previous = _gesture_token(window_key)
    if previous in _color_gestures:
        if observer is not None:
            return None
        _cancel_color_gesture(window_key, previous)
    auto_key = bool(scene is not None and _is_per_node_grade_node(node)
                    and not (fields and fields[0] in OUTPUT_LIMITS)
                    and scene.tool_settings.use_keyframe_insert_auto)
    frame = (float(scene.frame_current + scene.frame_subframe)
             if auto_key else None)
    related_nodes = (_gesture_related_nodes(node) if related_nodes is None
                     else related_nodes)
    targets = tuple(gesture_policy.Target(_gesture_identity(target),
                                         _gesture_signature_for(target))
                    for target in _live_gesture_targets(related_nodes))
    _dispatch_gesture(gesture_policy.Event(
        "press", window_id=window_key, token=observer,
        x=int(position[0]), y=int(position[1]),
        undo_owner="adapter" if observer is None else "native",
        frame=frame, color_pair=fields is not None,
        targets=targets, observed=_gesture_observations(window_key),
    ))
    token = _gesture_token(window_key)
    if token is None or token == previous:
        return None
    if frame is not None:
        _gesture_keyframe_baselines[token] = _capture_gesture_keyframe_baseline(targets, fields)
    if observer is not None:
        owner, settings = _grade_settings_for_node(node)
        if owner is not None and settings is not None:
            _sidebar_warp_gestures[token] = _SidebarWarpGesture(
                _gesture_identity(node), owner, _color_gesture_entry(node), _WarpOrigin.capture(settings),
            )
    return token


def _arm_gesture(window_key, node, position):
    """Explicit adapter entry point."""
    return _press_gesture(window_key, node, position, bpy.context.scene)


def _activate_gesture(window_key, token):
    _dispatch_gesture(gesture_policy.Event("activate", window_id=window_key,
                                          gesture_token=token))
    return None


def _begin_gesture(window_key, node):
    """Begin an explicit adapter-owned gesture."""
    token = _arm_gesture(window_key, node, (0, 0))
    _activate_gesture(window_key, token)
    return token


def _end_gesture(window_key, token):
    """Synchronous completion for explicit adapters with already-settled settings."""
    _dispatch_gesture(gesture_policy.Event("finish", window_id=window_key,
                                          gesture_token=token,
                                          observed=_gesture_observations(window_key)))
    return None


@dataclass(frozen=True)
class _ColorGesture:
    node_id: int
    owner: object
    entry_identity: str | int | None
    baseline: tuple[tuple[str, float | None], ...]
    active_fields: tuple[str, ...]
    warp_origin: _WarpOrigin | None = None

    @property
    def stage(self):
        field = self.baseline[0][0]
        if field in _LINEAR_FIELDS:
            return "linear"
        if field in _ANIMATABLE_TONE_FIELDS:
            return "tone"
        if field in OUTPUT_LIMITS:
            return "output"
        return "color"


@dataclass
class _SidebarWarpGesture:
    node_id: int
    owner: object
    entry_identity: str | int | None
    origin: _WarpOrigin
    field: str | None = None
    cancel_requested: bool = False


def _sidebar_warp_for(settings, name):
    window = bpy.context.window
    if window is None:
        return None
    gesture = _sidebar_warp_gestures.get(_gesture_token(window.as_pointer()))
    if gesture is None or gesture.field not in (None, name):
        return None
    node = _gesture_node(gesture.node_id)
    if node is None:
        return None
    owner, controls = _grade_settings_for_node(node)
    if (controls != settings or owner != gesture.owner
            or _color_gesture_entry(node) != gesture.entry_identity):
        return None
    gesture.field = name
    return gesture


def _color_gesture_entry(node):
    entry = _stack_active_entry(node) if _is_stack_node(node) else None
    return None if entry is None else (entry.key or entry.as_pointer())


def _begin_color_gesture(window_key, node, fields):
    """Bind one Adaptance a/b pair to its settings owner."""
    fields = tuple(fields)
    if fields not in _ADAPTANCE_GESTURE_PAIRS:
        raise ValueError("Invalid Warp gesture fields")
    if not _is_output_node(node):
        return None
    owner, settings = _grade_settings_for_node(node)
    return _begin_pair_gesture(window_key, node, owner, settings, fields)


def _begin_gizmo_gesture(window_key, node, fields):
    """Bind one supported Gizmo control to the current Grade owner."""
    fields = tuple(fields)
    if len(fields) == 1 and fields[0] in OUTPUT_LIMITS:
        if not _is_output_node(node):
            return None
        if not node.limit_to_gamut:
            return None
        return _begin_pair_gesture(window_key, node, node, node, fields, related_nodes=(node,))
    if fields in {("source_x", "source_y"), ("exposure",),
                  ("cr_balance",), ("yb_balance",), ("cr_spread", "yb_spread"),
                  ("cr_spread", "cr_heading"), ("yb_spread", "yb_heading")}:
        get_controls = _linear_controls
    elif len(fields) == 1 and fields[0] in _GIZMO_TONE_FIELDS:
        get_controls = _tone_controls
    elif fields in _GIZMO_COLOR_FIELDS:
        if not _is_output_node(node):
            return None
        owner, settings = _grade_settings_for_node(node)
        return _begin_pair_gesture(window_key, node, owner, settings, fields)
    else:
        raise ValueError("Invalid Gizmo gesture fields")
    owner = _linear_owner_for_node(node)
    if owner is None:
        return None
    return _begin_pair_gesture(window_key, node, owner, get_controls(owner), fields)


def _begin_pair_gesture(window_key, node, owner, settings, fields, *,
                        related_nodes=None):
    if (owner is None or _gesture_token(window_key) in _color_gestures
            or any(gesture.owner == owner for gesture in _color_gestures.values())):
        return None
    fields = tuple(fields)
    output_gesture = fields[0] in OUTPUT_LIMITS
    entry = None if output_gesture else _color_gesture_entry(node)
    baseline_fields = tuple(_WARP_SHAPE_FIELDS) if fields[0] in _WARP_SHAPE_FIELDS else fields
    origin = _WarpOrigin.capture(settings) if fields[0] in _WARP_SHAPE_FIELDS else None
    baseline = origin.authored if origin is not None else _property_values(settings, baseline_fields)
    token = _press_gesture(window_key, node, (0, 0), bpy.context.scene,
                           fields=baseline_fields, related_nodes=related_nodes)
    if token is not None:
        _color_gestures[token] = _ColorGesture(
            _gesture_identity(node), owner, entry, baseline, fields, origin,
        )
        _activate_gesture(window_key, token)
    return token


def _color_gesture_matches(gesture, node):
    try:
        if node is None or _gesture_node(gesture.node_id) != node:
            return False
        if gesture.stage in {"linear", "tone"}:
            return _linear_owner_for_node(node) == gesture.owner
        if gesture.stage == "output":
            return node == gesture.owner and node.limit_to_gamut
        owner, _settings = _grade_settings_for_node(node)
        return owner == gesture.owner and _color_gesture_entry(node) == gesture.entry_identity
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def _cancel_color_gesture(window_key, token, restore=True):
    """Restore the press-time pair for Escape, right click, or a lost owner."""
    if token in _color_gestures:
        event = "cancel_color_pair" if restore else "discard_color_pair"
        _dispatch_gesture(gesture_policy.Event(
            event, window_id=window_key, gesture_token=token,
            observed=_gesture_observations(window_key),
        ))


def _cancel_sidebar_warp_gesture(window_key, token):
    gesture = _sidebar_warp_gestures.get(token)
    if gesture is not None and gesture.field is not None:
        _dispatch_gesture(gesture_policy.Event(
            "cancel_native_warp", window_id=window_key, gesture_token=token,
            observed=_gesture_observations(window_key),
        ))


def _cancel_stale_color_gestures(node, *, removed=False):
    identity = _gesture_identity_for_pointer(node.as_pointer())
    if identity is None:
        return
    for active in _gesture_state.gestures:
        gesture = _color_gestures.get(active.token)
        if (gesture is not None and gesture.node_id == identity
                and (removed or not _color_gesture_matches(gesture, node))):
            _cancel_color_gesture(active.window_id, active.token)
        sidebar = _sidebar_warp_gestures.get(active.token)
        if (sidebar is not None and sidebar.node_id == identity
                and (removed or _grade_settings_for_node(node)[0] != sidebar.owner
                     or _color_gesture_entry(node) != sidebar.entry_identity)):
            _cancel_sidebar_warp_gesture(active.window_id, active.token)


def _color_gesture_is_current(window_key, token, node):
    gesture = _color_gestures.get(token)
    if gesture is None or _gesture_token(window_key) != token:
        return False
    if _color_gesture_matches(gesture, node):
        return True
    _cancel_color_gesture(window_key, token)
    return False


def _edit_gizmo_gesture(window_key, token, node, values, *, warp_point=None,
                        perpendicular_side=None, rebase=False):
    if not _color_gesture_is_current(window_key, token, node):
        return False
    gesture = _color_gestures[token]
    values = tuple(map(float, values))
    fields = gesture.active_fields
    if warp_point is not None:
        if fields not in _WARP_GESTURE_PAIRS:
            raise ValueError("Chart targets require a Warp handle")
    elif len(values) != len(fields) or not all(map(math.isfinite, values)):
        raise ValueError("Gesture values must match its settings fields and be finite")
    if gesture.stage in {"linear", "tone"}:
        controls = (_linear_controls if gesture.stage == "linear" else _tone_controls)(
            gesture.owner,
        )
        if fields == ("source_x", "source_y"):
            values = project_source_white(values)
        elif fields[0] in TONE_LEVEL_FIELDS:
            values = (clamp_tone_anchor(
                _tone_input_nits(controls), TONE_LEVEL_FIELDS.index(fields[0]), values[0],
            ),)
        else:
            limits = tuple(controls.bl_rna.properties[name] for name in fields)
            values = tuple(max(prop.hard_min, min(prop.hard_max, value))
                           for prop, value in zip(limits, values))
        values = ((round(values[0]),) if fields == ("fit",)
                  else tuple(float(np.float32(value)) for value in values))
    elif gesture.stage == "output":
        low, high = OUTPUT_LIMITS[fields[0]]
        values = (float(np.float32(min(high, max(low, values[0])))),)
    _dispatch_gesture(gesture_policy.Event(
        "edit_color_pair", window_id=window_key, gesture_token=token, color_values=values,
        warp_point=warp_point, perpendicular_side=perpendicular_side, rebase=rebase,
    ))
    return True


def _edit_color_gesture(window_key, token, node, values):
    return _edit_gizmo_gesture(window_key, token, node, values)


def _end_color_gesture(window_key, token, node):
    if not _color_gesture_is_current(window_key, token, node):
        return False
    _end_gesture(window_key, token)
    return True


def _write_color_gesture(gesture, values, *, token=None, warp_point=None,
                         perpendicular_side=None, rebase=False):
    try:
        if gesture.stage == "output":
            settings, changed = gesture.owner, _output_changed
        else:
            controls, changed = {
                "linear": (_linear_controls, _linear_changed),
                "tone": (_tone_controls, _tone_changed),
                "color": (_grade_controls, _grade_settings_changed),
            }[gesture.stage]
            settings = controls(gesture.owner)
    except ReferenceError:
        # A deleted owner has no surviving settings to restore.
        return
    active_fields = gesture.active_fields
    if values is None:
        writes = gesture.baseline
    elif active_fields[0] in _WARP_SHAPE_FIELDS:
        origin = gesture.warp_origin
        names = tuple(_WARP_SHAPE_FIELDS[name][0] for name in active_fields)
        anchors = tuple(_WARP_SHAPE_FIELDS[name][1] for name in active_fields)
        if len(set(anchors)) != 1:
            raise ValueError("Warp gesture fields must share an anchor")
        anchor = anchors[0]
        if warp_point is not None:
            projected = warp_geometry.project_handle(origin.warp, anchor, warp_point,
                                                     perpendicular_side)
        elif len(active_fields) == 1:
            projected = project_warp(origin.warp, active_field=names[0], active_index=anchor,
                                     requested=values[0])
        else:
            projected = project_warp_pair(origin.warp, active_fields=names, active_index=anchor,
                                          requested=values)
        writes = origin.writes(projected)
    else:
        if active_fields[0] in _ADAPTANCE_FIELDS:
            values = tuple(
                max(settings.bl_rna.properties[name].hard_min,
                    min(settings.bl_rna.properties[name].hard_max, value))
                for name, value in zip(active_fields, values, strict=True)
            )
        writes = tuple(zip(active_fields, values, strict=True))
    if values is not None and gesture.warp_origin is None:
        writes = tuple((name, value) for name, value in writes
                       if value != float(getattr(settings, name)))
    written = _write_properties(settings, writes)
    if rebase and gesture.warp_origin is not None:
        _color_gestures[token] = replace(gesture, warp_origin=_WarpOrigin.capture(settings))
    if not written:
        return
    recording = timing_recording.active()
    if (recording is not None and values is not None
            and tuple(name for name, _value in gesture.baseline) == ("source_x", "source_y")):
        node = _gesture_node(gesture.node_id)
        if node is not None and recording.matches_node(node.as_pointer()):
            recording.accept_white(token, (float(settings.source_x), float(settings.source_y)))
    changed(settings, bpy.context)


def _push_gesture_undo(window_key):
    for manager in tuple(bpy.data.window_managers):
        for window in tuple(getattr(manager, "windows", ())):
            try:
                if window.as_pointer() != window_key:
                    continue
                area = next((item for item in window.screen.areas
                             if item.type == "NODE_EDITOR"), None)
                region = (None if area is None else next(
                    (item for item in area.regions if item.type == "WINDOW"), None
                ))
                override = {"window": window}
                if area is not None:
                    override["area"] = area
                if region is not None:
                    override["region"] = region
                with bpy.context.temp_override(**override):
                    result = bpy.ops.ed.undo_push(
                        message=localization.tr("undo.gesture")
                    )
                if result != {"FINISHED"}:
                    raise RuntimeError("Blender did not record the Grade gesture")
                return True
            except (AttributeError, ReferenceError, RuntimeError, StopIteration) as error:
                print("Perceptual Grade undo checkpoint failed:", error)
                return False
    return False


def _gesture_finished(event):
    return ((event.type == "LEFTMOUSE" and event.value == "RELEASE")
            or (event.type in {"ESC", "RIGHTMOUSE"} and event.value in {"PRESS", "RELEASE"})
            or event.type == "WINDOW_DEACTIVATE")


def _remember_sidebar_cancel(window_key, token, event):
    if token == _gesture_token(window_key) and event.type in {
            "ESC", "RIGHTMOUSE", "WINDOW_DEACTIVATE"}:
        gesture = _sidebar_warp_gestures.get(token)
        if gesture is not None:
            gesture.cancel_requested = True


def _observe_gesture_finish(window_key, token):
    """Observe after the native widget has applied release/cancel restoration."""
    sidebar = _sidebar_warp_gestures.get(token)
    cancelled = sidebar is not None and sidebar.field is not None and sidebar.cancel_requested
    _dispatch_gesture(gesture_policy.Event(
        "cancel_native_warp" if cancelled else "finish_observed",
        window_id=window_key, gesture_token=token,
        observed=_gesture_observations(window_key),
    ))
    return None


def _handoff_gesture_router(window_key, router_token, gesture_token):
    """Observe the gesture after Blender installs its native button handler."""
    _dispatch_gesture(gesture_policy.Event(
        "handoff_due", window_id=window_key, token=router_token,
        gesture_token=gesture_token,
    ))
    return None


def _gesture_window(window_key):
    for manager in bpy.data.window_managers:
        for window in manager.windows:
            if window.as_pointer() == window_key:
                return window
    return None


def _invoke_gesture_observer(action):
    success = False
    receipt = {"observation": None, "error": None, "gesture_token": action.gesture_token}
    _gesture_invocations[action.token] = receipt
    try:
        window = _gesture_window(action.window_id)
        if window is not None:
            with bpy.context.temp_override(window=window):
                result = bpy.ops.perceptual_grade.gesture_router(
                    "INVOKE_DEFAULT", observer_token=action.token,
                )
            success = result == {"RUNNING_MODAL"} and receipt["observation"] is not None
    except Exception as error:
        receipt["error"] = error
    observation = receipt["observation"]
    latest, x, y = observation if observation is not None else ("none", 0, 0)
    try:
        _dispatch_gesture(gesture_policy.Event(
            "observer_install_result", window_id=action.window_id, token=action.token,
            gesture_token=action.gesture_token, success=success, latest=latest, x=x, y=y,
        ))
    finally:
        _gesture_invocations.pop(action.token, None)


# pg-book: technical-report/en#grade-policy.gesture
def _consume_gesture_effects(effects):
    refresh = []

    def flush_refresh():
        if refresh:
            _refresh_nodes(tuple(refresh))
            refresh.clear()

    for action in effects.actions:
        if action.kind in ("refresh", "node_begin"):
            node = _gesture_node(action.node_id)
            if node is not None:
                if action.kind == "node_begin":
                    failures = _dispatch(node, node_policy.Event("gesture_begin"))
                    if failures:
                        print("Perceptual Grade gesture transition failed:", failures[-1])
                refresh.append(node)
            continue
        flush_refresh()
        if action.kind == "invoke_observer":
            _invoke_gesture_observer(action)
        elif action.kind == "schedule_handoff":
            _register_host_timer(partial(
                _handoff_gesture_router, action.window_id, action.token,
                action.gesture_token), first_interval=0.0)
        elif action.kind == "schedule_finish":
            _register_host_timer(partial(
                _observe_gesture_finish, action.window_id, action.gesture_token),
                first_interval=0.0)
        elif action.kind == "node_release":
            node = _gesture_node(action.node_id)
            if node is not None:
                failures = _dispatch(node, node_policy.Event("gesture_release"))
                if failures:
                    print("Perceptual Grade gesture transition failed:", failures[-1])
        elif action.kind == "keyframe":
            _keyframe_gesture(action.gesture_token, action.frame)
        elif action.kind == "forget_node":
            _gesture_nodes.pop(action.node_id, None)
        elif action.kind == "clear_registry":
            _gesture_nodes.clear()
            _gesture_invocations.clear()
            _gesture_keyframe_baselines.clear()
            _color_gestures.clear()
            _sidebar_warp_gestures.clear()
        elif action.kind == "report_install_failure":
            print("Perceptual Grade could not install gesture observer for window",
                  action.window_id, ":", _gesture_invocations.get(action.token, {}).get("error")
                  or "Blender did not retain the modal observer")
        elif action.kind == "restore_native_warp":
            gesture = _sidebar_warp_gestures.get(action.gesture_token)
            if gesture is not None:
                try:
                    settings = _grade_controls(gesture.owner)
                    if _write_properties(settings, gesture.origin.authored):
                        _grade_settings_changed(settings, bpy.context)
                except ReferenceError:
                    pass  # Removing the owner also removed its authored fields.
        elif action.kind in ("write_color_pair", "restore_color_pair"):
            gesture = _color_gestures.get(action.gesture_token)
            if gesture is not None:
                _write_color_gesture(
                    gesture, action.color_values, token=action.gesture_token,
                    warp_point=action.warp_point, perpendicular_side=action.perpendicular_side,
                    rebase=action.rebase,
                )
    flush_refresh()
    if effects.undo_window is not None:
        _push_gesture_undo(effects.undo_window)


def _dispatch_gesture(event):
    global _gesture_state
    previous = _gesture_state.gestures
    _gesture_state, effects = gesture_policy.step(_gesture_state, event)
    try:
        _consume_gesture_effects(effects)
    finally:
        if _gesture_state.gestures is not previous:
            for gesture in previous:
                if _gesture_token(gesture.window_id) != gesture.token:
                    _gesture_keyframe_baselines.pop(gesture.token, None)
                    _color_gestures.pop(gesture.token, None)
                    _sidebar_warp_gestures.pop(gesture.token, None)


class PG_OT_gesture_router(bpy.types.Operator):
    bl_idname = "perceptual_grade.gesture_router"
    bl_label = localization.native("operator.gesture_router")
    bl_translation_context = localization.CONTEXT
    bl_options = {"INTERNAL", "MODAL_PRIORITY"}

    observer_token: IntProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        window = context.window
        if window is None:
            return {"CANCELLED"}
        self.window_key = window.as_pointer()
        self.token = self.observer_token
        if (gesture_policy.observer_status(_gesture_state, self.window_key, self.token) != "pending"
                or self.token not in _gesture_invocations):
            return {"CANCELLED"}
        context.window_manager.modal_handler_add(self)
        # INVOKE_DEFAULT observes the window's latest event. Installation is
        # acknowledged by the consumer before this observation affects policy.
        receipt = _gesture_invocations.get(self.token)
        if (receipt is None or gesture_policy.observer_status(
                _gesture_state, self.window_key, self.token) != "pending"):
            return {"CANCELLED"}
        latest = "finish" if _gesture_finished(event) else "move"
        if latest == "finish":
            _remember_sidebar_cancel(self.window_key, receipt["gesture_token"], event)
        receipt["observation"] = latest, int(event.mouse_x), int(event.mouse_y)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        admission = gesture_policy.observer_status(_gesture_state, self.window_key, self.token)
        if admission == "pending":
            return {"PASS_THROUGH"}
        if admission == "stale":
            return {"CANCELLED", "PASS_THROUGH"}
        if vectorscope_ui.pointer_event(context.window, event):
            return {"RUNNING_MODAL"}
        if (event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}
                or (event.type.endswith("MOUSE") and event.value == "PRESS")):
            vectorscope_ui.remember_viewport(context.window, event.mouse_x, event.mouse_y)
        if _gesture_token(self.window_key) in _color_gestures:
            return {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            active = _gesture_target_at(context.window, event.mouse_x, event.mouse_y)
            if active is not None:
                _press_gesture(self.window_key, active, (event.mouse_x, event.mouse_y),
                               getattr(context, "scene", None), observer=self.token)
        elif event.type == "MOUSEMOVE":
            _dispatch_gesture(gesture_policy.Event(
                "move", window_id=self.window_key, token=self.token,
                gesture_token=_gesture_token(self.window_key),
                x=int(event.mouse_x), y=int(event.mouse_y),
            ))
        elif _gesture_finished(event):
            _remember_sidebar_cancel(self.window_key, _gesture_token(self.window_key), event)
            _dispatch_gesture(gesture_policy.Event(
                "finish_requested", window_id=self.window_key, token=self.token,
                gesture_token=_gesture_token(self.window_key),
            ))
        return {"PASS_THROUGH"}

    def cancel(self, _context):
        if hasattr(self, "window_key") and hasattr(self, "token"):
            _dispatch_gesture(gesture_policy.Event(
                "observer_lost", window_id=self.window_key, token=self.token))


def _ensure_gesture_router_timer():
    """Keep interactive drag observation available across native file loads."""
    if (not bpy.app.background
            and PG_OT_gesture_router in _registered_classes
            and not _timer_registered(_gesture_router_tick)):
        _register_host_timer(_gesture_router_tick, first_interval=0.1,
                             persistent=True)


def _gesture_router_tick():
    if not _registered_classes or PG_OT_gesture_router not in _registered_classes:
        return None
    if _lifecycle.reset_pending:
        # Keep the timer alive until lifecycle recovery has fenced the old
        # node identities; only then install observers for the current file.
        return 0.1
    try:
        managers = tuple(bpy.data.window_managers)
    except (AttributeError, ReferenceError, RuntimeError):
        managers = (bpy.context.window_manager,)
    live_windows = set()
    for manager in managers:
        for window in tuple(getattr(manager, "windows", ())):
            key = window.as_pointer()
            live_windows.add(key)
            try:
                _dispatch_gesture(gesture_policy.Event("window_seen", window_id=key))
            except (AttributeError, ReferenceError, RuntimeError):
                continue
    for gesture in _gesture_state.gestures:
        if gesture.window_id not in live_windows:
            _cancel_color_gesture(gesture.window_id, gesture.token)
            _cancel_sidebar_warp_gesture(gesture.window_id, gesture.token)
    for observer in _gesture_state.observers:
        if observer.window_id not in live_windows:
            _dispatch_gesture(gesture_policy.Event(
                "window_gone", window_id=observer.window_id,
                observed=_gesture_observations(observer.window_id),
            ))
    return 0.5


def _clear_gestures():
    _dispatch_gesture(gesture_policy.Event("reset"))


def _cancel_color_gestures():
    for gesture in _gesture_state.gestures:
        _cancel_color_gesture(gesture.window_id, gesture.token)
        _cancel_sidebar_warp_gesture(gesture.window_id, gesture.token)


def _stack_active_grade(node):
    item = _stack_active_entry(node)
    return None if item is None else item.grade


def _stack_active_entry(node):
    if not node.pg_stack_entries:
        return None
    index = min(max(0, node.pg_active_index), len(node.pg_stack_entries) - 1)
    item = node.pg_stack_entries[index]
    return item if item.enabled else None


def _grade_changed(grade):
    if _frame_change_active or _lifecycle.reset_pending:
        return
    grade_pointer = grade.as_pointer()
    users = []
    stacks = []
    failures = []
    for node in _indexed_consumers(grade_pointer):
        try:
            if _is_shared_grade_node(node) and node.pg_grade == grade:
                users.append(node)
            elif _is_stack_node(node):
                record = _record_for(node)
                referenced = grade_is_referenced(
                    record["stack_entries"], grade_pointer,
                )
                stacks.append((node, referenced))
        except (AttributeError, ReferenceError, RuntimeError):
            continue
    refresh = []
    for node in users:
        _bake.invalidate(node)
        armed = _gesture_is_armed(node.as_pointer())
        if not armed:
            refresh.append(node)
    failures.extend(_refresh_nodes(refresh))
    for node, referenced in stacks:
        failures.extend(
            (node, error) for error in _dispatch(
                node, node_policy.Event(
                    "grade_changed", grade_referenced=referenced,
                ),
            )
        )
    for failed_nodes, error in failures:
        print("Perceptual Grade kernel repair failed:", error)


def _all_node_trees():
    if not hasattr(bpy.data, "node_groups"):
        return
    seen = set()
    owners = [bpy.data.node_groups]
    owners.extend(getattr(bpy.data, name, ()) for name in (
        "materials", "worlds", "lights", "scenes", "linestyles",
    ))
    for collection in owners:
        for owner in tuple(collection):
            try:
                tree = owner if hasattr(owner, "nodes") else getattr(owner, "node_tree", None)
                if tree is None:
                    continue
                pointer = tree.as_pointer()
            except (AttributeError, ReferenceError, RuntimeError):
                continue
            if pointer not in seen:
                seen.add(pointer)
                yield tree


def _all_grade_nodes():
    for tree in _all_node_trees():
        try:
            nodes = tuple(tree.nodes)
        except (AttributeError, ReferenceError, RuntimeError):
            continue
        for node in nodes:
            if _is_output_node(node):
                yield node


@persistent
def _frame_change_pre(scene, *_args):
    global _frame_change_active
    _frame_change_active = True
    vectorscope_ui.frame_change_pre(scene)


def _reconcile_pending_frames_in_scope():
    """Reconcile queued frames while the publication gate is already held."""
    for pointer in tuple(_frame_reconcile_scenes):
        if _lifecycle.reset_pending or _frame_change_active:
            return
        # An observation posted during reconciliation belongs to the next turn.
        scene = _frame_reconcile_scenes.pop(pointer, None)
        if scene is None:
            continue
        try:
            live = scene.as_pointer() == pointer
        except ReferenceError:
            live = False
        if not live:
            continue
        nodes = None
        with timing_recording.measure(
                "frame_reconciliation", scene_pointer=pointer,
                frame=int(scene.frame_current), subframe=float(scene.frame_subframe)):
            try:
                nodes = _scene_grade_nodes(scene)
                with timing_recording.measure(
                        "grade_refresh", scene_pointer=pointer,
                        frame=int(scene.frame_current), subframe=float(scene.frame_subframe)):
                    failures = _refresh_nodes(nodes, frame_scene=pointer)
                with timing_recording.measure(
                        "bake_reconciliation", scene_pointer=pointer,
                        frame=int(scene.frame_current), subframe=float(scene.frame_subframe)):
                    _bake.reconcile_in_scope(nodes)
            except PublicationDeferred:
                _frame_reconcile_scenes.setdefault(pointer, scene)
                raise
            except Exception as error:
                print("Perceptual Grade frame update failed:", error)
                if nodes is None:
                    _frame_reconcile_scenes.setdefault(pointer, scene)
                    continue
                failures = _block_nodes(nodes, error)
                if failures:
                    _frame_reconcile_scenes.setdefault(pointer, scene)
            for failed_nodes, error in failures:
                names = ", ".join(getattr(node, "name", "Grade") for node in failed_nodes)
                print(f"Perceptual Grade frame update failed for {names}: {error}")


def _reconcile_pending_frames():
    """Admit and reconcile evaluated frame observations on the main thread."""
    if _grade_resources is not None and not (_lifecycle.reset_pending or _frame_change_active):
        with _grade_resources.gate.commit():
            _reconcile_pending_frames_in_scope()


def _observe_evaluated_frame(scene):
    _frame_reconcile_scenes[scene.as_pointer()] = scene
    if _scheduler is None and threading.current_thread() is threading.main_thread():
        _frame_reconcile_tick()


@persistent
def _frame_change_post(scene, *_args):
    global _frame_change_active
    _frame_change_active = False
    _observe_evaluated_frame(scene)
    if (_scheduler is not None and threading.current_thread() is threading.main_thread()
            and scene.as_pointer() in _playback_sessions):
        # Give the scheduler the native gap before the next preview/Viewer job.
        observe_scheduled_work()
        _scheduler.service_playback_frame(_FRAME_TASK)
    if (_scheduler is None and threading.current_thread() is threading.main_thread()
            and scene.as_pointer() in _playback_sessions
            and _preparation_runtime is not None and not _lifecycle.reset_pending):
        try:
            if _preparation_runtime.failure is not None:
                _ensure_timer()
                return
            # Publish in the gap between native Viewer jobs. A timer retry
            # can miss that gap when playback immediately starts the next job.
            for _nodes, error in _handle_preparation_completions(
                    _preparation_runtime.collect()):
                print("Perceptual Grade frame publication failed:", error)
        except Exception:
            # The preparation timer handles runtime failures under admission.
            _ensure_timer()


@persistent
def _playback_begin(scene, *_args):
    scene = scene or getattr(bpy.context, "scene", None)
    if scene is not None:
        pointer = scene.as_pointer()
        _playback_sessions[pointer] = next(_playback_serial)
        vectorscope_ui.playback_begin(pointer)


@persistent
def _playback_end(scene, *_args):
    scene = scene or getattr(bpy.context, "scene", None)
    if scene is not None:
        pointer = scene.as_pointer()
        if _playback_sessions.pop(pointer, None) is not None:
            vectorscope_ui.playback_end(pointer)
        _observe_evaluated_frame(scene)


def _frame_reconcile_tick():
    if PGShaderGrade not in _registered_classes:
        return None
    if _frame_reconcile_scenes:
        try:
            _reconcile_pending_frames()
        except PublicationDeferred:
            pass  # Keep the scene queued until the next admitted turn.
        except Exception as error:
            print("Perceptual Grade frame reconciliation failed:", error)
    return 0.1


def _ensure_all_kernels(working_space=None, *, recovery=None):
    global _last_working_space
    if not _lifecycle.admits(recovery):
        return ()
    if not hasattr(bpy.data, "node_groups"):
        return ()
    nodes = tuple(_all_grade_nodes())
    try:
        working_space = working_space or _working_space()
    except Exception as error:
        _last_working_space = None
        if recovery is not None:
            raise
        failures = _block_nodes(nodes, error)
        for failed_nodes, failure in failures:
            names = ", ".join(getattr(node, "name", "Grade") for node in failed_nodes)
            print(f"Perceptual Grade output failed closed for {names}: {failure}")
        return tuple(failures)
    failures = []
    try:
        # Lifecycle/render reconciliation also checks tracked graphs. Ordinary
        # slider requests deliberately keep their cheap signature check, but
        # rendering must not trust externally changed image-reader bindings.
        for node in nodes:
            record = _node_stores.get(node.as_pointer())
            if (record is not None and not record["stack"]
                    and record["state"].applied_signature is not None
                    and not _parameter_kernel_valid(_kernel_for_node(node))):
                failures.extend(((node,), error) for error in _dispatch(
                    node, node_policy.Event(
                        "installation_result", record["state"].desired_signature,
                        "Grade parameter readers are missing or have inconsistent bindings"),
                    recovery=recovery))
        failures.extend(_refresh_nodes(
            nodes, working_space, defer_failure_mutations=recovery is not None,
            recovery=recovery))
    except Exception as error:
        if recovery is not None:
            raise
        failures.extend(_block_nodes(nodes, error))
    if recovery is not None and failures:
        raise ExceptionGroup("Could not reconcile Grade kernels", [error for _, error in failures])
    _last_working_space = working_space
    if _preparation_runtime is not None:
        _ensure_timer()
    for nodes, error in failures:
        names = ", ".join(getattr(node, "name", "Grade") for node in nodes)
        print(f"Perceptual Grade output failed closed for {names}: {error}")
    return tuple(failures)


def _cleanup_conversion_backups():
    for tree in tuple(bpy.data.node_groups):
        if (tree.get(_CONVERSION_BACKUP)
                and tree.get(_CONVERSION_BACKUP + "_safe_to_cleanup")
                and tree.users == 0):
            try:
                bpy.data.node_groups.remove(tree, do_unlink=True)
            except Exception as error:
                print("Perceptual Grade conversion backup cleanup failed:", error)


def _startup_reconcile_tick():
    global _lifecycle_inventory_ready
    if PGShaderGrade not in _registered_classes:
        return None
    if _lifecycle.reset_pending:
        return 0.02
    if type(bpy.data).__name__ == "_RestrictData" or not hasattr(bpy.data, "node_groups"):
        return 0.1
    if not _lifecycle_inventory_ready:
        with _restore_capture_sources():
            _cleanup_conversion_backups()
            _rebuild_output_registry()
            _ensure_all_kernels()
        if _scheduler is not None:
            _lifecycle_inventory_ready = True
    if _scheduler is None:
        _bake.reconcile()
    elif _scheduler.has(_STARTUP_TASK):
        if _frame_reconcile_scenes and not _frame_change_active:
            _reconcile_pending_frames()
        if not _startup_grades_current():
            _scheduler.submit(
                _STARTUP_TASK, "lifecycle", _startup_reconcile_tick,
                ready=_startup_reconcile_ready,
            )
            return None
        _bake.reconcile()
        if _startup_bake_pending():
            return 0.02
        _finish_startup_reconciliation()
    return None


def _startup_task_ready():
    """Do not inspect Blender data while registration is restricted."""
    if _lifecycle.reset_pending:
        return False
    try:
        return type(bpy.data).__name__ != "_RestrictData"
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def _startup_bake_pending():
    return bool(_bake.pending_reconciliations or _bake.pending_invalidations)


def _startup_grades_current():
    return all(_node_kernel_current(node) for node in _all_grade_nodes())


def _startup_reconcile_ready():
    if not _startup_task_ready():
        return False
    if _startup_grades_current():
        return True
    return (_frame_reconcile_scenes and not _frame_change_active
            and _grade_resources is not None and not _grade_resources.gate.blocked())


def _finish_startup_reconciliation():
    _scheduler.withdraw(_STARTUP_TASK)
    _scheduler.set_phase("ready")


@persistent
def _load_pre(_filepath):
    _begin_lifecycle_change()


@persistent
def _load_post(_filepath):
    try:
        _finish_lifecycle_change()
    except Exception as error:
        print("Perceptual Grade load repair failed:", error)
    finally:
        _schedule_lifecycle_reconciliation()


@persistent
def _undo_redo_pre(*_args):
    _begin_lifecycle_change(preserve_gizmo=True)


def _begin_lifecycle_change(*, preserve_gizmo=False):
    try:
        _end_all_inspections()
    except Exception as error:
        print("Perceptual Grade inspection cleanup failed:", error)
    if _scheduler is not None:
        _scheduler.set_phase("changing")
        _scheduler.withdraw(_STARTUP_TASK)
        _scheduler.withdraw(_LIFECYCLE_TASK)
        _scheduler.discard_ordinary()
    failures = _lifecycle.begin((
        _cancel_color_gestures, _clear_gestures, _bake.withdraw_all,
        lambda: vectorscope_ui.reset(preserve_preferences=preserve_gizmo),
        _invalidate_node_stores,
    ))
    for error in failures:
        print("Perceptual Grade lifecycle cleanup failed:", error)


def _invalidate_render_preflights():
    if _grade_resources is not None:
        _grade_resources.gate.invalidate_render_preflights()


def _finish_lifecycle_change():
    _lifecycle.finish(_invalidate_render_preflights)
    if _scheduler is not None:
        _scheduler.set_phase("recovering")


@persistent
def _undo_redo_post(*_args):
    try:
        _finish_lifecycle_change()
    finally:
        _schedule_lifecycle_reconciliation()


def _schedule_lifecycle_reconciliation():
    _bake.ensure_timer()
    if _scheduler is not None:
        _scheduler.submit(_LIFECYCLE_TASK, "lifecycle", _undo_redo_reconcile_tick)
    elif not _timer_registered(_undo_redo_reconcile_tick):
        _register_host_timer(_undo_redo_reconcile_tick, first_interval=0.0)


def _release_lifecycle_resources():
    if _grade_resources is not None:
        _grade_resources.release_lifecycle_images()
    _retire_displaced_lifecycle_kernels()


def _repair_lifecycle_outputs(recovery):
    global _lifecycle_inventory_ready
    with _grade_resources.gate.commit():
        if not _lifecycle_inventory_ready:
            with _restore_capture_sources():
                _cleanup_conversion_backups()
                _rebuild_output_registry()
                _ensure_all_kernels(recovery=recovery)
            _lifecycle_inventory_ready = True

        if _preparation_runtime.failure is not None:
            raise PreparationCoordinatorError(_preparation_runtime.failure)
        _preparation_runtime.pump_main_thread()
        _queue_preparation_completions(_preparation_runtime.collect())
        failures = _publish_pending_preparations(recovery=recovery)
        if failures:
            # Retry the failed owners and allow other sources to finish.
            failed_nodes = {node.as_pointer(): node
                            for nodes, _error in failures for node in nodes}
            _refresh_nodes(failed_nodes.values(), recovery=recovery)
            raise PublicationDeferred("Grade recovery is retrying failed kernels")
        if _preparation_runtime.pending or _grade_resources.pending:
            raise PublicationDeferred("Grade recovery is waiting for current kernels")

        _bake.reconcile_in_scope(tuple(_all_grade_nodes()), retry_errors=True)


def _fail_lifecycle_outputs(error, recovery):
    global _lifecycle_inventory_ready
    _lifecycle_inventory_ready = False
    print("Perceptual Grade lifecycle repair failed:", error)
    failures = _block_nodes(_all_grade_nodes(), error, recovery=recovery)
    if failures:
        raise ExceptionGroup("Could not install Grade recovery error output",
                             [failure for _, failure in failures])


def _undo_redo_reconcile_tick():
    if PGShaderGrade not in _registered_classes:
        return None
    try:
        result = _lifecycle.reconcile(
            _release_lifecycle_resources, _repair_lifecycle_outputs, _fail_lifecycle_outputs)
        if result is None and _scheduler is not None and not _lifecycle.reset_pending:
            _scheduler.set_phase("ready")
        return result
    except Exception as error:
        print("Perceptual Grade lifecycle error output failed:", error)
        return 0.2
    finally:
        _ensure_gesture_router_timer()


# pg-book: technical-report/en#grade-policy.render-preflight
@persistent
def _render_pre(scene):
    if _grade_resources is None:
        return
    gate = _grade_resources.gate
    scene_identity = scene.as_pointer()
    with gate.callback():
        ticket = gate.request_render_preflight(
            scene_identity, scene.frame_current,
            float(scene.frame_subframe).hex(),
        )
    if threading.current_thread() is threading.main_thread():
        task_key = (_RENDER_TASK, "inline", id(ticket))
        try:
            if _scheduler is None:
                # Legacy host integration has no application scheduler.
                _service_render_preflight(defer=False, exact=ticket)
            else:
                # Blender cannot return to the timer while this callback holds
                # the render. Dispatch only this exact render-priority task.
                _scheduler.submit(
                    task_key, "render",
                    lambda: _service_render_preflight(defer=False, exact=ticket),
                )
                if not _scheduler.dispatch_render(task_key):
                    _scheduler.withdraw(task_key)
                    raise PublicationDeferred(
                        "Exact render preflight could not enter the scheduler")
            if ticket.state.phase == "waiting":
                _fail_render_preflight(
                    ticket, RuntimeError("Exact render preflight was not serviced"))
        except Exception as error:
            _fail_render_preflight(ticket, error)
            print("Perceptual Grade render preflight failed:", error)
    else:
        try:
            # Blender invokes this callback from its render worker. Release the
            # GIL while the main-thread scheduler validates this frame.
            ticket.wait()
        except Exception as error:
            print("Perceptual Grade render preflight failed:", error)


def _service_render_preflight(*, defer=True, exact=None):
    if _grade_resources is None:
        return
    gate = _grade_resources.gate
    if _lifecycle.changing and defer:
        return
    ticket = gate.take_render_preflight(exact)
    if ticket is not None:
        if ticket.failure_authorized:
            _fail_render_preflight(
                ticket, RuntimeError(ticket.state.error or "Render preflight failed"))
            return
        try:
            with gate.render_preflight(ticket, defer=defer, deliver_failure=False):
                try:
                    _prepare_render_frame(gate, ticket)
                except Exception as error:
                    ticket.fail(error)
                    print("Perceptual Grade frame output failed closed:", error)
                if ticket.failure_authorized:
                    _revoke_render_output(ticket)
        except PublicationDeferred as error:
            if not defer:
                _fail_render_preflight(ticket, error)
        except Exception as error:
            _fail_render_preflight(ticket, error)
        else:
            if ticket.failure_authorized:
                gate.finish_render_preflight_failure(ticket)


def _prepare_render_frame(gate, ticket):
    if _lifecycle.changing:
        raise PublicationDeferred("Blender is replacing Grade scene data")
    _end_all_inspections()
    request = ticket.state
    scene = next((candidate for candidate in bpy.data.scenes
                  if candidate.as_pointer() == request.scene_identity), None)
    if scene is None:
        raise RuntimeError("Render scene no longer exists")
    if (scene.frame_current != request.frame
            or float(scene.frame_subframe).hex() != request.subframe):
        raise RuntimeError("Render frame changed before Grade preflight")
    # An evaluated render scene can advance while the original ID still holds
    # the previous frame's RNA values. Set the ticket time before reading them.
    with (_restore_capture_sources(update_view_layer=False)
          if _lifecycle.reset_pending else nullcontext()):
        scene.frame_set(request.frame, subframe=float.fromhex(request.subframe))
    if ticket.failure_authorized:
        return
    nodes, _signatures, signature = _animation_snapshot(scene)
    with _lifecycle.render_recovery(node.as_pointer() for node in nodes) as recovery:
        _bake.reconcile_in_scope(nodes, scoped=recovery is not None)
        failures = _refresh_nodes(nodes, defer_failure_mutations=True, recovery=recovery)
        failures += _drain_preparations_in_scope(
            nodes, defer_failure_mutations=True, recovery=recovery)
        if not _lifecycle.admits(recovery):
            raise RuntimeError("Grade lifecycle changed during frame preflight")
        current_nodes, current_signatures, current_signature = _animation_snapshot(scene)
        if current_signature != signature:
            raise RuntimeError("Evaluated Grade settings changed during frame preflight")
        node_ids = current_signatures.keys()
        relevant = [failure for failed_nodes, failure in failures
                    if any(node.as_pointer() in node_ids for node in failed_nodes)]
        if relevant:
            raise relevant[-1]
        ready, error = _animation_outputs_current(
            current_nodes, current_signatures,
            validate_graph=recovery is not None
            or request.scene_identity not in _render_validated_scenes)
        if not ready:
            raise RuntimeError(error or "Grade output did not become current for this render frame")
        effects = gate.publish_render_preflight(
            ticket, scene_identity=scene.as_pointer(), frame=scene.frame_current,
            subframe=float(scene.frame_subframe).hex(), signature=signature,
            published_signature=current_signature,
        )
        if effects.action == "release":
            _render_validated_scenes.add(request.scene_identity)


def _revoke_render_output(ticket):
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Render failure reconciliation requires Blender's main thread")
    scene = next((candidate for candidate in bpy.data.scenes
                  if candidate.as_pointer() == ticket.state.scene_identity), None)
    if scene is not None:
        error = RuntimeError(ticket.state.error or "Render preflight failed")
        failures = _block_nodes(_scene_grade_nodes(scene, compositor_mode="render"), error,
                                during_reset=_lifecycle.reset_pending)
        for _nodes, failure in failures:
            print("Perceptual Grade could not install render failure output:", failure)


def _fail_render_preflight(ticket, error):
    if ticket.state.phase == "waiting":
        ticket.fail(error)
    if ticket.failure_authorized:
        try:
            _revoke_render_output(ticket)
        finally:
            _grade_resources.gate.finish_render_preflight_failure(ticket)


def _render_preflight_tick():
    if _grade_resources is None:
        return None
    try:
        _service_render_preflight()
    except Exception as error:
        print("Perceptual Grade render preparation failed:", error)
    collect_viewer_receipts()
    return 0.02 if _grade_resources.gate.has_render_preflight else 0.1


def _advance_render_preflight():
    _service_render_preflight()
    return 0.02 if _grade_resources.gate.has_render_preflight else None


def _advance_frame_reconciliation():
    _frame_reconcile_tick()
    return 0.02 if _frame_reconcile_scenes else None


def observe_scheduled_work():
    # A render worker can post a ticket while the host is between scheduler
    # turns. Only the host thread mutates the scheduler or Blender data.
    preparation_polling.observe_orphaned_work(
        _preparation_runtime, _scheduler,
    )
    if _grade_resources is None:
        return
    if _grade_resources.gate.has_render_preflight and not _scheduler.has(_RENDER_TASK):
        _scheduler.submit(_RENDER_TASK, "render", _advance_render_preflight)
    if _scheduler.phase != "ready":
        return
    if _frame_reconcile_scenes and not _scheduler.has(_FRAME_TASK):
        _scheduler.submit(_FRAME_TASK, "frame", _advance_frame_reconciliation)


def collect_viewer_receipts():
    try:
        _collect_compositor_receipts()
    except Exception as error:
        print("Perceptual Grade compositor Viewer maintenance failed:", error)


@persistent
def _render_init(scene, *_args):
    if _grade_resources is not None:
        _render_validated_scenes.discard(scene.as_pointer())
        with _grade_resources.gate.callback():
            _grade_resources.gate.evaluation_started("render", scene.as_pointer())


@persistent
def _render_finished(scene, *_args):
    if _grade_resources is not None:
        _render_validated_scenes.discard(scene.as_pointer())
        with _grade_resources.gate.callback():
            _grade_resources.gate.evaluation_finished("render", scene.as_pointer())


@persistent
def _render_cancelled(scene, *_args):
    if _grade_resources is not None:
        _render_validated_scenes.discard(scene.as_pointer())
        with _grade_resources.gate.callback():
            _grade_resources.gate.evaluation_finished(
                "render", scene.as_pointer(), successful=False)


@persistent
def _compositor_pre(scene, *_args):
    if _grade_resources is not None:
        with _grade_resources.gate.callback():
            identity = scene.as_pointer()
            snapshot = _compositor_receipts.snapshot(identity)
            _grade_resources.gate.evaluation_started(
                "compositor", identity, snapshot=snapshot)


@persistent
def _compositor_finished(scene, *, successful):
    if _grade_resources is not None:
        with _grade_resources.gate.callback():
            receipt = _grade_resources.gate.evaluation_finished(
                "compositor", scene.as_pointer(), successful=successful)
            _compositor_receipts.completed(receipt)


@persistent
def _compositor_post(scene, *_args):
    _compositor_finished(scene, successful=True)


@persistent
def _compositor_cancel(scene, *_args):
    _compositor_finished(scene, successful=False)


@persistent
def _save_pre(_filepath):
    _end_all_inspections()
    # Persist queued source invalidations before Blender serializes the file. This is
    # deliberately metadata-only and includes nodes with Use Bake disabled.
    if _grade_resources is not None:
        try:
            _bake.flush_source_invalidations()
        except PublicationDeferred:
            pass
    # Pixels are derived from authoritative settings. Save committed buffers;
    # file-load reconciliation repairs any saved preview against those settings.
    for image in bpy.data.images:
        pack_image_for_save(image, generated=image.get(PARAMETER_IMAGE) == PARAMETER_SCHEMA,
                            pack=_pack_grade_parameters)


def _drain_preparations(nodes=None):
    """Explicit synchronous bridge for quiescent, main-thread callers."""
    if _grade_resources is None:
        return ()
    with _grade_resources.gate.commit():
        return _drain_preparations_in_scope(nodes=nodes)


def _drain_preparations_in_scope(nodes=None, *, defer_failure_mutations=False, recovery=None):
    if not _lifecycle.admits(recovery):
        raise PublicationDeferred("Grade lifecycle reconciliation is pending")
    if _preparation_runtime is None:
        return ()
    failures = []
    if recovery is not None and nodes is not None:
        nodes = tuple(node for node in nodes if _lifecycle.admits(recovery, node.as_pointer()))
    records = (tuple(_node_stores.values()) if nodes is None else tuple(
        record for node in nodes
        if (record := _node_stores.get(node.as_pointer())) is not None
    ))
    sources = {record["source"] for record in records
               if record.get("source") is not None}
    # The async barrier waits only for preparation, never for Blender mutation.
    try:
        for source in sources:
            _start_scheduled_preparation(source)
        _queue_preparation_completions(_preparation_runtime.wait(
            sources, preempt=defer_failure_mutations))
        failures.extend(_publish_pending_preparations(
            drain=True, sources=sources, recovery=recovery))
    except Exception as error:
        failed_nodes = tuple(record["node"] for record in records)
        if _preparation_runtime.failure is not None:
            error = _preparation_runtime.failure
            _ensure_timer()
        if defer_failure_mutations:
            failures.append((failed_nodes, error))
        else:
            # Blender need not abort a render when a handler raises. Revoke
            # output before returning to the host.
            failures.extend(_block_nodes(failed_nodes, error, recovery=recovery))
    for record in records:
        state = record["state"]
        node = record["node"]
        if (not node_policy.output_allowed(state) or not _output_bound(node)
                or not _kernel_is_current(
                    _kernel_for_node(node), node.id_data.bl_idname, state.desired_signature,
                    state.applied_quality or "full", stack=record["stack"],
                    validate_graph=False)):
            error = RuntimeError(
                state.error or "Grade did not become current for rendering")
            if defer_failure_mutations:
                failures.append(((node,), error))
            else:
                errors = _dispatch(node, node_policy.Event(
                    "installation_result", state.desired_signature, str(error)),
                    recovery=recovery)
                failures.extend(((node,), failure) for failure in errors)
    return tuple(failures)


@persistent
def _depsgraph_update_post(_scene, _depsgraph=None):
    global _last_working_space
    if _lifecycle.reset_pending:
        return
    # Images, Mesh geometry and Object transforms invalidate their readers.
    # Object geometry-only updates also arise from material/selector changes.
    changed_ids = []
    scope_ids = []
    scope_types = tuple(
        value for value in (
            getattr(bpy.types, name, None) for name in (
                "Image", "Object", "Mesh", "Curve", "Curves", "PointCloud",
                "Volume", "Camera", "Light", "Collection", "Scene", "NodeTree",
                "Material", "World",
            )
        )
        if value is not None
    )
    if _depsgraph is not None:
        try:
            for update in _depsgraph.updates:
                try:
                    identifier = update.id
                    include_scope = isinstance(identifier, scope_types)
                    if isinstance(identifier, bpy.types.Image):
                        changed_ids.append(identifier)
                    elif isinstance(identifier, bpy.types.Object):
                        transform = getattr(update, "is_updated_transform", None)
                        geometry = getattr(update, "is_updated_geometry", None)
                        if transform is None or transform:
                            changed_ids.append(identifier)
                        include_scope = (transform is None or bool(transform)
                                         or geometry is None
                                         or geometry and (
                                             identifier.type != "MESH"
                                             or bool(identifier.modifiers)
                                             or identifier.data is None
                                             or getattr(identifier.data, "shape_keys", None) is not None
                                             or identifier.mode == "EDIT"))
                    elif isinstance(identifier, bpy.types.Mesh):
                        geometry = getattr(update, "is_updated_geometry", None)
                        if geometry is None or geometry:
                            changed_ids.append(identifier)
                        include_scope = geometry is None or bool(geometry)
                    if include_scope:
                        original = getattr(identifier, "original", None)
                        scope_ids.append(identifier if original is None else original)
                except (AttributeError, ReferenceError, RuntimeError, TypeError):
                    # Depsgraph wrappers can become invalid during iteration.
                    # Preserve independent observations from the rest of the batch.
                    continue
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            # An iterator failure must not discard notifications already read.
            pass
    if changed_ids and not _restoring_capture_sources:
        _bake.mark_sources(changed_ids)
    if scope_ids and not _restoring_capture_sources:
        vectorscope_ui.invalidate(_scene, scope_ids)
    try:
        working_space = _working_space()
    except Exception as error:
        _last_working_space = None
        _block_nodes(tuple(_all_grade_nodes()), error)
        return
    working_space_changed = working_space != _last_working_space
    if working_space_changed and not _reconciling:
        _ensure_all_kernels(working_space)


def _linear_changed(settings, _context):
    pointer = settings.as_pointer()
    if pointer in _syncing:
        return
    holder = _holder(settings)
    if holder is None:
        return
    if holder.bl_idname == PGGradeData.bl_idname:
        if not _frame_change_active:
            vectorscope_ui.linear_changed(holder)
        _grade_changed(holder)
        return

    if _is_per_node_grade_node(holder):
        if not _frame_change_active:
            vectorscope_ui.linear_changed(holder)
        _per_node_grade_changed(holder)
        return

    if _is_shared_grade_node(holder) and holder.pg_grade is None:
        # Local settings only supply the disabled controls' neutral values.
        # A Grade must be explicitly created before its settings can be edited.
        _reset_linear(settings)


def _tone_changed(settings, _context):
    pointer = settings.as_pointer()
    if pointer in _syncing:
        return
    holder = _holder(settings)
    if holder is None:
        return
    if holder.bl_idname == PGGradeData.bl_idname:
        if not _frame_change_active:
            vectorscope_ui.tone_changed(holder)
        _grade_changed(holder)
        return
    if _is_per_node_grade_node(holder):
        if not _frame_change_active:
            vectorscope_ui.tone_changed(holder)
        _per_node_grade_changed(holder)
        return
    if _is_shared_grade_node(holder) and holder.pg_grade is None:
        _reset_tone(settings)


def _grade_settings_changed(settings, _context):
    pointer = settings.as_pointer()
    if pointer in _syncing:
        return
    holder = _holder(settings)
    if holder is None:
        return
    if holder.bl_idname == PGGradeData.bl_idname:
        if not _frame_change_active:
            vectorscope_ui.appearance_changed(holder)
        _grade_changed(holder)
        return
    if _is_per_node_grade_node(holder):
        if not _frame_change_active:
            vectorscope_ui.appearance_changed(holder)
        _per_node_grade_changed(holder)
        return
    if _is_shared_grade_node(holder) and holder.pg_grade is None:
        _reset_grade_controls(settings)


def _peak_changed(settings, context):
    _select_peak(settings, settings.peak_nits, context, peak_changed=True)


def _select_peak(settings, peak_nits, context, *, peak_changed=False):
    if settings.as_pointer() in _syncing or _frame_change_active:
        return False
    needs_assignment = settings.peak_nits != peak_nits
    highlight = clamp_tone_anchor(
        _tone_input_nits(settings), TONE_LEVEL_FIELDS.index("input_highlights"), float(peak_nits),
    )
    highlight = float(np.float32(highlight))
    highlight_changed = settings.input_highlights != highlight
    if not (peak_changed or needs_assignment or highlight_changed):
        return False
    with _suspend(settings):
        if needs_assignment:
            settings.peak_nits = peak_nits
        if highlight_changed:
            settings.input_highlights = highlight
    _tone_changed(settings, context)
    return True


def _per_node_grade_changed(node):
    if _frame_change_active:
        return
    if _gesture_is_armed(node.as_pointer()):
        return
    failures = _refresh_nodes((node,))
    if failures:
        print("Perceptual Grade kernel repair failed:", failures[-1][1])


def _tone_anchor_changed(index):
    def update(settings, context):
        pointer = settings.as_pointer()
        if pointer in _syncing:
            return
        holder = _holder(settings)
        if holder is None:
            return
        name = TONE_LEVEL_FIELDS[index]
        input_nits = _tone_input_nits(settings)
        value = float(np.float32(clamp_tone_anchor(input_nits, index, input_nits[index])))
        if value != getattr(settings, name):
            with _suspend(settings):
                setattr(settings, name, value)
        _tone_changed(settings, context)
    return update


def _source_white_changed(axis):
    def update(settings, context):
        pointer = settings.as_pointer()
        if pointer in _syncing:
            return
        name = "source_x" if axis == 0 else "source_y"
        value = project_source_white_component(
            (settings.source_x, settings.source_y), axis
        )
        if abs(value - getattr(settings, name)) > 1e-7:
            with _suspend(settings):
                setattr(settings, name, value)
        _linear_changed(settings, context)
    return update


def _selection_changed(node, _context):
    if node.as_pointer() in _syncing:
        return
    if _inspecting(node):
        _set_inspection(node)
    _cancel_stale_color_gestures(node)
    _index_output_node(node)
    vectorscope_ui.linear_changed(node)
    if node.pg_grade is None:
        _reset_linear(node.pg_linear)
        _reset_tone(node.pg_tone)
        _reset_grade_controls(node.pg_settings)
    else:
        _grade_changed(node.pg_grade)
        return
    _replace_kernel(node)


def _assign_values(node, values):
    if _is_per_node_grade_node(node):
        settings = _linear_controls(node)
        with _suspend(settings):
            for name, value in values.items():
                setattr(settings, name, value)
        vectorscope_ui.linear_changed(node)
        _per_node_grade_changed(node)
        return
    if not _is_shared_grade_node(node) or node.pg_grade is None:
        return
    settings = node.pg_grade.pg_linear
    with _suspend(settings):
        for name, value in values.items():
            setattr(settings, name, value)
    vectorscope_ui.linear_changed(node.pg_grade)
    _grade_changed(node.pg_grade)


def _node_from_context(context):
    node = getattr(context, "pg_node", None)
    if _is_grade_node(node):
        return node
    space = getattr(context, "space_data", None)
    tree = getattr(space, "edit_tree", None)
    node = getattr(getattr(tree, "nodes", None), "active", None)
    return node if _is_grade_node(node) else None


def _output_node_from_context(context):
    node = getattr(context, "pg_stack_node", None)
    if _is_stack_node(node):
        return node
    node = _node_from_context(context)
    if node is not None:
        return node
    space = getattr(context, "space_data", None)
    tree = getattr(space, "edit_tree", None)
    node = getattr(getattr(tree, "nodes", None), "active", None)
    return node if _is_output_node(node) else None


def _float_setting(message_id, default, minimum, maximum, precision, update,
                   *, animatable, description_id=None, **kwargs):
    options = {"ANIMATABLE"} if animatable else set()
    return FloatProperty(
        name=localization.native(message_id),
        translation_context=localization.CONTEXT,
        description=localization.native(
            description_id or "tooltip." + message_id.removeprefix("property.")
        ),
        default=default, min=minimum, max=maximum, precision=precision,
        options=options, update=update, **kwargs,
    )


def _linear_setting_properties(*, animatable):
    return {
        "exposure": _float_setting("property.exposure", 0.0, -6.0, 6.0, 2,
                                    _linear_changed, animatable=animatable),
        "source_x": _float_setting("property.source_x", D65[0], 0.0, 0.9, 5,
                                    _source_white_changed(0), animatable=animatable),
        "source_y": _float_setting("property.source_y", D65[1], 0.0, 0.9, 5,
                                    _source_white_changed(1), animatable=animatable),
        "cr_balance": _float_setting("property.cr_balance", 0.0, -2.0, 2.0, 3,
                                      _linear_changed, animatable=animatable),
        "yb_balance": _float_setting("property.yb_balance", 0.0, -2.0, 2.0, 3,
                                      _linear_changed, animatable=animatable),
        "cr_spread": _float_setting("property.cr_spread", 0.0, -100.0, 150.0, 1,
                                     _linear_changed, animatable=animatable),
        "yb_spread": _float_setting("property.yb_spread", 0.0, -100.0, 150.0, 1,
                                     _linear_changed, animatable=animatable),
        "cr_heading": _float_setting("property.cr_heading", 0.0, -180.0, 180.0, 1,
                                      _linear_changed, animatable=animatable),
        "yb_heading": _float_setting("property.yb_heading", 0.0, -180.0, 180.0, 1,
                                      _linear_changed, animatable=animatable),
    }


def _tone_peak_items():
    return [(str(peak), localization.native(f"tone.peak.{peak}"), "")
            for peak in TONE_PEAKS]


def _tone_setting_properties(*, animatable):
    fields = {
        name: _float_setting(
            "property." + name, TONE_DEFAULTS[name], *TONE_LIMITS[index],
            3 if index < 2 else 2,
            _tone_anchor_changed(index), animatable=animatable,
        )
        for index, name in enumerate(TONE_LEVEL_FIELDS)
    }
    fields.update({
        "fit": IntProperty(
            name=localization.native("property.fit"),
            translation_context=localization.CONTEXT,
            description=localization.native("tooltip.fit"),
            default=0, min=-2, max=2,
            options={"ANIMATABLE"} if animatable else set(),
            update=_tone_changed,
        ),
        "peak_nits": EnumProperty(
            name=localization.native("property.peak"),
            translation_context=localization.CONTEXT,
            description=localization.native("tooltip.peak"),
            default="1000",
            items=_tone_peak_items(),
            options=set(), update=_peak_changed,
        ),
    })
    fields["black_compression_nits"] = _float_setting(
        "property.black_compression_nits", TONE_DEFAULTS["black_compression_nits"],
        *BLACK_COMPRESSION_LIMITS, 3,
        _tone_changed, animatable=animatable,
    )
    return fields


def _slope_authoring_transform(name):
    """Stop only the edited slider, before Blender stores its binary32 value."""
    def transform(settings, value, prior, is_set):
        if settings.as_pointer() in _syncing or _frame_change_active:
            return value
        if name == "compression_slope":
            knee = _rna_bounded_float(settings.saturation_knee, APPEARANCE_LIMITS["saturation_knee"])
            bound = chroma_slope.slope_limit(knee)
        else:
            bound = .9 / math.hypot(.9, chroma_slope.SATURATION_AXIS_SCALE * settings.compression_slope)
        # Round the admissible bound inward so reading the authored pair is always valid.
        limit = np.float32(bound)
        if float(limit) > bound:
            limit = np.nextafter(limit, np.float32(0.))
        return math.copysign(min(abs(value), float(limit)), value)

    return transform


def _grade_setting_properties(*, animatable):
    fields = {}
    fields["warp_neutral_protection"] = _float_setting(
        "property.warp_neutral_protection", Warp6Settings.neutral_protection,
        0.05, 1.0, 2, _grade_settings_changed, animatable=animatable, step=1,
    )
    for tone in range(4):
        for axis in ("a", "b"):
            name = f"adaptance_{axis}_{tone}"
            fields[name] = _float_setting(
                "property.adaptance_" + axis, 0.0, -100.0, 100.0, 1,
                _grade_settings_changed, animatable=animatable, step=10,
            )
    for field, (minimum, maximum) in FIELD_RANGES.items():
        for anchor in range(6):
            name = f"warp_{field}_{anchor}"
            callbacks = ({"update": _grade_settings_changed} if field == "exposure_stops"
                         else _warp_authoring_transform(field, anchor))
            options = {"ANIMATABLE"} if animatable else set()
            fields[name] = FloatProperty(
                name=localization.native("property.warp_" + field),
                translation_context=localization.CONTEXT,
                description=localization.native("tooltip.warp_" + field),
                default=_GRADE_DEFAULTS[name],
                min=minimum,
                max=maximum,
                precision=3,
                options=options,
                **callbacks,
            )
    defaults = AppearanceSettings()
    for name, (minimum, maximum) in APPEARANCE_LIMITS.items():
        options = {}
        if name in chroma_slope.LIMITS:
            options["step"] = 1
            if name != "chroma_compression_strength":
                options["set_transform"] = _slope_authoring_transform(name)
        fields[name] = _float_setting(
            "property." + name, getattr(defaults, name), minimum, maximum, 3,
            _grade_settings_changed, animatable=animatable, **options,
        )
    return fields


def _output_properties():
    limit = BoolProperty(
        name=localization.native("property.limit_to_gamut"),
        translation_context=localization.CONTEXT,
        description=localization.native("tooltip.limit_to_gamut"),
        default=True, update=_output_changed, options=set(),
    )

    fields = {"limit_to_gamut": limit}
    for name, (minimum, maximum) in OUTPUT_LIMITS.items():
        fields[name] = _float_setting(
            "property." + name, OUTPUT_DEFAULTS[name], minimum, maximum, 3,
            _output_changed, animatable=False,
        )
    return fields


class PGLinearSettings(bpy.types.PropertyGroup):
    __annotations__ = _linear_setting_properties(animatable=False)


class PGToneSettings(bpy.types.PropertyGroup):
    __annotations__ = _tone_setting_properties(animatable=False)


class PGGradeSettings(bpy.types.PropertyGroup):
    __annotations__ = _grade_setting_properties(animatable=False)


class PGGradeData(bpy.types.NodeTree):
    bl_idname = "PGGradeData"
    bl_label = localization.native("node.grade.title")
    bl_translation_context = localization.CONTEXT
    bl_icon = "COLOR"

    pg_linear: PointerProperty(type=PGLinearSettings)
    pg_tone: PointerProperty(type=PGToneSettings)
    pg_settings: PointerProperty(type=PGGradeSettings)

    @classmethod
    def poll(cls, _context):
        return False


def _poll_grade_data(_node, value):
    return value is None or value.bl_idname == PGGradeData.bl_idname


class PGStackEntry(bpy.types.PropertyGroup):
    key: StringProperty(options={"HIDDEN"})
    enabled: BoolProperty(
        name=localization.native("property.enabled"),
        translation_context=localization.CONTEXT,
        description=localization.native("tooltip.enabled"),
        default=True, update=_stack_changed)
    direction: EnumProperty(
        name=localization.native("property.stack_direction"),
        translation_context=localization.CONTEXT,
        items=(("FORWARD", localization.native("enum.direction.forward"), ""),
               ("INVERSE", localization.native("enum.direction.inverse"), "")),
        default="FORWARD", options=set(), update=_stack_changed)
    grade: PointerProperty(
                           type=PGGradeData,
                           name=localization.native("property.grade"),
                           translation_context=localization.CONTEXT,
                           poll=_poll_grade_data,
                           update=_stack_changed)


def _draw_stack_node(node, context, layout):
    layout.context_pointer_set("pg_stack_node", node)
    layout.prop(node, "pg_stack_backend")
    for index, entry in enumerate(node.pg_stack_entries):
        row = layout.row(align=True)
        row.alignment = "EXPAND"
        row.prop(entry, "enabled", text="", icon="HIDE_OFF" if entry.enabled else "HIDE_ON",
                 toggle=True)
        row.template_ID(entry, "grade")
        row.prop(entry, "direction", text="")
        op = row.operator(PG_OT_new_stack_grade.bl_idname, text="", icon="ADD")
        op.index = index
        op = row.operator(PG_OT_stack_action.bl_idname, text="", icon="GREASEPENCIL",
                          depress=node.pg_active_index == index)
        op.action, op.index = "SELECT", index
        op = row.operator(PG_OT_stack_action.bl_idname, text="", icon="TRIA_UP")
        op.action, op.index, op.direction = "MOVE", index, -1
        op = row.operator(PG_OT_stack_action.bl_idname, text="", icon="TRIA_DOWN")
        op.action, op.index, op.direction = "MOVE", index, 1
        op = row.operator(PG_OT_stack_action.bl_idname, text="", icon="X")
        op.action, op.index = "REMOVE", index
    op = layout.operator(
        PG_OT_stack_action.bl_idname,
        text=localization.tr("action.stack_add"), icon="ADD",
    )
    op.action = "ADD"
    _draw_node_status(node, layout)
    kernel = _kernel_for_node(node)
    if kernel is None:
        return
    vertices = kernel.get(_STACK_INVERSE_APPROXIMATE_VERTICES)
    residual = kernel.get(_STACK_INVERSE_MAX_RESIDUAL)
    if type(vertices) is int and vertices > 0 and isinstance(residual, (int, float)):
        layout.label(text=localization.tr("status.stack_inverse_approximation"), icon="INFO")
        layout.label(text=localization.tr("status.stack_inverse_affected_vertices", vertices=vertices))
        layout.label(text=localization.tr(
            "status.stack_inverse_worst_error", residual=residual,
        ))


def _draw_stack_settings(node, layout):
    grade = _stack_active_grade(node)
    if grade is None:
        return
    layout.separator()
    layout.label(text=grade.name, icon="COLOR")
    settings = grade.pg_linear
    for field in _LINEAR_FIELDS:
        layout.prop(settings, field, slider=field not in {"source_x", "source_y"})


def _draw_tone_settings(node, layout):
    is_stack = _is_stack_node(node)
    layout.context_pointer_set("pg_stack_node" if is_stack else "pg_node", node)
    owner = _peak_owner_for_node(node)
    if is_stack and owner is None:
        return
    settings = _tone_controls(owner if owner is not None else node)
    column = layout.column()
    column.enabled = owner is not None
    column.prop(settings, "black_compression_nits", slider=True)
    for field in TONE_LEVEL_FIELDS:
        column.prop(settings, field, slider=True)
    column.prop(settings, "fit", slider=True)
    peak_row = column.row()
    peak_row.operator_context = "INVOKE_DEFAULT"
    value = localization.tr(f"tone.peak.{settings.peak_nits}")
    peak_operator = peak_row.operator(
        PG_OT_gizmo_set_peak.bl_idname,
        text=localization.tr("gizmo.peak", value=value),
        icon="DOWNARROW_HLT",
    )
    if owner is not None:
        peak_operator.node_pointer = str(node.as_pointer())
        peak_operator.owner_pointer = str(owner.as_pointer())
    column.label(text=localization.tr("label.reference"))
    column.operator(PG_OT_reset_tone.bl_idname, icon="LOOP_BACK")


def _grade_settings_for_node(node):
    if _is_stack_node(node):
        grade = _stack_active_grade(node)
        return (grade, grade.pg_settings if grade is not None else None)
    if _is_shared_grade_node(node):
        grade = node.pg_grade
        return (grade, grade.pg_settings if grade is not None else node.pg_settings)
    return (node, _grade_controls(node))


def _grade_settings_panel(node, layout):
    layout.context_pointer_set("pg_stack_node" if _is_stack_node(node) else "pg_node", node)
    owner, settings = _grade_settings_for_node(node)
    if settings is None:
        return None, None
    column = layout.column()
    column.enabled = _is_per_node_grade_node(node) or owner is not None
    return settings, column


def _draw_warp_settings(node, layout):
    settings, column = _grade_settings_panel(node, layout)
    if column is None:
        return
    column.prop(settings, "warp_neutral_protection", slider=True)
    for field in FIELD_RANGES:
        box = column.box()
        box.label(text=localization.tr("property.warp_" + field))
        grid = box.grid_flow(row_major=True, columns=-2, even_columns=True, align=True)
        for anchor, degrees in enumerate(ANCHOR_DEGREES):
            grid.prop(settings, f"warp_{field}_{anchor}", text=f"{degrees:.0f}°", slider=True)


def _draw_adaptance_settings(node, layout):
    settings, column = _grade_settings_panel(node, layout)
    if column is None:
        return
    for tone, tone_name in enumerate(_ADAPTANCE_TONES):
        box = column.box()
        box.label(text=localization.tr("tone." + tone_name))
        row = box.row(align=True)
        row.prop(settings, f"adaptance_a_{tone}", text="a", slider=True)
        row.prop(settings, f"adaptance_b_{tone}", text="b", slider=True)


def _draw_appearance_settings(node, layout):
    settings, column = _grade_settings_panel(node, layout)
    if column is None:
        return
    for name in _APPEARANCE_FIELDS:
        column.prop(settings, name, slider=True)


def _draw_output_settings(node, layout, context):
    settings, column = node, layout.column()
    column.label(text=_working_space(), translate=False)
    column.prop(settings, "limit_to_gamut")
    controls = column.column(align=True)
    controls.enabled = settings.limit_to_gamut
    for name in OUTPUT_LIMITS:
        controls.prop(settings, name, slider=True)
    vectorscope_ui.draw_toggle(column, context, node)
    column.operator(PG_OT_reset_output.bl_idname, icon="LOOP_BACK")


def _grade_publication_gate():
    return None if _grade_resources is None else _grade_resources.gate


_bake = bake_controller.BakeController(
    bpy,
    gate=_grade_publication_gate,
    nodes=_all_grade_nodes,
    prepare_kernels=_prepare_bake_kernels,
    wrapper=_bake_wrapper,
    ensure_wrapper=_ensure_bake_wrapper,
    synchronize_output=_synchronize_bake_output,
    live_error=_bake_live_error,
    fail_output=_fail_bake_output,
    block_nodes=_block_nodes,
    timer_callback=_bake_tick,
)


def _bake_image_poll(node, image):
    return _bake.image_poll(node, image)


def _bake_image_changed(node, context):
    _bake.image_changed(node, context)


def _bake_use_changed(node, context):
    if node.as_pointer() not in _bake.mode_updates and _inspecting(node):
        _set_inspection(node)
    _bake.use_changed(node, context)
    vectorscope_ui.appearance_changed(node)


def _bake_dimension_changed(node, context):
    _bake.dimension_changed(node, context)


class PGShaderGradeStack(bpy.types.ShaderNodeCustomGroup):
    bl_idname = "PGShaderGradeStack"
    bl_label = localization.native("node.stack.title")
    bl_translation_context = localization.CONTEXT
    bl_width_default = 320
    __annotations__ = _output_properties()
    pg_stack_entries: CollectionProperty(type=PGStackEntry)
    pg_active_index: IntProperty(default=0, min=0, update=_stack_focus_changed)
    pg_stack_backend: EnumProperty(
        name=localization.native("property.stack_backend"),
        description=localization.native("tooltip.stack_backend"),
        translation_context=localization.CONTEXT,
        items=(("GPU", localization.native("enum.stack_backend.gpu"), ""),
               ("CPU", localization.native("enum.stack_backend.cpu"), "")),
        default="GPU", options=set(), update=_stack_backend_changed,
    )
    pg_bake_image: PointerProperty(
        type=bpy.types.Image, name=localization.native("property.bake_image"),
        description=localization.native("tooltip.bake_image"),
        poll=_bake_image_poll, update=_bake_image_changed, options=set(),
    )
    pg_use_bake: BoolProperty(
        name=localization.native("property.use_bake"),
        description=localization.native("tooltip.use_bake"),
        default=False, update=_bake_use_changed, options=set(),
    )
    pg_bake_width: IntProperty(
        name=localization.native("property.bake_width"),
        description=localization.native("tooltip.bake_width"),
        default=bake_routes.DEFAULT_UV_SIZE, min=1, max=bake_routes.MAX_UV_SIZE,
        update=_bake_dimension_changed, options=set(),
    )
    pg_bake_height: IntProperty(
        name=localization.native("property.bake_height"),
        description=localization.native("tooltip.bake_height"),
        default=bake_routes.DEFAULT_UV_SIZE, min=1, max=bake_routes.MAX_UV_SIZE,
        update=_bake_dimension_changed, options=set(),
    )

    def init(self, _context):
        self["_perceptual_grade_stack"] = 1
        _index_output_node(self)

    def copy(self, _source):
        source = _source
        if _bake_wrapper(source) is not None and self.node_tree == source.node_tree:
            self.node_tree = source.node_tree.copy()
        _reconcile_inspection(self, copied=True)
        _index_output_node(self)

    def draw_buttons(self, context, layout):
        _draw_stack_node(self, context, layout)
        _draw_bake_controls(self, context, layout)

    def draw_buttons_ext(self, context, layout):
        _draw_stack_node(self, context, layout)
        _draw_bake_controls(self, context, layout)

    def free(self):
        _dispose_node(self)


class PGCompositorGradeStack(bpy.types.CompositorNodeCustomGroup):
    bl_idname = "PGCompositorGradeStack"
    bl_label = localization.native("node.stack.title")
    bl_translation_context = localization.CONTEXT
    bl_width_default = 320
    __annotations__ = _output_properties()
    pg_stack_entries: CollectionProperty(type=PGStackEntry)
    pg_active_index: IntProperty(default=0, min=0, update=_stack_focus_changed)
    pg_stack_backend: EnumProperty(
        name=localization.native("property.stack_backend"),
        description=localization.native("tooltip.stack_backend"),
        translation_context=localization.CONTEXT,
        items=(("GPU", localization.native("enum.stack_backend.gpu"), ""),
               ("CPU", localization.native("enum.stack_backend.cpu"), "")),
        default="GPU", options=set(), update=_stack_backend_changed,
    )
    pg_bake_image: PointerProperty(
        type=bpy.types.Image, name=localization.native("property.bake_image"),
        description=localization.native("tooltip.bake_image"),
        poll=_bake_image_poll, update=_bake_image_changed, options=set(),
    )
    pg_use_bake: BoolProperty(
        name=localization.native("property.use_bake"),
        description=localization.native("tooltip.use_bake"),
        default=False, update=_bake_use_changed, options=set(),
    )
    pg_bake_width: IntProperty(
        name=localization.native("property.bake_width"),
        description=localization.native("tooltip.bake_width"),
        default=bake_routes.DEFAULT_UV_SIZE, min=1, max=bake_routes.MAX_UV_SIZE,
        update=_bake_dimension_changed, options=set(),
    )
    pg_bake_height: IntProperty(
        name=localization.native("property.bake_height"),
        description=localization.native("tooltip.bake_height"),
        default=bake_routes.DEFAULT_UV_SIZE, min=1, max=bake_routes.MAX_UV_SIZE,
        update=_bake_dimension_changed, options=set(),
    )

    def init(self, _context):
        self["_perceptual_grade_stack"] = 1
        _index_output_node(self)

    def copy(self, _source):
        source = _source
        if _bake_wrapper(source) is not None and self.node_tree == source.node_tree:
            self.node_tree = source.node_tree.copy()
        _reconcile_inspection(self, copied=True)
        _index_output_node(self)

    def draw_buttons(self, context, layout):
        _draw_stack_node(self, context, layout)
        _draw_bake_controls(self, context, layout)

    def draw_buttons_ext(self, context, layout):
        _draw_stack_node(self, context, layout)
        _draw_bake_controls(self, context, layout)

    def free(self):
        _dispose_node(self)


class PGShaderGrade(bpy.types.ShaderNodeCustomGroup):
    bl_idname = "PGShaderGrade"
    __annotations__ = _output_properties()
    bl_label = localization.native("node.grade.title")
    bl_translation_context = localization.CONTEXT
    pg_linear: PointerProperty(type=PGLinearSettings)
    pg_tone: PointerProperty(type=PGToneSettings)
    pg_settings: PointerProperty(type=PGGradeSettings)
    pg_grade: PointerProperty(type=PGGradeData, poll=_poll_grade_data,
                              update=_selection_changed)
    pg_bake_image: PointerProperty(
        type=bpy.types.Image, name=localization.native("property.bake_image"),
        description=localization.native("tooltip.bake_image"),
        poll=_bake_image_poll, update=_bake_image_changed, options=set(),
    )
    pg_use_bake: BoolProperty(
        name=localization.native("property.use_bake"),
        description=localization.native("tooltip.use_bake"),
        default=False, update=_bake_use_changed, options=set(),
    )
    pg_bake_width: IntProperty(
        name=localization.native("property.bake_width"),
        description=localization.native("tooltip.bake_width"),
        default=bake_routes.DEFAULT_UV_SIZE, min=1, max=bake_routes.MAX_UV_SIZE,
        update=_bake_dimension_changed, options=set(),
    )
    pg_bake_height: IntProperty(
        name=localization.native("property.bake_height"),
        description=localization.native("tooltip.bake_height"),
        default=bake_routes.DEFAULT_UV_SIZE, min=1, max=bake_routes.MAX_UV_SIZE,
        update=_bake_dimension_changed, options=set(),
    )

    def init(self, _context):
        _index_output_node(self)

    def copy(self, _source):
        ensure_node_uuid(self, fresh=True)
        source = _source
        if _bake_wrapper(source) is not None and self.node_tree == source.node_tree:
            self.node_tree = source.node_tree.copy()
        _reconcile_inspection(self, copied=True)
        _index_output_node(self)

    def draw_buttons(self, context, layout):
        layout.context_pointer_set("pg_node", self)
        layout.template_ID(self, "pg_grade", new=PG_OT_new_grade.bl_idname,
                           unlink=PG_OT_unlink_grade.bl_idname)
        _draw_node_status(self, layout)
        _draw_bake_controls(self, context, layout)

    def draw_buttons_ext(self, context, layout):
        self.draw_buttons(context, layout)

    def free(self):
        _dispose_node(self)


class PGCompositorGrade(bpy.types.CompositorNodeCustomGroup):
    bl_idname = "PGCompositorGrade"
    __annotations__ = _output_properties()
    bl_label = localization.native("node.grade.title")
    bl_translation_context = localization.CONTEXT
    pg_linear: PointerProperty(type=PGLinearSettings)
    pg_tone: PointerProperty(type=PGToneSettings)
    pg_settings: PointerProperty(type=PGGradeSettings)
    pg_grade: PointerProperty(type=PGGradeData, poll=_poll_grade_data,
                              update=_selection_changed)
    pg_bake_image: PointerProperty(
        type=bpy.types.Image, name=localization.native("property.bake_image"),
        description=localization.native("tooltip.bake_image"),
        poll=_bake_image_poll, update=_bake_image_changed, options=set(),
    )
    pg_use_bake: BoolProperty(
        name=localization.native("property.use_bake"),
        description=localization.native("tooltip.use_bake"),
        default=False, update=_bake_use_changed, options=set(),
    )
    pg_bake_width: IntProperty(
        name=localization.native("property.bake_width"),
        description=localization.native("tooltip.bake_width"),
        default=bake_routes.DEFAULT_UV_SIZE, min=1, max=bake_routes.MAX_UV_SIZE,
        update=_bake_dimension_changed, options=set(),
    )
    pg_bake_height: IntProperty(
        name=localization.native("property.bake_height"),
        description=localization.native("tooltip.bake_height"),
        default=bake_routes.DEFAULT_UV_SIZE, min=1, max=bake_routes.MAX_UV_SIZE,
        update=_bake_dimension_changed, options=set(),
    )

    def init(self, _context):
        _index_output_node(self)

    def copy(self, _source):
        ensure_node_uuid(self, fresh=True)
        source = _source
        if _bake_wrapper(source) is not None and self.node_tree == source.node_tree:
            self.node_tree = source.node_tree.copy()
        _reconcile_inspection(self, copied=True)
        _index_output_node(self)

    def draw_buttons(self, context, layout):
        layout.context_pointer_set("pg_node", self)
        layout.template_ID(self, "pg_grade", new=PG_OT_new_grade.bl_idname,
                           unlink=PG_OT_unlink_grade.bl_idname)
        _draw_node_status(self, layout)
        _draw_bake_controls(self, context, layout)

    def draw_buttons_ext(self, context, layout):
        self.draw_buttons(context, layout)

    def free(self):
        _dispose_node(self)


class PGShaderGradePerNode(bpy.types.ShaderNodeCustomGroup):
    bl_idname = "PGShaderGradePerNode"
    bl_label = localization.native("node.grade.per_node_title")
    bl_translation_context = localization.CONTEXT
    bl_width_default = 260
    __annotations__ = (
        _linear_setting_properties(animatable=True)
        | _tone_setting_properties(animatable=True)
        | _grade_setting_properties(animatable=True)
        | _output_properties()
    )

    def init(self, _context):
        _index_output_node(self)

    def copy(self, _source):
        ensure_node_uuid(self, fresh=True)
        if _NODE_ANIMATION_ERROR in self:
            del self[_NODE_ANIMATION_ERROR]
        _reconcile_inspection(self, copied=True)
        _index_output_node(self)

    def draw_buttons(self, _context, layout):
        _draw_node_status(self, layout)

    def draw_buttons_ext(self, context, layout):
        self.draw_buttons(context, layout)

    def free(self):
        _dispose_node(self)


class PGCompositorGradePerNode(bpy.types.CompositorNodeCustomGroup):
    bl_idname = "PGCompositorGradePerNode"
    bl_label = localization.native("node.grade.per_node_title")
    bl_translation_context = localization.CONTEXT
    bl_width_default = 260
    __annotations__ = (
        _linear_setting_properties(animatable=True)
        | _tone_setting_properties(animatable=True)
        | _grade_setting_properties(animatable=True)
        | _output_properties()
    )

    def init(self, _context):
        _index_output_node(self)

    def copy(self, _source):
        ensure_node_uuid(self, fresh=True)
        if _NODE_ANIMATION_ERROR in self:
            del self[_NODE_ANIMATION_ERROR]
        _reconcile_inspection(self, copied=True)
        _index_output_node(self)

    def draw_buttons(self, _context, layout):
        _draw_node_status(self, layout)

    def draw_buttons_ext(self, context, layout):
        self.draw_buttons(context, layout)

    def free(self):
        _dispose_node(self)


class PG_OT_new_grade(bpy.types.Operator):
    bl_idname = "perceptual_grade.new_grade"
    bl_label = localization.native("operator.new_grade")
    bl_description = localization.native("action.new_grade_description")
    bl_translation_context = localization.CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _is_shared_grade_node(_node_from_context(context))

    def execute(self, context):
        node = _node_from_context(context)
        if not _is_shared_grade_node(node):
            return {"CANCELLED"}
        source = node.pg_grade
        grade = _make_grade(source)
        try:
            node.pg_grade = grade
        except BaseException:
            if grade.users == 0:
                bpy.data.node_groups.remove(grade)
            raise
        return {"FINISHED"}


class PG_OT_bake(bpy.types.Operator):
    bl_idname = "perceptual_grade.bake"
    bl_label = localization.native("operator.bake")
    bl_description = localization.native("action.bake_description")
    bl_translation_context = localization.CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    node_pointer: StringProperty(options={"SKIP_SAVE"})
    tree_pointer: StringProperty(options={"SKIP_SAVE"})
    cancel: BoolProperty(default=False, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        node = _bake_node_from_context(
            context, getattr(getattr(context, "active_operator", None), "node_pointer", ""),
            getattr(getattr(context, "active_operator", None), "tree_pointer", ""),
        )
        if _bake.manager is None or not bake_routes.is_bake_target(node):
            return False
        busy = _bake.busy(node)
        if busy:
            return True
        return bake_routes.observe(
            node, context, call_site="bake_operator_poll",
        )["state"] == "ready"

    def execute(self, context):
        node = _bake_node_from_context(
            context,
            getattr(self, "node_pointer", ""),
            getattr(self, "tree_pointer", ""),
        )
        if _bake.manager is None or not bake_routes.is_bake_target(node):
            return {"CANCELLED"}
        try:
            if bool(getattr(self, "cancel", False)):
                _bake.cancel(node)
            else:
                _end_all_inspections()
                _bake.request(node, context)
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class PG_OT_invalidate_image(bpy.types.Operator):
    bl_idname = "perceptual_grade.invalidate_image"
    bl_label = localization.native("operator.invalidate_image")
    bl_description = localization.native("action.invalidate_image_description")
    bl_translation_context = localization.CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    image: StringProperty(name="Image", options={"SKIP_SAVE"})

    def execute(self, _context):
        images = tuple(image for image in bpy.data.images
                       if image.name_full == self.image)
        if len(images) != 1:
            self.report({"ERROR"}, "Choose a unique source Image name")
            return {"CANCELLED"}
        invalidate_source(images[0])
        return {"FINISHED"}


class PG_OT_unlink_bake_image(bpy.types.Operator):
    bl_idname = "perceptual_grade.unlink_bake_image"
    bl_label = localization.native("operator.unlink_bake_image")
    bl_description = localization.native("action.unlink_bake_image_description")
    bl_translation_context = localization.CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bake_routes.is_bake_target(_bake_node_from_context(context))

    def execute(self, context):
        node = _bake_node_from_context(context)
        if not bake_routes.is_bake_target(node):
            return {"CANCELLED"}
        _bake.set_mode(node, False)
        node.pg_bake_image = None
        _bake.write_receipt(node, None)
        return {"FINISHED"}


class PG_OT_unlink_grade(bpy.types.Operator):
    bl_idname = "perceptual_grade.unlink_grade"
    bl_label = localization.native("operator.unlink_grade")
    bl_description = localization.native("action.unlink_grade_description")
    bl_translation_context = localization.CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        node = _node_from_context(context)
        return _is_shared_grade_node(node) and node.pg_grade is not None

    def execute(self, context):
        node = _node_from_context(context)
        if not _is_shared_grade_node(node):
            return {"CANCELLED"}
        node.pg_grade = None
        return {"FINISHED"}


class PG_OT_match_white(bpy.types.Operator):
    bl_idname = "perceptual_grade.match_white"
    bl_label = localization.native("operator.match_white")
    bl_description = localization.native("action.match_white_description")
    bl_translation_context = localization.CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        node = _node_from_context(context)
        return (_is_per_node_grade_node(node)
                or (_is_shared_grade_node(node) and node.pg_grade is not None))

    def execute(self, context):
        node = _node_from_context(context)
        if not _is_per_node_grade_node(node) and (
                not _is_shared_grade_node(node) or node.pg_grade is None):
            return {"CANCELLED"}
        _assign_values(node, {"source_x": D65[0], "source_y": D65[1]})
        return {"FINISHED"}


class PG_OT_reset_directions(bpy.types.Operator):
    bl_idname = "perceptual_grade.reset_directions"
    bl_label = localization.native("operator.reset_directions")
    bl_description = localization.native("action.reset_directions_description")
    bl_translation_context = localization.CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        node = _node_from_context(context)
        return (_is_per_node_grade_node(node)
                or (_is_shared_grade_node(node) and node.pg_grade is not None))

    def execute(self, context):
        node = _node_from_context(context)
        if not _is_per_node_grade_node(node) and (
                not _is_shared_grade_node(node) or node.pg_grade is None):
            return {"CANCELLED"}
        _assign_values(node, {name: 0.0 for name in _LINEAR_FIELDS[3:]})
        return {"FINISHED"}


class PG_OT_reset_tone(bpy.types.Operator):
    bl_idname = "perceptual_grade.reset_tone"
    bl_label = localization.native("operator.reset_tone")
    bl_description = localization.native("action.reset_tone_description")
    bl_translation_context = localization.CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        node = _output_node_from_context(context)
        if node is None:
            return False
        if _is_per_node_grade_node(node):
            return True
        return (_stack_active_grade(node) if _is_stack_node(node)
                else node.pg_grade) is not None

    def execute(self, context):
        node = _output_node_from_context(context)
        if node is None:
            return {"CANCELLED"}
        if _is_per_node_grade_node(node):
            settings = _tone_controls(node)
            _reset_tone(settings)
            _tone_changed(settings, context)
            return {"FINISHED"}
        grade = _stack_active_grade(node) if _is_stack_node(node) else node.pg_grade
        if grade is None:
            return {"CANCELLED"}
        _reset_tone(grade.pg_tone)
        _tone_changed(grade.pg_tone, context)
        return {"FINISHED"}


class PG_OT_gizmo_set_peak(bpy.types.Operator):
    bl_idname = "perceptual_grade.gizmo_set_peak"
    bl_label = localization.native("property.peak")
    bl_description = localization.native("tooltip.peak")
    bl_translation_context = localization.CONTEXT
    bl_options = {"INTERNAL", "UNDO"}

    peak_nits: EnumProperty(items=_tone_peak_items(), options={"SKIP_SAVE"})
    node_pointer: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    owner_pointer: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def _target(self, context):
        try:
            node = _output_node_from_context(context)
            owner = _peak_owner_for_node(node)
            if owner is None or not node.select:
                return None
            has_node = bool(self.node_pointer)
            has_owner = bool(self.owner_pointer)
            if has_node != has_owner:
                return None
            if has_node and (str(node.as_pointer()) != self.node_pointer
                             or str(owner.as_pointer()) != self.owner_pointer):
                return None
        except ReferenceError:
            return None
        return node, owner

    def invoke(self, context, _event):
        if self.properties.is_property_set("peak_nits"):
            return self.execute(context)
        target = self._target(context)
        if target is None:
            return {"CANCELLED"}
        _show_gizmo_peak_menu(context, target[0])
        return {"FINISHED"}

    def execute(self, context):
        target = self._target(context)
        if target is None:
            return {"CANCELLED"}
        _node, owner = target
        _select_peak(_tone_controls(owner), self.peak_nits, context)
        if context.area is not None:
            context.area.tag_redraw()
        return {"FINISHED"}


def _show_gizmo_peak_menu(context, node):
    owner = _peak_owner_for_node(node)
    if owner is None:
        return
    node_pointer = str(node.as_pointer())
    owner_pointer = str(owner.as_pointer())
    selected = _tone_controls(owner).peak_nits

    def draw(menu, _context):
        menu.layout.operator_context = "EXEC_DEFAULT"
        for peak in TONE_PEAKS:
            value = str(peak)
            icon = "RADIOBUT_ON" if value == selected else "RADIOBUT_OFF"
            operator = menu.layout.operator(
                PG_OT_gizmo_set_peak.bl_idname, icon=icon,
                text=localization.tr(f"tone.peak.{value}"),
            )
            operator.peak_nits = value
            operator.node_pointer = node_pointer
            operator.owner_pointer = owner_pointer

    context.window_manager.popup_menu(draw, title=localization.tr("property.peak"))


class PG_OT_reset_output(bpy.types.Operator):
    bl_idname = "perceptual_grade.reset_output"
    bl_label = localization.native("operator.reset_output")
    bl_description = localization.native("action.reset_output_description")
    bl_translation_context = localization.CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _is_output_node(_output_node_from_context(context))

    def execute(self, context):
        node = _output_node_from_context(context)
        if not _is_output_node(node):
            return {"CANCELLED"}
        _reset_grade_controls(node, _OUTPUT_FIELDS)
        _output_changed(node, context)
        return {"FINISHED"}


class PG_OT_add_grade(bpy.types.Operator):
    bl_idname = "perceptual_grade.add_grade"
    bl_label = localization.native("operator.add_grade")
    bl_description = localization.native("action.add_grade_description")
    bl_translation_context = localization.CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        space = getattr(context, "space_data", None)
        tree = getattr(space, "edit_tree", None)
        return tree is not None and tree.bl_idname in NODE_TYPES

    def execute(self, context):
        space = context.space_data
        tree = space.edit_tree
        node = create_node(tree)
        node.location = space.cursor_location
        for item in tree.nodes:
            item.select = item == node
        tree.nodes.active = node
        return {"FINISHED"}


class PG_OT_convert_grade(bpy.types.Operator):
    bl_idname = "perceptual_grade.convert_grade"
    bl_label = localization.native("operator.convert_grade")
    bl_description = localization.native("action.convert_grade_description")
    bl_translation_context = localization.CONTEXT
    bl_options = {"REGISTER", "UNDO"}
    target_kind: EnumProperty(
        items=(
            ("NODE", localization.native("action.convert_to_node"), ""),
            ("DATABLOCK", localization.native("action.convert_to_datablock"), ""),
        ),
        options={"HIDDEN", "SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context):
        node = _node_from_context(context)
        space = getattr(context, "space_data", None)
        return (node is not None and node.id_data.bl_idname in NODE_TYPES
                and getattr(space, "type", None) == "NODE_EDITOR"
                and space.edit_tree == node.id_data
                and node.id_data.is_editable and not _lifecycle.reset_pending)

    @classmethod
    def description(cls, _context, properties):
        message = ("action.convert_to_node_description"
                   if properties.target_kind == "NODE"
                   else "action.convert_to_datablock_description")
        return localization.tr(message, locale=localization.tooltip_language())

    def execute(self, context):
        node = _node_from_context(context)
        if node is None or not PG_OT_convert_grade.poll(context):
            return {"CANCELLED"}
        try:
            convert_grade_node(node, self.target_kind)
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class PG_OT_add_stack(bpy.types.Operator):
    bl_idname = "perceptual_grade.add_stack"
    bl_label = localization.native("operator.add_stack")
    bl_description = localization.native("action.add_stack_description")
    bl_translation_context = localization.CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        space = getattr(context, "space_data", None)
        tree = getattr(space, "edit_tree", None)
        return tree is not None and tree.bl_idname in STACK_NODE_TYPES

    def execute(self, context):
        space = context.space_data
        tree = space.edit_tree
        node = create_stack_node(tree)
        node.location = space.cursor_location
        for item in tree.nodes:
            item.select = item == node
        tree.nodes.active = node
        return {"FINISHED"}


class PG_OT_stack_action(bpy.types.Operator):
    bl_idname = "perceptual_grade.stack_action"
    bl_label = localization.native("operator.stack_action")
    bl_description = localization.native("action.stack_action_description")
    bl_translation_context = localization.CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    action: EnumProperty(
        name=localization.native("property.action"),
        translation_context=localization.CONTEXT,
        items=(("ADD", localization.native("enum.action.add"), ""),
               ("REMOVE", localization.native("enum.action.remove"), ""),
               ("MOVE", localization.native("enum.action.move"), ""),
               ("SELECT", localization.native("enum.action.select"), "")),
    )
    index: IntProperty(default=0, options={"SKIP_SAVE"})
    direction: IntProperty(default=0, min=-1, max=1, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        node = getattr(context, "pg_stack_node", None)
        if not _is_stack_node(node):
            space = getattr(context, "space_data", None)
            tree = getattr(space, "edit_tree", None)
            node = getattr(getattr(tree, "nodes", None), "active", None)
        return _is_stack_node(node)

    def execute(self, context):
        node = getattr(context, "pg_stack_node", None)
        if not _is_stack_node(node):
            node = context.space_data.edit_tree.nodes.active
        entries = node.pg_stack_entries
        if self.action == "ADD":
            entries.add().key = uuid4().hex
            _index_output_node(node)
            node.pg_active_index = len(entries) - 1
            _refresh_stack_policy(node)
        elif not 0 <= self.index < len(entries):
            return {"CANCELLED"}
        elif self.action == "REMOVE":
            entries.remove(self.index)
            node.pg_active_index = min(max(0, self.index), max(0, len(entries) - 1))
            _refresh_stack_policy(node)
        elif self.action == "MOVE":
            target = self.index + self.direction
            if 0 <= target < len(entries):
                entries.move(self.index, target)
                if node.pg_active_index == self.index:
                    node.pg_active_index = target
                elif node.pg_active_index == target:
                    node.pg_active_index = self.index
                _refresh_stack_policy(node)
        elif self.action == "SELECT":
            node.pg_active_index = self.index
        return {"FINISHED"}


class PG_OT_new_stack_grade(bpy.types.Operator):
    bl_idname = "perceptual_grade.new_stack_grade"
    bl_label = localization.native("operator.new_stack_grade")
    bl_description = localization.native("action.new_stack_grade_description")
    bl_translation_context = localization.CONTEXT
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty(default=0, min=0, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return _is_stack_node(getattr(context, "pg_stack_node", None))

    def execute(self, context):
        node = getattr(context, "pg_stack_node", None)
        if not _is_stack_node(node) or not 0 <= self.index < len(node.pg_stack_entries):
            return {"CANCELLED"}
        grade = _make_grade()
        try:
            node.pg_stack_entries[self.index].grade = grade
            node.pg_active_index = self.index
        except BaseException:
            if grade.users == 0:
                bpy.data.node_groups.remove(grade)
            raise
        return {"FINISHED"}


def _scene_grade_nodes(scene, *, compositor_mode=None):
    roots = [root for _, root in compositor_occurrences(scene, mode=compositor_mode)]
    for _kind, owner in shader_scene_inventory(scene).owners:
        if getattr(owner, "use_nodes", True):
            roots.append(getattr(owner, "node_tree", None))

    outputs = {}
    seen = set()

    def visit(tree):
        if tree is None:
            return
        try:
            pointer = tree.as_pointer()
            if not pointer or pointer in seen:
                return
            seen.add(pointer)
            tree_nodes = tuple(tree.nodes)
        except (AttributeError, ReferenceError, RuntimeError):
            return
        for node in tree_nodes:
            if _is_output_node(node):
                outputs[node.as_pointer()] = node
                continue
            child = getattr(node, "node_tree", None)
            if child is not None:
                visit(child)

    for tree in roots:
        visit(tree)
    return tuple(outputs.values())


def _animation_snapshot(scene):
    nodes = _scene_grade_nodes(scene, compositor_mode="render")
    signatures = []
    for node in nodes:
        signature = _settings_signature_for(node)
        if signature is None:
            raise RuntimeError("Could not read evaluated Grade settings")
        signatures.append((node.as_pointer(), signature))
    signatures = tuple(sorted(signatures))
    digest = hashlib.sha256(json.dumps(signatures, separators=(",", ":"))
                            .encode("ascii")).hexdigest()
    return nodes, dict(signatures), digest


def _animation_outputs_current(nodes, signatures, *, validate_graph=True):
    for node in nodes:
        pointer = node.as_pointer()
        signature = signatures.get(pointer)
        record = _node_stores.get(pointer)
        if record is None:
            return False, None
        state = record["state"]
        if state.error is not None:
            return False, state.error
        if (signature is None or state.desired_signature != signature
                or state.applied_signature != signature
                or state.applied_quality != "full"
                or not node_policy.output_allowed(state)):
            return False, None
        if not _output_bound(node) or not _kernel_is_current(
                _kernel_for_node(node), node.id_data.bl_idname, signature, "full",
                stack=_is_stack_node(node), validate_graph=validate_graph):
            return False, "Installed Grade kernel does not match the evaluated frame"
    return True, None


class PG_PT_linear(bpy.types.Panel):
    bl_idname = "PG_PT_linear"
    bl_label = localization.native("panel.linear")
    bl_translation_context = localization.CONTEXT
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_order = 0

    @classmethod
    def poll(cls, context):
        node = getattr(context, "pg_stack_node", None)
        if _is_stack_node(node):
            return True
        node = _node_from_context(context)
        if node is not None:
            return True
        space = getattr(context, "space_data", None)
        tree = getattr(space, "edit_tree", None)
        node = getattr(getattr(tree, "nodes", None), "active", None)
        return _is_stack_node(node)

    def draw(self, context):
        node = getattr(context, "pg_stack_node", None)
        if _is_stack_node(node):
            _draw_stack_node(node, context, self.layout)
            _draw_stack_settings(node, self.layout)
            return
        node = _node_from_context(context)
        if node is None:
            space = getattr(context, "space_data", None)
            tree = getattr(space, "edit_tree", None)
            node = getattr(getattr(tree, "nodes", None), "active", None)
            if _is_stack_node(node):
                _draw_stack_node(node, context, self.layout)
                _draw_stack_settings(node, self.layout)
                return
        if node is None:
            return
        grade = node.pg_grade if _is_shared_grade_node(node) else None
        settings = _linear_controls(grade if grade is not None else node)
        layout = self.layout.column()
        layout.enabled = _is_per_node_grade_node(node) or grade is not None
        layout.prop(settings, "exposure", slider=True)
        row = layout.row(align=True)
        row.prop(settings, "source_x")
        row.prop(settings, "source_y")
        layout.operator(
            PG_OT_match_white.bl_idname,
            text=localization.tr("operator.match_white"), icon="COLOR",
        )
        row = layout.row()
        row.enabled = False
        row.label(text=localization.tr("label.working_white"))
        layout.separator()
        layout.prop(settings, "cr_balance", slider=True)
        layout.prop(settings, "yb_balance", slider=True)
        layout.prop(settings, "cr_spread", slider=True)
        layout.prop(settings, "yb_spread", slider=True)
        layout.prop(settings, "cr_heading", slider=True)
        layout.prop(settings, "yb_heading", slider=True)
        layout.operator(PG_OT_reset_directions.bl_idname, icon="LOOP_BACK")
        vectorscope_ui.draw_toggle(layout, context, node)


class PG_PT_tone(bpy.types.Panel):
    bl_idname = "PG_PT_tone"
    bl_label = localization.native("panel.tone")
    bl_translation_context = localization.CONTEXT
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_order = 2

    @classmethod
    def poll(cls, context):
        return PG_PT_linear.poll(context)

    def draw(self, context):
        node = _output_node_from_context(context)
        if _is_output_node(node):
            _draw_tone_settings(node, self.layout)


class PG_PT_warp(bpy.types.Panel):
    bl_idname = "PG_PT_warp"
    bl_label = localization.native("panel.warp")
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_translation_context = localization.CONTEXT
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 1

    @classmethod
    def poll(cls, context):
        return PG_PT_linear.poll(context)

    def draw(self, context):
        node = _output_node_from_context(context)
        if _is_output_node(node):
            _draw_warp_settings(node, self.layout)


class PG_PT_adaptance(bpy.types.Panel):
    bl_idname = "PG_PT_adaptance"
    bl_label = localization.native("panel.adaptance")
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_translation_context = localization.CONTEXT
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 3

    @classmethod
    def poll(cls, context):
        return PG_PT_linear.poll(context)

    def draw(self, context):
        node = _output_node_from_context(context)
        if _is_output_node(node):
            _draw_adaptance_settings(node, self.layout)


class PG_PT_appearance(bpy.types.Panel):
    bl_idname = "PG_PT_appearance"
    bl_label = localization.native("panel.appearance")
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_translation_context = localization.CONTEXT
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 4

    @classmethod
    def poll(cls, context):
        return PG_PT_linear.poll(context)

    def draw(self, context):
        node = _output_node_from_context(context)
        if _is_output_node(node):
            _draw_appearance_settings(node, self.layout)


class PG_PT_output(bpy.types.Panel):
    bl_idname = "PG_PT_output"
    bl_label = localization.native("panel.output")
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_translation_context = localization.CONTEXT
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 5

    @classmethod
    def poll(cls, context):
        return PG_PT_linear.poll(context)

    def draw(self, context):
        node = _output_node_from_context(context)
        if _is_output_node(node):
            _draw_output_settings(node, self.layout, context)


def convert_grade_node(node, target_kind):
    """Replace a Grade's ownership while retaining its graph and current values."""
    if not _is_grade_node(node) or target_kind not in {"NODE", "DATABLOCK"}:
        raise ValueError("Grade conversion requires a Grade node and an ownership kind")
    tree = node.id_data
    if not tree.is_editable or _lifecycle.reset_pending:
        raise RuntimeError("The Grade node tree is not currently editable")
    target_types = PER_NODE_NODE_TYPES if target_kind == "NODE" else NODE_TYPES
    if node.bl_idname == target_types[tree.bl_idname]:
        return node

    owner = node.pg_grade if _is_shared_grade_node(node) else node
    values = (_LINEAR_DEFAULTS | TONE_DEFAULTS | _GRADE_DEFAULTS) if owner is None else {
        name: getattr(controls, name)
        for controls, fields in ((_linear_controls(owner), _LINEAR_FIELDS),
                                 (_tone_controls(owner), _TONE_FIELDS),
                                 (_grade_controls(owner), _GRADE_FIELDS))
        for name in fields
    }
    snapshot = _kernel_snapshot(node)
    conversion_snapshot = snapshot
    if target_kind == "NODE" and _bake_wrapper(node) is not None:
        # Per-Node Grades expose only their live inputs. Keep the complete
        # source snapshot for rollback, but drop the baked sampler input from
        # the replacement graph together with its incoming connections.
        conversion_snapshot = dict(
            snapshot,
            values=tuple((key, value) for key, value in snapshot["values"]
                         if key != "Vector"),
            links=tuple((source, target, muted)
                        for source, target, muted in snapshot["links"]
                        if target != "Vector"),
        )
    name = node.name
    parent, location = node.parent, tuple(node.location)
    active = tree.nodes.active
    source_record = _node_stores.get(node.as_pointer())
    presentation = {
        field: getattr(node, field)
        for field in ("label", "width", "height", "hide", "mute", "select",
                      "show_options", "show_preview", "show_texture",
                      "use_custom_color")
    }
    presentation["color"] = tuple(node.color)
    custom = {}
    for key, value in node.items():
        if (key.startswith(("_perceptual_grade", "_pg_next_bake_"))
                or key in node.bl_rna.properties):
            continue
        if hasattr(value, "to_dict"):
            value = value.to_dict()
        elif hasattr(value, "to_list"):
            value = value.to_list()
        custom[key] = value

    replacement = None
    grade = None
    animation = None
    source_pointer = node.as_pointer()
    replacement_temporary_name = None
    source_temporary_name = "_pg_conversion_" + uuid4().hex
    source_removed = False
    source_disposal_finalized = False
    try:
        replacement = tree.nodes.new(target_types[tree.bl_idname])
        with _suspend(replacement):
            for field in _OUTPUT_FIELDS:
                if node.is_property_set(field):
                    setattr(replacement, field, getattr(node, field))
        replacement_temporary_name = replacement.name
        replacement.parent = parent
        replacement.location = location
        for field, value in presentation.items():
            setattr(replacement, field, value)
        for key, value in custom.items():
            replacement[key] = value
        if target_kind == "DATABLOCK":
            grade = _make_grade()
            with _suspend(replacement):
                replacement.pg_grade = grade
        destination = grade if grade is not None else replacement
        for controls, fields in ((_linear_controls(destination), _LINEAR_FIELDS),
                                 (_tone_controls(destination), _TONE_FIELDS),
                                 (_grade_controls(destination), _GRADE_FIELDS)):
            with _suspend(controls):
                for field in fields:
                    setattr(controls, field, values[field])
        removed = ((*_LINEAR_FIELDS, *_TONE_FIELDS, *_GRADE_FIELDS)
                   if target_kind == "DATABLOCK" else ())
        target_mapping = {}
        if target_kind == "DATABLOCK":
            target_mapping = {
                **{field: (grade, "pg_linear." + field)
                   for field in _LINEAR_FIELDS},
                **{field: (grade, "pg_tone." + field)
                   for field in _TONE_FIELDS},
                **{field: (grade, "pg_settings." + field)
                   for field in _GRADE_FIELDS},
            }
        else:
            target_mapping = {
                **{"pg_grade.pg_linear." + field:
                   (tree, replacement.path_from_id(field))
                   for field in _LINEAR_FIELDS},
                **{"pg_grade.pg_tone." + field:
                   (tree, replacement.path_from_id(field))
                   for field in _TONE_FIELDS},
                **{"pg_grade.pg_settings." + field:
                   (tree, replacement.path_from_id(field))
                   for field in _GRADE_FIELDS},
            }
        animation = NodeAnimationConversion(
            tree, node, replacement, removed_properties=removed,
            property_target_mapping=target_mapping,
        )
        animation.prepare()
        tree.nodes.active = replacement if active == node else active

        # Rename both nodes while the original still exists. Every operation
        # that can fail remains reversible until the final native deletion.
        _rename_conversion_node(node, source_temporary_name)
        _rename_conversion_node(replacement, name)
        animation.finish()

        failures = _refresh_nodes((replacement,))
        if failures:
            raise RuntimeError("Could not finalize converted Grade: "
                               + str(failures[-1][1]))
        for link in tuple(tree.links):
            if link.from_node == node or link.to_node == node:
                tree.links.remove(link)
        _restore_node_connections(replacement, conversion_snapshot)
        failures = _refresh_nodes((replacement,))
        if failures:
            raise RuntimeError("Could not reconcile converted Grade graph: "
                               + str(failures[-1][1]))
        failures = _drain_preparations((replacement,))
        if failures:
            raise RuntimeError("Could not prepare converted Grade: "
                               + str(failures[-1][1]))
        animation.remove_grade_drivers()

        # Native disposal is the final authoritative mutation. Blender can
        # raise from a free callback after it has already removed the node.
        try:
            _remove_conversion_source(tree, node)
        except Exception as error:
            source_removed = not _conversion_source_present(tree, source_pointer)
            if not source_removed:
                raise
            print("Perceptual Grade source cleanup failed after conversion:", error)
            disposal_errors = _finalize_conversion_source(
                source_pointer, snapshot["kernel"], source_record,
            )
            source_disposal_finalized = True
            for disposal_error in disposal_errors:
                print("Perceptual Grade source disposal failed after conversion:",
                      disposal_error)
        else:
            source_removed = not _conversion_source_present(tree, source_pointer)
            if not source_removed:
                raise RuntimeError("Blender did not remove the converted Grade node")

        for cleanup_error in animation.commit():
            print("Perceptual Grade conversion cleanup failed:", cleanup_error)
        return replacement
    except Exception as error:
        if source_removed or not _conversion_source_present(tree, source_pointer):
            # The source is gone, so preserve the completed replacement and
            # report failure through its normal fail-closed policy path.
            source_removed = True
            if not source_disposal_finalized:
                disposal_errors = _finalize_conversion_source(
                    source_pointer, snapshot["kernel"], source_record,
                )
                source_disposal_finalized = True
                for disposal_error in disposal_errors:
                    print("Perceptual Grade source disposal failed after conversion:",
                          disposal_error)
            if animation is not None:
                try:
                    for cleanup_error in animation.commit():
                        print("Perceptual Grade conversion cleanup failed:", cleanup_error)
                except Exception as cleanup_error:
                    print("Perceptual Grade conversion cleanup failed:", cleanup_error)
            print("Perceptual Grade conversion committed with cleanup error:", error)
            return replacement
        rollback_errors = []
        if replacement is not None and replacement_temporary_name is not None:
            try:
                _rename_conversion_node(replacement, replacement_temporary_name)
            except Exception as rollback_error:
                rollback_errors.append(rollback_error)
        try:
            _rename_conversion_node(node, name)
        except Exception as rollback_error:
            rollback_errors.append(rollback_error)
        if animation is not None:
            try:
                animation.rollback()
            except Exception as rollback_error:
                rollback_errors.append(rollback_error)
        if replacement is not None:
            try:
                tree.nodes.remove(replacement)
            except Exception as rollback_error:
                rollback_errors.append(rollback_error)
        try:
            _restore_node_connections(node, snapshot)
            tree.nodes.active = active
        except Exception as rollback_error:
            rollback_errors.append(rollback_error)
            _block_nodes((node,), rollback_error)
        if grade is not None and grade.users == 0:
            bpy.data.node_groups.remove(grade)
        if rollback_errors:
            raise ExceptionGroup("Grade conversion rollback failed",
                                 [error, *rollback_errors]) from error
        raise


def _rename_conversion_node(node, name):
    node.name = name


def _remove_conversion_source(tree, node):
    tree.nodes.remove(node)


def _conversion_source_present(tree, pointer):
    return any(candidate.as_pointer() == pointer for candidate in tree.nodes)


def create_node(tree):
    try:
        node_type = NODE_TYPES[tree.bl_idname]
    except KeyError as exc:
        raise ValueError("Grade nodes require a Shader or Compositor tree") from exc

    node = tree.nodes.new(node_type)
    try:
        failures = _refresh_nodes((node,))
        if failures:
            print("Perceptual Grade kernel initialization failed:", failures[-1][1])
    except BaseException:
        tree.nodes.remove(node)
        raise
    return node


def create_per_node_node(tree):
    try:
        node_type = PER_NODE_NODE_TYPES[tree.bl_idname]
    except KeyError as exc:
        raise ValueError("Per-Node Grade nodes require a Shader or Compositor tree") from exc

    node = tree.nodes.new(node_type)
    try:
        failures = _refresh_nodes((node,))
        if failures:
            print("Perceptual Grade kernel initialization failed:", failures[-1][1])
    except BaseException:
        tree.nodes.remove(node)
        raise
    return node


def create_stack_node(tree):
    try:
        node_type = STACK_NODE_TYPES[tree.bl_idname]
    except KeyError as exc:
        raise ValueError("Grade Stack nodes require a Shader or Compositor tree") from exc

    node = tree.nodes.new(node_type)
    try:
        _refresh_nodes((node,))
    except BaseException:
        tree.nodes.remove(node)
        raise
    return node


def draw_add_menu(self, context):
    space = getattr(context, "space_data", None)
    tree = getattr(space, "edit_tree", None)
    if tree is None or tree.bl_idname not in NODE_TYPES:
        return
    self.layout.separator()
    self.layout.operator(
        PG_OT_add_grade.bl_idname,
        text=localization.tr("operator.add_grade"), icon="COLOR",
    )
    self.layout.operator(
        PG_OT_add_stack.bl_idname,
        text=localization.tr("operator.add_stack"), icon="NODETREE",
    )


def draw_context_menu(self, context):
    if not PG_OT_convert_grade.poll(context):
        return
    node = _node_from_context(context)
    target_kind = "NODE" if _is_shared_grade_node(node) else "DATABLOCK"
    message = "action.convert_to_node" if target_kind == "NODE" else "action.convert_to_datablock"
    self.layout.separator()
    self.layout.operator(
        PG_OT_convert_grade.bl_idname, text=localization.tr(message),
        icon="ANIM_DATA" if target_kind == "NODE" else "NODETREE",
    ).target_kind = target_kind


def _register_handlers():
    bindings = (
        (bpy.app.handlers.load_pre, _load_pre),
        (bpy.app.handlers.load_post, _load_post),
        (bpy.app.handlers.load_post_fail, _load_post),
        (bpy.app.handlers.undo_pre, _undo_redo_pre),
        (bpy.app.handlers.redo_pre, _undo_redo_pre),
        (bpy.app.handlers.undo_post, _undo_redo_post),
        (bpy.app.handlers.redo_post, _undo_redo_post),
        (bpy.app.handlers.frame_change_pre, _frame_change_pre),
        (bpy.app.handlers.frame_change_post, _frame_change_post),
        (bpy.app.handlers.animation_playback_pre, _playback_begin),
        (bpy.app.handlers.animation_playback_post, _playback_end),
        (bpy.app.handlers.render_pre, _render_pre),
        (bpy.app.handlers.render_init, _render_init),
        (bpy.app.handlers.render_complete, _render_finished),
        (bpy.app.handlers.render_cancel, _render_cancelled),
        (bpy.app.handlers.composite_pre, _compositor_pre),
        (bpy.app.handlers.composite_post, _compositor_post),
        (bpy.app.handlers.composite_cancel, _compositor_cancel),
        (bpy.app.handlers.save_pre, _save_pre),
        (bpy.app.handlers.depsgraph_update_post, _depsgraph_update_post),
    )
    if _host_callbacks is None:
        raise RuntimeError("Grade host callbacks require the application router")
    _host_callbacks.register_handlers("grade", bindings)


def _unregister_handlers():
    if _host_callbacks is None:
        raise RuntimeError("Grade host callbacks require the application router")
    errors = _host_callbacks.unregister_handlers("grade")
    if errors:
        raise ExceptionGroup("Grade host handler teardown failed", list(errors))


def register(callbacks, *, scheduler=None):
    global _host_callbacks, _scheduler
    if callbacks is None:
        raise TypeError("Grade registration requires the callback router")
    _host_callbacks = callbacks
    _scheduler = scheduler
    _bake.set_timer_router(callbacks)
    _register()


def register_bake(create_job):
    snapshot = partial(freeze_snapshot, bpy)
    _bake.start(freeze_snapshot=snapshot, create_job=create_job)
    _bake.set_scheduler(_scheduler)
    _bake.ensure_timer()
    return _bake


def register_scope(create_job, *, scheduler=None):
    if _host_callbacks is None:
        raise RuntimeError("Grade services must be registered before Vectorscope")
    snapshot = partial(freeze_snapshot, bpy)
    vectorscope_ui.register(lambda: ScopeRuntime(
        snapshot, _working_space, grade_settings=_scope_grade_settings, output_settings=_output_settings,
        create_job=create_job, gate=_grade_publication_gate,
        upstream_ready=_scope_upstream_ready,
        scheduler=scheduler, consistency_keys=_consistency_keys,
        resource_ready=_scope_plot_resource_ready,
    ), begin=_begin_gizmo_gesture, edit=_edit_gizmo_gesture,
        finish=_end_color_gesture, cancel=_cancel_color_gesture,
        linear_settings=_scope_linear_settings, tone_settings=_scope_tone_settings,
        appearance_settings=_scope_appearance_settings,
        warp_settings=_scope_warp_settings, warp_origin=_scope_warp_origin,
        adaptance_settings=_scope_adaptance_settings,
        output_settings=_scope_output_settings, toggle_output=_toggle_output,
        end_inspection=_end_inspection,
        peak_menu=_show_gizmo_peak_menu, timer_router=_host_callbacks,
        scheduler=scheduler)


def registration_cleanup_needed():
    return _bake.manager is not None and _bake.manager.closed


def close_admission():
    global _shutdown_admission
    _end_all_inspections()
    _shutdown_admission = None
    if _grade_resources is not None:
        gate = _grade_resources.gate
        _shutdown_admission = (gate, gate.reset())


def _timer_registered(callback):
    if _host_callbacks is None:
        raise RuntimeError("Grade host timers require the application router")
    return _host_callbacks.timer_registered(callback)


def _register_host_timer(callback, *, first_interval, persistent=False):
    if _host_callbacks is None:
        raise RuntimeError("Grade host timers require the application router")
    _host_callbacks.ensure_timer(
        "grade", callback, first_interval=first_interval, persistent=persistent,
    )


def _unregister_timer(callback):
    if _host_callbacks is None:
        raise RuntimeError("Grade host timers require the application router")
    _host_callbacks.unregister_timer("grade", callback)


def _scope_upstream_ready(grades):
    if _lifecycle.changing or _lifecycle.reset_pending or _frame_change_active:
        return False
    if not grades:
        return True
    signatures = {node.as_pointer(): _settings_signature_for(node) for node in grades}
    if any(signature is None for signature in signatures.values()):
        raise RuntimeError("Could not read evaluated upstream Grade settings")
    current, error = _animation_outputs_current(grades, signatures)
    if error is not None:
        raise RuntimeError(error)
    return current


def _scope_plot_resource_ready():
    if _preparation_runtime is None:
        return True
    _preparation_runtime.request_yield_lane("lut")
    return _preparation_runtime.poll_yielded_lane("lut")


def _register():
    global _preparation_runtime, _grade_preparer, _grade_resources
    global _shutdown_admission
    initial_registration = PGShaderGrade not in _registered_classes
    if _host_callbacks is None:
        raise RuntimeError("Grade registration must be started by the application")
    if _bake.manager is not None and _bake.manager.closed:
        raise RuntimeError("Closed Grade runtime must be removed by the application first")
    retrying_preparation_runtime = (
        _preparation_runtime is not None and _preparation_runtime.closed
    )
    if retrying_preparation_runtime:
        # addon_utils can mark an add-on disabled even when unregister fails.
        # Retry the retained host owner before replacing its coordinator.
        _preparation_runtime.close()
        _preparation_runtime = None
    classes = (
        PGLinearSettings,
        PGToneSettings,
        PGGradeSettings,
        PGGradeData,
        PGStackEntry,
        PGShaderGradeStack,
        PGCompositorGradeStack,
        PGShaderGrade,
        PGCompositorGrade,
        PGShaderGradePerNode,
        PGCompositorGradePerNode,
        PG_OT_new_grade,
        PG_OT_bake,
        PG_OT_invalidate_image,
        PG_OT_unlink_bake_image,
        PG_OT_unlink_grade,
        PG_OT_match_white,
        PG_OT_reset_directions,
        PG_OT_reset_tone,
        PG_OT_gizmo_set_peak,
        PG_OT_reset_output,
        PG_OT_add_grade,
        PG_OT_convert_grade,
        PG_OT_add_stack,
        PG_OT_stack_action,
        PG_OT_new_stack_grade,
        PG_OT_gesture_router,
        PG_PT_linear,
        PG_PT_warp,
        PG_PT_tone,
        PG_PT_adaptance,
        PG_PT_appearance,
        PG_PT_output,
    )
    try:
        localization.register()
        if _grade_resources is None:
            _grade_resources = GradeResources(bpy)
        elif _preparation_runtime is None and not retrying_preparation_runtime:
            # Recover lifecycle caches if registration had failed after their
            # coordinator was already released.
            _reset_node_stores()
        if _grade_preparer is None:
            _grade_preparer = GradePreparer(workers=3)
        if _preparation_runtime is None:
            _preparation_runtime = PreparationRuntime(default_lane="grade")
            _preparation_runtime.register_async_lane(
                "grade", _grade_preparer.prepare, serial=True,
            )
            _preparation_runtime.register_polled_lane(
                "lut", StackHelperBackend(), progressive=True
            )
        for cls in classes:
            if cls not in _registered_classes:
                if not cls.is_registered:
                    bpy.utils.register_class(cls)
                _registered_classes.append(cls)

        menus = tuple((menu_type, draw_add_menu) for menu_type in MENU_TYPES) + (
            (bpy.types.NODE_MT_context_menu, draw_context_menu),
        )
        for menu_type, callback in menus:
            record = (menu_type, callback)
            if record not in _registered_menus:
                if callback not in getattr(menu_type.draw, "_draw_funcs", ()):
                    menu_type.append(callback)
                _registered_menus.append(record)
        _register_handlers()
        if _scheduler is not None and initial_registration:
            _scheduler.set_phase("starting")
            _scheduler.submit(
                _STARTUP_TASK, "lifecycle", _startup_reconcile_tick,
                ready=_startup_task_ready,
            )
        elif _scheduler is None and not _timer_registered(_startup_reconcile_tick):
            _register_host_timer(_startup_reconcile_tick, first_interval=0.1)
        _ensure_gesture_router_timer()
        if _scheduler is None and not _timer_registered(_render_preflight_tick):
            _register_host_timer(_render_preflight_tick, first_interval=0.02,
                                 persistent=True)
        if _scheduler is None and not _timer_registered(_frame_reconcile_tick):
            _register_host_timer(_frame_reconcile_tick, first_interval=0.1,
                                 persistent=True)
        _shutdown_admission = None
    except Exception as registration_error:
        raise


def unregister():
    global _preparation_runtime, _grade_preparer, _grade_resources
    if _scheduler is not None:
        _scheduler.withdraw(_STARTUP_TASK)
    errors = []
    if _preparation_runtime is not None:
        _preparation_runtime.close()
        _preparation_runtime = None
    _clear_gestures()
    try:
        _unregister_timer(_render_preflight_tick)
    except Exception as exc:
        errors.append(exc)
    try:
        _unregister_timer(_startup_reconcile_tick)
    except Exception as exc:
        errors.append(exc)
    try:
        _unregister_timer(_gesture_router_tick)
    except Exception as exc:
        errors.append(exc)
    try:
        _unregister_timer(_frame_reconcile_tick)
    except Exception as exc:
        errors.append(exc)
    try:
        _unregister_timer(_undo_redo_reconcile_tick)
    except Exception as exc:
        errors.append(exc)
    try:
        _unregister_handlers()
    except Exception as exc:
        errors.append(exc)

    try:
        _unregister_timer(_preparation_tick)
    except Exception as exc:
        errors.append(exc)
    if _grade_preparer is not None:
        try:
            _grade_preparer.close()
        except Exception as exc:
            errors.append(exc)
        _grade_preparer = None
    try:
        _reset_node_stores()
    except Exception as exc:
        # Retain the pool and its image pins if host work started meanwhile.
        errors.append(exc)
    else:
        _grade_resources = None

    for menu_type, callback in reversed(tuple(_registered_menus)):
        try:
            menu_type.remove(callback)
        except ValueError:
            pass
        except Exception as exc:
            errors.append(exc)
            continue
        _registered_menus.remove((menu_type, callback))

    for cls in reversed(tuple(_registered_classes)):
        try:
            if cls.is_registered:
                bpy.utils.unregister_class(cls)
        except Exception as exc:
            errors.append(exc)
            continue
        _registered_classes.remove(cls)

    try:
        localization.unregister()
    except Exception as exc:
        errors.append(exc)

    if errors:
        raise ExceptionGroup("Grade node teardown failed", errors)
