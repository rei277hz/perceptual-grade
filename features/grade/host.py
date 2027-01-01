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

from ...kernel import (
    LinearSettings,
    ToningSettings,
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
from ...kernel.pg014_spec import HUES, TONE_SLIDER_ORDER, TONING_NAMES, LIMITS as MODEL_LIMITS
from ...kernel.settings import D65, SPACES, StackEntrySettings, split_stack_entries, stack_directions
from ...kernel.tone_ui import (
    TONE_SHAPE_LIMITS, TONE_DEFAULTS, TONE_FIELDS,
    TONE_LEVEL_FIELDS, TONE_LIMITS, clamp_tone_anchor,
)
from ...kernel.grade_ui import (
    GRADE_DEFAULTS as _GRADE_UI_DEFAULTS,
    APPEARANCE_FIELDS as _APPEARANCE_FIELDS,
    GRADE_FIELDS as _ALL_GRADE_FIELDS,
    OUTPUT_FIELDS as _OUTPUT_FIELDS, OUTPUT_DEFAULTS, OUTPUT_INPUTS,
    WARP_ANCHOR_FIELDS as _WARP_ANCHOR_FIELDS,
    TONING_FIELDS as _TONING_FIELDS, WARP_TONING_FIELDS,
)
from ...kernel.settings import APPEARANCE_LIMITS, OUTPUT_LIMITS
from .policy import compositor as compositor_policy
from .policy import delivery as delivery_policy
from .policy import reconciliation as reconciliation_policy
from .delivery import publish as publish_reader
from .policy import node as node_policy
from ...policy import resources as resource_policy
from ...policy import lifecycle as lifecycle_policy
from ..interaction import runtime as gesture_policy
from ..interaction.policy import gesture as gesture_decisions
from ...runtime import timing_recording
from ...runtime.preparation import PreparationCoordinatorError, PreparationRuntime, receipt_slot
from ...policy import preparation as preparation_policy
from ...policy import compositor_probe as probe_policy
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
from .conversion import NodeAnimationConversion, run_conversion
from .stack_observations import grade_is_referenced, stack_changed
from . import inventory as grade_inventory
from ...runtime.image_publication import (
    pack_image_for_save, write_metadata,
)
from ...runtime.capture_snapshot import freeze_snapshot
from ...runtime.lifecycle import Changes, LifecycleCoordinator
from .publisher import GradePublicationOperations, publish_grade_parameters
from ..bake import controller as bake_controller, graph as bake_graph, routes as bake_routes
from ..vectorscope import editor as scope_editor, ui as vectorscope_ui
from ..vectorscope import distribution_geometry, warp_geometry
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
_output_registry = grade_inventory.OutputRegistry()
_output_registry_ready = False
_lifecycle_displaced_kernels = None
_startup_inventory_ready = False
_LIFECYCLE_TASK = ("grade", "recover")
_STARTUP_TASK = ("grade", "startup")
_RENDER_TASK = ("grade", "render-preflight")
_FRAME_TASK = ("grade", "frame")
_INSPECTION_TASK = ("grade", "inspection")
_PREPARATION_FAILURE_TASK = ("grade", "preparation-failure")
_FALLBACK_TASK = ("grade", "fallback")
_deferred_fallbacks = {}
_deferred_outputs = {}
_OUTPUT_TASK = ("grade", "output")
_READER_TASK = ("grade", "readers")
_reader_demand = reconciliation_policy.new()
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
_gesture_frame_epochs = {}
_before_evaluation_scene = None
_color_gestures = {}
_sidebar_warp_gestures = {}
_compositor_receipts = CompositorReceipts()
_frame_evaluations = {}
_frame_reconcile_scenes = {}
_compositor_probe_wrapper_leases = {}
_playback_sessions = {}
_playback_serial = count(1)
_KERNEL_SCHEMA = 36
_KERNEL_KIND = "_perceptual_grade_kernel"
_KERNEL_SIGNATURE = "_perceptual_grade_signature"
_KERNEL_QUALITY = "_perceptual_grade_quality"
_STACK_INVERSE_APPROXIMATE_VERTICES = "_perceptual_grade_inverse_approximate_vertices"
_STACK_INVERSE_MAX_RESIDUAL = "_perceptual_grade_inverse_max_residual"
_IDENTITY_KERNEL_KIND = "_perceptual_grade_identity_kernel"
_ERROR_KERNEL_KIND = "_perceptual_grade_error_kernel"
_NODE_ERROR = "_perceptual_grade_kernel_error"
_NODE_PRE_ERROR_COLOR = "_perceptual_grade_pre_error_color"
_NODE_ERROR_REASON = "_perceptual_grade_kernel_error_reason"
_NODE_PENDING = "_perceptual_grade_kernel_pending"
_NODE_ANIMATION_ERROR = "_perceptual_grade_animation_error"
_CONVERSION_BACKUP = "_perceptual_grade_conversion_backup"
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
_SECTIONS = ("LINEAR", "WARP", "TONE", "TONING", "APPEARANCE", "OUTPUT")
_ANIMATABLE_TONE_FIELDS = _TONE_FIELDS
_GIZMO_TONE_FIELDS = _TONE_FIELDS
_TONING_TONES = TONING_NAMES
_WARP_GESTURE_PAIRS = {
    tuple(f"warp_{field}_{anchor}" for field in pair)
    for anchor in range(6)
    for pair in (("radial_density", "radial_hue_offset"),
                 ("midpoint_density", "midpoint_hue"))
}
_TONING_GESTURE_PAIRS = {
    (f"toning_a_{tone}", f"toning_b_{tone}") for tone in range(len(_TONING_TONES))
}
_WARP_SHAPE_FIELDS = {
    f"warp_{field}_{anchor}": (field, anchor)
    for field in FIELD_RANGES if field != "exposure_stops"
    for anchor in range(len(ANCHOR_DEGREES))
}
_GIZMO_COLOR_FIELDS = (_WARP_GESTURE_PAIRS | _TONING_GESTURE_PAIRS
                       | set(distribution_geometry.FIELDS.values())
                       | {(name,) for name in ("warp_neutral_protection", *_WARP_ANCHOR_FIELDS)})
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


def _probe_topology(wrapper):
    return (
        wrapper.as_pointer(),
        tuple(sorted(item.as_pointer() for item in wrapper.nodes)),
        frozenset((link.from_socket.as_pointer(), link.to_socket.as_pointer())
                  for link in wrapper.links if link.is_valid and not link.is_muted),
    )


@dataclass(frozen=True)
class _ProbeLease:
    topology: tuple
    image: int
    baked: bool


def _acquire_compositor_probe_wrapper_lease(node, wrapper):
    if (wrapper is None or node.node_tree != wrapper
            or wrapper.bl_idname != COMPOSITOR_TREE or node.pg_bake_image is None):
        raise RuntimeError("Cannot lease an invalid compositor bake wrapper")
    image, color, alpha = bake_graph.selection(node)
    baked = _showing_bake(node)
    if not node_policy.branch_verified(baked, image, color, alpha, False):
        raise RuntimeError("Cannot lease an unverified compositor selection")
    pointer = node.as_pointer()
    if pointer in _compositor_probe_wrapper_leases:
        raise RuntimeError("Compositor bake wrapper is already leased by a probe")
    lease = _ProbeLease(_probe_topology(wrapper), node.pg_bake_image.as_pointer(), baked)
    _compositor_probe_wrapper_leases[pointer] = lease
    return pointer, lease


def _release_compositor_probe_wrapper_lease(token):
    if token is None:
        return
    pointer, lease = token
    if _compositor_probe_wrapper_leases.get(pointer) is lease:
        _compositor_probe_wrapper_leases.pop(pointer)


def _ensure_bake_wrapper(node):
    wrapper = _bake_wrapper(node)
    if wrapper is not None and bake_graph.structure_valid(wrapper):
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
    return node_policy.effective_bake(
        bool(getattr(node, "pg_use_bake", False)), _inspecting(node),
        _bake_live_error(node) is not None)


def _observed_inspection(node):
    socket = node.inputs.get("Affected Only")
    if (socket is None or socket.is_linked or not socket.hide
            or socket.default_value not in (0., 1.)):
        return None
    return bool(socket.default_value)


def _effective_output_bound(node, *, require_normal=False):
    """Read the actual outer socket, image and selectors of this reader."""
    try:
        wrapped = _bake_wrapper(node) is not None
        baked = _showing_bake(node)
        image, color, alpha = bake_graph.selection(node) if wrapped else (False, None, None)
        return node_policy.selection_verified(
            baked, _inspecting(node), _observed_inspection(node), require_normal, wrapped,
            image and (not baked or _bake.image_valid(node)), color, alpha,
            node.id_data.bl_idname == SHADER_TREE,
        )
    except (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError):
        return False


def _select_bake_branch(node, *, use_bake):
    """Apply and verify both the selector values and the native connections."""
    lease = _compositor_probe_wrapper_leases.get(node.as_pointer())
    same = verified = False
    if lease is not None:
        wrapper = _bake_wrapper(node)
        same = (wrapper is not None and _probe_topology(wrapper) == lease.topology
                and node.pg_bake_image is not None and node.pg_bake_image.as_pointer() == lease.image)
        image, color, alpha = bake_graph.selection(node)
        verified = node_policy.branch_verified(use_bake, image, color, alpha, False)
    if probe_policy.reconcile_branch(
            same, verified, use_bake, None if lease is None else lease.baked) is None:
        return False
    changed = bake_graph.synchronize(node, use_bake=use_bake)
    image, color, alpha = bake_graph.selection(node)
    if not node_policy.branch_verified(
            use_bake, image, color, alpha,
            node.id_data.bl_idname == SHADER_TREE):
        raise RuntimeError("Bake wrapper did not select the requested output")
    return changed


def _synchronize_bake_output(node, *, use_bake):
    use_bake = node_policy.effective_bake(
        use_bake, _inspecting(node), _bake_live_error(node) is not None)
    tree = getattr(node, "node_tree", None)
    wrapper_present = bool(tree is not None and tree.get(bake_graph.WRAPPER))
    if use_bake or wrapper_present:
        _ensure_bake_wrapper(node)
        selection_changed = _select_bake_branch(node, use_bake=use_bake)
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
        if _consistency_keys(candidates):
            return False
        if not all(_effective_output_bound(item, require_normal=True) for item in candidates):
            raise RuntimeError("Bake requires verified ordinary Grade output")
        return True
    failures = _refresh_nodes(candidates)
    if failures:
        raise RuntimeError("Bake requires current Grade kernels: "
                           + "; ".join(str(error) for _nodes, error in failures))
    failures = _drain_preparations(candidates)
    if failures:
        raise RuntimeError("Bake Grade preparation failed: "
                           + "; ".join(str(error) for _nodes, error in failures))
    if not _verify_bake_kernels(node, upstream_grades):
        raise RuntimeError("Bake source Grade kernel is not current")
    return True


def _verify_bake_kernels(node, upstream_grades):
    """Inspect the actual scene at freeze time, including every private binding."""
    if _lifecycle.changing or _lifecycle.reset_pending or _frame_evaluations:
        return False
    candidates = {item.as_pointer(): item for item in (node, *upstream_grades)}
    signatures = {key: _settings_signature_for(item) for key, item in candidates.items()}
    if any(signature is None for signature in signatures.values()):
        raise RuntimeError("Could not read evaluated Bake settings")
    current, error = _animation_outputs_current(candidates.values(), signatures)
    if error is not None:
        raise RuntimeError(error)
    return current


def _bake_stage(phase):
    stage = {
        "checking": "preparing", "freezing": "preparing",
        "activating": "publishing", "terminal": "publishing",
        "containment_pending": "containing",
    }.get(phase, phase)
    return localization.tr("bake." + stage)


def _draw_bake_controls(node, context, layout):
    if not (_is_shared_grade_node(node) or _is_stack_node(node)):
        return
    if hasattr(layout, "separator"):
        layout.separator()
    layout.context_pointer_set("pg_bake_node", node)
    box = layout.box()
    progress = _bake.progress(node)
    label = localization.tr("label.bake")
    if progress is None:
        box.label(text=label, icon="RENDER_STILL")
    else:
        minutes, seconds = divmod(progress.seconds, 60)
        stage = _bake_stage(progress.state.phase)
        # Keep the action in the same position throughout the request.
        title = stage if progress.cancellable else label
        box.label(text=f"{minutes:02d}:{seconds:02d}    {title}", icon="TIME")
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
    action = row.row(align=True)
    if progress is not None:
        action.enabled = progress.cancellable
        label = localization.tr("label.cancel_bake") if progress.cancellable else stage
    else:
        action.enabled = status["state"] == "ready"
    op = action.operator("perceptual_grade.bake", text=label,
                         icon="CANCEL" if progress is not None else "RENDER_STILL")
    op.node_pointer = str(node.as_pointer())
    op.tree_pointer = str(node.id_data.as_pointer())
    if progress is not None:
        op.cancel_request = progress.request_id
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
    return Warp6Settings(
        **anchors,
        neutral_protection=_rna_bounded_float(settings.warp_neutral_protection, MODEL_LIMITS["warp_neutral_protection"]),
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
        if settings.as_pointer() in _syncing or _frame_evaluations:
            return value
        gesture = _sidebar_warp_for(settings, name)
        # RNA's set transform runs before Blender stores the requested scalar.
        # This also supplies a correct starting grade for a typed or scripted edit.
        origin = gesture.origin if gesture is not None else _WarpOrigin.capture(settings)
        projected = project_warp(origin.warp, active_field=field, active_index=anchor,
                                 requested=value)
        writes = origin.writes(projected)
        compensation = tuple(item for item in writes if item[0] != name)
        previous = ({field: getattr(settings, field) for field, _ in compensation}
                    if _gesture_keyframe_baselines else {})
        if _write_properties(settings, compensation) and previous:
            _record_authorship(settings, tuple(field for field, prior in previous.items()
                                                if getattr(settings, field) != prior))
        active = dict(writes)[name]
        return 0. if active is None else active

    def update(settings, context):
        if settings.as_pointer() in _syncing or _frame_evaluations:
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


def _animation_binding(node):
    tree = node.id_data
    data = tree.animation_data
    if data is None:
        return tree, None, None
    return tree, data.action, data.action_slot


def _keyframe_curves(binding, path):
    _, action, slot = binding
    if action is None or slot is None:
        return ()
    return tuple(curve for layer in action.layers for strip in layer.strips
                 if (channels := strip.channelbag(slot)) is not None
                 for curve in channels.fcurves if curve.data_path == path)


def _keyframe_channel(node, binding, field, value):
    current = _animation_binding(node)
    path = node.path_from_id(field)
    curves = _keyframe_curves(current, path)
    animation = node.id_data.animation_data
    action = gesture_decisions.insert_channel(
        binding == current, float(getattr(node, field)) == value, len(curves),
        locked=any(curve.lock for curve in curves),
        driven=animation is not None and any(driver.data_path == path for driver in animation.drivers),
        has_nla=animation is not None and bool(animation.nla_tracks),
        tweaking=animation is not None and animation.use_tweak_mode,
    )
    if action == "error":
        raise RuntimeError(f"Cannot key the original Grade animation channel {field}")
    return action, path, curves


def _insert_node_keyframes(node, edits, frame, binding):
    """Check the whole edit first, then reobserve after every native insertion."""
    for field, value in edits:
        _keyframe_channel(node, binding, field, value)
    for field, value in edits:
        action, path, curves = _keyframe_channel(node, binding, field, value)
        if action == "native":
            if not node.keyframe_insert(data_path=field, frame=frame):
                raise RuntimeError("Blender rejected a Per-Node Grade keyframe")
        elif action == "recorded":
            curve, = curves
            curve.keyframe_points.insert(frame, value)
            curve.update()
        after = _animation_binding(node)
        channels = _keyframe_curves(after, path)
        verified = len(channels) == 1 and any(
            point.co.x == float(np.float32(frame)) and point.co.y == value
            for point in channels[0].keyframe_points)
        receipt = gesture_decisions.keyframe_receipt(
            binding[0] == after[0], after == binding,
            binding[1] is None and after[1] is not None and after[2] is not None,
            action == "native", verified)
        if receipt is None:
            raise RuntimeError("Grade keyframe readback failed")
        if receipt == "adopt":
            binding = after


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
        balance=(settings.cr_balance, settings.yb_balance),
        spread=(settings.cr_spread, settings.yb_spread),
        heading=(settings.cr_heading, settings.yb_heading),
    )


def _linear_owner_for_node(node):
    if _is_shared_grade_node(node):
        return node.pg_grade
    return node if _is_per_node_grade_node(node) else None


def _tone_owner_for_node(node):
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
        return Settings(space=space)
    return Settings(space=space) if owner is None else _grade_settings(owner, space)


def _scope_output_settings(node):
    return _working_space(), _output_settings(node), _inspecting(node)


def _schedule_inspections():
    if _scheduler is not None:
        if _scheduler.phase != "closed" and not _scheduler.has(_INSPECTION_TASK):
            _scheduler.submit(_INSPECTION_TASK, "consistency", _retry_inspections)
    elif not _timer_registered(_retry_inspections):
        _register_host_timer(_retry_inspections, first_interval=0.02)


@dataclass(frozen=True)
class _Inspection:
    editor: tuple
    identity: tuple


def _inspection_matches(request, node):
    return request is not None and vectorscope_ui.inspection_matches(
        request.editor, node, request.identity)


def _advance_inspection(pointer, record):
    """Keep the last admitted output until the current editor request can run."""
    request = record["inspection_request"]
    node = record["node"]

    def decide(admitted):
        matches = admitted and _inspection_matches(request, node)
        previous = matches and any(
            other is not record and (active := other.get("inspection_editor")) is not None
            and active.editor == request.editor for other in _node_stores.values())
        current = (not _lifecycle.reset_pending and _node_stores.get(pointer) is record
                   and "inspection_request" in record and record["inspection_request"] is request)
        return node_policy.inspection_action(
            current, admitted, request is not None,
            current and record["state"].applied_signature is not None and not node.mute,
            matches, previous)

    try:
        with _grade_resources.gate.graph_commit():
            action = decide(True)
            if action is None:
                return
            if action == "defer":
                _schedule_inspections()
                return
            del record["inspection_request"]
            if action == "inspect":
                record["inspection_editor"] = request
            failures = _dispatch(node, node_policy.Event(
                "inspection", affected_only=action == "inspect"))
            if failures:
                raise ExceptionGroup("Grade inspection failed", list(failures))
    except PublicationDeferred:
        if decide(False) == "defer":
            _schedule_inspections()


def _retry_inspections():
    if _lifecycle.reset_pending:
        return None
    for pointer, record in tuple(_node_stores.items()):
        if "inspection_request" in record:
            request = record["inspection_request"]
            try:
                _advance_inspection(pointer, record)
            except ReferenceError:
                if record.get("inspection_request") is request:
                    record.pop("inspection_request", None)
            except Exception as error:
                # A failed reader has its own error output. Continue restoring
                # the other readers even if this timer will now retire.
                print("Perceptual Grade inspection failed:", error)
    return 0.02 if any("inspection_request" in record for record in _node_stores.values()) else None


def _set_inspection(node, key=None):
    pointer = node.as_pointer()
    record = _node_stores.get(pointer)
    if record is None or _lifecycle.reset_pending:
        return
    record["inspection_request"] = (
        None if key is None else _Inspection(key, scope_editor.inspection_identity(node)))
    _advance_inspection(pointer, record)


def _inspection_requested(node):
    record = _node_stores.get(node.as_pointer())
    return record is not None and record.get(
        "inspection_request", record.get("inspection_editor")) is not None


def _end_inspection(key):
    for record in tuple(_node_stores.values()):
        request = record.get("inspection_request", record.get("inspection_editor"))
        if request is not None and request.editor == key:
            _set_inspection(record["node"])


def _end_all_inspections():
    failures = []
    deferred = False
    for record in tuple(_node_stores.values()):
        node = record["node"]
        try:
            if _node_stores.get(node.as_pointer()) is not record:
                continue
            if ("inspection_request" in record or record["state"].affected_only
                    or (record["state"].applied_signature is not None
                        and _observed_inspection(node) is not False)):
                _set_inspection(node)
                if "inspection_request" in record:
                    deferred = True
                    continue
                if (record["state"].applied_signature is not None
                        and not _effective_output_bound(node, require_normal=True)):
                    raise RuntimeError("Could not verify ordinary Grade output")
        except ReferenceError:
            continue
        except Exception as error:
            failures.append(error)
    if failures:
        raise ExceptionGroup("Could not restore Grade output", failures)
    if deferred:
        raise PublicationDeferred("Waiting to restore ordinary Grade output")


def _toggle_output(key, node, control):
    if control in {"compression_enabled", "clip_negative"}:
        setattr(node, control, not getattr(node, control))
        _push_gesture_undo(key[0])
    elif control == "affected_only":
        if _inspection_requested(node):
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


def _scope_toning_settings(node):
    """Return the authoritative Toning settings used by the Warp Gizmo."""
    _owner, settings = _grade_settings_for_node(node)
    if settings is None:
        return ToningSettings()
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


def _tone_input_ev(settings):
    # RNA stores binary32 controls; recover exact declared defaults and endpoints.
    return tuple(_rna_bounded_float(getattr(settings, name), (TONE_DEFAULTS[name], *limits))
                 for name, limits in zip(TONE_LEVEL_FIELDS, TONE_LIMITS))


def _tone_settings(settings):
    return ToneSettings(
        input_ev=_tone_input_ev(settings),
        **{name: _rna_bounded_float(getattr(settings, name), limits)
           for name, limits in TONE_SHAPE_LIMITS.items()},
    )


def _rna_bounded_float(value, limits):
    """Recover the declared limit from its binary32 RNA representation."""
    value = float(value)
    for boundary in limits:
        if value == float(np.float32(boundary)):
            return boundary
    return value


def _output_settings(settings):
    return OutputSettings(compression_enabled=bool(settings.compression_enabled), clip_negative=bool(settings.clip_negative), **{
        name: _rna_bounded_float(getattr(settings, name), (OUTPUT_DEFAULTS[name], *limits))
        for name, limits in OUTPUT_LIMITS.items()
    })


def _nonlinear_settings(settings):
    # Validate all animation channels together. Reject a folded frame without rewriting keys.
    warp = project_warp(_warp_settings(settings))
    targets = tuple(tuple(float(getattr(settings, f"toning_{axis}_{row}"))
                        for axis in ("a", "b")) for row in range(5))
    toning = ToningSettings(targets=targets)
    appearance = AppearanceSettings(**{
        name: _rna_bounded_float(getattr(settings, name), (_GRADE_DEFAULTS[name], *limits))
        for name, limits in APPEARANCE_LIMITS.items()
    })
    return warp, toning, appearance


def _raw_grade_settings(owner, working_space):
    warp, toning, appearance = _nonlinear_settings(_grade_controls(owner))
    return Settings(linear=_linear_settings(_linear_controls(owner)),
                    tone=_tone_settings(_tone_controls(owner)), warp=warp,
                    toning=toning, appearance=appearance,
                    space=working_space)


def _grade_settings(owner, working_space):
    return _raw_grade_settings(owner, working_space)


def _snapshot_values(settings):
    if isinstance(settings, LinearSettings):
        settings = Settings(linear=settings)
    linear = settings.linear
    tone = settings.tone
    warp, toning, appearance = settings.warp, settings.toning, settings.appearance
    return tuple(float(value).hex() for value in (
        linear.exposure, *linear.source_xy,
        *linear.balance, *linear.spread, *linear.heading,
        *tone.input_ev, *(getattr(tone, name) for name in TONE_SHAPE_LIMITS),
        *(value for field in FIELD_RANGES for value in warp.field(field)),
        warp.neutral_protection,
        *(value for pair in toning.targets for value in pair),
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
    built = instantiate_stack(prepared, tree_type, quality=quality, retire=_retire_template_resource)
    tree = built.tree
    try:
        tree.name = localization.tr("datablock.stack")
        tree[_KERNEL_KIND] = _KERNEL_SCHEMA
        tree["_perceptual_grade_stack_kernel"] = True
        tree[_KERNEL_SIGNATURE] = signature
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


def _kernel_status(node, kernel, signature, preparation_signature, *,
                   previous=None, restoring=False, validate_graph=True, working_space=None):
    """Observe native assets, then ask policy whether they can supply this demand."""
    try:
        stack = _is_stack_node(node)
        if (kernel is None or kernel.get(_KERNEL_KIND) != _KERNEL_SCHEMA
                or kernel.get("_perceptual_grade_tree_type") != node.id_data.bl_idname
                or bool(kernel.get("_perceptual_grade_stack_kernel")) != stack):
            return None
        observed = kernel.get(_KERNEL_SIGNATURE)
        if not isinstance(observed, str) or not observed:
            return None
        parameter = active_parameter = None
        if stack:
            # Stack atlases can be shared by equal settings across owners.
            owned = True
            valid = validate_stack_instance(kernel, deep=validate_graph)
        else:
            valid = (_parameter_kernel_valid(kernel) if validate_graph
                     else _packed_parameter_kernel_banks(kernel) is not None)
            owned = valid and _grade_resources.accepts_kernel(
                node, kernel, working_space or _working_space())
            if valid:
                active = kernel.get(PARAMETER_ACTIVE_BANK)
                image = kernel.get(PARAMETER_BANK_BINDINGS[active])
                parameter = kernel.get(PARAMETER_SIGNATURE)
                active_parameter = image.get(PARAMETER_SIGNATURE)
                if not isinstance(parameter, str) or not parameter:
                    return None
        return resource_policy.kernel_status(resource_policy.Kernel(
            owned, valid, stack, observed, kernel.get(_KERNEL_QUALITY),
            parameter, active_parameter,
        ), signature, preparation_signature, previous, restoring)
    except (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError):
        return None


def _kernel_is_current(node, state, *, validate_graph=True):
    return _kernel_status(
        node, _kernel_for_node(node), state.desired_signature,
        state.desired_preparation_signature, validate_graph=validate_graph,
    ) == "current"


def _stack_kernel_matches(node, kernel, signature, quality, *, validate_graph=True):
    # Skip the atlas readback for unrelated candidates during Stack reuse.
    return (kernel is not None and kernel.get(_KERNEL_SIGNATURE) == signature
            and kernel.get(_KERNEL_QUALITY) == quality
            and _kernel_status(node, kernel, signature, signature,
                               validate_graph=validate_graph) is not None)


def _kernel_error_text(node):
    record = _node_stores.get(node.as_pointer())
    failed = record is not None and record["state"].error is not None
    marked = bool(node.get(_NODE_ERROR))
    notice = lifecycle_policy.failure_notice(
        failed, marked, (failed or marked) and _error_graph_verified(node))
    if notice == "magenta":
        return localization.tr("error.output_magenta")
    if notice == "unprotected":
        return localization.tr("error.output_unverified")
    return ""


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
        attempt = _deferred_fallbacks.get(node.as_pointer())
        if (attempt is not None and attempt[0] is _node_stores.get(node.as_pointer())
                and attempt[0]["state"] is attempt[1] and attempt[2].output_mode == "pending"):
            return localization.tr("status.updating")
        if node.as_pointer() in _bake.pending_reconciliations and not _effective_output_bound(node):
            return localization.tr("status.showing_last_good")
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
    error = _kernel_error_text(node)
    if error:
        layout.label(text=error, icon="ERROR")
    if node.get(_NODE_ANIMATION_ERROR):
        layout.label(text=_animation_error_text(node), icon="ERROR")


def _draw_preview_clock(self, context):
    tree = context.space_data.edit_tree
    if tree is None or tree.bl_idname not in NODE_TYPES:
        return
    for record in _node_stores.values():
        try:
            node = record["node"]
            if node.id_data == tree and _pending_message(node) is not None:
                self.layout.label(text="", icon="TIME")
                return
        except grade_inventory.RNA_ERRORS:
            continue


def _redraw_node_editors(header_tree=None):
    if bpy.app.background or threading.current_thread() is not threading.main_thread():
        return
    try:
        for window in bpy.context.window_manager.windows:
            if window.screen is None:
                continue
            for area in window.screen.areas:
                if area.type != "NODE_EDITOR":
                    continue
                if header_tree is None:
                    area.tag_redraw()
                elif area.spaces.active.edit_tree == header_tree:
                    for region in area.regions:
                        if region.type == "HEADER":
                            region.tag_redraw()
    except grade_inventory.RNA_ERRORS:
        # A disappearing editor cannot invalidate a Grade or Bake publication.
        return


_VIEWER_READ_ERRORS = (*grade_inventory.RNA_ERRORS, KeyError)


def _viewer_pointer(value):
    pointer = value.as_pointer()
    if not pointer:
        raise ReferenceError("Viewer discovery encountered a removed Blender ID")
    return pointer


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
            scene = _viewer_pointer(window.scene)
            if scene not in scenes:
                continue
            for area in tuple(window.screen.areas):
                space = area.spaces.active
                backdrop = (area.type == "NODE_EDITOR"
                            and space.tree_type == COMPOSITOR_TREE
                            and space.show_backdrop)
                image = space.image if area.type == "IMAGE_EDITOR" else None
                viewer = image is not None and image.type == "COMPOSITING"
                if backdrop or viewer:
                    expected.add(scene)
                    break
    return tuple(expected)


def _compositor_output_pending(node):
    try:
        if node.id_data.bl_idname != COMPOSITOR_TREE:
            return False
        pointer = _viewer_pointer(node)
        record = _node_stores[pointer]
        expected_scenes = _visible_compositor_scenes(_compositor_scene_bindings((record,)))
        return _compositor_receipts.awaiting(pointer, expected_scenes)
    except _VIEWER_READ_ERRORS:
        return compositor_policy.awaiting(False)


def _refresh_compositor_presentation(record, *, waiting=None):
    """Consume presentation authorization without rebuilding a Grade graph."""
    state, effects = node_policy.step(record["state"], node_policy.Event("presentation"))
    record["state"] = state
    if effects.output_mode is not None:
        _apply_output_presentation(record["node"], effects.output_mode, effects.error,
                                   waiting=waiting)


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
    """Adopt a verified existing live reader without rewriting its graph."""
    owner = _ReaderDecision.capture(record)
    node = record["node"]
    kernel = _kernel_for_node(node)

    def verify():
        return (kernel is not None and _kernel_for_node(node) == kernel
                and kernel.get(_KERNEL_SIGNATURE) == owner.state.applied_signature
                and kernel.get(_KERNEL_QUALITY) == owner.state.applied_quality
                and not _showing_bake(node))

    try:
        outcome = _deliver_reader(record, owner.current, None, verify)
    except Exception as error:
        if owner.current():
            failures = _fail_installation((record,), None, error)
            if failures:
                raise ExceptionGroup(
                    "Could not deliver compositor output", [error, *failures],
                ) from error
        raise
    if outcome == "retry":
        raise PublicationDeferred("Compositor reader adoption is busy")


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
        if (record["state"].applied_signature is None
                or node.id_data.bl_idname != COMPOSITOR_TREE
                or _showing_bake(node)):
            continue
        if _viewer_pointer(node) != pointer:
            raise ReferenceError("Viewer discovery encountered a replaced Grade")
        tree = _bake_wrapper(node)
        if tree is not None:
            selector = bake_graph.marked(tree, bake_graph.SELECTOR)
            if selector is None:
                raise ReferenceError("Viewer discovery could not resolve Bake selection")
            if selector.inputs["Switch"].default_value:
                continue
        live[pointer] = record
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
        additions = {pair: undo for pair, undo in effects.rollback.items()
                     if undo.previous is None}
        _compositor_receipts.restore(additions)
        if not isinstance(error, PublicationDeferred):
            print("Perceptual Grade compositor scene reconciliation failed:", error)


def _collect_compositor_receipts():
    if _lifecycle.reset_pending or threading.current_thread() is not threading.main_thread():
        return
    _compositor_receipts.collect()
    try:
        live = _live_compositor_records()
        scenes = _compositor_scene_bindings(live.values())
        visible_scenes = _visible_compositor_scenes(scenes)
        complete = True
    except _VIEWER_READ_ERRORS:
        # Partial membership or visibility cannot establish a hidden Viewer.
        # Retain prior generations and refresh every readable compositor node.
        live, scenes, visible_scenes = _node_stores, {}, ()
        complete = False
    effects = _compositor_receipts.reconcile({
        identity: nodes for identity, (_scene, nodes) in scenes.items()
    }, complete=complete)
    _consume_compositor_membership(effects, scenes)
    # Reconcile visibility changes too: a hidden Viewer must not leave the
    # node permanently marked Updating when no evaluation is expected.
    visible = {}
    for identity in visible_scenes:
        for pointer in scenes[identity][1]:
            visible.setdefault(pointer, []).append(identity)
    for pointer in live.keys() | {node for _scene, node in effects.rollback}:
        record = _node_stores.get(pointer)
        if record is not None:
            try:
                if record["node"].id_data.bl_idname != COMPOSITOR_TREE:
                    continue
                waiting = _compositor_receipts.awaiting(
                    pointer, visible.get(pointer, ()), complete=complete)
                _refresh_compositor_presentation(record, waiting=waiting)
            except _VIEWER_READ_ERRORS as error:
                print("Perceptual Grade compositor presentation failed:", error)


def _apply_output_presentation(node, mode, error, *, waiting=None):
    if mode == "current" and node.as_pointer() in _deferred_outputs:
        mode = "preview"
    using_bake = _showing_bake(node)
    awaiting_compositor = (mode == "current" and not using_bake
                           and (_compositor_output_pending(node) if waiting is None else waiting))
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
    pending_changed = bool(node.get(_NODE_PENDING)) != (_NODE_PENDING in values)
    for key in (_NODE_ERROR, _NODE_PENDING, _NODE_ERROR_REASON):
        if key in values:
            if node.get(key) != values[key]:
                node[key] = values[key]
        elif key in node:
            del node[key]
    # A pending result must never take ownership of the user's node tint.
    # Store the original on the node so error recovery survives undo and load.
    if mode == "error":
        if _NODE_PRE_ERROR_COLOR not in node:
            node[_NODE_PRE_ERROR_COLOR] = (float(node.use_custom_color), *node.color)
        if not node.use_custom_color:
            node.use_custom_color = True
        red = (0.65, 0.04, 0.04)
        if any(abs(a-b) > 1e-6 for a, b in zip(node.color, red)):
            node.color = red
    elif _NODE_PRE_ERROR_COLOR in node:
        enabled, *color = node[_NODE_PRE_ERROR_COLOR]
        node.color = color
        node.use_custom_color = bool(enabled)
        del node[_NODE_PRE_ERROR_COLOR]
    if pending_changed:
        _redraw_node_editors(node.id_data)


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
                    _select_bake_branch(node, use_bake=_showing_bake(node))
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
            _select_bake_branch(node, use_bake=_showing_bake(node))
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
    if mode == "error" and node.node_tree is not None and not getattr(node, "pg_use_bake", False):
        current = node.node_tree
        if current.get(_ERROR_KERNEL_KIND) == _KERNEL_SCHEMA and validate_fallback_instance(
                current, mode, vector=node.inputs.get("Vector") is not None):
            _retain_fallback_kernel(current)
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


def _output_socket_values(node):
    """Match the native reader's binary32 values, including the derived shoulder."""
    settings = _output_settings(node)
    return {name: float(np.float32(getattr(settings, field))) for field, name in OUTPUT_INPUTS.items()}


def _output_bound(node):
    """Compare the native reader with the node's authoritative float32 RNA."""
    try:
        return all((socket := node.inputs.get(name)) is not None
                   and socket.hide and not socket.is_linked
                   and socket.default_value == value
                   for name, value in _output_socket_values(node).items())
    except (AttributeError, ReferenceError, RuntimeError, ValueError):
        return False


def _write_output_sockets(node, live):
    values = _output_socket_values(node) if live else {}
    for name in OUTPUT_INPUTS.values():
        socket = node.inputs.get(name)
        if socket is None or socket.is_linked:
            if live:
                raise RuntimeError(f"Missing or linked private Grade input: {name}")
            continue
        if not socket.hide:
            socket.hide = True
        if live and socket.default_value != values[name]:
            socket.default_value = values[name]


def _deliver_reader(record, owned, write, verify, *, changed=True):
    compositor = record is not None and record["node"].id_data.bl_idname == COMPOSITOR_TREE

    def notify():
        if compositor:
            _refresh_compositor_presentation(record)
            if owned():
                _tag_compositor_outputs((record,))

    return publish_reader(
        _grade_resources.gate, owned=owned, write=write, verify=verify,
        bind=lambda: _record_compositor_bindings((record,)) if compositor else None,
        notify=notify, restore=_restore_compositor_bindings, changed=changed,
    )


def _apply_output_binding(node, effects):
    if effects.action == "dispose" or effects.output_mode is None:
        return
    pointer = node.as_pointer()
    if effects.output_mode not in ("current", "preview"):
        # The fallback writer already holds the graph gate.
        _deferred_outputs.pop(pointer, None)
        _write_output_sockets(node, False)
        return
    record = _node_stores.get(pointer)
    if record is None:
        return
    state = record["state"]
    generation = _lifecycle.generation

    def owned():
        return (_lifecycle.generation == generation and _node_stores.get(pointer) is record
                and record["state"] is state)

    outcome = _deliver_reader(record, owned, lambda: _write_output_sockets(node, True),
                              lambda: _output_bound(node), changed=not _output_bound(node))
    if outcome == "retry":
        # Keep only the owner. The next attempt samples the latest RNA and policy.
        _deferred_outputs[pointer] = record
        _ensure_timer()
    elif owned():
        _deferred_outputs.pop(pointer, None)


def _advance_outputs():
    if _lifecycle.reset_pending:
        return None
    for pointer, record in tuple(_deferred_outputs.items()):
        if _deferred_outputs.get(pointer) is not record:
            continue
        if _node_stores.get(pointer) is not record:
            _deferred_outputs.pop(pointer)
            continue
        failures = _dispatch(record["node"], node_policy.Event("presentation"))
        if failures:
            print("Perceptual Grade Output delivery failed:", failures[-1])
    return 0.02 if _deferred_outputs else None


def _apply_inspection_effect(node, effects):
    """The outer input belongs to this node, even for shared Grade readers."""
    enabled = effects.affected_only
    if enabled is None or effects.action == "dispose":
        return
    pointer = node.as_pointer()
    record = _node_stores.get(pointer)
    editor = None if record is None else record.get("inspection_editor")
    if record is not None and effects.error is not None:
        record.pop("inspection_request", None)
    socket = node.inputs.get("Affected Only")
    if socket is None:
        if enabled or effects.output_mode in ("preview", "current"):
            raise RuntimeError("Grade kernel has no inspection input")
        if record is not None:
            record.pop("inspection_editor", None)
        return
    if socket.is_linked:
        raise RuntimeError("The private Grade inspection input cannot be linked")
    generation = _lifecycle.generation
    state = record["state"] if record is not None else None

    def current():
        return (generation == _lifecycle.generation and record is _node_stores.get(pointer)
                and (record is None or record["state"] is state))

    def owned():
        return current() and (not enabled or _inspection_matches(editor, node))

    def verify():
        return _observed_inspection(node) == enabled and (
            _bake_wrapper(node) is None or _effective_output_bound(node))

    def write():
        if not socket.hide:
            socket.hide = True
        if socket.default_value != float(enabled):
            socket.default_value = float(enabled)
        if _bake_wrapper(node) is not None:
            _select_bake_branch(node, use_bake=_showing_bake(node))

    live = state is not None and state.applied_signature is not None
    outcome = _deliver_reader(record if live else None, owned, write, verify, changed=not verify())
    verified = outcome != "retry" and current() and verify()
    matches = not enabled or (current() and _inspection_matches(editor, node))
    receipt = node_policy.inspection_receipt(current(), enabled, matches, verified)
    if receipt == "release" and record is not None:
        record.pop("inspection_editor", None)
    if receipt in ("retry", "restore") and not _lifecycle.reset_pending:
        if record is None:
            record = _record_for(node)
        if record is _node_stores.get(pointer):
            record.setdefault("inspection_request", editor if enabled and receipt == "retry" else None)
            _schedule_inspections()
    elif current() and outcome == "commit":
        vectorscope_ui.appearance_changed(node)


def _reconcile_inspection(node, *, copied=False):
    record = None if copied else _node_stores.get(node.as_pointer())
    state = node_policy.new() if record is None else record["state"]
    _, effects = node_policy.step(
        state, node_policy.Event("inspection", affected_only=state.affected_only))
    if not copied:
        _apply_output_binding(node, effects)
    _apply_inspection_effect(node, effects)


def _apply_output_effect(node, effects, *, retire=True):
    if effects.output_mode is None:
        return
    if effects.output_mode not in ("pending", "error"):
        _apply_output_in_scope(node, effects, retire=retire)
        return
    # Fallback replacement also writes a Blender graph. Even a nested error
    # handler must recheck native readers after the operation that failed.
    pointer = node.as_pointer()
    record = _node_stores.get(pointer) if retire else None
    state = record["state"] if record is not None else None
    generation = _lifecycle.generation

    def current():
        return (generation == _lifecycle.generation and
                (record is None or (_node_stores.get(pointer) is record
                                    and record["state"] is state)))

    def receipt(deferred, asynchronous):
        failed = effects.output_mode == "error"
        installed = current() and not deferred and (
            _error_output_installed(node, during_reset=not retire) if failed
            else _pending_graph_verified(node))
        return lifecycle_policy.fallback_receipt(current(), deferred, failed, installed, asynchronous)

    gate = _grade_publication_gate()
    if gate is None:
        raise PublicationDeferred("Grade fallback has no publication gate")
    try:
        with gate.graph_commit():
            if lifecycle_policy.fallback(current(), True).action != "apply":
                raise PublicationDeferred("Grade fallback was superseded")
            _apply_output_in_scope(node, effects, retire=retire)
            result = receipt(False, False)
            if result.action == "unconfirmed":
                raise RuntimeError("Grade output did not match its requested fallback group")
    except Exception as error:
        # Ordinary error delivery can also fail after admission (for example
        # a silent write rejection). Scoped attempts own their own retries.
        retry = receipt(
            isinstance(error, PublicationDeferred),
            record is not None and _lifecycle.admits(None) and not gate.has_render_preflight)
        if retry.action == "retry":
            first = pointer not in _deferred_fallbacks or _deferred_fallbacks[pointer][1] is not state
            _deferred_fallbacks[pointer] = (record, state, effects)
            if first:
                _redraw_node_editors()
            _ensure_timer()
            if effects.output_mode == "pending":
                return retry.retry_ms / 1000
        raise
    if result.action == "confirmed" and current():
        _deferred_fallbacks.pop(pointer, None)


def _advance_fallbacks():
    if _lifecycle.reset_pending:
        return None
    delay = None
    for pointer, attempt in tuple(_deferred_fallbacks.items()):
        if _deferred_fallbacks.get(pointer) is not attempt:
            continue
        record, state, effects = attempt
        if _node_stores.get(pointer) is not record or record["state"] is not state:
            _deferred_fallbacks.pop(pointer)
            continue
        try:
            retry = _apply_output_effect(record["node"], effects)
            if retry is not None:
                return retry
        except PublicationDeferred:
            return 0.02
        except Exception as error:
            print("Perceptual Grade fallback retry failed:", error)
            delay = 0.2
    return (delay or 0.02) if _deferred_fallbacks else None


def _apply_output_in_scope(node, effects, *, retire):
    record = _node_stores.get(node.as_pointer()) if retire else None
    owner = _ReaderDecision.capture(record) if record is not None else None
    failures = []
    previous = getattr(node, "node_tree", None)
    previous_live = bake_graph.live_tree(previous)
    for operation, args in (
        (_apply_output_kernel, (node, effects.output_mode)),
        (_apply_output_binding, (node, effects)),
        (_apply_inspection_effect, (node, effects)),
        (_apply_output_presentation, (node, effects.output_mode, effects.error)),
    ):
        if owner is not None and not owner.current():
            break
        try:
            operation(*args)
        except Exception as failure:
            failures.append(failure)
    if owner is not None and not owner.live():
        return
    current = getattr(node, "node_tree", None)
    if retire and previous != current:
        failures.extend(_retire_kernels((previous,)))
    elif retire and previous_live != bake_graph.live_tree(current):
        failures.extend(_retire_kernels((previous_live,)))
    if failures:
        if len(failures) == 1:
            raise failures[0]
        raise ExceptionGroup("Could not apply Grade output policy", failures)


def _source_key(node, working_space):
    if _is_stack_node(node):
        return ("stack-node", node.as_pointer(), working_space)
    grade = node.pg_grade if _is_shared_grade_node(node) else None
    owner = ("grade", grade.as_pointer()) if grade is not None else ("node", node.as_pointer())
    return (*owner, working_space)


def _source_for(node, working_space):
    return _preparation_sources.setdefault(_source_key(node, working_space), object())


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


def _record_for(node, desired_signature=None, source=None, *, preparation_signature=None,
                working_space=None):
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
    previous = None if previous_state is None else previous_state.applied_signature
    if desired_signature is not None and _kernel_status(
            node, kernel, desired_signature, preparation_signature,
            previous=previous, restoring=_lifecycle_displaced_kernels is not None,
            working_space=working_space) is not None:
        # A restored frame can remain an updating preview. Keep its actual
        # signature so node policy still requests the new frame.
        applied_signature = kernel.get(_KERNEL_SIGNATURE)
        applied_quality = kernel.get(_KERNEL_QUALITY)
    stack_entries = _stack_entry_observations(node) if _is_stack_node(node) else ()
    state = node_policy.new(
        desired_signature=desired_signature,
        desired_preparation_signature=preparation_signature,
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
            and (_deferred_fallbacks or _deferred_outputs or _reader_demand.phase == "pending"
                 or _preparation_runtime.pending
                 or (_grade_resources is not None and _grade_resources.pending))
            and not _timer_registered(_preparation_tick)):
        _register_host_timer(_preparation_tick, first_interval=0.0)


# pg-book: technical-report/en#grade-policy.node-output
@dataclass(frozen=True)
class _ReaderDecision:
    """Capture identities before crossing a reentrant Blender boundary."""

    pointer: int
    record: dict
    state: node_policy.State
    generation: int

    @staticmethod
    def capture(record):
        return _ReaderDecision(record["node"].as_pointer(), record, record["state"],
                               _lifecycle.generation)

    def live(self):
        return (self.generation == _lifecycle.generation
                and _node_stores.get(self.pointer) is self.record)

    def current(self):
        return self.live() and self.record["state"] is self.state


def _consume_effects(node, effects, preparation, record, defer_build=False,
                     *, recovery=None):
    if effects.action == "dispose":
        failures = []
        for operation, args in ((_apply_inspection_effect, (node, effects)),
                                (_apply_node_disposal, (node,))):
            try:
                operation(*args)
            except Exception as error:
                failures.append(error)
        return tuple(failures)
    owner = _ReaderDecision.capture(record)
    failures = []
    try:
        _apply_output_effect(node, effects)
    except Exception as error:
        if not owner.current():
            return ()
        failures.append(error)
        if effects.error is None:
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

    if not owner.current():
        return ()
    pointer = owner.pointer if recovery is not None else None
    if effects.action == "rebuild":
        if not _lifecycle.admits(recovery, pointer):
            return tuple(failures)
        _bake.invalidate(node)
        if owner.current():
            failures.extend(error for _, error in _refresh_nodes((node,), recovery=recovery))

    if effects.action == "prepare":
        if not _lifecycle.admits(recovery, pointer):
            return tuple(failures)
        try:
            if preparation is None or _preparation_runtime is None:
                raise RuntimeError("Grade preparation inputs or runtime are unavailable")
            source, signature, settings, working_space, lane, progressive, backend = preparation
            if signature != effects.signature:
                raise RuntimeError("Preparation effect does not match its snapshot")
            if not _preparation_runtime.admit_preparation():
                raise PreparationCoordinatorError(_preparation_runtime.failure)
            payload = settings if lane == "grade" else (settings, working_space, backend)
            request = (signature, payload, lane, progressive, record.get("playback_session"))
            if _scheduler is not None and recovery is None:
                _schedule_preparation(source, request)
            else:
                _scheduled_preparations.pop(source, None)
                _submit_preparation(source, request)
            if _grade_resources is not None and owner.current():
                key = (source, lane)
                queued = _grade_resources.pending.get(key)
                if queued is not None and queued.error is not None:
                    del _grade_resources.pending[key]
            _ensure_timer()
        except PreparationCoordinatorError as error:
            # The coordinator can fail while admitting a request. Only the
            # global failure turn may install its error output.
            _ensure_timer()
            failures.append(error)
        except Exception as error:
            if not owner.current():
                return tuple(failures)
            failures.extend(_dispatch(node, node_policy.Event(
                "preparation_result", error=str(error),
                preparation_signature=effects.signature), recovery=recovery))
            failures.append(error)

    if effects.action == "build" and not defer_build:
        if not _lifecycle.admits(recovery, pointer):
            return tuple(failures)
        failures.extend(_fail_installation(
            (record,), effects.signature,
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
        record = _record_for(node, desired_signature, preparation_signature=(
            event.preparation_signature if event.kind == "request" else None))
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
    record = _record_for(node, signature, source, preparation_signature=preparation_signature,
                         working_space=working_space)
    if recovery is not None and record["stack"]:
        record["stack_entries"] = _stack_entry_observations(node)
        record["stack_backend"] = backend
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
    valid = True
    if state.applied_signature is not None:
        kernel = _kernel_for_node(node)
        # When the installed graph matches the new request, check the bank
        # against that exact snapshot, even if it was previously a preview.
        incoming = state.applied_signature == signature
        valid = (kernel is not None
                 and kernel.get(_KERNEL_SIGNATURE) == state.applied_signature
                 and kernel.get(_KERNEL_QUALITY) == state.applied_quality
                 and _kernel_status(
                     node, kernel,
                     signature if incoming else state.desired_signature,
                     preparation_signature if incoming else state.desired_preparation_signature,
                     previous=state.applied_signature, working_space=working_space,
                     validate_graph=needs_compositor_adoption or recovery is not None,
                 ) is not None)
    if needs_compositor_adoption and valid:
        owner = _ReaderDecision.capture(record)
        # Loaded/undone graphs can already satisfy demand and skip publication.
        try:
            _publish_compositor_binding(record)
        except PublicationDeferred:
            # The compositor membership tick retries the unbound output.
            pass
        if not owner.current():
            return ()
    if not valid:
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
        toning=prepared.toning,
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
                               playback_session=None, *, recovery=None, recipients=None, publication=None):
    global _reconciling
    transitions = []
    if recipients is None:
        recipients = tuple(_ReaderDecision.capture(r) for r in _publication_records(source, lane))

    def authorized(owner, failed):
        record = owner.record
        state = record["state"]
        action = preparation_policy.recipient(
            owner.live() and record.get("source") is source
            and (publication is None or _grade_resources.pending.get((source, lane)) is publication)
            and _lifecycle.admits(recovery, owner.pointer),
            state is owner.state, preparation_signature == state.desired_preparation_signature,
            state.gesture_active or _playback_preview(record, playback_session), failed)
        if action == "retry":
            raise PublicationDeferred("Reader changed during Grade delivery")
        return action == "apply"

    for owner in recipients:
        record = owner.record
        if not authorized(owner, error is not None):
            continue
        state = owner.state
        current = preparation_signature == state.desired_preparation_signature
        playback_preview = _playback_preview(record, playback_session)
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
        if failure is not None or transition[1].action == "build":
            transitions.append((owner, event, transition, failure))

    # A deferred bank build must leave both the receipt and node state intact.
    if lane == "grade" and any(effects.action == "build"
                               for _, _, (_, effects), _ in transitions):
        if not _grade_resources.gate.retirement_allowed():
            raise PublicationDeferred("Grade bank publication requires quiescent readers")

    failures = []
    authorized_builds = {}
    previous_reconciling = _reconciling
    _reconciling = True
    try:
        for owner, event, transition, failure in transitions:
            if not authorized(owner, failure is not None):
                continue
            record = owner.record
            node = record["node"]
            if failure is not None:
                failures.append(((node,), failure))
            if failure is None and transition[0] is record["state"]:
                effects, transition_failures = transition[1], ()
            else:
                effects, transition_failures = _dispatch_transition(
                    node, record, event, defer_build=True, transition=transition, recovery=recovery,
                )
            failures.extend(((node,), error) for error in transition_failures)
            if not transition_failures and effects.action == "build":
                authorized_builds.setdefault((effects.signature, effects.quality), []).append(owner)
        grade_records = []
        for (signature, build_quality), owners in authorized_builds.items():
            records = [owner.record for owner in owners if authorized(owner, False)]
            if not records:
                continue
            if records[0]["stack"]:
                failures.extend(_build_and_install(
                    signature, tuple(records), prepared, build_quality, recovery=recovery,
                    playback_session=playback_session,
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
        pointer = _viewer_pointer(root)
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
        node = record["node"]
        tree = node.id_data
        if tree.bl_idname == COMPOSITOR_TREE:
            pointer = _viewer_pointer(tree)
            trees[pointer] = tree
            owners.setdefault(pointer, []).append(_viewer_pointer(node))
    scenes = {}
    if not owners:
        return scenes
    for scene in tuple(bpy.data.scenes):
        nodes = tuple(dict.fromkeys(
            node for _, keys in _compositor_preview_roots(scene, trees)
            for key in keys for node in owners[key]
        ))
        if nodes:
            scenes[_viewer_pointer(scene)] = scene, nodes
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
        return
    raise PublicationDeferred("Compositor preview disappeared before evaluation")


def _tag_compositor_outputs(records):
    """Invalidate compositor graphs that consume successfully published Grades."""
    owners = {}
    kernels = {}
    for record in records:
        node = record["node"]
        tree = node.id_data
        if tree.bl_idname != COMPOSITOR_TREE:
            continue
        owners[_viewer_pointer(tree)] = tree
        kernel = node.node_tree
        for candidate in (kernel, bake_graph.live_tree(kernel)):
            if candidate is not None:
                kernels[_viewer_pointer(candidate)] = candidate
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
        for root, _ in _compositor_preview_roots(scene, owners):
            scenes[_viewer_pointer(scene)] = scene
            roots[_viewer_pointer(root)] = root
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
        source_matches=lambda node, space: _preparation_sources.get(_source_key(node, space)) is source,
        error_output_installed=_error_output_installed,
        output_bound=_output_bound,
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
    if (type(active) is not int or active not in (resource_policy.BANK_A, resource_policy.BANK_B)
            or type(generation) is not int or generation < 0):
        return None
    banks = tuple(kernel.get(key) for key in PARAMETER_BANK_BINDINGS)
    role_bundles = parameter_bank_pair_images(banks)
    if (role_bundles is None
            or any(image.is_dirty or image.packed_file is None
                   for bundle in role_bundles for image in bundle.values())):
        return None
    return active, role_bundles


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


def _install_stack_reader(record, kernel, signature, quality, recovery, before, generation,
                          playback_session):
    node = record["node"]
    pointer = node.as_pointer()
    kind = "recovery_result" if before.error is not None else "installation_result"
    event = node_policy.Event(kind, signature, quality=quality,
                              playback_preview=_playback_preview(record, playback_session))
    transition = node_policy.step(before, event)
    expected = before
    previous = None

    def owned():
        return (_lifecycle.generation == generation and _lifecycle.admits(recovery, pointer)
                and _node_stores.get(pointer) is record and record["state"] is expected)

    proposed = transition[0]
    if not delivery_policy.stack_install(
            owned(), _settings_signature_for(node), before.desired_signature,
            signature, proposed.applied_signature, quality, proposed.applied_quality,
            proposed.error is not None):
        if owned():
            _reader_event("invalidate")
        return ()

    def install():
        nonlocal previous, expected
        previous = _replace_node_kernel(node, kernel)
        if not owned():
            return
        expected = transition[0]
        _, errors = _dispatch_transition(node, record, event, transition=transition, recovery=recovery)
        if errors:
            raise ExceptionGroup("Stack delivery failed", list(errors))

    def verify():
        return (expected.applied_signature == signature and expected.applied_quality == quality
                and expected.error is None and expected.desired_signature == _settings_signature_for(node)
                and _kernel_for_node(node) == kernel and _output_bound(node)
                and _effective_output_bound(node)
                and _stack_kernel_matches(node, kernel, signature, quality))

    try:
        outcome = _deliver_reader(record, owned, install, verify)
    except Exception as error:
        failures = _publication_failure((record,), error, recovery=recovery) if owned() else ()
        if previous is not None and previous != kernel and _error_output_installed(node):
            _retire_kernels((previous,))
        return failures
    if outcome == "retry":
        raise PublicationDeferred("Stack reader is busy")
    if outcome == "commit" and previous is not None and previous != kernel:
        _retire_kernels((previous,))
    return ()


def _build_and_install(signature, authorized_records, prepared, quality="full",
                       *, recovery=None, playback_session=None):
    global _reconciling
    users = tuple(record for record in authorized_records
                  if _node_stores.get(record["node"].as_pointer()) is record
                  and _lifecycle.admits(recovery, record["node"].as_pointer()))
    if not users:
        return ()
    generation = _lifecycle.generation
    attempts = tuple((record, record["state"]) for record in users)
    tree_type = users[0]["node"].id_data.bl_idname
    kernel = next((_kernel_for_node(record["node"]) for record in tuple(_node_stores.values())
                   if record["stack"] and _stack_kernel_matches(
                       users[0]["node"], _kernel_for_node(record["node"]), signature, quality)), None)
    built_kernel = False
    previous_reconciling = _reconciling
    _reconciling = True
    try:
        if kernel is None:
            try:
                kernel = _stack_kernel(tree_type, prepared, signature, quality)
                built_kernel = True
            except Exception as error:
                live = tuple(record for record, state in attempts
                             if generation == _lifecycle.generation and record["state"] is state
                             and _node_stores.get(record["node"].as_pointer()) is record)
                return _publication_failure(live, error, recovery=recovery) if live else ()
        failures = []
        for record, state in attempts:
            if record["state"] is state and generation == _lifecycle.generation:
                failures.extend(_install_stack_reader(
                    record, kernel, signature, quality, recovery, state, generation, playback_session))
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
            key = (publication.source, publication.lane)
            if receipt_slot(_grade_resources.pending.get(key), publication) is None:
                continue
            _grade_resources.pending[key] = publication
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
        if _preparation_runtime.failure is not None:
            raise PreparationCoordinatorError(_preparation_runtime.failure)
        publication = pending.get(key)
        if publication is None:
            continue
        owners = tuple(_ReaderDecision.capture(record) for record in _publication_records(*key))
        try:
            failures.extend(_handle_preparation_result(
                publication.source, publication.signature, publication.prepared,
                publication.error, publication.quality, publication.lane,
                True, None if drain else publication.playback_session,
                recovery=recovery, recipients=owners, publication=publication,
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
            # Failure is another delivery. Recheck the mailbox and the reader
            # immediately before every write, including after a nested callback.
            for owner in owners:
                action = preparation_policy.recipient(
                    pending.get(key) is publication and owner.live()
                    and _lifecycle.admits(recovery, owner.pointer),
                    owner.current(), publication.signature == owner.record["state"].desired_preparation_signature,
                    False, True)
                if action == "retry":
                    raise PublicationDeferred("Reader changed during failure delivery") from error
                if action == "apply":
                    failures.extend(_publication_failure((owner.record,), error, recovery=recovery))
        # Processing can withdraw or replace this source.
        if pending.get(key) is publication:
            del pending[key]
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
            if not _frame_evaluations and _frame_reconcile_scenes:
                _reconcile_pending_frames_in_scope()
            if not preparation_policy.publication_allowed(
                    bool(_frame_evaluations), bool(_frame_reconcile_scenes)):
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


def _deliver_preparation_failure(runtime, *, recovery=None):
    """One admitted pass shared by scheduler, legacy timer and file recovery."""
    resources = _grade_resources
    generation = _lifecycle.generation
    failure = runtime.pending_failure
    if failure is None or runtime is not _preparation_runtime or resources is None:
        return None

    def current():
        return (runtime is _preparation_runtime and resources is _grade_resources
                and generation == _lifecycle.generation and _lifecycle.admits(recovery))

    attempt = None
    complete = protected = False
    try:
        with resources.gate.graph_commit():
            attempt = runtime.begin_failure_delivery(admitted=current())
            if attempt is None:
                return 0.02
            if _scheduler is not None:
                for source in tuple(_preparation_sources.values()):
                    _scheduler.withdraw(_consistency_task_key(source))
            _scheduled_preparations.clear()
            resources.pending.clear()
            observed = _grade_inventory()
            failed = False
            for node in observed.nodes:
                if not current():
                    return 0.02
                for _nodes, error in _block_nodes((node,), failure, recovery=recovery):
                    print("Perceptual Grade failure output failed:", error)
                    failed = True
            if current() and observed.complete and not failed:
                # Native callbacks can replace readers during installation.
                # A final complete scan must see error output on every reader.
                final = _grade_inventory()
                complete = final.complete
                protected = complete and current() and all(
                    _error_output_installed(node) for node in final.nodes)
    except PublicationDeferred:
        return 0.02
    except Exception as error:
        print("Perceptual Grade preparation failure delivery failed:", error)
        return 0.2
    finally:
        if attempt is not None:
            acknowledged = runtime.finish_failure_delivery(
                attempt, same_generation=current(), complete=complete, protected=protected)
            if acknowledged:
                print("Perceptual Grade asynchronous preparation failed:", failure)
    return 0.02 if runtime.pending_failure is not None else None


def _preparation_tick():
    runtime = _preparation_runtime
    if runtime is None:
        return None
    if _lifecycle.reset_pending:
        return 0.02
    try:
        if runtime.failure is None:
            for source in tuple(_scheduled_preparations):
                _start_scheduled_preparation(source)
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
                    _block_nodes(_grade_inventory().nodes, error)
            except PublicationDeferred:
                return 0.02
    if runtime.pending_failure is not None:
        delay = _deliver_preparation_failure(runtime)
        if delay is not None:
            return delay
    if _reader_demand.phase == "pending":
        _advance_reader_reconciliation()
    if _deferred_outputs:
        _advance_outputs()
    if _deferred_fallbacks:
        delay = _advance_fallbacks()
        if delay is not None:
            return delay
    pending = (_reader_demand.phase == "pending" or _deferred_outputs or runtime.pending
               or bool(_grade_resources and _grade_resources.pending))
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
        return (node_policy.output_allowed(state)
                and _output_bound(node)
                and (state.desired_signature, state.desired_preparation_signature)
                == _settings_signatures_for(node)
                and _kernel_is_current(node, state, validate_graph=False))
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
        if not _preparation_runtime.admit_preparation():
            raise PreparationCoordinatorError(_preparation_runtime.failure)
        _submit_preparation(source, request)


def _advance_preparation(source, lane):
    runtime = _preparation_runtime
    if runtime.failure is not None:
        return None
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
    if lane == "grade" and source in _scheduled_preparations:
        request = _scheduled_preparations[source]
        current = all(_node_kernel_current(item["node"]) for item in _publication_records(source, lane))
        action = preparation_policy.successor(
            _scheduled_preparations.get(source) is request,
            runtime.pending_for(source), key in _grade_resources.pending,
            bool(_frame_evaluations) or bool(_frame_reconcile_scenes),
            current, runtime.lane_busy(lane), _scheduler.playback_analysis_active)
        if action == "withdraw" and _scheduled_preparations.get(source) is request:
            _scheduled_preparations.pop(source)
        elif action == "start":
            if (had_receipt and request[4] is not None
                    and _scheduler.yield_preview_to_waiting_task()):
                return 0.01
            if _scheduled_preparations.get(source) is request:
                _start_scheduled_preparation(source)
    if (source in _scheduled_preparations or runtime.pending_for(source)
            or key in _grade_resources.pending):
        return 0.01
    if any(not _node_kernel_current(record["node"])
           for record in _publication_records(source, lane)):
        raise RuntimeError("Grade preparation retired without a current kernel")
    return None


def _retry_preparation(source, lane, error):
    if _preparation_runtime.failure is not None:
        return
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
                    or not _stack_kernel_matches(
                        node, _kernel_for_node(node), state.desired_signature, quality,
                        validate_graph=False)):
                return False
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            return False
    return True


def _consistency_keys(nodes):
    keys = {}
    for node in nodes:
        if _preparation_runtime.failure is not None:
            raise PreparationCoordinatorError(_preparation_runtime.failure)
        if _node_kernel_current(node):
            continue
        space = _working_space()
        source = _source_for(node, space)
        signature, preparation = _settings_signatures_for(node, space)
        record = _record_for(node, signature, source, preparation_signature=preparation,
                             working_space=space)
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
    runtime = _preparation_runtime
    if runtime is not None and runtime.failure is not None:
        # A new reader after acknowledgement reopens the global obligation.
        # Existing protected readers need no work on subsequent edits.
        runtime.admit_preparation(protected=all(_error_output_installed(node) for node in nodes))
        _ensure_timer()
        return ((nodes, PreparationCoordinatorError(runtime.failure)),)

    try:
        working_space = working_space or _working_space()
    except Exception as error:
        if defer_failure_mutations:
            return tuple(((node,), error) for node in nodes)
        return _block_nodes(nodes, error, recovery=recovery)
    failures = []
    snapshots = {}
    generation = _lifecycle.generation
    # Readers share a settings snapshot only until a nested edit changes one
    # of the remaining readers. Reobserve before scheduling that reader.
    initial = tuple(_node_stores.get(node.as_pointer(), {}).get("state") for node in nodes)
    for node, expected in zip(nodes, initial):
        if generation != _lifecycle.generation:
            break
        try:
            if _node_stores.get(node.as_pointer(), {}).get("state") is not expected:
                snapshots.clear()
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


def _pending_graph_verified(node):
    try:
        kernel = _kernel_for_node(node)
        return (kernel is not None and kernel.get(_IDENTITY_KERNEL_KIND) == _KERNEL_SCHEMA
                and validate_fallback_instance(
                    kernel, "pending", vector=_bake_wrapper(node) is None
                    and node.inputs.get("Vector") is not None))
    except grade_inventory.RNA_ERRORS:
        return False


def _error_graph_verified(node):
    try:
        kernel = node.node_tree
        return (not getattr(node, "pg_use_bake", False)
                and kernel is not None and kernel.get(_ERROR_KERNEL_KIND) == _KERNEL_SCHEMA
                and validate_fallback_instance(
                    kernel, "error", vector=node.inputs.get("Vector") is not None))
    except grade_inventory.RNA_ERRORS:
        return False


def _error_output_installed(node, *, during_reset=False):
    try:
        record = _node_stores.get(node.as_pointer())
        return ((during_reset or record is not None and record["state"].error is not None)
                and bool(node.get(_NODE_ERROR)) and _error_graph_verified(node))
    except grade_inventory.RNA_ERRORS:
        return False


def _block_bake_readers(nodes, error):
    """A skipped dispatch or a live error hidden by a wrapper cannot settle recovery."""
    failures = list(_block_nodes(nodes, error))
    for node in nodes:
        if not _error_output_installed(node):
            failures.append(((node,), RuntimeError("Bake reader did not install the error output")))
    return tuple(failures)


def _forget_node(node):
    try:
        pointer = node.as_pointer()
    except (AttributeError, ReferenceError, RuntimeError):
        return
    _forget_node_pointer(pointer)


def _forget_node_pointer(pointer):
    _deferred_fallbacks.pop(pointer, None)
    _deferred_outputs.pop(pointer, None)
    _bake.forget(pointer)
    record = _node_stores.pop(pointer, None)
    _output_registry.discard(pointer)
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
    global _lifecycle_displaced_kernels, _startup_inventory_ready
    _frame_evaluations.clear()
    _startup_inventory_ready = False
    if _lifecycle_displaced_kernels is None:
        _lifecycle_displaced_kernels = {}
    _frame_reconcile_scenes.clear()
    _deferred_fallbacks.clear()
    _deferred_outputs.clear()
    _reader_event("reset")
    _playback_sessions.clear()
    if _grade_resources is not None:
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
    failures = _lifecycle.begin((_bake.clear, _invalidate_node_stores))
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


def _reader_event(kind, **observations):
    global _reader_demand
    _reader_demand, effect = reconciliation_policy.step(
        _reader_demand, reconciliation_policy.Event(kind, **observations))
    if effect.action == "schedule":
        _ensure_timer()
    return effect.action


def _reader_delivered(node):
    pointer = node.as_pointer()
    record = _node_stores.get(pointer)
    if record is None:
        return False
    state = record["state"]
    indexed = _output_registry.grades.get(pointer) == _consumer_grade_ids(node)
    if _is_stack_node(node):
        indexed = (indexed and record["stack_entries"] == _stack_entry_observations(node)
                   and _output_registry.entries.get(pointer) == tuple(
                       entry.as_pointer() for entry in node.pg_stack_entries))
    return reconciliation_policy.observed(
        _settings_signature_for(node), state.desired_signature, indexed,
        _gesture_is_armed(pointer), state.error is not None,
        state.error is not None and _error_output_installed(node))


def _advance_reader_reconciliation():
    """One complete ownership scan discharges all missed shared edits at once."""
    if _reader_demand.phase != "pending" or _lifecycle.reset_pending:
        return None
    if _frame_evaluations:
        return 0.02
    generation = _lifecycle.generation
    revision = _reader_demand.revision
    nodes = _rebuild_output_registry()
    action = _reader_event("inventory", revision=revision, complete=nodes is not None,
                           same_generation=generation == _lifecycle.generation)
    if action == "refresh":
        delivered = complete = False
        try:
            for node in nodes:
                if revision != _reader_demand.revision:
                    break
                try:
                    if _gesture_is_armed(node.as_pointer()) or _reader_delivered(node):
                        continue
                    if _is_stack_node(node):
                        _dispatch_stack_replacement(node)
                    if not _reader_delivered(node):
                        _bake.invalidate(node)
                        _refresh_nodes((node,))
                except grade_inventory.RNA_ERRORS:
                    # A transiently unreadable reader cannot block independent
                    # readers. The final readback still requires every owner.
                    continue
            observed = _grade_inventory()
            complete = (observed.complete and _output_registry_ready
                        and {node.as_pointer() for node in observed.nodes}
                        == {node.as_pointer() for node in nodes})
            delivered = complete and all(_reader_delivered(node) for node in observed.nodes)
        except grade_inventory.RNA_ERRORS:
            pass
        finally:
            _reader_event("refreshed", revision=revision, complete=complete,
                          delivered=delivered, same_generation=generation == _lifecycle.generation)
    return 0.02 if _reader_demand.phase == "pending" else None


def _clear_output_registry():
    global _output_registry, _output_registry_ready
    _output_registry = grade_inventory.OutputRegistry()
    _output_registry_ready = False


def _index_membership(registry, node):
    grades = _consumer_grade_ids(node)
    entries = (tuple(entry.as_pointer() for entry in node.pg_stack_entries)
               if _is_stack_node(node) else ())
    registry.index(node, grades, entries)


def _index_output_node(node):
    """Read the whole membership before replacing the previous one."""
    global _output_registry_ready
    try:
        if _is_output_node(node):
            _index_membership(_output_registry, node)
        return True
    except grade_inventory.RNA_ERRORS:
        _output_registry_ready = False
        _reader_event("invalidate")
        return False


def _rebuild_output_registry():
    global _output_registry, _output_registry_ready
    generation = _lifecycle.generation
    observed = _grade_inventory()
    candidate = grade_inventory.OutputRegistry()
    try:
        for node in observed.require():
            _index_membership(candidate, node)
        observed.require(same_generation=generation == _lifecycle.generation)
    except grade_inventory.RNA_ERRORS:
        if generation == _lifecycle.generation:
            _output_registry_ready = False
        return None
    _output_registry = candidate
    _output_registry_ready = True
    return observed.nodes


def _indexed_consumers(grade_pointer):
    global _output_registry_ready
    if not _output_registry_ready:
        _rebuild_output_registry()
    if not _output_registry_ready:
        # Offer updates to readable owners without declaring missing ones gone.
        consumers = {}
        for node in _grade_inventory().nodes:
            try:
                if grade_pointer in _consumer_grade_ids(node):
                    consumers[node.as_pointer()] = node
            except grade_inventory.RNA_ERRORS:
                continue
        return tuple(consumers.values())
    consumers = _output_registry.consumers.get(grade_pointer, {})
    live = []
    for pointer, node in tuple(consumers.items()):
        try:
            if node.as_pointer() != pointer or not _is_output_node(node):
                _output_registry_ready = False
                continue
            grades = _consumer_grade_ids(node)
            if grades != _output_registry.grades.get(pointer, ()):
                if not _index_output_node(node):
                    continue
                if grade_pointer not in _output_registry.grades.get(pointer, ()):
                    continue
            if grade_pointer in _output_registry.grades.get(pointer, ()):
                live.append(node)
        except grade_inventory.RNA_ERRORS:
            _output_registry_ready = False
    return tuple(live)


def _stack_owner(entry):
    try:
        pointer = entry.as_pointer()
    except (AttributeError, ReferenceError, RuntimeError):
        return None
    indexed = _output_registry.entry_owners.get(pointer)
    owner = indexed[1] if indexed is not None else None
    if owner is not None:
        try:
            if (owner.as_pointer() == indexed[0] and _is_stack_node(owner)
                    and any(item.as_pointer() == pointer
                            for item in owner.pg_stack_entries)):
                return owner
        except (AttributeError, ReferenceError, RuntimeError):
            pass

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
    if _rebuild_output_registry() is None:
        return None
    indexed = _output_registry.entry_owners.get(pointer)
    return indexed[1] if indexed is not None else None


def _stack_changed(entry, _context):
    if _lifecycle.reset_pending:
        return
    node = _stack_owner(entry)
    if node is None or _reader_demand.phase == "applying":
        _reader_event("invalidate")
    if node is not None:
        try:
            _refresh_stack_policy(node)
        except grade_inventory.RNA_ERRORS:
            _reader_event("invalidate")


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
    if changed and not _frame_evaluations:
        vectorscope_ui.appearance_changed(node)
    return _dispatch(node, node_policy.Event("stack_replace", stack_changed=changed))


def _stack_focus_changed(node, _context):
    if _is_stack_node(node):
        node.select = True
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
            try:
                signature = _gesture_signature_for(node)
            except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                signature = None
            observed.append(gesture_policy.Target(target.node_id, signature))
    return tuple(observed)


@dataclass(frozen=True)
class _AutoKeyBaseline:
    values: dict[str, float]
    frame: tuple[object, int, float, int]
    binding: tuple[object, object | None, object | None]


def _capture_gesture_keyframe_baseline(targets, scene, fields=None):
    values = {}
    for target in targets:
        node = _gesture_node(target.node_id)
        if node is None or not _is_per_node_grade_node(node):
            continue
        baseline = (dict(_animated_values_for_node(node)) if fields is None
                    else {name: float(getattr(node, name)) for name in fields})
        values[target.node_id] = _AutoKeyBaseline(baseline, _gesture_frame(scene), _animation_binding(node))
    return values


def _record_authorship(node, fields, *, token=None):
    """Supply actual changed fields, including compensation written under RNA suspension."""
    if not fields or not _gesture_keyframe_baselines or node.as_pointer() in _syncing:
        return
    identity = _gesture_identity_for_pointer(node.as_pointer())
    if identity is None:
        return
    window = bpy.context.window
    window_id = window.as_pointer() if window is not None else None
    candidates = []
    for gesture in _gesture_state.gestures:
        baseline = _gesture_keyframe_baselines.get(gesture.token, {}).get(identity)
        if baseline is None:
            continue
        if gesture_decisions.author_candidate(
                gesture.token, token, gesture.color_pair, gesture.undo_owner, gesture.window_id == window_id):
            candidates.append((gesture, baseline))
    for gesture, baseline in candidates:
        edits = []
        for field in fields:
            if field in baseline.values:
                value = float(getattr(node, field))
                edits.append((field, None if value == baseline.values[field] else value))
        if edits:
            _dispatch_gesture(gesture_policy.Event(
                "authored", window_id=gesture.window_id, gesture_token=gesture.token,
                node_id=identity, edits=tuple(edits), evaluating=bool(_frame_evaluations),
                same_frame=_matches_press_frame(baseline.frame), ambiguous=len(candidates) != 1,
            ))


def _authoring_callback(field, update):
    def observe(settings, context):
        update(settings, context)
        _record_authorship(settings, (field,))
    return observe


def _keyframe_gesture(token, identity, frame, edits):
    baseline = _gesture_keyframe_baselines.get(token, {}).get(identity)
    node = _gesture_node(identity)
    if node is None or not _is_per_node_grade_node(node):
        return
    failure = None
    try:
        if baseline is None or frame is None:
            raise RuntimeError("Cannot establish Grade edit ownership")
        _insert_node_keyframes(node, edits, frame, baseline.binding)
    except Exception as error:
        failure = error
    current = _gesture_node(identity)
    action = gesture_decisions.keyframe_result(
        current is not None and current == node, failure is not None,
        current is not None and _NODE_ANIMATION_ERROR in current)
    _apply_keyframe_status(action, current, failure)


def _apply_keyframe_status(action, node, error):
    if action == "report_keyframe_error":
        node[_NODE_ANIMATION_ERROR] = True
        print("Perceptual Grade Auto Key failed:", error)
    elif action == "clear_keyframe_error":
        del node[_NODE_ANIMATION_ERROR]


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
                return scope_editor.selected(space)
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


def _settings_signatures_for(node, space=None, *, include_preparation=True):
    try:
        space = space or _working_space()
        settings = _settings_for_node(node, space)
        if _is_stack_node(node):
            signature = _stack_signature(settings, space, node.pg_stack_backend)
            return signature, signature
        values = _snapshot_values(settings)
        preparation = _preparation_signature(values, space) if include_preparation else None
        return _signature(node.id_data.bl_idname, values, space), preparation
    except (AttributeError, ReferenceError, RuntimeError, ValueError):
        return None, None


def _settings_signature_for(node):
    return _settings_signatures_for(node, include_preparation=False)[0]


def _gesture_signature_for(node):
    """Use the authoritative Grade snapshot as the gesture signature."""
    signature = _settings_signature_for(node)
    if signature is None:
        return None
    return _signature("gesture", (signature, tuple(getattr(node, name) for name in _OUTPUT_FIELDS)),
                      _working_space())


def _gesture_frame(scene):
    if scene is None:
        return None
    epoch = _gesture_frame_epochs.setdefault(scene.as_pointer(), 0)
    return scene, scene.frame_current, scene.frame_subframe, epoch


def _matches_press_frame(frame, *, allow_before_evaluation=False):
    if frame is None:
        return True
    try:
        scene, position, subframe, epoch = frame
        current = _gesture_frame_epochs.get(scene.as_pointer())
        return current is not None and gesture_decisions.frame_matches(
            epoch, current, (scene.frame_current, scene.frame_subframe) == (position, subframe),
            allow_before_evaluation and _before_evaluation_scene == scene,
        )
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def _same_gesture_frame(token, *, allow_before_evaluation=False):
    gesture = _color_gestures.get(token) or _sidebar_warp_gestures.get(token)
    frame = None if gesture is None else gesture.frame
    return _matches_press_frame(frame, allow_before_evaluation=allow_before_evaluation)


def _settle_gesture_cancellation(window_key):
    """A replacement press must sample its baseline after the prior restoration."""
    cancellation = gesture_policy.cancellation(_gesture_state, window_key)
    if cancellation is None:
        return True
    token = _gesture_token(window_key)
    if cancellation == "deferred":
        _observe_gesture_finish(window_key, token)
    elif cancellation == "retry":
        _dispatch_gesture(gesture_policy.Event(
            "retry_restore", window_id=window_key, gesture_token=token,
            same_frame=_same_gesture_frame(token), observed=_gesture_observations(window_key),
        ))
    return _gesture_token(window_key) is None


def _press_gesture(window_key, node, position, scene, *, observer=None, fields=None,
                   related_nodes=None, native_undo=False):
    if observer is not None and observer != _gesture_observer_token(window_key):
        return None
    if not _settle_gesture_cancellation(window_key):
        return None
    previous = _gesture_token(window_key)
    if previous in _color_gestures:
        if observer is not None:
            return None
        _cancel_color_gesture(window_key, previous)
        if _gesture_token(window_key) is not None:
            return None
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
        undo_owner="native" if native_undo or observer is not None else "adapter",
        frame=frame, color_pair=fields is not None,
        targets=targets, observed=_gesture_observations(window_key),
    ))
    token = _gesture_token(window_key)
    if token is None or token == previous:
        return None
    if frame is not None:
        _gesture_keyframe_baselines[token] = _capture_gesture_keyframe_baseline(targets, scene, fields)
    if observer is not None:
        owner, settings = _grade_settings_for_node(node)
        if owner is not None and settings is not None:
            _sidebar_warp_gestures[token] = _SidebarWarpGesture(
                _gesture_identity(node), owner, _color_gesture_entry(node), _WarpOrigin.capture(settings),
                _gesture_frame(scene),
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
                                          same_frame=_same_gesture_frame(token),
                                          observed=_gesture_observations(window_key)))
    return None


@dataclass(frozen=True)
class _ColorGesture:
    node_id: int
    owner: object
    entry_identity: str | int | None
    baseline: tuple[tuple[str, float | None], ...]
    active_fields: tuple[str, ...]
    frame: tuple[object, int, float, int] | None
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
    frame: tuple[object, int, float, int] | None
    field: str | None = None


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
    """Bind one Toning a/b pair to its settings owner."""
    fields = tuple(fields)
    if fields not in _TONING_GESTURE_PAIRS:
        raise ValueError("Invalid Warp gesture fields")
    if not _is_output_node(node):
        return None
    owner, settings = _grade_settings_for_node(node)
    return _begin_pair_gesture(window_key, node, owner, settings, fields)


def _reset_gizmo_page(window_key, node, stage):
    return _reset_controls(window_key, node, stage, page=True)


@dataclass(frozen=True)
class _ResetGesture:
    node_id: int
    owner: object
    frame: tuple | None
    groups: tuple
    output: bool


def _edit_conflict(window_key, owner, *, exclusive):
    for active in _gesture_state.gestures:
        edit = _color_gestures.get(active.token) or _sidebar_warp_gestures.get(active.token)
        if edit is not None and gesture_decisions.edit_conflict(
                edit.owner == owner, active.window_id == window_key,
                exclusive or active.color_pair, active.cancellation is not None):
            return True
    return False


def _restore_reset(gesture, token):
    # Retry notification even if an earlier attempt wrote the value successfully.
    verified = True
    for controls, before, changed in reversed(gesture.groups):
        if _color_gestures.get(token) is not gesture or not _same_gesture_frame(
                token, allow_before_evaluation=True):
            return False
        try:
            if not _restore_gesture_fields(controls, before, changed):
                verified = False
        except Exception as error:
            print("Perceptual Grade reset restoration failed:", error)
            verified = False
    return verified and all(
        _property_values(controls, (name for name, _ in before)) == before
        for controls, before, _ in gesture.groups)


def _apply_reset(window_key, token, gesture):
    def current():
        return (_color_gestures.get(token) is gesture and _gesture_token(window_key) == token
                and gesture_policy.cancellation(_gesture_state, window_key) is None)

    def defaults():
        return all(not controls.is_property_set(name)
                   for controls, before, _ in gesture.groups for name, _ in before)

    failure = None
    for phase in ("begin", "written", "notified"):
        try:
            verified = failure is None and (phase == "begin" or defaults())
        except Exception as error:
            failure, verified = error, False
        action = gesture_decisions.reset_action(current(), _same_gesture_frame(token), phase, verified)
        if action is None:
            return False
        if action in ("cancel", "discard"):
            _cancel_color_gesture(window_key, token, restore=action == "cancel")
            if failure is not None:
                raise failure
            if action == "cancel":
                raise RuntimeError("Grade reset did not match its defaults")
            return False
        if action == "confirm":
            _end_gesture(window_key, token)
            return True
        try:
            for controls, before, changed in gesture.groups:
                if not current() or not _same_gesture_frame(token):
                    break
                if action == "write":
                    _write_properties(controls, tuple((name, None) for name, _ in before))
                elif action == "notify":
                    _record_authorship(controls, tuple(name for name, _ in before), token=token)
                    changed(controls, bpy.context)
        except Exception as error:
            failure = error


def _reset_controls(window_key, node, stage, *, page=False):
    """Share one reset transaction. Sidebar buttons own Blender's undo step."""
    if not _is_output_node(node) or stage not in _SECTIONS:
        return False
    if not _settle_gesture_cancellation(window_key):
        return False
    if (page and _gesture_token(window_key) is not None) or _gesture_token(window_key) in _color_gestures:
        return False
    if stage == "OUTPUT":
        owner = node
        groups = ((node, _OUTPUT_FIELDS, _output_changed),)
    else:
        owner = _tone_owner_for_node(node)
        if owner is None:
            return False
        if stage == "LINEAR":
            groups = ((_linear_controls(owner), _LINEAR_FIELDS, _linear_changed),)
        elif stage == "TONE":
            groups = ((_tone_controls(owner), _TONE_FIELDS, _tone_changed),)
            if page:
                groups += ((_grade_controls(owner), _APPEARANCE_FIELDS, _grade_settings_changed),)
        else:
            names = {
                "WARP": WARP_TONING_FIELDS if page else ("warp_neutral_protection", *_WARP_ANCHOR_FIELDS),
                "TONING": _TONING_FIELDS,
                "APPEARANCE": _APPEARANCE_FIELDS,
            }[stage]
            groups = ((_grade_controls(owner), names, _grade_settings_changed),)
    if _edit_conflict(window_key, owner, exclusive=True):
        return False
    fields = tuple(name for _, names, _ in groups for name in names)
    baselines = []
    for controls, names, changed in groups:
        before = _property_values(controls, names)
        if any(value is not None for _, value in before):
            baselines.append((controls, before, changed))
    token = _press_gesture(window_key, node, (0, 0), bpy.context.scene, fields=fields, native_undo=not page,
                           related_nodes=(node,) if stage == "OUTPUT" else None)
    if token is None:
        return False
    gesture = _ResetGesture(_gesture_identity(node), owner, _gesture_frame(bpy.context.scene),
                            tuple(baselines), stage == "OUTPUT")
    _color_gestures[token] = gesture
    _activate_gesture(window_key, token)
    return _apply_reset(window_key, token, gesture)


def _begin_gizmo_gesture(window_key, node, fields):
    """Bind one supported Gizmo control to the current Grade owner."""
    fields = tuple(fields)
    if len(fields) == 1 and fields[0] in OUTPUT_LIMITS:
        if not _is_output_node(node) or not node.compression_enabled:
            return None
        return _begin_pair_gesture(window_key, node, node, node, fields, related_nodes=(node,))
    if fields in {("source_x", "source_y"), ("exposure",),
                  ("cr_balance",), ("yb_balance",),
                  ("cr_spread", "cr_heading"), ("yb_spread", "yb_heading")}:
        get_controls = _linear_controls
    elif ((len(fields) == 1 and fields[0] in _GIZMO_TONE_FIELDS)
          or fields == ("input_midtones_ev", "midtone_contrast")):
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
    if (owner is None or not _settle_gesture_cancellation(window_key)
            or _gesture_token(window_key) in _color_gestures
            or _edit_conflict(window_key, owner, exclusive=True)):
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
            _gesture_identity(node), owner, entry, baseline, fields, _gesture_frame(bpy.context.scene),
            origin,
        )
        _activate_gesture(window_key, token)
    return token


def _color_gesture_matches(gesture, node):
    try:
        if node is None or _gesture_node(gesture.node_id) != node:
            return False
        if isinstance(gesture, _ResetGesture):
            return gesture.owner == (node if gesture.output else _tone_owner_for_node(node))
        if gesture.stage in {"linear", "tone"}:
            return _linear_owner_for_node(node) == gesture.owner
        if gesture.stage == "output":
            return node == gesture.owner and node.compression_enabled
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
            same_frame=_same_gesture_frame(token, allow_before_evaluation=True),
            observed=_gesture_observations(window_key),
        ))


def _cancel_sidebar_warp_gesture(window_key, token):
    gesture = _sidebar_warp_gestures.get(token)
    if gesture is not None and gesture.field is not None:
        _dispatch_gesture(gesture_policy.Event(
            "cancel_native_warp", window_id=window_key, gesture_token=token,
            same_frame=_same_gesture_frame(token),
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
    if (gesture is None or isinstance(gesture, _ResetGesture) or _gesture_token(window_key) != token
            or gesture_policy.cancellation(_gesture_state, window_key) is not None):
        return False
    if _color_gesture_matches(gesture, node) and _same_gesture_frame(token):
        return True
    _cancel_color_gesture(window_key, token)
    return False


def _edit_gizmo_gesture(window_key, token, node, values, *, warp_point=None,
                        rebase=False):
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
                _tone_input_ev(controls), TONE_LEVEL_FIELDS.index(fields[0]), values[0],
            ), *values[1:])
        if fields != ("source_x", "source_y"):
            limits = tuple(controls.bl_rna.properties[name] for name in fields)
            values = tuple(max(prop.hard_min, min(prop.hard_max, value))
                           for prop, value in zip(limits, values))
        values = tuple(float(np.float32(value)) for value in values)
    elif gesture.stage == "output":
        low, high = OUTPUT_LIMITS[fields[0]]
        values = (float(np.float32(min(high, max(low, values[0])))),)
    _dispatch_gesture(gesture_policy.Event(
        "edit_color_pair", window_id=window_key, gesture_token=token, color_values=values,
        warp_point=warp_point, rebase=rebase,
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
                         rebase=False):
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
        if values is None:
            raise
        return
    active_fields = gesture.active_fields
    if values is None:
        return _restore_gesture_fields(settings, gesture.baseline, changed)
    elif active_fields[0] in _WARP_SHAPE_FIELDS:
        origin = gesture.warp_origin
        names = tuple(_WARP_SHAPE_FIELDS[name][0] for name in active_fields)
        anchors = tuple(_WARP_SHAPE_FIELDS[name][1] for name in active_fields)
        if len(set(anchors)) != 1:
            raise ValueError("Warp gesture fields must share an anchor")
        anchor = anchors[0]
        if warp_point is not None:
            projected = warp_geometry.project_handle(origin.warp, anchor, warp_point,
                                                     midpoint=names[0] == "midpoint_density")
        elif len(active_fields) == 1:
            projected = project_warp(origin.warp, active_field=names[0], active_index=anchor,
                                     requested=values[0])
        else:
            projected = project_warp_pair(origin.warp, active_fields=names, active_index=anchor,
                                          requested=values)
        writes = origin.writes(projected)
    else:
        if active_fields[0] in (*_TONING_FIELDS, *_APPEARANCE_FIELDS):
            values = tuple(
                max(settings.bl_rna.properties[name].hard_min,
                    min(settings.bl_rna.properties[name].hard_max, value))
                for name, value in zip(active_fields, values, strict=True)
            )
        writes = tuple(zip(active_fields, values, strict=True))
    if gesture.warp_origin is None:
        writes = tuple((name, value) for name, value in writes
                       if value != float(getattr(settings, name)))
    written = _write_properties(settings, writes)
    if rebase and gesture.warp_origin is not None:
        _color_gestures[token] = replace(gesture, warp_origin=_WarpOrigin.capture(settings))
    if not written:
        return
    _record_authorship(settings, tuple(name for name, _ in writes), token=token)
    recording = timing_recording.active()
    if (recording is not None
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


def _gesture_cancelled(event):
    return event.type in {"ESC", "RIGHTMOUSE", "WINDOW_DEACTIVATE"}


def _observe_gesture_finish(window_key, token):
    """Observe after the native widget has applied release/cancel restoration."""
    _dispatch_gesture(gesture_policy.Event(
        "finish_observed", window_id=window_key, gesture_token=token,
        same_frame=_same_gesture_frame(token),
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


def _deferred_gesture_tick():
    """Drain one snapshot of deferred effects. Reentrant work runs next turn."""
    if _lifecycle.reset_pending or PG_OT_gesture_router not in _registered_classes:
        return None
    pending = gesture_policy.pending_callbacks(_gesture_state)
    if pending:
        _service_gesture_callbacks(pending, *_gesture_windows())
    return .01 if gesture_policy.pending_callbacks(_gesture_state) else None


def _gesture_windows():
    live = set()
    try:
        for manager in tuple(bpy.data.window_managers):
            for window in tuple(manager.windows):
                pointer = window.as_pointer()
                if not pointer:
                    return live, False
                live.add(pointer)
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return live, False
    return live, True


def _service_gesture_callbacks(pending, live, complete):
    for action in pending:
        try:
            event = gesture_decisions.window_event(
                action.gesture_token, _gesture_token(action.window_id),
                action.window_id in live, complete)
            if event is None:
                continue
            if event == "window_gone":
                _gesture_window_gone(action.window_id)
            elif action.kind == "schedule_finish":
                _observe_gesture_finish(action.window_id, action.gesture_token)
            else:
                _handoff_gesture_router(action.window_id, action.token, action.gesture_token)
        except Exception as error:
            print("Perceptual Grade deferred gesture observation failed:", error)


def _gesture_window_gone(window_key):
    _dispatch_gesture(gesture_policy.Event(
        "window_gone", window_id=window_key,
        same_frame=_same_gesture_frame(_gesture_token(window_key)),
        observed=_gesture_observations(window_key),
    ))


def _gesture_window(window_key):
    for manager in bpy.data.window_managers:
        for window in manager.windows:
            if window.as_pointer() == window_key:
                return window
    return None


def _invoke_gesture_observer(action):
    success = False
    receipt = {"observation": None, "error": None}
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
    latest, x, y, cancelled = observation if observation is not None else ("none", 0, 0, False)
    try:
        _dispatch_gesture(gesture_policy.Event(
            "observer_install_result", window_id=action.window_id, token=action.token,
            gesture_token=action.gesture_token, success=success, latest=latest, x=x, y=y,
            cancelled=cancelled,
        ))
    finally:
        _gesture_invocations.pop(action.token, None)


def _restore_gesture_fields(settings, baseline, changed):
    names = tuple(name for name, _ in baseline)
    _write_properties(settings, baseline)
    if _property_values(settings, names) != baseline:
        return False
    # A previous attempt can have written every field but failed to notify readers.
    changed(settings, bpy.context)
    return _property_values(settings, names) == baseline


def _restore_gesture(action):
    """Send a receipt after readback, retaining the original owner on failure."""
    token = action.gesture_token
    color = action.kind == "restore_color_pair"
    gesture = (_color_gestures if color else _sidebar_warp_gestures).get(token)
    verified = owner_gone = False
    try:
        if gesture is not None:
            try:
                owner_gone = not gesture.owner.as_pointer()
            except ReferenceError:
                owner_gone = True
        if not owner_gone:
            if isinstance(gesture, _ResetGesture):
                verified = _restore_reset(gesture, token)
            elif color:
                verified = _write_color_gesture(gesture, None, token=token) is True
            elif gesture is not None and gesture.field is not None:
                verified = _restore_gesture_fields(
                    _grade_controls(gesture.owner), gesture.origin.authored, _grade_settings_changed,
                )
            else:
                # Ordinary sidebar widgets have no additional Warp fields to restore.
                verified = True
            if not verified:
                raise RuntimeError("Grade gesture restoration did not match the original fields")
    except Exception as error:
        print("Perceptual Grade gesture restoration failed, will retry:", error)
    _dispatch_gesture(gesture_policy.Event(
        "restore_result", window_id=action.window_id, gesture_token=token,
        success=verified, owner_gone=owner_gone,
        observed=_gesture_observations(action.window_id),
    ))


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
        elif action.kind in ("schedule_handoff", "schedule_finish"):
            try:
                _register_host_timer(_deferred_gesture_tick, first_interval=0.0)
            except Exception as error:
                # Work remains owned by the gesture. The persistent router services it too.
                print("Perceptual Grade gesture timer unavailable, using router:", error)
        elif action.kind == "node_release":
            node = _gesture_node(action.node_id)
            if node is not None:
                failures = _dispatch(node, node_policy.Event("gesture_release"))
                if failures:
                    print("Perceptual Grade gesture transition failed:", failures[-1])
        elif action.kind == "keyframe":
            _keyframe_gesture(action.gesture_token, action.node_id, action.frame, action.authored)
        elif action.kind == "report_keyframe_error":
            node = _gesture_node(action.node_id)
            if node is not None:
                _apply_keyframe_status(action.kind, node, "Ambiguous Grade edit ownership")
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
        elif action.kind in ("restore_native_warp", "restore_color_pair"):
            _restore_gesture(action)
        elif action.kind == "write_color_pair":
            gesture = _color_gestures.get(action.gesture_token)
            if gesture is not None:
                _write_color_gesture(
                    gesture, action.color_values, token=action.gesture_token,
                    warp_point=action.warp_point,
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
        if not _gesture_state.gestures:
            _gesture_frame_epochs.clear()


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
        receipt["observation"] = (latest, int(event.mouse_x), int(event.mouse_y),
                                  _gesture_cancelled(event))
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
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            active = _gesture_target_at(context.window, event.mouse_x, event.mouse_y)
            if active is not None:
                if (_edit_conflict(self.window_key, active, exclusive=False)
                        or _edit_conflict(self.window_key, _tone_owner_for_node(active), exclusive=False)):
                    return {"RUNNING_MODAL"}
                _press_gesture(self.window_key, active, (event.mouse_x, event.mouse_y),
                               getattr(context, "scene", None), observer=self.token)
                if gesture_policy.cancellation(_gesture_state, self.window_key) is not None:
                    # A failed restore still owns the fields the native widget would overwrite.
                    return {"RUNNING_MODAL"}
        elif _gesture_token(self.window_key) in _color_gestures:
            return {"PASS_THROUGH"}
        elif event.type == "MOUSEMOVE":
            _dispatch_gesture(gesture_policy.Event(
                "move", window_id=self.window_key, token=self.token,
                gesture_token=_gesture_token(self.window_key),
                x=int(event.mouse_x), y=int(event.mouse_y),
            ))
        elif _gesture_finished(event):
            _dispatch_gesture(gesture_policy.Event(
                "finish_requested", window_id=self.window_key, token=self.token,
                gesture_token=_gesture_token(self.window_key),
                cancelled=_gesture_cancelled(event),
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
    before = _gesture_state
    pending = gesture_policy.pending_callbacks(before)
    live, complete = _gesture_windows()
    known = {observer.window_id for observer in before.observers}
    known.update(gesture.window_id for gesture in before.gestures)
    for key in known | live:
        token = gesture_policy.current_gesture(before, key)
        event = gesture_decisions.window_event(token, _gesture_token(key), key in live, complete)
        if event is None:
            continue
        try:
            if event == "window_seen":
                _dispatch_gesture(gesture_policy.Event("window_seen", window_id=key))
            else:
                _gesture_window_gone(key)
            if (token == _gesture_token(key) and gesture_policy.cancellation(before, key) == "retry"):
                _settle_gesture_cancellation(key)
        except Exception as error:
            print("Perceptual Grade gesture observer failed:", error)
    _service_gesture_callbacks(pending, live, complete)
    return 0.5


def _clear_gestures():
    _dispatch_gesture(gesture_policy.Event("reset"))


def _cancel_color_gestures():
    failures = []
    for gesture in _gesture_state.gestures:
        try:
            if gesture.cancellation is not None:
                _settle_gesture_cancellation(gesture.window_id)
            else:
                _cancel_color_gesture(gesture.window_id, gesture.token)
                _cancel_sidebar_warp_gesture(gesture.window_id, gesture.token)
        except Exception as error:
            failures.append(error)
    if failures:
        raise ExceptionGroup("Could not cancel all Grade gestures", failures)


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
    if _frame_evaluations or _lifecycle.reset_pending:
        return
    if _reader_demand.phase == "applying":
        _reader_event("invalidate")
    try:
        grade_pointer = grade.as_pointer()
    except grade_inventory.RNA_ERRORS:
        _reader_event("invalidate")
        return
    users = []
    stacks = []
    failures = []
    for node in _indexed_consumers(grade_pointer):
        try:
            if _is_shared_grade_node(node) and node.pg_grade == grade:
                users.append(node)
            elif _is_stack_node(node):
                entries = _stack_entry_observations(node)
                stacks.append((node, grade_is_referenced(entries, grade_pointer)))
        except grade_inventory.RNA_ERRORS:
            _reader_event("invalidate")
    if not _output_registry_ready:
        _reader_event("invalidate")
    refresh = []
    for node in users:
        try:
            _bake.invalidate(node)
            if not _gesture_is_armed(node.as_pointer()):
                refresh.append(node)
        except grade_inventory.RNA_ERRORS as error:
            failures.append(((node,), error))
    try:
        failures.extend(_refresh_nodes(refresh))
    except grade_inventory.RNA_ERRORS as error:
        failures.append((tuple(refresh), error))
    for node, referenced in stacks:
        try:
            failures.extend(
                ((node,), error) for error in _dispatch(
                    node, node_policy.Event(
                        "grade_changed", grade_referenced=referenced,
                    ),
                )
            )
        except grade_inventory.RNA_ERRORS as error:
            failures.append(((node,), error))
    if failures:
        _reader_event("invalidate")
    for failed_nodes, error in failures:
        print("Perceptual Grade kernel repair failed:", error)


def _grade_inventory():
    generation = _lifecycle.generation
    observed = grade_inventory.global_inventory(bpy.data, _is_output_node)
    if generation != _lifecycle.generation:
        return grade_inventory.Inventory((), (PublicationDeferred("Grade inventory superseded"),))
    return observed


def _all_grade_nodes():
    return _grade_inventory().require()


@persistent
def _frame_change_pre(scene, *_args):
    global _before_evaluation_scene
    pointer = scene.as_pointer()
    _frame_evaluations[pointer] = preparation_policy.evaluation_depth(
        _frame_evaluations.get(pointer, 0), True)
    previous, _before_evaluation_scene = _before_evaluation_scene, scene
    try:
        # Restore active drags before evaluation, even if Blender already moved the frame.
        vectorscope_ui.frame_change_pre(scene)
    finally:
        _before_evaluation_scene = previous
        if pointer in _gesture_frame_epochs:
            _gesture_frame_epochs[pointer] += 1


@dataclass(eq=False)
class _EvaluatedFrame:
    scene: object
    phase: str = "pending"


def _reconcile_evaluated_frame(generation, pointer, request):
    def current():
        return (generation == _lifecycle.generation and not _lifecycle.reset_pending
                and _frame_reconcile_scenes.get(pointer) is request)

    def decide(outcome):
        return preparation_policy.frame_action(
            current(), bool(_frame_evaluations), request.phase, outcome)

    action = decide("ready")
    if action != "observe":
        return
    scene = request.scene
    request.phase = action
    try:
        try:
            gone = scene.as_pointer() != pointer
        except ReferenceError:
            gone = True
        if gone:
            action = decide("gone")
            return
        timing = dict(scene_pointer=pointer, frame=int(scene.frame_current),
                      subframe=float(scene.frame_subframe))
        with timing_recording.measure("frame_reconciliation", **timing):
            nodes = _scene_grade_nodes(scene)
            action = decide("ready")
            if action != "refresh":
                return
            request.phase = action
            with timing_recording.measure("grade_refresh", **timing):
                failures = _refresh_nodes(nodes, frame_scene=pointer)
            for failed_nodes, error in failures:
                names = ", ".join(getattr(node, "name", "Grade") for node in failed_nodes)
                print(f"Perceptual Grade frame update failed for {names}: {error}")
            protected = all(_error_output_installed(node)
                            for failed, _ in failures for node in failed)
            action = decide("ready" if protected else "deferred")
            if action != "bake":
                return
            request.phase = action
            with timing_recording.measure("bake_reconciliation", **timing):
                _bake.reconcile_in_scope(nodes, retry_errors=True)
        action = decide("ready")
    except PublicationDeferred:
        action = decide("deferred")
        if action == "retry":
            raise
    except Exception as error:
        action = decide("failed")
        if action is not None:
            print("Perceptual Grade frame update failed:", error)
        if action == "protect":
            _block_nodes(nodes, error)
    finally:
        if current():
            if action == "release":
                del _frame_reconcile_scenes[pointer]
            else:
                request.phase = "pending"


def _reconcile_pending_frames_in_scope():
    """A newer post, even at the same frame number, supersedes an older pass."""
    deferred = None
    generation = _lifecycle.generation
    for pointer, request in tuple(_frame_reconcile_scenes.items()):
        if request.phase == "pending":
            try:
                _reconcile_evaluated_frame(generation, pointer, request)
            except PublicationDeferred as error:
                deferred = error
    if deferred is not None:
        raise deferred


def _reconcile_pending_frames():
    """Admit and reconcile evaluated frame observations on the main thread."""
    if _grade_resources is not None and not (_lifecycle.reset_pending or _frame_evaluations):
        with _grade_resources.gate.commit():
            _reconcile_pending_frames_in_scope()


def _observe_evaluated_frame(scene, *, end_evaluation=False):
    pointer = scene.as_pointer()
    # Transfer the publication fence before dropping the last evaluation.
    _frame_reconcile_scenes[pointer] = _EvaluatedFrame(scene)
    if end_evaluation:
        depth = preparation_policy.evaluation_depth(_frame_evaluations.get(pointer, 0), False)
        if depth:
            _frame_evaluations[pointer] = depth
        else:
            _frame_evaluations.pop(pointer, None)
    if _scheduler is None and threading.current_thread() is threading.main_thread():
        _frame_reconcile_tick()


@persistent
def _frame_change_post(scene, *_args):
    _observe_evaluated_frame(scene, end_evaluation=True)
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
        if pointer in _playback_sessions:
            return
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


def _ensure_all_kernels(working_space=None, *, recovery=None, nodes=None):
    global _last_working_space
    if not _lifecycle.admits(recovery):
        return ()
    if not hasattr(bpy.data, "node_groups"):
        return ()
    if nodes is None:
        nodes = _all_grade_nodes()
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
    global _startup_inventory_ready
    if PGShaderGrade not in _registered_classes:
        return None
    if _lifecycle.reset_pending:
        return 0.02
    if type(bpy.data).__name__ == "_RestrictData" or not hasattr(bpy.data, "node_groups"):
        return 0.1
    generation = _lifecycle.generation

    def current():
        return (generation == _lifecycle.generation and not _lifecycle.reset_pending
                and _scheduler is not None and _scheduler.has(_STARTUP_TASK))

    if not _startup_inventory_ready or not _output_registry_ready:
        with _restore_capture_sources():
            _cleanup_conversion_backups()
            nodes = _rebuild_output_registry()
            if nodes is None:
                return 0.02
            _ensure_all_kernels(nodes=nodes)
        if generation != _lifecycle.generation:
            return None
        if _scheduler is not None:
            _startup_inventory_ready = True
    try:
        if _scheduler is None:
            _bake.reconcile()
            return None
        if _frame_reconcile_scenes and not _frame_evaluations:
            _reconcile_pending_frames()
        for checked in (False, True):
            # Reobserve after Bake, which can invoke native callbacks and replace readers.
            if not current():
                return None
            readers = _all_grade_nodes()
            pending = tuple(node for node in readers if not _node_kernel_current(node))
            orphaned = tuple(node for node in pending if not _startup_producer(node))
            bake_pending = _startup_bake_pending() or (checked and any(
                not _effective_output_bound(node, require_normal=True) for node in readers))
            effect = lifecycle_policy.startup(
                current(), bool(_frame_evaluations) or bool(_frame_reconcile_scenes),
                _output_registry_ready and not pending, bool(orphaned),
                checked, bake_pending)
            if effect.action == "reconcile_bake":
                _bake.reconcile()
                continue
            if effect.action == "repair":
                _ensure_all_kernels(nodes=orphaned)
            elif effect.action == "finish":
                _finish_startup_reconciliation(effect)
            return None if effect.retry_ms is None else effect.retry_ms / 1000
    except PublicationDeferred:
        # Frame and Bake reader scans can fail after the initial Grade scan.
        return 0.02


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


def _startup_producer(node):
    pointer = node.as_pointer()
    record = _node_stores.get(pointer)
    source = record.get("source") if record is not None else None
    return (pointer in _deferred_outputs or pointer in _deferred_fallbacks
            or source is not None and _scheduler.has(_consistency_task_key(source)))


def _finish_startup_reconciliation(effect):
    _scheduler.withdraw(_STARTUP_TASK)
    _scheduler.set_phase(effect.scheduler_phase)


@persistent
def _load_pre(_filepath):
    _begin_lifecycle_change()


@persistent
def _load_post(_filepath):
    try:
        _finish_lifecycle_change()
    except Exception as error:
        print("Perceptual Grade load repair failed:", error)


@persistent
def _undo_redo_pre(*_args):
    _begin_lifecycle_change(preserve_gizmo=True)


def _begin_lifecycle_change(*, preserve_gizmo=False):
    try:
        _end_all_inspections()
    except Exception as error:
        print("Perceptual Grade inspection cleanup failed:", error)
    failures = _lifecycle.begin((
        _discard_lifecycle_work, _invalidate_render_preflights,
        _cancel_color_gestures, _clear_gestures, _bake.withdraw_all,
        lambda: vectorscope_ui.reset(preserve_preferences=preserve_gizmo),
        _bake.clear, _invalidate_node_stores,
    ))
    for error in failures:
        print("Perceptual Grade lifecycle cleanup failed:", error)


def _discard_lifecycle_work():
    if _scheduler is not None:
        _scheduler.withdraw(_STARTUP_TASK)
        _scheduler.withdraw(_LIFECYCLE_TASK)
        _scheduler.withdraw(_FALLBACK_TASK)
        _scheduler.withdraw(_OUTPUT_TASK)
        _scheduler.discard_ordinary()


def _invalidate_render_preflights():
    if _grade_resources is not None:
        _grade_resources.gate.invalidate_render_preflights()


def _finish_lifecycle_change():
    _lifecycle.finish(_invalidate_render_preflights)


@persistent
def _undo_redo_post(*_args):
    _finish_lifecycle_change()


def _set_lifecycle_phase(phase):
    if _scheduler is not None:
        _scheduler.set_phase(phase)
    if phase != "recovering":
        return
    if _scheduler is not None:
        if not _scheduler.has(_LIFECYCLE_TASK):
            _scheduler.submit(_LIFECYCLE_TASK, "lifecycle", _undo_redo_reconcile_tick)
    elif not _timer_registered(_undo_redo_reconcile_tick):
        _register_host_timer(_undo_redo_reconcile_tick, first_interval=0.0)
    _bake.ensure_timer()


_lifecycle = LifecycleCoordinator(_set_lifecycle_phase)


def _release_lifecycle_resources():
    if _grade_resources is not None:
        _grade_resources.release_lifecycle_images()
    _retire_displaced_lifecycle_kernels()


def _inventory_lifecycle_outputs(recovery):
    with _restore_capture_sources():
        _cleanup_conversion_backups()
        _lifecycle.require(recovery)
        nodes = _rebuild_output_registry()
        _lifecycle.require(recovery)
        if nodes is None:
            return False
        _ensure_all_kernels(recovery=recovery, nodes=nodes)
    return True


def _observe_lifecycle_outputs(recovery, *, verify):
    """Callbacks are fenced. Read live ownership and demand before trusting receipts."""
    if not verify:
        if _preparation_runtime.failure is not None:
            raise PreparationCoordinatorError(_preparation_runtime.failure)
        _preparation_runtime.pump_main_thread()
        _lifecycle.require(recovery)
        _queue_preparation_completions(_preparation_runtime.collect())
        if not _grade_resources.pending and _preparation_runtime.pending:
            return None, False
    space = _working_space()
    observed = _grade_inventory()
    _lifecycle.require(recovery)
    if not observed.complete:
        return None, False
    nodes = observed.nodes
    signatures = {}
    changed = []
    for node in nodes:
        _lifecycle.require(recovery)
        pointer = node.as_pointer()
        signature = _settings_signature_for(node)
        if signature is None:
            raise RuntimeError("Could not read Grade settings during recovery")
        signatures[pointer] = signature
        record = _node_stores.get(pointer)
        source = _preparation_sources.get(_source_key(node, space))
        if (record is None or source is None or record["source"] is not source
                or record["state"].desired_signature != signature
                or record["stack"] != _is_stack_node(node)):
            changed.append(node)
            continue
        if record["stack"] and (
                record["stack_backend"] != node.pg_stack_backend
                or record["stack_entries"] != _stack_entry_observations(node)
                or _output_registry.entries.get(pointer) != tuple(
                    entry.as_pointer() for entry in node.pg_stack_entries)):
            changed.append(node)
            continue
        if node_policy.output_allowed(record["state"]):
            if not _output_bound(node):
                changed.append(node)
            elif verify and not _kernel_belongs_to_node(node, _kernel_for_node(node)):
                raise RuntimeError("Grade kernel belongs to a different output owner")
    removed = tuple(_node_stores.keys() - signatures.keys())
    changes = Changes(tuple(changed), removed)
    if changes or not verify:
        return changes, False
    if not _output_registry_ready:
        raise RuntimeError("Grade output ownership could not be reconciled")
    current, error = _animation_outputs_current(nodes, signatures, validate_graph=True)
    if error is not None:
        raise RuntimeError(error)
    return changes, current


def _refresh_lifecycle_outputs(changes, recovery):
    global _last_working_space
    for pointer in changes.removed:
        _lifecycle.require(recovery)
        _forget_node_pointer(pointer)
    _lifecycle.require(recovery)
    space = _working_space()
    failures = _refresh_nodes(changes.refresh, space, defer_failure_mutations=True,
                              recovery=recovery)
    _lifecycle.require(recovery)
    if failures:
        raise ExceptionGroup("Could not refresh Grade outputs", [error for _, error in failures])
    _last_working_space = space


def _publish_lifecycle_outputs(recovery):
    failures = _publish_pending_preparations(recovery=recovery)
    _lifecycle.require(recovery)
    # Retry only failed owners while other sources continue to make progress.
    failed = {node.as_pointer(): node for nodes, _error in failures for node in nodes}
    return Changes(tuple(failed.values()))


def _protect_grade_outputs(inventory, current, error, *, recovery=None, during_reset=False):
    """Protect readable outputs, then verify the live inventory under the same authority."""
    retried = False
    while current():
        observed = inventory()
        for node in observed.nodes:
            if not current():
                return
            if retried and _error_output_installed(node, during_reset=during_reset):
                continue
            failures = _block_nodes((node,), error, recovery=recovery, during_reset=during_reset)
            for _nodes, failure in failures:
                print("Perceptual Grade could not install failure output:", failure)
        if not current():
            return
        # Callbacks can silently replace a reader or ignore a graph write.
        final = inventory() if observed.complete else observed
        protected = final.complete and all(
            _error_output_installed(node, during_reset=during_reset) for node in final.nodes)
        effect = lifecycle_policy.containment(current(), final.complete, protected, retried)
        if effect.action == "repeat":
            retried = True
            continue
        if effect.action == "unconfirmed":
            raise RuntimeError("Could not verify error output on every live Grade reader") from error
        return


def _fail_lifecycle_outputs(error, recovery):
    print("Perceptual Grade lifecycle repair failed:", error)
    if _preparation_runtime.failure is not None:
        _deliver_preparation_failure(_preparation_runtime, recovery=recovery)
        return
    _protect_grade_outputs(_grade_inventory, lambda: _lifecycle.admits(recovery),
                           error, recovery=recovery)


def _undo_redo_reconcile_tick():
    if PGShaderGrade not in _registered_classes:
        return None
    try:
        return _lifecycle.reconcile(
            invalidate=_invalidate_render_preflights,
            release=_release_lifecycle_resources,
            commit=lambda: _grade_resources.gate.commit(),
            inventory=_inventory_lifecycle_outputs,
            observe=_observe_lifecycle_outputs,
            refresh=_refresh_lifecycle_outputs,
            publish=_publish_lifecycle_outputs,
            pending=lambda: bool(_preparation_runtime.pending or _grade_resources.pending),
            bake=lambda: _bake.reconcile_in_scope(tuple(_all_grade_nodes()), retry_errors=True),
            fail_closed=_fail_lifecycle_outputs,
        )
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
                    gate, ticket, RuntimeError("Exact render preflight was not serviced"))
        except Exception as error:
            _fail_render_preflight(gate, ticket, error)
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
    if ticket is None:
        return
    try:
        if not ticket.failure_authorized:
            with gate.render_preflight(ticket, defer=defer, deliver_failure=False):
                _prepare_render_frame(gate, ticket)
    except PublicationDeferred as error:
        if ticket.failure_authorized:
            print("Perceptual Grade frame output failed:", error)
    except Exception as error:
        print("Perceptual Grade frame output failed:", error)
    finally:
        if ticket.failure_authorized:
            _fail_render_preflight(gate, ticket)


def _require_render_preflight(gate, ticket):
    if (_lifecycle.changing or _grade_resources is None
            or _grade_resources.gate is not gate):
        raise PublicationDeferred("Blender is replacing Grade scene data")
    gate.require_render_preflight(ticket)


def _prepare_render_frame(gate, ticket):
    _require_render_preflight(gate, ticket)
    _end_all_inspections()
    _require_render_preflight(gate, ticket)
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
        _require_render_preflight(gate, ticket)
        scene.frame_set(request.frame, subframe=float.fromhex(request.subframe))
    _require_render_preflight(gate, ticket)
    initial = _scene_inventory(scene, compositor_mode="render")
    nodes, _signatures, signature = _animation_snapshot(scene, inventory=initial)
    _require_render_preflight(gate, ticket)
    _bake.require_contained(nodes)
    with _lifecycle.render_recovery(node.as_pointer() for node in nodes) as recovery:
        _require_render_preflight(gate, ticket)
        _bake.reconcile_in_scope(nodes, scoped=recovery is not None)
        _require_render_preflight(gate, ticket)
        failures = _refresh_nodes(nodes, defer_failure_mutations=True, recovery=recovery)
        _require_render_preflight(gate, ticket)
        failures += _drain_preparations_in_scope(
            nodes, defer_failure_mutations=True, recovery=recovery,
            check_render=lambda: _require_render_preflight(gate, ticket))
        _require_render_preflight(gate, ticket)
        if not _lifecycle.admits(recovery):
            raise RuntimeError("Grade lifecycle changed during frame preflight")
        final = _scene_inventory(scene, compositor_mode="render")
        current_nodes, current_signatures, current_signature = _animation_snapshot(
            scene, inventory=final)
        if current_signature != signature:
            raise RuntimeError("Evaluated Grade settings changed during frame preflight")
        node_ids = current_signatures.keys()
        relevant = [failure for failed_nodes, failure in failures
                    if any(node.as_pointer() in node_ids for node in failed_nodes)]
        if relevant:
            raise relevant[-1]
        # A single render lease spans many frame handlers. They can replace
        # a native reader or selector without changing any Grade metadata.
        ready, error = _animation_outputs_current(
            current_nodes, current_signatures, validate_graph=True)
        if error is not None:
            raise RuntimeError(error)
        _require_render_preflight(gate, ticket)
        _bake.require_contained(current_nodes)
        gate.publish_render_preflight(
            ticket, scene_identity=scene.as_pointer(), frame=scene.frame_current,
            subframe=float(scene.frame_subframe).hex(), signature=signature,
            published_signature=current_signature,
            inventory_complete=initial.complete and final.complete, bindings_verified=ready,
        )


def _revoke_render_output(gate, ticket):
    generation = _lifecycle.generation

    def current():
        return (generation == _lifecycle.generation and not _lifecycle.changing
                and _grade_resources is not None
                and _grade_resources.gate is gate and gate.render_failure_current(ticket))

    if not current():
        return
    scene = next((candidate for candidate in bpy.data.scenes
                  if candidate.as_pointer() == ticket.state.scene_identity), None)
    if scene is None:
        raise RuntimeError("Failed render scene is no longer available")

    def inventory():
        return _scene_inventory(
            scene, compositor_mode="render",
            known=(record["node"] for record in tuple(_node_stores.values())))

    error = RuntimeError(ticket.state.error or "Render preflight failed")
    try:
        _protect_grade_outputs(inventory, current, error, during_reset=_lifecycle.reset_pending)
    except Exception:
        if current() and not _lifecycle.reset_pending:
            # After wakeup only fresh demand may act, never the failed ticket.
            _observe_evaluated_frame(scene)
        raise


def _fail_render_preflight(gate, ticket, error=None):
    if error is not None:
        gate.fail_render_preflight(ticket, error)
    try:
        gate.reconcile_render_failure(ticket, _revoke_render_output)
    except Exception as failure:
        print("Perceptual Grade could not install render failure output:", failure)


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
    if _grade_resources is None:
        return
    if _grade_resources.gate.has_render_preflight and not _scheduler.has(_RENDER_TASK):
        _scheduler.submit(_RENDER_TASK, "render", _advance_render_preflight)
    if _deferred_outputs and not _lifecycle.reset_pending and not _scheduler.has(_OUTPUT_TASK):
        _scheduler.submit(_OUTPUT_TASK, "output_retry", _advance_outputs)
    if _deferred_fallbacks and not _lifecycle.reset_pending and not _scheduler.has(_FALLBACK_TASK):
        _scheduler.submit(_FALLBACK_TASK, "lifecycle", _advance_fallbacks)
    runtime = _preparation_runtime
    if (runtime is not None and runtime.pending_failure is not None
            and not _lifecycle.reset_pending and not _scheduler.has(_PREPARATION_FAILURE_TASK)):
        _scheduler.submit(_PREPARATION_FAILURE_TASK, "lifecycle",
                          partial(_deliver_preparation_failure, runtime))
    preparation_polling.observe_orphaned_work(_preparation_runtime, _scheduler)
    if _scheduler.phase != "ready":
        return
    if _reader_demand.phase == "pending" and not _scheduler.has(_READER_TASK):
        _scheduler.submit(_READER_TASK, "frame", _advance_reader_reconciliation)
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
        with _grade_resources.gate.callback():
            _grade_resources.gate.evaluation_started("render", scene.as_pointer())


@persistent
def _render_finished(scene, *_args):
    if _grade_resources is not None:
        with _grade_resources.gate.callback():
            _grade_resources.gate.evaluation_finished("render", scene.as_pointer())


@persistent
def _render_cancelled(scene, *_args):
    if _grade_resources is not None:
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
    _bake.require_contained()
    # Persist queued source invalidations before Blender serializes the file. This is
    # deliberately metadata-only and includes nodes with Use Bake disabled.
    if _grade_resources is not None:
        _bake.flush_source_invalidations()
    # Pixels are derived from authoritative settings. Save committed buffers;
    # file-load reconciliation repairs any saved preview against those settings.
    for image in bpy.data.images:
        pack_image_for_save(image, generated=image.get(PARAMETER_IMAGE) == PARAMETER_SCHEMA,
                            pack=_pack_grade_parameters)


def _drain_preparations(nodes=None):
    """Explicit synchronous bridge for quiescent, main-thread callers."""
    if _grade_resources is None:
        raise RuntimeError("Grade resources are unavailable")
    with _grade_resources.gate.commit():
        return _drain_preparations_in_scope(nodes=nodes)


def _drain_preparations_in_scope(nodes=None, *, defer_failure_mutations=False,
                                 recovery=None, check_render=None):
    if not _lifecycle.admits(recovery):
        raise PublicationDeferred("Grade lifecycle reconciliation is pending")
    if _preparation_runtime is None:
        raise RuntimeError("Grade preparation is unavailable")
    failures = []
    if nodes is None:
        records = tuple(_node_stores.values())
    else:
        records = []
        for node in nodes:
            pointer = node.as_pointer()
            if not _lifecycle.admits(recovery, pointer):
                raise PublicationDeferred("Grade is outside the current recovery scope")
            record = _node_stores.get(pointer)
            if record is None:
                error = RuntimeError("Grade has no preparation record")
                failures.append(((node,), error))
                if not defer_failure_mutations:
                    failures.extend(_block_nodes((node,), error, recovery=recovery))
                continue
            records.append(record)
    sources = {record["source"] for record in records
               if record.get("source") is not None}
    # The async barrier waits only for preparation, never for Blender mutation.
    try:
        for source in sources:
            _start_scheduled_preparation(source)
        _queue_preparation_completions(_preparation_runtime.wait(
            sources, preempt=defer_failure_mutations))
        # Waiting released the GIL. Preserve the receipts for a successor,
        # but never mutate its output under the old render's authority.
        if check_render is not None:
            check_render()
        failures.extend(_publish_pending_preparations(
            drain=True, sources=sources, recovery=recovery))
    except Exception as error:
        failed_nodes = tuple(record["node"] for record in records)
        if _preparation_runtime.failure is not None:
            error = _preparation_runtime.failure
            _ensure_timer()
        failures.append((failed_nodes, error))
        if not defer_failure_mutations:
            # Blender need not abort a render when a handler raises. Revoke
            # output before returning to the host.
            failures.extend(_block_nodes(failed_nodes, error, recovery=recovery))
    if check_render is not None:
        check_render()
    for record in records:
        state = record["state"]
        node = record["node"]
        if _node_stores.get(node.as_pointer()) is not record:
            failures.append(((node,), RuntimeError("Grade preparation record was replaced")))
            continue
        if (not node_policy.output_allowed(state) or not _output_bound(node)
                or not _kernel_is_current(node, state, validate_graph=False)):
            error = RuntimeError(
                state.error or "Grade did not become current for rendering")
            failures.append(((node,), error))
            if not defer_failure_mutations:
                errors = _dispatch(node, node_policy.Event(
                    "installation_result", state.desired_signature, str(error)),
                    recovery=recovery)
                failures.extend(((node,), failure) for failure in errors)
    return tuple(failures)


@persistent
def _depsgraph_update_post(_scene, _depsgraph=None):
    from ..vectorscope.policy import invalidation as scope_invalidation

    global _last_working_space
    if _lifecycle.reset_pending:
        return
    # Bake and Gizmo share the evaluated geometry classification. A plain
    # Mesh's Object can also be tagged by harmless material/selector changes.
    changed_ids = []
    scope_ids = []
    scope_geometry = set()
    batch_complete = True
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
                    if identifier is None:
                        batch_complete = False
                        continue
                    include_scope = isinstance(identifier, scope_types)
                    evaluated_geometry = False
                    if isinstance(identifier, bpy.types.Image):
                        changed_ids.append(identifier)
                    elif isinstance(identifier, bpy.types.Object):
                        transform = getattr(update, "is_updated_transform", None)
                        geometry = getattr(update, "is_updated_geometry", None)
                        simple_mesh = (identifier.type == "MESH" and not identifier.modifiers
                                       and identifier.data is not None
                                       and getattr(identifier.data, "shape_keys", None) is None
                                       and identifier.mode != "EDIT")
                        change = scope_invalidation.object_update(transform, geometry, simple_mesh)
                        include_scope = change is not None
                        evaluated_geometry = change == "geometry"
                        if include_scope:
                            changed_ids.append(identifier)
                    elif isinstance(identifier, bpy.types.Mesh):
                        geometry = getattr(update, "is_updated_geometry", None)
                        if geometry is None or geometry:
                            changed_ids.append(identifier)
                        include_scope = geometry is None or bool(geometry)
                    if include_scope:
                        original = getattr(identifier, "original", None)
                        source = identifier if original is None else original
                        scope_ids.append(source)
                        if evaluated_geometry:
                            scope_geometry.add(int(source.as_pointer()))
                except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
                    # Depsgraph wrappers can become invalid during iteration.
                    # Preserve independent observations from the rest of the batch.
                    batch_complete = False
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            # An iterator failure must not discard notifications already read.
            batch_complete = False
    if (changed_ids or not batch_complete) and not _restoring_capture_sources:
        _bake.mark_sources(changed_ids, complete=batch_complete)
    if (scope_ids or not batch_complete) and not _restoring_capture_sources:
        vectorscope_ui.invalidate(_scene, scope_ids, complete=batch_complete,
                                  geometry_pointers=scope_geometry)
    try:
        working_space = _working_space()
    except Exception as error:
        _last_working_space = None
        _block_nodes(_grade_inventory().nodes, error)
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
        if not _frame_evaluations:
            vectorscope_ui.linear_changed(holder)
        _grade_changed(holder)
        return

    if _is_per_node_grade_node(holder):
        if not _frame_evaluations:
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
        if not _frame_evaluations:
            vectorscope_ui.tone_changed(holder)
        _grade_changed(holder)
        return
    if _is_per_node_grade_node(holder):
        if not _frame_evaluations:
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
        if not _frame_evaluations:
            vectorscope_ui.appearance_changed(holder)
        _grade_changed(holder)
        return
    if _is_per_node_grade_node(holder):
        if not _frame_evaluations:
            vectorscope_ui.appearance_changed(holder)
        _per_node_grade_changed(holder)
        return
    if _is_shared_grade_node(holder) and holder.pg_grade is None:
        _reset_grade_controls(settings)


def _per_node_grade_changed(node):
    if _frame_evaluations:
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
        if _frame_evaluations:
            return
        input_ev = _tone_input_ev(settings)
        value = float(np.float32(clamp_tone_anchor(input_ev, index, input_ev[index])))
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
    if _inspection_requested(node):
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


def _float_setting(message_id, default, minimum, maximum, precision, update,
                   *, animatable, description_id=None, channel=None, **kwargs):
    options = {"ANIMATABLE"} if animatable else set()
    if animatable:
        update = _authoring_callback(channel or message_id.removeprefix("property."), update)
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
        "pg_working_white": StringProperty(
            name=localization.native("label.working_white"),
            description=localization.native("tooltip.working_white"),
            translation_context=localization.CONTEXT, options={"SKIP_SAVE"},
            get=lambda _settings: localization.tr("label.working_white"),
        ),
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


def _tone_setting_properties(*, animatable):
    fields = {
        name: _float_setting(
            "property." + name, TONE_DEFAULTS[name], *TONE_LIMITS[index],
            3 if index < 2 else 2,
            _tone_anchor_changed(index), animatable=animatable,
        )
        for index, name in enumerate(TONE_LEVEL_FIELDS)
    }
    for name, limits in TONE_SHAPE_LIMITS.items():
        fields[name] = _float_setting(
            "property." + name, TONE_DEFAULTS[name], *limits, 3,
            _tone_changed, animatable=animatable,
        )
    return fields


def _grade_setting_properties(*, animatable):
    fields = {}
    fields["warp_neutral_protection"] = _float_setting(
        "property.warp_neutral_protection", Warp6Settings.neutral_protection,
        *MODEL_LIMITS["warp_neutral_protection"], 3, _grade_settings_changed, animatable=animatable, step=1,
    )
    for tone in range(5):
        for axis in ("a", "b"):
            name = f"toning_{axis}_{tone}"
            fields[name] = _float_setting(
                "property.toning_" + axis, 0.0, -100.0, 100.0, 1,
                _grade_settings_changed, animatable=animatable, step=10, channel=name,
            )
    for field, (minimum, maximum) in FIELD_RANGES.items():
        for anchor in range(6):
            name = f"warp_{field}_{anchor}"
            callbacks = ({"update": _grade_settings_changed} if field == "exposure_stops"
                         else _warp_authoring_transform(field, anchor))
            if animatable:
                callbacks["update"] = _authoring_callback(name, callbacks["update"])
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
        fields[name] = _float_setting(
            "property." + name, getattr(defaults, name), minimum, maximum, 3,
            _grade_settings_changed, animatable=animatable,
        )
    return fields


def _output_properties():
    fields = {
        name: BoolProperty(
            name=localization.native("property." + name),
            translation_context=localization.CONTEXT,
            description=localization.native("tooltip." + name),
            default=OUTPUT_DEFAULTS[name], update=_output_changed, options=set(),
        )
        for name in ("compression_enabled", "clip_negative")
    }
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


def _draw_stack_node(node, context, layout, *, sidebar=False):
    layout.context_pointer_set("pg_stack_node", node)
    header = layout.row(align=True)
    header.prop(node, "pg_stack_backend")
    if not sidebar:
        vectorscope_ui.draw_toggle(header, context, node)
    for index, entry in enumerate(node.pg_stack_entries):
        # Let the native ID name own all available width on the first line.
        item = layout.column(align=True)
        item.template_ID(entry, "grade")
        row = item.row(align=True)
        row.prop(entry, "enabled", text="", icon="HIDE_OFF" if entry.enabled else "HIDE_ON",
                 toggle=True)
        row.prop(entry, "direction", text="")
        op = row.operator(PG_OT_new_stack_grade.bl_idname, text="", icon="ADD")
        op.index = index
        active = node.pg_active_index == index
        op = row.operator(PG_OT_stack_action.bl_idname, text="", depress=active,
                          icon="RADIOBUT_ON" if active else "RADIOBUT_OFF")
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


def _draw_linear_settings(node, layout):
    owner = _tone_owner_for_node(node)
    if _is_stack_node(node):
        if owner is None:
            return
        layout.separator()
        layout.label(text=owner.name, icon="COLOR")
    settings = _linear_controls(owner if owner is not None else node)
    column = layout.column()
    column.enabled = owner is not None
    column.prop(settings, "exposure", slider=True)
    row = column.row(align=True)
    row.prop(settings, "source_x")
    row.prop(settings, "source_y")
    if not _is_stack_node(node):
        column.operator(PG_OT_match_white.bl_idname, icon="COLOR")
    layout.prop(settings, "pg_working_white", text="", icon="INFO", emboss=False)
    layout.separator()
    column = layout.column()
    column.enabled = owner is not None
    for field in _LINEAR_FIELDS[3:]:
        column.prop(settings, field, slider=True)


def _draw_tone_settings(node, layout):
    is_stack = _is_stack_node(node)
    layout.context_pointer_set("pg_stack_node" if is_stack else "pg_node", node)
    owner = _tone_owner_for_node(node)
    if is_stack and owner is None:
        return
    settings = _tone_controls(owner if owner is not None else node)
    column = layout.column()
    column.enabled = owner is not None
    for field in TONE_SLIDER_ORDER:
        column.prop(settings, field, slider=True)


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
        for anchor, hue in enumerate(HUES):
            label = localization.tr("hue." + hue)
            if field.startswith("midpoint_"):
                label += "–" + localization.tr("hue." + HUES[(anchor + 1) % 6])
            grid.prop(settings, f"warp_{field}_{anchor}", text=label, slider=True)


def _draw_toning_settings(node, layout):
    settings, column = _grade_settings_panel(node, layout)
    if column is None:
        return
    for tone, tone_name in enumerate(_TONING_TONES):
        box = column.box()
        box.label(text=localization.tr("tone." + tone_name))
        row = box.row(align=True)
        row.prop(settings, f"toning_a_{tone}", text="a", slider=True)
        row.prop(settings, f"toning_b_{tone}", text="b", slider=True)


def _draw_appearance_settings(node, layout):
    settings, column = _grade_settings_panel(node, layout)
    if column is None:
        return
    for name in _APPEARANCE_FIELDS:
        column.prop(settings, name, slider=True)


def _draw_output_settings(node, layout):
    settings, column = node, layout.column()
    column.label(text=_working_space(), translate=False)
    column.prop(settings, "compression_enabled")
    controls = column.column(align=True)
    controls.enabled = settings.compression_enabled
    for name in OUTPUT_LIMITS:
        controls.prop(settings, name, slider=True)
    column.prop(settings, "clip_negative")


def _grade_publication_gate():
    return None if _grade_resources is None else _grade_resources.gate


_bake = bake_controller.BakeController(
    bpy,
    gate=_grade_publication_gate,
    nodes=_all_grade_nodes,
    reader_inventory=_grade_inventory,
    prepare_kernels=_prepare_bake_kernels,
    verify_kernels=_verify_bake_kernels,
    verify_blocked=_error_output_installed,
    verify_reader=_effective_output_bound,
    lifecycle_generation=lambda: _lifecycle.generation,
    wrapper=_bake_wrapper,
    ensure_wrapper=_ensure_bake_wrapper,
    synchronize_output=_synchronize_bake_output,
    live_error=_bake_live_error,
    fail_output=_fail_bake_output,
    block_nodes=_block_bake_readers,
    timer_callback=_bake_tick,
    redraw=_redraw_node_editors,
)


def _bake_image_poll(node, image):
    return _bake.image_poll(node, image)


def _bake_image_changed(node, context):
    _bake.image_changed(node, context)


def _bake_use_changed(node, context):
    if node.as_pointer() not in _bake.mode_updates and _inspection_requested(node):
        _set_inspection(node)
    _bake.use_changed(node, context)
    vectorscope_ui.appearance_changed(node)


def _bake_dimension_changed(node, context):
    _bake.dimension_changed(node, context)


class PGShaderGradeStack(bpy.types.ShaderNodeCustomGroup):
    bl_idname = "PGShaderGradeStack"
    bl_label = localization.native("node.stack.title")
    bl_translation_context = localization.CONTEXT
    bl_width_default = 400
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
    bl_width_default = 400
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
    bl_width_default = 320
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
        row = layout.row(align=True)
        row.template_ID(self, "pg_grade", new=PG_OT_new_grade.bl_idname,
                        unlink=PG_OT_unlink_grade.bl_idname)
        vectorscope_ui.draw_toggle(row, context, self)
        _draw_node_status(self, layout)
        _draw_bake_controls(self, context, layout)

    def draw_buttons_ext(self, context, layout):
        self.draw_buttons(context, layout)

    def free(self):
        _dispose_node(self)


class PGCompositorGrade(bpy.types.CompositorNodeCustomGroup):
    bl_idname = "PGCompositorGrade"
    bl_width_default = 320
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
        row = layout.row(align=True)
        row.template_ID(self, "pg_grade", new=PG_OT_new_grade.bl_idname,
                        unlink=PG_OT_unlink_grade.bl_idname)
        vectorscope_ui.draw_toggle(row, context, self)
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
    bl_width_default = 320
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

    def draw_buttons(self, context, layout):
        row = layout.row()
        row.alignment = "RIGHT"
        vectorscope_ui.draw_toggle(row, context, self)
        _draw_node_status(self, layout)

    def draw_buttons_ext(self, context, layout):
        self.draw_buttons(context, layout)

    def free(self):
        _dispose_node(self)


class PGCompositorGradePerNode(bpy.types.CompositorNodeCustomGroup):
    bl_idname = "PGCompositorGradePerNode"
    bl_label = localization.native("node.grade.per_node_title")
    bl_translation_context = localization.CONTEXT
    bl_width_default = 320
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

    def draw_buttons(self, context, layout):
        row = layout.row()
        row.alignment = "RIGHT"
        vectorscope_ui.draw_toggle(row, context, self)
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
    cancel_request: StringProperty(options={"SKIP_SAVE", "HIDDEN"})

    @classmethod
    def description(cls, _context, properties):
        message = ("action.cancel_bake_description" if properties.is_property_set("cancel_request")
                   else "action.bake_description")
        return localization.tr(message, locale=localization.tooltip_language())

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
            request_id = getattr(self, "cancel_request", None) or None
            if request_id is not None:
                if not _bake.cancel(node, request_id):
                    return {"CANCELLED"}
            else:
                if _bake.busy(node):
                    return {"CANCELLED"}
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


class PG_OT_reset_section(bpy.types.Operator):
    bl_idname = "perceptual_grade.reset_section"
    bl_label = localization.native("operator.reset_section")
    bl_translation_context = localization.CONTEXT
    bl_options = {"INTERNAL", "UNDO"}

    section: EnumProperty(
        items=tuple((stage, localization.native("panel." + stage.lower()), "") for stage in _SECTIONS),
        translation_context=localization.CONTEXT, options={"SKIP_SAVE"},
    )

    @classmethod
    def description(cls, _context, properties):
        return localization.tr("action.reset_" + properties.section.lower() + "_description",
                               locale=localization.tooltip_language())

    def execute(self, context):
        node = scope_editor.selected(context.space_data)
        if (node is None or context.window is None
                or node != getattr(context, "pg_reset_node", node)):
            return {"CANCELLED"}
        if not _reset_controls(context.window.as_pointer(), node, self.section):
            return {"CANCELLED"}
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


def _scene_inventory(scene, *, compositor_mode=None, known=()):
    generation = _lifecycle.generation
    observed = grade_inventory.scene_inventory(
        scene, _is_output_node, compositor_mode=compositor_mode, known=known)
    if generation != _lifecycle.generation:
        return grade_inventory.Inventory((), (PublicationDeferred("Grade inventory superseded"),))
    return observed


def _scene_grade_nodes(scene, *, compositor_mode=None):
    return _scene_inventory(scene, compositor_mode=compositor_mode).require()


def _animation_snapshot(scene, *, inventory=None):
    if inventory is None:
        inventory = _scene_inventory(scene, compositor_mode="render")
    nodes = inventory.require()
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


def _animation_outputs_current(nodes, signatures, *, validate_graph=True, require_normal=True):
    for node in nodes:
        pointer = node.as_pointer()
        signature = signatures.get(pointer)
        record = _node_stores.get(pointer)
        if record is None:
            return False, None
        state = record["state"]
        if state.error is not None:
            return False, state.error
        if not node_policy.output_allowed(state):
            return False, None
        status = delivery_policy.reader_status(
            signature, state.desired_signature, state.applied_signature, state.applied_quality,
            _effective_output_bound(node, require_normal=require_normal), _output_bound(node),
            _kernel_is_current(node, state, validate_graph=validate_graph),
        )
        if status == "pending":
            return False, None
        if status == "branch_error":
            return False, "Effective Grade output does not match the selected branch"
        if status == "kernel_error":
            return False, "Installed Grade kernel does not match the evaluated frame"
    return True, None


def _sidebar_poll(_cls, context):
    return scope_editor.selected(context.space_data) is not None


def _draw_section_reset(self, context):
    node = scope_editor.selected(context.space_data)
    if node is None:
        return
    row = self.layout.row(align=True)
    row.context_pointer_set("pg_reset_node", node)
    row.enabled = self.section == "OUTPUT" or _tone_owner_for_node(node) is not None
    row.operator(PG_OT_reset_section.bl_idname, text="", icon="LOOP_BACK",
                 emboss=False).section = self.section


class PG_PT_gizmo(bpy.types.Panel):
    bl_idname = "PG_PT_gizmo"
    bl_label = localization.native("label.gizmo")
    bl_translation_context = localization.CONTEXT
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_options = {"HIDE_HEADER"}
    bl_order = 0

    poll = classmethod(_sidebar_poll)

    def draw(self, context):
        vectorscope_ui.draw_toggle(self.layout, context)


class PG_PT_linear(bpy.types.Panel):
    bl_idname = "PG_PT_linear"
    bl_label = localization.native("panel.linear")
    bl_translation_context = localization.CONTEXT
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_order = 1

    section = "LINEAR"
    poll = classmethod(_sidebar_poll)
    draw_header_preset = _draw_section_reset

    def draw(self, context):
        node = scope_editor.selected(context.space_data)
        if node is None:
            return
        if _is_stack_node(node):
            _draw_stack_node(node, context, self.layout, sidebar=True)
        _draw_linear_settings(node, self.layout)


class PG_PT_tone(bpy.types.Panel):
    bl_idname = "PG_PT_tone"
    bl_label = localization.native("panel.tone")
    bl_translation_context = localization.CONTEXT
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_order = 3

    section = "TONE"
    poll = classmethod(_sidebar_poll)
    draw_header_preset = _draw_section_reset

    def draw(self, context):
        node = scope_editor.selected(context.space_data)
        if node is None:
            return
        _draw_tone_settings(node, self.layout)


class PG_PT_warp(bpy.types.Panel):
    bl_idname = "PG_PT_warp"
    bl_label = localization.native("panel.warp")
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_translation_context = localization.CONTEXT
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 2

    section = "WARP"
    poll = classmethod(_sidebar_poll)
    draw_header_preset = _draw_section_reset

    def draw(self, context):
        node = scope_editor.selected(context.space_data)
        if node is None:
            return
        _draw_warp_settings(node, self.layout)


class PG_PT_toning(bpy.types.Panel):
    bl_idname = "PG_PT_toning"
    bl_label = localization.native("panel.toning")
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_translation_context = localization.CONTEXT
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 4

    section = "TONING"
    poll = classmethod(_sidebar_poll)
    draw_header_preset = _draw_section_reset

    def draw(self, context):
        node = scope_editor.selected(context.space_data)
        if node is None:
            return
        _draw_toning_settings(node, self.layout)


class PG_PT_appearance(bpy.types.Panel):
    bl_idname = "PG_PT_appearance"
    bl_label = localization.native("panel.appearance")
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_translation_context = localization.CONTEXT
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 5

    section = "APPEARANCE"
    poll = classmethod(_sidebar_poll)
    draw_header_preset = _draw_section_reset

    def draw(self, context):
        node = scope_editor.selected(context.space_data)
        if node is None:
            return
        _draw_appearance_settings(node, self.layout)


class PG_PT_output(bpy.types.Panel):
    bl_idname = "PG_PT_output"
    bl_label = localization.native("panel.output")
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = localization.native("panel.category")
    bl_translation_context = localization.CONTEXT
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 6

    section = "OUTPUT"
    poll = classmethod(_sidebar_poll)
    draw_header_preset = _draw_section_reset

    def draw(self, context):
        node = scope_editor.selected(context.space_data)
        if node is None:
            return
        _draw_output_settings(node, self.layout)


def _conversion_values(owner):
    if owner is None:
        defaults = _LINEAR_DEFAULTS | TONE_DEFAULTS | _GRADE_DEFAULTS
        return {name: float(np.float32(value)) for name, value in defaults.items()}
    return {
        name: getattr(controls, name)
        for controls, fields in ((_linear_controls(owner), _LINEAR_FIELDS),
                                 (_tone_controls(owner), _TONE_FIELDS),
                                 (_grade_controls(owner), _GRADE_FIELDS))
        for name in fields
    }


def _conversion_connections_match(node, snapshot):
    actual = _kernel_snapshot(node)
    # Blender may enumerate ordinary links in a different order. Multi-input
    # order is significant and is captured separately in the snapshot.
    def links(graph):
        def key(socket):
            return socket if isinstance(socket, str) else socket.as_pointer()

        return {(key(source), key(target), muted)
                for source, target, muted in graph["links"]}

    return (actual["values"] == snapshot["values"]
            and len(actual["links"]) == len(snapshot["links"])
            and links(actual) == links(snapshot)
            and actual["multi_input_groups"] == snapshot["multi_input_groups"])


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
    values = _conversion_values(owner)
    output = {field: getattr(node, field) for field in _OUTPUT_FIELDS}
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
        if (key.startswith(("_perceptual_grade", "_pg_bake_"))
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

    def verify_replacement(*, migrated):
        record = _node_stores.get(replacement.as_pointer())
        signature = _settings_signature_for(replacement)
        destination = replacement.pg_grade if target_kind == "DATABLOCK" else replacement
        return {
            "settings_match": (
                not _lifecycle.reset_pending and tree.is_editable
                and replacement.name == name and tree.nodes.get(name) == replacement
                and (target_kind != "DATABLOCK" or destination == grade)
                and (not _is_shared_grade_node(node) or node.pg_grade == owner)
                and _conversion_values(owner) == values
                and _conversion_values(destination) == values
            ),
            "kernel_current": (
                record is not None and record["node"] == replacement
                and node_policy.output_allowed(record["state"])
                and record["state"].desired_signature == signature
                and _kernel_is_current(replacement, record["state"])
            ),
            "output_bound": (
                all(getattr(node, field) == value == getattr(replacement, field)
                    for field, value in output.items())
                and _output_bound(replacement)
            ),
            "connections_match": _conversion_connections_match(replacement, conversion_snapshot),
            "animation_matches": animation.matches(migrated=migrated),
        }

    def stage():
        nonlocal replacement, replacement_temporary_name, grade, animation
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
        return verify_replacement(migrated=False)

    def migrate():
        animation.remove_grade_drivers()
        return verify_replacement(migrated=True)

    def restore():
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
        try:
            _restore_node_connections(node, snapshot)
            tree.nodes.active = active
        except Exception as rollback_error:
            rollback_errors.append(rollback_error)
        if rollback_errors:
            raise ExceptionGroup("Grade conversion rollback failed", rollback_errors)
        return {"restored": (
            node.name == name and tree.nodes.get(name) == node and tree.nodes.active == active
            and _conversion_connections_match(node, snapshot)
        )}

    def release(_errors):
        failures = []
        if replacement is not None:
            try:
                tree.nodes.remove(replacement)
            except Exception as error:
                failures.append(error)
        if animation is not None:
            failures.extend(animation.release_rollback())
        if grade is not None and grade.users == 0:
            bpy.data.node_groups.remove(grade)
        return failures

    def commit(errors):
        failures = []
        if errors or source_pointer in _node_stores:
            failures.extend(_finalize_conversion_source(
                source_pointer, snapshot["kernel"], source_record,
            ))
        failures.extend(animation.commit())
        return failures

    def block(errors):
        # Keep both owners and all backups available for manual recovery.
        # The original node wrapper may already have been invalidated.
        pointers = {source_pointer}
        if replacement is not None:
            pointers.add(replacement.as_pointer())
        survivors = tuple(item for item in tree.nodes if item.as_pointer() in pointers)
        return tuple(error for _, error in _block_nodes(survivors, errors[-1]))

    run_conversion({
        "stage": stage,
        "migrate": migrate,
        "remove": lambda: _remove_conversion_source(tree, node),
        "restore": restore,
        "release": release,
        "commit": commit,
        "block": block,
    }, lambda: _conversion_source_present(tree, source_pointer))
    return replacement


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


def bake_controller_handle():
    return _bake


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
        observe_work=observe_scheduled_work,
    ), begin=_begin_gizmo_gesture, edit=_edit_gizmo_gesture,
        finish=_end_color_gesture, cancel=_cancel_color_gesture,
        linear_settings=_scope_linear_settings, tone_settings=_scope_tone_settings,
        appearance_settings=_scope_appearance_settings,
        warp_settings=_scope_warp_settings, warp_origin=_scope_warp_origin,
        toning_settings=_scope_toning_settings,
        output_settings=_scope_output_settings, toggle_output=_toggle_output,
        reset_page=_reset_gizmo_page,
        end_inspection=_end_inspection,
        timer_router=_host_callbacks,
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
    if _lifecycle.changing or _lifecycle.reset_pending or _frame_evaluations:
        return False
    if not grades:
        return True
    signatures = {node.as_pointer(): _settings_signature_for(node) for node in grades}
    if any(signature is None for signature in signatures.values()):
        raise RuntimeError("Could not read evaluated upstream Grade settings")
    current, error = _animation_outputs_current(grades, signatures, require_normal=False)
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
        PG_OT_reset_section,
        PG_OT_add_grade,
        PG_OT_convert_grade,
        PG_OT_add_stack,
        PG_OT_stack_action,
        PG_OT_new_stack_grade,
        PG_OT_gesture_router,
        PG_PT_gizmo,
        PG_PT_linear,
        PG_PT_warp,
        PG_PT_tone,
        PG_PT_toning,
        PG_PT_appearance,
        PG_PT_output,
    )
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
        (bpy.types.NODE_HT_header, _draw_preview_clock),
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
        _unregister_timer(_deferred_gesture_tick)
    except Exception as exc:
        errors.append(exc)
    try:
        _unregister_timer(_retry_inspections)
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
        else:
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
