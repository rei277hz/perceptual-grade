"""Blender registration and editor lifetime for the Gizmo."""

from contextlib import contextmanager
from functools import partial
import logging
import threading

import bpy

from ... import localization
from ...runtime.publication import PublicationDeferred
from . import display, editor, output_geometry
from .interaction import GestureCallbacks, Interaction


_INTERVAL = 1 / 60
_LOG = logging.getLogger(__name__)
_editors = {}
_last_view = {}
_runtime = None
_interaction = None
_timer_router = None
_draw_handle = None
_shutting_down = False
_pending_redraws = set()
_redraw_lock = threading.Lock()


class PG_OT_toggle_vectorscope(bpy.types.Operator):
    bl_idname = "perceptual_grade.toggle_vectorscope"
    bl_label = localization.native("label.gizmo")
    bl_description = localization.native("tooltip.toggle_gizmo")
    bl_translation_context = localization.CONTEXT
    bl_options = {"INTERNAL"}

    # A click on an inactive node can activate it before Blender executes
    # the button. Preserve the action shown on that button at draw time.
    show_node: bpy.props.BoolProperty(options={"SKIP_SAVE", "HIDDEN"})

    @classmethod
    def poll(cls, context):
        return not _shutting_down and editor.is_node_editor(context) and (
            editor.key(context.window, context.area) in _editors
            or getattr(context, "pg_gizmo_node", None) is not None
            or editor.selected(context.space_data) is not None)

    def execute(self, context):
        key = editor.key(context.window, context.area)
        show = key not in _editors
        if self.properties.is_property_set("show_node"):
            node = getattr(context, "pg_gizmo_node", None)
            tree = context.space_data.edit_tree
            if (node is None or tree is None or node.id_data != tree
                    or tree.nodes.get(node.name) != node):
                return {"CANCELLED"}
            show = self.show_node
            if show:
                if key in _editors:
                    _release(key)
                node.select = True
                tree.nodes.active = node
            elif node != editor.selected(context.space_data):
                return {"CANCELLED"}
        if not show:
            _close(key)
        else:
            _editors.setdefault(key, editor.Preferences())
            _runtime.focus(key)
            _ensure_timer()
        context.area.tag_redraw()
        return {"FINISHED"}


def draw_toggle(layout, context, node=None):
    if not editor.is_node_editor(context):
        return
    enabled = editor.key(context.window, context.area) in _editors
    if node is None:
        layout.operator(PG_OT_toggle_vectorscope.bl_idname, depress=enabled, icon="GREASEPENCIL")
        return
    button = layout.row(align=True)
    button.context_pointer_set("pg_gizmo_node", node)
    active = enabled and node == editor.selected(context.space_data)
    op = button.operator(PG_OT_toggle_vectorscope.bl_idname, text="", depress=active,
                         icon="GREASEPENCIL")
    op.show_node = not active


def remember_viewport(window, x, y):
    if (_shutting_down or window is None or window.screen is None
            or not callable(getattr(window, "as_pointer", None))):
        return
    for area in window.screen.areas:
        if area.type != "VIEW_3D":
            continue
        for region in editor.view_regions(area):
            if (region.x <= x < region.x + region.width
                    and region.y <= y < region.y + region.height):
                _last_view[window.as_pointer()] = area.as_pointer(), region.as_pointer()
                return


def _matrix(value):
    return tuple(tuple(float(item) for item in row) for row in value)


def _viewport_target(window):
    if window is None or window.screen is None:
        return None
    views = tuple((area, region, index)
                  for area in window.screen.areas if area.type == "VIEW_3D"
                  for index, region in enumerate(editor.view_regions(area)))
    if not views:
        return None
    remembered = _last_view.get(window.as_pointer())
    selected = next((item for item in views
                     if (item[0].as_pointer(), item[1].as_pointer()) == remembered), None)
    if selected is None:
        selected = max(views, key=lambda item: item[1].width * item[1].height)
    return selected


def shader_selected():
    """Look for an eligible editor without resolving a route or reading pixels."""
    manager = bpy.context.window_manager
    for window in (() if manager is None else manager.windows):
        if window.screen is None or window.screen.is_animation_playing:
            continue
        for area in window.screen.areas:
            if area.type != "NODE_EDITOR":
                continue
            space = area.spaces.active
            if (space.tree_type == "ShaderNodeTree" and editor.selected(space) is not None
                    and _viewport_target(window) is not None):
                return True
    return False


def recording_viewport(window):
    selected = _viewport_target(window)
    return None if selected is None else selected[:2]


def _viewport_descriptor(window, context):
    selected = _viewport_target(window)
    if selected is None:
        return None
    area, region, index = selected
    space = area.spaces.active
    quadviews = tuple(space.region_quadviews)
    view = quadviews[index] if index < len(quadviews) else space.region_3d
    if view is None:
        return None
    scene = context.scene
    layer = context.view_layer
    return {
        "source": "viewport",
        "scene": scene.name,
        "frame": scene.frame_current,
        "frame_subframe": scene.frame_subframe,
        "view_layer": layer.name,
        "engine": scene.render.engine,
        "width": region.width,
        "height": region.height,
        "view_matrix": _matrix(view.view_matrix),
        "projection_matrix": _matrix(view.window_matrix),
        "clip_start": space.clip_start,
        "clip_end": space.clip_end,
        "perspective": view.view_perspective,
        "visible_objects": tuple(sorted(obj.name for obj in layer.objects
                                        if obj.visible_get(view_layer=layer, viewport=space))),
        "viewport": (area.as_pointer(), region.as_pointer()),
    }


def inspection_matches(key, node, identity):
    """Observe Blender directly. Selection can change between two UI ticks."""
    preferences = _editors.get(key)
    if preferences is None or preferences.stage != "OUTPUT" or _shutting_down:
        return False
    manager = bpy.context.window_manager
    for window in (() if manager is None else manager.windows):
        if window.as_pointer() != key[0] or window.screen is None:
            continue
        for area in window.screen.areas:
            if area.type == "NODE_EDITOR" and area.as_pointer() == key[1]:
                return (editor.selected(area.spaces.active) == node
                        and editor.inspection_identity(node) == identity)
    return False


def _change_stage(key, stage):
    preferences = _editors[key]
    if preferences.stage == "OUTPUT" and stage != "OUTPUT":
        _interaction.callbacks.end_inspection(key)
        preferences.inspection_binding = None
    preferences.stage = stage
    if stage != "TONE":
        _runtime.release_appearance(key)
        display.release(key, appearance_only=True)


def _release(key, *, closing=False):
    preferences = _editors.get(key)
    if preferences is not None and preferences.stage == "OUTPUT":
        _interaction.callbacks.end_inspection(key)
        preferences.inspection_binding = None
    _interaction.release(key)
    _runtime.release(key, closing=closing)
    display.release(key)


def _close(key):
    _release(key, closing=True)
    _editors.pop(key, None)


def _readout(key, node, scene):
    return _runtime.display_state(
        key, node, frame=editor.frame_key(scene), stage=_editors[key].stage,
    )


def display_state(context):
    """Return the runtime's readout for the selected Grade."""
    if _shutting_down or _runtime is None or not editor.is_node_editor(context):
        return None
    key = editor.key(context.window, context.area)
    node = editor.selected(context.space_data)
    if key not in _editors or node is None:
        return None
    return _readout(key, node, context.scene)


@contextmanager
def _capture_context(key, window, area, region):
    """Resolve the editor again when the scheduler actually acquires pixels."""
    if key not in _editors or _shutting_down or area.type != "NODE_EDITOR":
        raise PublicationDeferred("Gizmo editor is no longer active")
    with bpy.context.temp_override(window=window, area=area, region=region):
        context = bpy.context
        node = editor.selected(context.space_data)
        if node is None:
            raise PublicationDeferred("Gizmo selection changed before capture")
        affected_only = (_editors[key].stage == "OUTPUT"
                         and bool(_interaction.callbacks.output_settings(node)[2]))
        view = (_viewport_descriptor(window, context)
                if node.id_data.bl_idname == "ShaderNodeTree" else None)
        yield context, node, view, affected_only


def _observe(key, window, area, region, node):
    with bpy.context.temp_override(window=window, area=area, region=region):
        context = bpy.context
        stage = _editors[key].stage
        output = _interaction.callbacks.output_settings(node) if stage == "OUTPUT" else None
        _runtime.observe_editor(
            key, context, node, frame=editor.frame_key(context.scene),
            stage=stage, dragging=_interaction.dragging(key),
            held_ring=_interaction.held_ring(key, window, node) if stage == "WARP" else None,
            affected_only=output is not None and bool(output[2]),
            viewport_for=(lambda: _viewport_descriptor(window, context)
                          if node.id_data.bl_idname == "ShaderNodeTree" else None),
            capture_context=partial(_capture_context, key, window, area, region),
        )
        _interaction.reconcile(key, window, node)


def _display_changed(before, after):
    if before is None or after is None:
        return before is not after
    return (
        before.rgba is not after.rgba
        or before.tone_histogram is not after.tone_histogram
        or before.appearance is not after.appearance
        or before.status != after.status or before.error != after.error
        or before.appearance_status != after.appearance_status
        or before.appearance_error != after.appearance_error
        or before.warp is not after.warp
        or before.output is not after.output
    )


def _tick():
    if _runtime is None or _shutting_down:
        return None
    try:
        return _refresh_editors()
    except Exception:
        # Blender drops a timer that raises. Keep the next observation and
        # helper retirement turn available after a transient host failure.
        _LOG.exception("Gizmo editor observation failed")
        return _INTERVAL


def _refresh_editors():
    _tag_redraw(())
    observed = []
    drags = []
    manager = bpy.context.window_manager
    windows = () if manager is None else tuple(manager.windows)
    areas = {editor.key(window, area): (window, area)
             for window in windows if window.screen is not None
             for area in window.screen.areas if area.type == "NODE_EDITOR"}
    foreground = (bpy.context.window, bpy.context.area)
    if (foreground[0] is not None and foreground[1] is not None
            and editor.key(*foreground) in _editors):
        _runtime.focus(editor.key(*foreground))
    for key, preferences in tuple(_editors.items()):
        try:
            area_context = areas.get(key)
            if area_context is None:
                _release(key)
                _editors.pop(key, None)
                continue
            window, area = area_context
            region = next(iter(editor.view_regions(area)), None)
            node = editor.selected(area.spaces.active)
            if node is not None and region is not None and editor.layout(area, region, preferences):
                if preferences.stage == "OUTPUT":
                    identity = editor.inspection_identity(node)
                    if (preferences.inspection_binding is not None
                            and preferences.inspection_binding != identity):
                        _interaction.callbacks.end_inspection(key)
                    preferences.inspection_binding = identity
                previous = _readout(key, node, window.scene)
                _observe(key, window, area, region, node)
                observed.append((key, window, area, node, previous))
                if _interaction.dragging(key):
                    ticket = _runtime.demand(key)
                    if ticket is not None:
                        drags.append(ticket)
            elif _runtime.has_editor(key) or preferences.inspection_binding is not None:
                _release(key)
                area.tag_redraw()
        except Exception as error:
            _runtime.observation_failed(key, error)
            _LOG.warning("Could not observe Gizmo editor %s", key, exc_info=True)
    live_windows = {window.as_pointer() for window in windows}
    for key in _last_view.keys() - live_windows:
        del _last_view[key]
    _interaction.reconcile_windows(live_windows)
    active = _runtime.sync_work(offer_white=not drags)
    if drags:
        _runtime.dispatch_cached_drag(drags, _interaction.dragging)
    for key, window, area, node, previous in observed:
        current = _readout(key, node, window.scene)
        if _display_changed(previous, current):
            area.tag_redraw()
    return _INTERVAL if _editors or active else None


def _ensure_timer():
    if bpy.app.background:
        return
    if _timer_router is None:
        raise RuntimeError("Vectorscope timers require the application router")
    _timer_router.ensure_timer(
        "vectorscope", _tick, first_interval=0.0, persistent=True,
    )


def _draw():
    context = bpy.context
    region = context.region
    if (_shutting_down or not editor.is_node_editor(context)
            or region is None or region.type != "WINDOW"):
        return
    key = editor.key(context.window, context.area)
    preferences = _editors.get(key)
    node = editor.selected(context.space_data)
    if preferences is None or node is None:
        return
    box = editor.layout(context.area, region, preferences)
    if box is None:
        return
    callbacks = _interaction.callbacks
    output_only = editor.output_only(node)
    linear = None if output_only else callbacks.linear_settings(node)
    tone = callbacks.tone_settings(node) if not output_only and preferences.stage == "TONE" else None
    appearance = (callbacks.appearance_settings(node)
                  if not output_only and preferences.stage == "TONE" else None)
    warp = callbacks.warp_settings(node) if not output_only and preferences.stage == "WARP" else None
    toning = callbacks.toning_settings(node) if not output_only and preferences.stage == "WARP" else None
    output = callbacks.output_settings(node) if preferences.stage == "OUTPUT" else None
    active_control = None
    output_bin = None
    active_ring, ring_held = None, False
    if output is not None:
        active_control = _interaction.active_output_control(key, box, output)
        output_bin = output_geometry.histogram_bin(box["output_histogram"], _interaction.hover_point(key))
    elif appearance is not None:
        active_control = _interaction.active_tone_feedback(key, box, tone, appearance)
    elif warp is not None:
        active_ring, ring_held = _interaction.toning_feedback(key, context.window, node, box, warp, toning)
    state = _runtime.display_state(
        key, node, frame=editor.frame_key(context.scene), stage=preferences.stage,
        draw_drag=_interaction.dragging(key), held_ring=active_ring if ring_held else None,
    )
    display.draw(region, box, state, key, preferences.stage, linear, tone, appearance,
                 preferences.tone_anchor, active_control, warp, toning,
                 preferences.warp_anchor, preferences.warp_family,
                 active_ring=active_ring, ring_held=ring_held, output=output, output_only=output_only,
                 output_bin=output_bin)
    if (_runtime.timing is not None and state is not None and state.rgba is not None
            and state.status in {"updating", "current"}):
        _runtime.record_draw(key, state.rgba, current=state.status == "current")


def pointer_event(window, event):
    if _shutting_down or _interaction is None:
        return False
    consumed = _interaction.pointer_event(window, event)
    if (window is None or window.screen is None
            or not callable(getattr(window, "as_pointer", None))):
        return consumed
    x, y = getattr(event, "mouse_x", None), getattr(event, "mouse_y", None)
    if x is not None and y is not None:
        for area in window.screen.areas:
            key = editor.key(window, area)
            if (key in _editors and area.x <= x < area.x + area.width
                    and area.y <= y < area.y + area.height):
                _runtime.focus(key)
                break
    return consumed


def playback_begin(scene_pointer):
    if _runtime is not None and not _shutting_down:
        _tag_redraw(_runtime.playback_begin(scene_pointer))


def playback_end(scene_pointer):
    if _runtime is not None and not _shutting_down:
        keys = _runtime.playback_end(scene_pointer)
        if keys and threading.current_thread() is threading.main_thread():
            # Queue stopped-frame demand even if playback restarts before the
            # next editor timer. The scheduler still owns capture admission.
            manager = bpy.context.window_manager
            for window in manager.windows if manager is not None else ():
                if window.screen is None or window.scene.as_pointer() != scene_pointer:
                    continue
                for area in window.screen.areas:
                    key = editor.key(window, area)
                    if key not in keys or key not in _editors:
                        continue
                    node = editor.selected(area.spaces.active)
                    region = next(iter(editor.view_regions(area)), None)
                    if node is not None and region is not None:
                        _observe(key, window, area, region, node)
        _tag_redraw(keys)


def frame_change_pre(scene):
    if _runtime is not None and not _shutting_down:
        scene_pointer = scene.as_pointer()
        _interaction.frame_change_pre(scene_pointer)
        _tag_redraw(_runtime.frame_changed(scene_pointer))


def _tag_redraw(affected):
    affected = set(affected or ())
    if threading.current_thread() is not threading.main_thread():
        with _redraw_lock:
            _pending_redraws.update(affected)
        return
    with _redraw_lock:
        affected.update(_pending_redraws)
        _pending_redraws.clear()
    if not affected:
        return
    manager = bpy.context.window_manager
    if manager is None:
        return
    for window in manager.windows:
        if window.screen is not None:
            for area in window.screen.areas:
                if editor.key(window, area) in affected:
                    area.tag_redraw()


def invalidate(scene, changed_ids, *, complete=True, geometry_pointers=()):
    if _runtime is not None and not _shutting_down:
        _tag_redraw(_runtime.invalidate(
            scene, changed_ids, complete=complete, geometry_pointers=geometry_pointers,
        ))


def linear_changed(owner):
    if _runtime is not None and not _shutting_down:
        _tag_redraw(_runtime.linear_changed(owner))


def tone_changed(owner):
    if _runtime is not None and not _shutting_down:
        _tag_redraw(_runtime.tone_changed(owner))


def appearance_changed(owner):
    if _runtime is not None and not _shutting_down:
        _tag_redraw(_runtime.appearance_changed(owner))


def _clear_ui(*, preserve_preferences=False):
    if _interaction is not None:
        for key, preferences in tuple(_editors.items()):
            if preferences.stage == "OUTPUT":
                _interaction.callbacks.end_inspection(key)
                preferences.inspection_binding = None
        _interaction.reset()
    if not preserve_preferences:
        _editors.clear()
    _last_view.clear()
    display.reset()
    with _redraw_lock:
        _pending_redraws.clear()


def reset(*, preserve_preferences=False):
    if _shutting_down:
        return
    _clear_ui(preserve_preferences=preserve_preferences)
    if _runtime is not None:
        _runtime.reset()


def register(create_runtime, *, begin, edit, finish, cancel,
             linear_settings, tone_settings, appearance_settings, warp_settings, warp_origin,
             toning_settings, timer_router,
             output_settings, toggle_output, end_inspection, reset_page, scheduler):
    global _runtime, _interaction, _draw_handle, _shutting_down, _timer_router
    _timer_router = timer_router
    if _runtime is None:
        _runtime = create_runtime()
        if _runtime.coordinator is not scheduler:
            raise ValueError("Vectorscope runtime must share the application scheduler")
        _runtime.on_display = _tag_redraw
        callbacks = GestureCallbacks(begin, edit, finish, cancel, linear_settings,
                                     tone_settings=tone_settings,
                                     appearance_settings=appearance_settings,
                                     warp_settings=warp_settings,
                                     warp_origin=warp_origin,
                                     toning_settings=toning_settings,
                                     output_settings=output_settings,
                                     toggle_output=toggle_output,
                                     end_inspection=end_inspection, reset_page=reset_page)
        _interaction = Interaction(_runtime, callbacks, _editors, _close, _change_stage, _observe)
        _runtime.white.controls_held = _interaction.controls_held
    _shutting_down = False
    if not PG_OT_toggle_vectorscope.is_registered:
        bpy.utils.register_class(PG_OT_toggle_vectorscope)
    if not bpy.app.background and _draw_handle is None:
        _draw_handle = bpy.types.SpaceNodeEditor.draw_handler_add(
            _draw, (), "WINDOW", "POST_PIXEL")


def begin_shutdown():
    global _shutting_down
    _shutting_down = True
    # The application can retry after a partial editor or worker withdrawal.
    # Closing admission alone is not a cleanup receipt.
    _clear_ui()
    if _runtime is not None:
        _runtime.begin_shutdown()


def finish_shutdown():
    global _runtime
    if _runtime is not None:
        _runtime.finish_shutdown()
        _runtime = None


def unregister():
    global _interaction, _draw_handle
    if _runtime is not None:
        begin_shutdown()
        finish_shutdown()
    if _timer_router is None:
        if _draw_handle is None and not PG_OT_toggle_vectorscope.is_registered:
            return
        raise RuntimeError("Vectorscope timers require the application router")
    errors = []
    try:
        _timer_router.unregister_timer("vectorscope", _tick)
    except Exception as error:
        errors.append(error)
    if _draw_handle is not None:
        try:
            bpy.types.SpaceNodeEditor.draw_handler_remove(_draw_handle, "WINDOW")
        except Exception as error:
            errors.append(error)
        else:
            _draw_handle = None
    if PG_OT_toggle_vectorscope.is_registered:
        try:
            bpy.utils.unregister_class(PG_OT_toggle_vectorscope)
        except Exception as error:
            errors.append(error)
    _interaction = None
    display.close()
    if errors:
        raise ExceptionGroup("Vectorscope teardown failed", errors)
