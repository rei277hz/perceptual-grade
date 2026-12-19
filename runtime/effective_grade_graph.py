"""Read-only Grade graph ABI shared by Bake and scope capture."""

from ..kernel.grade_ui import OUTPUT_INPUTS

WRAPPER = "_pg_next_bake_wrapper"
LIVE = "_pg_next_bake_live"
READER = "_pg_next_bake_reader"
SELECTOR = "_pg_next_bake_selector"
UV = "_pg_next_bake_uv"
SCHEMA = "_pg_next_bake_schema"
DOMAIN = "_pg_next_bake_domain"
OPERATION = "_pg_next_bake_operation"


def marked(tree, key):
    if tree is None:
        return None
    return next((node for node in tree.nodes if node.get(key)), None)


def live_tree(tree):
    if tree is not None and tree.get(WRAPPER):
        live = marked(tree, LIVE)
        return None if live is None else live.node_tree
    return tree


def wrapper_structure_valid(tree):
    """Check the derived wrapper independently of its embedded live kernel."""
    try:
        if tree is None or tree.get(WRAPPER) != 1:
            return False
        shader = tree.bl_idname == "ShaderNodeTree"
        if not shader and tree.bl_idname != "CompositorNodeTree":
            return False
        def unique(predicate):
            matches = tuple(item for item in tree.nodes if predicate(item))
            if len(matches) != 1:
                raise ValueError("Bake wrapper node is not unique")
            return matches[0]
        source = unique(lambda item: item.bl_idname == "NodeGroupInput")
        output = unique(lambda item: item.bl_idname == "NodeGroupOutput")
        live = unique(lambda item: bool(item.get(LIVE)))
        reader = unique(lambda item: bool(item.get(READER)))
        if (not output.is_active_output or live.node_tree is None
                or live.bl_idname != ("ShaderNodeGroup" if shader else "CompositorNodeGroup")
                or reader.bl_idname != ("ShaderNodeTexImage" if shader else "CompositorNodeImage")
                or any(item.mute for item in tree.nodes)):
            return False
        expected_interface = [
            *(("INPUT", name, "NodeSocketFloat") for name in OUTPUT_INPUTS.values()),
            ("INPUT", "Color", "NodeSocketColor"),
            ("INPUT", "Affected Only", "NodeSocketFloat"),
            ("OUTPUT", "Color", "NodeSocketColor"),
        ]
        if shader:
            expected_interface.extend((("INPUT", "Alpha", "NodeSocketFloat"),
                                       ("INPUT", "Vector", "NodeSocketVector"),
                                       ("OUTPUT", "Alpha", "NodeSocketFloat")))
        interface = [(item.in_out, item.name, item.socket_type)
                     for item in tree.interface.items_tree if item.item_type == "SOCKET"]
        if sorted(interface) != sorted(expected_interface):
            return False
        clipped = tuple(item for item in tree.interface.items_tree
                        if item.item_type == "SOCKET" and item.in_out == "INPUT"
                        and item.name == "Affected Only")
        if (len(clipped) != 1 or clipped[0].default_value != 0.
                or clipped[0].min_value != 0. or clipped[0].max_value != 1.
                or (hasattr(clipped[0], "hide_value") and not clipped[0].hide_value)):
            return False
        expected = [
            *((source.outputs[name], live.inputs[name]) for name in OUTPUT_INPUTS.values()),
            (source.outputs["Color"], live.inputs["Color"]),
            (source.outputs["Affected Only"], live.inputs["Affected Only"]),
        ]
        if shader:
            uv = unique(lambda item: bool(item.get(UV)))
            if (uv.bl_idname != "ShaderNodeUVMap" or getattr(uv, "from_instancer", False)
                    or reader.projection != "FLAT"):
                return False
            expected.append((source.outputs["Alpha"], live.inputs["Alpha"]))
            links = tuple(reader.inputs["Vector"].links)
            if (len(links) != 1 or links[0].from_socket not in
                    (source.outputs["Vector"], uv.outputs["UV"])):
                return False
            expected.append((links[0].from_socket, reader.inputs["Vector"]))
            for name in ("Color", "Alpha"):
                selector = unique(lambda item: item.get(SELECTOR) == name)
                if (selector.bl_idname != "ShaderNodeMixRGB"
                        or selector.blend_type != "MIX" or selector.use_clamp
                        or selector.use_alpha
                        or selector.inputs[0].default_value not in (0.0, 1.0)):
                    return False
                targets = (selector.inputs[1], selector.inputs[2])
                use_bake = bool(selector.inputs[0].default_value)
                selected_target = targets[1] if use_bake else targets[0]
                allowed = {
                    (live.outputs[name].as_pointer(), selector.inputs[1].as_pointer()),
                    (reader.outputs[name].as_pointer(), selector.inputs[2].as_pointer()),
                }
                branch_links = tuple(
                    link for link in tree.links
                    if link.to_socket in targets and link.is_valid and not link.is_muted
                )
                if (len(branch_links) not in (1, 2)
                        or not any(link.to_socket == selected_target for link in branch_links)
                        or any((link.from_socket.as_pointer(), link.to_socket.as_pointer())
                               not in allowed for link in branch_links)):
                    return False
                expected.extend((link.from_socket, link.to_socket) for link in branch_links)
                expected.append((selector.outputs[0], output.inputs[name]))
        else:
            selector = unique(lambda item: item.get(SELECTOR) == "Color")
            if selector.bl_idname != "CompositorNodeSwitch":
                return False
            targets = (selector.inputs["Off"], selector.inputs["On"])
            use_bake = bool(selector.inputs["Switch"].default_value)
            selected_target = targets[1] if use_bake else targets[0]
            allowed = {
                (live.outputs["Color"].as_pointer(), selector.inputs["Off"].as_pointer()),
                (reader.outputs["Image"].as_pointer(), selector.inputs["On"].as_pointer()),
            }
            branch_links = tuple(
                link for link in tree.links
                if link.to_socket in targets and link.is_valid and not link.is_muted
            )
            if (len(branch_links) not in (1, 2)
                    or not any(link.to_socket == selected_target for link in branch_links)
                    or any((link.from_socket.as_pointer(), link.to_socket.as_pointer())
                           not in allowed for link in branch_links)):
                return False
            expected.extend((link.from_socket, link.to_socket) for link in branch_links)
            expected.append((selector.outputs["Image"], output.inputs["Color"]))
        actual = {(link.from_socket.as_pointer(), link.to_socket.as_pointer())
                  for link in tree.links if link.is_valid and not link.is_muted}
        return (len(tree.nodes) == (7 if shader else 5)
                and len(tree.links) == len(expected)
                and actual == {(origin.as_pointer(), target.as_pointer())
                               for origin, target in expected})
    except (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError):
        return False


