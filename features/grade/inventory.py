"""Read Grade owners without treating an unreadable tree as an empty one."""

from typing import NamedTuple

from ...policy import lifecycle
from ...runtime.compositor_effects import compositor_occurrences
from ...runtime.publication import PublicationDeferred
from ...runtime.shader_scene import shader_scene_inventory


RNA_ERRORS = (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError)


class Inventory(NamedTuple):
    nodes: tuple
    errors: tuple

    @property
    def complete(self):
        return not self.errors

    def require(self, *, same_generation=True):
        if lifecycle.inventory_effect(self.complete, same_generation).action != "accept_inventory":
            raise PublicationDeferred("Incomplete or superseded Grade inventory") from (
                self.errors[0] if self.errors else None)
        return self.nodes


class OutputRegistry:
    """Derived indexes, replaced together after every owner has been read."""

    def __init__(self):
        self.consumers = {}
        self.entry_owners = {}
        self.grades = {}
        self.entries = {}

    def discard(self, pointer):
        for grade in set(self.grades.pop(pointer, ())):
            consumers = self.consumers[grade]
            consumers.pop(pointer, None)
            if not consumers:
                del self.consumers[grade]
        for entry in self.entries.pop(pointer, ()):
            owner = self.entry_owners.get(entry)
            if owner is not None and owner[0] == pointer:
                del self.entry_owners[entry]

    def index(self, node, grades, entries):
        pointer = _pointer(node)
        if not all(grades) or not all(entries):
            raise ReferenceError("Grade owner or Stack entry is unavailable")
        self.discard(pointer)
        self.grades[pointer] = grades
        self.entries[pointer] = entries
        for grade in grades:
            self.consumers.setdefault(grade, {})[pointer] = node
        for entry in entries:
            self.entry_owners[entry] = pointer, node


def _pointer(value):
    pointer = value.as_pointer()
    if not pointer:
        raise ReferenceError("Grade inventory encountered a removed Blender ID")
    return pointer


def _collect(roots, is_output, errors, *, recursive, known=()):
    outputs = {}
    seen = set()
    unreadable = set()

    def visit(tree):
        if tree is None:
            return
        try:
            pointer = _pointer(tree)
            if pointer in seen:
                return
            seen.add(pointer)
            try:
                nodes = tuple(tree.nodes)
            except RNA_ERRORS:
                unreadable.add(pointer)
                raise
        except RNA_ERRORS as error:
            errors.append(error)
            return
        for node in nodes:
            try:
                if is_output(node):
                    outputs[_pointer(node)] = node
                elif recursive:
                    visit(getattr(node, "node_tree", None))
            except RNA_ERRORS as error:
                unreadable.add(pointer)
                errors.append(error)

    for root in roots:
        visit(root)
    if unreadable:
        # Only for failure presentation. A known reader can still be live
        # when its owner's nodes collection cannot be traversed.
        for node in known:
            try:
                if _pointer(node.id_data) in unreadable and is_output(node):
                    outputs.setdefault(_pointer(node), node)
            except RNA_ERRORS as error:
                errors.append(error)
    return Inventory(tuple(outputs.values()), tuple(errors))


def global_inventory(data, is_output):
    roots, errors = [], []
    for name in ("node_groups", "materials", "worlds", "lights", "scenes", "linestyles"):
        try:
            owners = data.node_groups if name == "node_groups" else getattr(data, name, ())
            for owner in owners:
                try:
                    roots.append(owner if name == "node_groups" else getattr(owner, "node_tree", None))
                except RNA_ERRORS as error:
                    errors.append(error)
        except RNA_ERRORS as error:
            errors.append(error)
    return _collect(roots, is_output, errors, recursive=False)


def scene_inventory(scene, is_output, *, compositor_mode=None, known=()):
    roots, errors = [], []
    try:
        roots.extend(root for _, root in compositor_occurrences(scene, mode=compositor_mode))
    except RNA_ERRORS as error:
        errors.append(error)
    try:
        for _kind, owner in shader_scene_inventory(scene).owners:
            try:
                if getattr(owner, "use_nodes", True):
                    roots.append(owner.node_tree)
            except RNA_ERRORS as error:
                errors.append(error)
    except RNA_ERRORS as error:
        errors.append(error)
    return _collect(roots, is_output, errors, recursive=True, known=known)
