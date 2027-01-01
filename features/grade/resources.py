"""Lifecycle-owned fixed parameter-image banks for each Grade owner."""

from dataclasses import dataclass, field
from typing import Optional
from uuid import UUID, uuid4

from ...kernel.grade_bindings import (
    PARAMETER_ACTIVE_BANK, PARAMETER_BANK_BINDINGS, PARAMETER_GENERATION,
)
from ...kernel.grade_parameters import (
    PARAMETER_ROLES, parameter_bank_images, parameter_bank_pair_images,
)
from ...kernel.node_templates import grade_parameter_bindings_valid, validate_grade_template
from ...policy import resources as resource_policy
from ...runtime.publication import PublicationDeferred, PublicationGate
from .policy.bank_publication import BANK_A, BANK_B, inactive_bank


OWNER = "_perceptual_grade_parameter_owner"
OWNER_NODE = "_perceptual_grade_parameter_owner_node_uuid"
NODE_UUID = "_perceptual_grade_node_uuid"
SIGNATURE = "_perceptual_grade_parameter_signature"


def _node_uuid(node):
    value = node.get(NODE_UUID)
    if isinstance(value, str):
        try:
            if UUID(hex=value).hex == value:
                return value
        except ValueError:
            pass
    return None


def ensure_node_uuid(node, *, fresh=False):
    """Give a locally owned Grade a persistent identity independent of its name."""
    value = None if fresh else _node_uuid(node)
    if value is not None:
        return value
    value = uuid4().hex
    node[NODE_UUID] = value
    return value


@dataclass(eq=False)
class GradeResource:
    banks: Optional[tuple[object, object]] = None
    active_bank: Optional[int] = None
    generation: Optional[int] = None
    trees: dict = field(default_factory=dict)
    retiring_images: Optional[tuple[object, ...]] = None

    @property
    def images(self):
        if self.retiring_images is not None:
            return self.retiring_images
        if self.banks is None:
            return ()
        images = []
        for primary in self.banks:
            try:
                bundle = parameter_bank_images(primary)
            except (AttributeError, ReferenceError, RuntimeError):
                # External ID deletion also removes its role bindings. Keep
                # the wrapper available for eviction without dereferencing it;
                # surviving native readers protect their remaining images.
                images.append(primary)
                continue
            images.extend(image for role in PARAMETER_ROLES
                          if (image := bundle.get(role)) is not None)
        return tuple(images)

    @property
    def image(self):
        if self.banks is None or self.active_bank not in (BANK_A, BANK_B):
            return None
        return self.banks[self.active_bank]

    @property
    def candidate_bank(self):
        return None if self.banks is None else inactive_bank(self.active_bank)


class GradeResources:
    """Adopt persistent image identities at load/undo and own their retirement."""

    def __init__(self, bpy):
        self.bpy = bpy
        self._resources = {}
        self._lifecycle_images = {}
        self.pending = {}
        self.gate = PublicationGate(bpy)
        self._serial = 0

    @staticmethod
    def _same_image(first, second):
        try:
            return first is second or first == second
        except (ReferenceError, AttributeError):
            return first is second

    @staticmethod
    def _same_banks(first, second):
        return (first is not None and second is not None and len(first) == 2
                and len(second) == 2
                and all(GradeResources._same_image(a, b)
                        for a, b in zip(first, second)))

    @staticmethod
    def _valid_bank_index(bank):
        return type(bank) is int and bank in (BANK_A, BANK_B)

    def next_generation(self, resource):
        self._serial = max(self._serial, resource.generation or 0) + 1
        return self._serial

    def owner(self, node):
        grade = getattr(node, "pg_grade", None)
        if grade is not None:
            return grade, None
        owner_node = ensure_node_uuid(node)
        tree = node.id_data
        if not tree.is_embedded_data:
            return tree, owner_node
        # Embedded trees cannot store their owner as an ID-valued property.
        for collection in ("materials", "worlds", "lights", "scenes", "linestyles"):
            for owner in getattr(self.bpy.data, collection, ()):
                if getattr(owner, "node_tree", None) == tree:
                    return owner, owner_node
        raise RuntimeError(
            f"Cannot resolve the containing datablock for Grade node {node.name!r} "
            f"in embedded node tree {tree.name!r}"
        )

    def resource(self, node, space):
        owner, owner_node = self.owner(node)
        key = (owner.as_pointer(), owner_node, space)
        resource = self._resources.get(key)
        cached = resource is not None
        if not cached:
            resource = GradeResource()
            # Scan persisted node groups only at an ownership/lifecycle boundary.
            trees = self.bpy.data.node_groups
        else:
            trees = tuple(resource.trees.values())

        selected = GradeResource(resource.banks, resource.active_bank, resource.generation)
        for tree in trees:
            observed = self._owned_banks(
                tree, owner, owner_node, space, selected,
                deep=not cached,
            )
            if observed is None:
                continue
            selected.banks, selected.active_bank, selected.generation = observed
            selected.trees[tree.bl_idname] = tree

        if not selected.trees and resource.trees:
            resource.banks = None
            resource.active_bank = None
            resource.generation = None
        if selected.trees:
            resource.banks = selected.banks
            resource.active_bank = selected.active_bank
            resource.generation = selected.generation
            self._serial = max(self._serial, selected.generation)
        resource.trees = selected.trees
        self._resources[key] = resource
        return resource

    @classmethod
    def _observation(cls, tree, owner, owner_node, space, selected,
                     banks, active, generation, *, image_valid):
        return resource_policy.Adoption(
            owner_matches=tree.get(OWNER) == owner,
            node_matches=tree.get(OWNER_NODE) == owner_node,
            space_matches=tree.get("_perceptual_grade_working_space") == space,
            complete=tree.get("_perceptual_grade_complete") is True,
            image_valid=image_valid,
            active=active,
            generation=generation,
            image_agrees=None if selected.banks is None else cls._same_banks(selected.banks, banks),
            expected_active=selected.active_bank,
            expected_generation=selected.generation,
        )

    @classmethod
    def _owned_banks(cls, tree, owner, owner_node, space, selected, *, deep=False):
        try:
            if (tree.get(OWNER) != owner
                    or tree.get(OWNER_NODE) != owner_node
                    or tree.get("_perceptual_grade_working_space") != space
                    or not bool(tree.get("_perceptual_grade_complete"))):
                return None
            banks = tuple(tree.get(key) for key in PARAMETER_BANK_BINDINGS)
            active = tree.get(PARAMETER_ACTIVE_BANK)
            generation = tree.get(PARAMETER_GENERATION)
            if type(active) is not int or type(generation) is not int or generation < 0:
                return None
            valid_banks = parameter_bank_pair_images(banks)
            observation = cls._observation(
                tree, owner, owner_node, space, selected, banks, active, generation,
                image_valid=(valid_banks is not None and cls._valid_bank_index(active)
                             and grade_parameter_bindings_valid(tree, active, valid_banks)
                             and (not deep or validate_grade_template(tree))),
            )
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            # A deleted ID may leave a stale wrapper in the Python cache.
            return None
        if not observation.image_valid:
            return None
        if not resource_policy.may_adopt(observation):
            raise RuntimeError("Grade parameter banks, selectors, or generations disagree across kernels")
        return banks, active, generation

    def accepts_kernel(self, node, tree, space):
        """Check the selected generation without rescanning graphs on slider updates."""
        active = tree.get(PARAMETER_ACTIVE_BANK)
        generation = tree.get(PARAMETER_GENERATION)
        if type(active) is not int or type(generation) is not int:
            return False
        owner, owner_node = self.owner(node)
        resource = self._resources.get((owner.as_pointer(), owner_node, space))
        if resource is None:
            resource = self.resource(node, space)
        return resource_policy.may_adopt(self._observation(
            tree, owner, owner_node, space, resource,
            tuple(tree.get(key) for key in PARAMETER_BANK_BINDINGS), active, generation,
            image_valid=resource.banks is not None and resource.trees.get(tree.bl_idname) == tree,
        ))

    def belongs_to(self, node, tree):
        try:
            owner, owner_node = self.owner(node)
            return tree.get(OWNER) == owner and tree.get(OWNER_NODE) == owner_node
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            return False

    def set_banks(self, resource, banks, active_bank, generation):
        banks = tuple(banks)
        if (parameter_bank_pair_images(banks) is None
                or not self._valid_bank_index(active_bank)
                or type(generation) is not int or generation < 0):
            raise ValueError("Grade resources require two valid banks and a selector")
        if resource.banks is not None and not self._same_banks(resource.banks, banks):
            raise RuntimeError("Grade parameter banks have fixed identities and cannot be replaced")
        resource.banks = banks
        resource.active_bank = active_bank
        resource.generation = generation
        resource.retiring_images = None
        self._serial = max(self._serial, generation)

    def publish(self, resource, bank, generation):
        if resource.banks is None or bank != resource.candidate_bank:
            raise RuntimeError("Grade publication must select the inactive fixed bank")
        if type(generation) is not int or generation <= (resource.generation or 0):
            raise RuntimeError("Grade publication generation must increase")
        resource.active_bank = bank
        resource.generation = generation
        self._serial = max(self._serial, generation)

    @staticmethod
    def restore(resource, active_bank, generation):
        """Restore bookkeeping after the caller has restored native selectors."""
        if resource.banks is None or not GradeResources._valid_bank_index(active_bank):
            raise RuntimeError("Cannot restore a Grade resource without its fixed banks")
        if type(generation) is not int or generation < 0:
            raise RuntimeError("Cannot restore an invalid Grade parameter generation")
        resource.active_bank = active_bank
        resource.generation = generation

    def protected(self, image):
        return self._lifecycle_protected(image) or any(self._same_image(bank, image)
                   for resource in self._resources.values()
                   for bank in resource.images)

    def _lifecycle_protected(self, image):
        return any(self._same_image(previous, image)
                   for previous in self._lifecycle_images.values())

    @staticmethod
    def _removable(image, retirement_allowed):
        try:
            if not image.as_pointer():
                return True
            if not retirement_allowed():
                return False
            if image.users != 0 or image.use_fake_user:
                return False
            # Re-observe gate and native references immediately before removal.
            return (retirement_allowed() and image.as_pointer() != 0
                    and image.users == 0 and not image.use_fake_user)
        except (AttributeError, ReferenceError, RuntimeError):
            return False

    def reclaim(self, resource, remove_image):
        """Delete a pair only after every tracked reader tree has been retired."""
        if (resource.banks is None and resource.retiring_images is None) or resource.trees:
            return ()
        failures = []
        removed = set()
        if resource.retiring_images is None:
            resource.retiring_images = tuple(resource.images)
        images = resource.retiring_images
        for image in images:
            try:
                pointer = image.as_pointer()
            except (AttributeError, ReferenceError, RuntimeError):
                removed.add(id(image))
                continue
            if pointer == 0:
                removed.add(id(image))
                continue
            if (self._lifecycle_protected(image)
                    or not self._removable(image, self.gate.retirement_allowed)):
                continue
            try:
                remove_image(image)
            except Exception as error:
                failures.append(error)
                continue
            try:
                still_live = image.as_pointer() != 0
            except (AttributeError, ReferenceError, RuntimeError):
                still_live = False
            if still_live:
                failures.append(RuntimeError("Grade parameter bank removal was not confirmed"))
            else:
                removed.add(id(image))
        if not failures and len(removed) == len(images):
            resource.banks = None
            resource.active_bank = None
            resource.generation = None
            resource.retiring_images = None
        return tuple(failures)

    def reclaim_all(self, remove_image):
        failures = []
        for resource in tuple(self._resources.values()):
            failures.extend(self.reclaim(resource, remove_image))
        return tuple(failures)

    def invalidate(self):
        """Fence pre-load/undo banks from adoption while keeping every role pinned."""
        for resource in self._resources.values():
            for image in resource.images:
                self._lifecycle_images[id(image)] = image
        self.pending.clear()
        self._resources.clear()

    def release_lifecycle_images(self, *, quiescence_epoch=None):
        quiescent = (self.gate.quiescent() if quiescence_epoch is None else
                     self.gate.quiescent_since(quiescence_epoch))
        if not quiescent:
            raise PublicationDeferred(
                "Cannot release Grade parameter banks while native readers are active"
            )
        self._lifecycle_images.clear()

    def clear(self, *, quiescence_epoch=None):
        self.release_lifecycle_images(quiescence_epoch=quiescence_epoch)
        self.pending.clear()
        self._resources.clear()

    def retire(self, tree):
        for resource in self._resources.values():
            for kind, existing in tuple(resource.trees.items()):
                if existing == tree:
                    del resource.trees[kind]

    def retire_image(self, image):
        """Evict every cache reference before a helper image is deleted."""
        for resource in self._resources.values():
            if any(self._same_image(bank, image) for bank in resource.images):
                resource.retiring_images = tuple(resource.images)
                resource.banks = None
                resource.active_bank = None
                resource.generation = None
                resource.trees.clear()

    def forget(self, source):
        for key in tuple(self.pending):
            if key[0] is source:
                del self.pending[key]
