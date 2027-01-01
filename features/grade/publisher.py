"""Host-adapted publication of complete Grade parameter-image banks."""

from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Any, Callable

from ...kernel import Settings
from ...kernel.grade_bindings import (
    PARAMETER_ACTIVE_BANK, PARAMETER_BANK_BINDINGS, PARAMETER_GENERATION,
    PARAMETER_IMAGE, PARAMETER_ROLE,
)
from ...kernel.grade_parameters import (
    PARAMETER_CONTENT_SIGNATURE, PARAMETER_ROLE_SHAPES, PARAMETER_ROLES,
    PARAMETER_SCHEMA,
    bind_parameter_bank, parameter_bank_images, parameter_bank_pair_images,
    parameter_bundle_receipt_matches,
    parameter_content_signature, parameter_image_matches, prepare_parameters,
    set_parameter_bundle_signature,
)
from ...runtime.image_publication import write_metadata
from ...runtime.publication import PublicationDeferred
from ...runtime import timing_recording
from .bank_publication import run_bank_publication
from .policy import bank_publication as bank_policy
from .policy import node as node_policy
from .resources import OWNER as PARAMETER_OWNER
from .resources import OWNER_NODE as PARAMETER_OWNER_NODE
from .resources import SIGNATURE as PARAMETER_SIGNATURE


@dataclass(frozen=True)
class GradePublicationOperations:
    bpy: Any
    lifecycle: Any
    node_stores: dict
    resources: Any
    all_grade_nodes: Callable[[], tuple]
    source_matches: Callable[[Any, str], bool]
    error_output_installed: Callable[[Any], bool]
    output_bound: Callable[[Any], bool]
    kernel_for_node: Callable[[Any], Any]
    snapshot_values: Callable[[Any], Any]
    preparation_signature: Callable[[Any, str], str]
    signature: Callable[[str, Any, str], str]
    parameter_image_content_matches: Callable[[Any], bool]
    parameter_role_receipt_matches: Callable[[Any, str, str], bool]
    write_grade_parameters: Callable[[Any, Any], None]
    pack_grade_parameters: Callable[[Any], None]
    parameter_kernel_structure_valid: Callable[[Any], bool]
    build_kernel: Callable[..., Any]
    set_parameter_selector: Callable[[Any, int], None]
    read_parameter_selector: Callable[[Any], int]
    replace_node_kernel: Callable[[Any, Any], Any]
    dispatch: Callable[..., list]
    playback_preview: Callable[[dict, Any], bool]
    tag_compositor_outputs: Callable[[tuple], None]
    invalidate_grade_parameters: Callable[[Any], None]
    record_compositor_bindings: Callable[[tuple], Any]
    restore_compositor_bindings: Callable[[Any], None]
    fail_installation: Callable[..., list]
    publication_failure: Callable[..., tuple]
    retire_kernels: Callable[[tuple], list]
    remove_parameter_image: Callable[[Any], None]
    kernel_signature_key: str


@dataclass
class PublicationTransaction:
    previous_trees: dict
    outer_before: tuple
    kernels: dict | None = None
    receipt_before: Any = None
    metadata_before: tuple = field(default_factory=tuple)


def publish_grade_parameters(operations, source, authorized_records, prepared, *,
                             admitted, playback_session=None, recovery=None):
    """Stage, select, and deliver one complete fixed-bank generation."""
    lifecycle = operations.lifecycle
    epoch = lifecycle.generation

    def current():
        return lifecycle.generation == epoch and lifecycle.admits(recovery)

    def source_readers():
        return {pointer: record for pointer, record in operations.node_stores.items()
                if record.get("source") is source and lifecycle.admits(recovery, pointer)}

    # Keep the actual subscriptions. A replacement can reuse a Blender pointer.
    readers = source_readers()

    def reader_allowed(record):
        if not current():
            return False
        node = record["node"]
        pointer = node.as_pointer()
        return bank_policy.reader_allowed(
            lifecycle.admits(recovery, pointer),
            readers.get(pointer) is record and operations.node_stores.get(pointer) is record,
            record.get("source") is source and operations.source_matches(node, prepared.space),
        )

    def complete():
        return (current() and source_readers().keys() == readers.keys()
                and all(reader_allowed(record) for record in readers.values()))

    users = tuple(authorized_records)
    if not users:
        return ()
    if not all(reader_allowed(record) for record in users):
        raise PublicationDeferred("Grade publication readers were superseded")

    created, failures = [], []
    resources = operations.resources
    resource = resources.resource(users[0]["node"], prepared.space)
    if recovery is not None and resource.banks is not None:
        for node in operations.all_grade_nodes():
            if operations.lifecycle.admits(recovery, node.as_pointer()):
                continue
            kernel = operations.kernel_for_node(node)
            if kernel is not None and any(
                    kernel.get(key) in resource.banks for key in PARAMETER_BANK_BINDINGS):
                return operations.publication_failure(
                    users,
                    RuntimeError("Render Grade bank is shared with nodes outside this preflight"),
                    recovery=recovery,
                )

    settings = Settings(
        linear=prepared.linear.settings,
        tone=prepared.tone.settings,
        warp=prepared.warp,
        toning=prepared.toning,
        appearance=prepared.appearance,
        space=prepared.space,
    )
    values = operations.snapshot_values(settings)
    preparation_signature = operations.preparation_signature(values, prepared.space)
    recording = timing_recording.active()
    if recording is not None and not recording.matches_source(source):
        recording = None
    transaction_started = perf_counter_ns() if recording is not None else None
    old_active = (resource.active_bank if resource.active_bank in (bank_policy.BANK_A, bank_policy.BANK_B)
                  else bank_policy.BANK_A)
    old_generation = resource.generation if resource.generation is not None else 0
    generation = resources.next_generation(resource)

    def verify_readback(role, size, start_ns, end_ns):
        recording.emit("verify_image", start_ns=start_ns, end_ns=end_ns, role=role,
                       bytes=size, preparation_signature=preparation_signature,
                       generation=generation)

    def timed(stage, operation, *args, role=None, size=None):
        if recording is None:
            return operation(*args)
        started = perf_counter_ns()
        try:
            return operation(*args)
        finally:
            recording.emit(stage, start_ns=started, end_ns=perf_counter_ns(), role=role, bytes=size,
                           preparation_signature=preparation_signature, generation=generation)

    verification = {} if recording is None else {"on_readback": verify_readback}
    active_valid = (resource.banks is None or operations.parameter_image_content_matches(
        resource.banks[old_active], **verification,
    ))
    if playback_session is not None and not active_valid and any(
            operations.signature(record["node"].id_data.bl_idname, values, prepared.space)
            != record["state"].desired_signature
            for record in users):
        return operations.publication_failure(
            users, RuntimeError("Grade parameter bank is corrupt"), recovery=recovery,
        )

    transaction = PublicationTransaction(
        previous_trees=dict(resource.trees),
        outer_before=tuple(
            (record["node"], operations.kernel_for_node(record["node"]))
            for record in users
        ),
    )

    def make_image(bank, role):
        height, width, _channels = PARAMETER_ROLE_SHAPES[role]
        image = operations.bpy.data.images.new(
            f"Perceptual Grade {role} bank {bank}",
            width=width, height=height,
            alpha=True, float_buffer=True,
        )
        image.colorspace_settings.name = "Non-Color"
        image.alpha_mode = "CHANNEL_PACKED"
        image.use_half_precision = False
        image.file_format = "OPEN_EXR"
        image[PARAMETER_IMAGE] = PARAMETER_SCHEMA
        image[PARAMETER_ROLE] = role
        image["_perceptual_grade_image"] = True
        return image

    def pack_role(image, role, pixels, content_signature, *, force=False):
        if (not force
                and operations.parameter_role_receipt_matches(
                    image, role, content_signature)
                and parameter_image_matches(image, content_signature, bundle=False, **verification)):
            return True
        image[PARAMETER_IMAGE] = PARAMETER_SCHEMA
        image[PARAMETER_ROLE] = role
        image["_perceptual_grade_image"] = True
        timed("write_image", operations.write_grade_parameters, image, pixels,
              role=role, size=pixels.nbytes)
        timed("pack_image", operations.pack_grade_parameters, image,
              role=role, size=pixels.nbytes)
        if image.packed_file is None or image.is_dirty:
            return False
        image[PARAMETER_CONTENT_SIGNATURE] = content_signature
        if role != "parameter" and PARAMETER_SIGNATURE in image:
            del image[PARAMETER_SIGNATURE]
        return parameter_image_matches(image, content_signature, bundle=False, **verification)

    def pack_bank(primary, parameters, content_signatures, signature, *, force=False):
        role_images = parameter_bank_images(primary)
        if not all(
                pack_role(role_images[role], role, parameters.roles[role],
                          content_signatures[role], force=force)
                for role in PARAMETER_ROLES):
            return False
        set_parameter_bundle_signature(primary, content_signatures)
        primary[PARAMETER_SIGNATURE] = signature
        return True

    def stage(candidate_bank, _errors, *, repair=False):
        if repair and not complete():
            raise RuntimeError("Grade readers changed before bank repair")
        parameters = prepared.parameters or timed("prepare_parameter_image", prepare_parameters, prepared)
        pixels_by_role = parameters.roles
        content_signatures = {
            role: timed("hash_candidate", parameter_content_signature, pixels_by_role[role],
                        role=role, size=pixels_by_role[role].nbytes)
            for role in PARAMETER_ROLES
        }
        banks = resource.banks
        # A native Image can disappear between a failed publication rollback
        # and the next retry. The cached resource still contains the old
        # wrappers, but passing one of those wrappers into a new kernel would
        # raise ``StructRNA of type Image has been removed`` and strand the
        # owner in its error output. Treat an invalid pair as a fresh bank
        # allocation and let the normal ownership scan reclaim survivors.
        if banks is not None and parameter_bank_pair_images(banks) is None:
            resource.banks = None
            resource.active_bank = None
            resource.generation = None
            resource.trees.clear()
            banks = None
        fresh = banks is None
        if fresh:
            allocated = []
            try:
                primaries = []
                for bank in (bank_policy.BANK_A, bank_policy.BANK_B):
                    role_images = {}
                    for role in PARAMETER_ROLES:
                        image = make_image(bank, role)
                        allocated.append(image)
                        role_images[role] = image
                        if not pack_role(image, role, parameters.roles[role],
                                         content_signatures[role]):
                            for allocated_image in allocated:
                                if allocated_image.users == 0:
                                    operations.bpy.data.images.remove(
                                        allocated_image, do_unlink=True)
                            return {"clean": False}
                    primaries.append(bind_parameter_bank(role_images))
                banks = tuple(primaries)
                for primary in banks:
                    primary[PARAMETER_SIGNATURE] = preparation_signature
                resources.set_banks(resource, banks, old_active, old_generation)
            except BaseException:
                for image in allocated:
                    if image.users == 0:
                        operations.bpy.data.images.remove(image, do_unlink=True)
                raise
        elif repair:
            if (not pack_bank(banks[old_active], parameters, content_signatures,
                              preparation_signature, force=True)
                    or not pack_bank(banks[candidate_bank], parameters,
                                     content_signatures, preparation_signature,
                                     force=True)):
                return {"clean": False}
        elif not pack_bank(banks[candidate_bank], parameters, content_signatures,
                           preparation_signature):
            return {"clean": False}

        kernels = dict(resource.trees)
        owner, owner_node = resources.owner(users[0]["node"])
        tree_types = set(kernels) | {
            record["node"].id_data.bl_idname for record in users
        }
        for tree_type in tree_types:
            kernel = kernels.get(tree_type)
            structure_valid = operations.parameter_kernel_structure_valid(kernel)
            if not structure_valid:
                kernel = operations.build_kernel(
                    tree_type, prepared, prepared.space,
                    operations.signature(tree_type, values, prepared.space),
                    banks, old_active, old_generation,
                )
                created.append(kernel)
                kernel[PARAMETER_OWNER] = owner
                if owner_node is not None:
                    kernel[PARAMETER_OWNER_NODE] = owner_node
                kernels[tree_type] = kernel
                structure_valid = operations.parameter_kernel_structure_valid(kernel)
            if not structure_valid:
                return {"clean": False}
            kernel[PARAMETER_ACTIVE_BANK] = old_active
            kernel[PARAMETER_GENERATION] = old_generation
            kernel[PARAMETER_SIGNATURE] = banks[old_active].get(PARAMETER_SIGNATURE)
        transaction.kernels = kernels
        transaction.metadata_before = tuple(
            (kernel, key, kernel.get(key))
            for kernel in kernels.values()
            for key in (PARAMETER_ACTIVE_BANK, PARAMETER_GENERATION,
                        PARAMETER_SIGNATURE, operations.kernel_signature_key)
        )
        verified_banks = banks if fresh or repair else (banks[candidate_bank],)
        return {"clean": all(
            operations.parameter_role_receipt_matches(image, role, content_signatures[role])
            for primary in verified_banks
            for role, image in parameter_bank_images(primary).items()
        ) and all(
            primary.get(PARAMETER_SIGNATURE) == preparation_signature
            and parameter_bundle_receipt_matches(primary)
            for primary in verified_banks
        )}

    def selected(bank, *, verify_bindings=False):
        return all(
            kernel.get(PARAMETER_ACTIVE_BANK) == bank
            and kernel.get(PARAMETER_GENERATION) == generation
            and kernel.get(PARAMETER_SIGNATURE) == preparation_signature
            and tuple(kernel.get(key) for key in PARAMETER_BANK_BINDINGS) == resource.banks
            and resource.banks[bank].get(PARAMETER_SIGNATURE) == preparation_signature
            and kernel.get(operations.kernel_signature_key) == operations.signature(
                kernel.bl_idname, values, prepared.space)
            # Full binding verification also checks the native selector.
            and (operations.parameter_kernel_structure_valid(kernel) if verify_bindings
                 else operations.read_parameter_selector(kernel) == bank)
            for kernel in transaction.kernels.values()
        )

    def select(bank, _errors):
        if not complete():
            raise RuntimeError("Grade readers changed before bank selection")
        for kernel in transaction.kernels.values():
            operations.set_parameter_selector(kernel, bank)
            kernel[PARAMETER_ACTIVE_BANK] = bank
            kernel[PARAMETER_GENERATION] = generation
            kernel[PARAMETER_SIGNATURE] = preparation_signature
            tree_type = kernel.bl_idname
            kernel[operations.kernel_signature_key] = operations.signature(
                tree_type, values, prepared.space,
            )
        for record in users:
            if not reader_allowed(record):
                raise RuntimeError("Grade reader changed during bank selection")
            node = record["node"]
            kernel = transaction.kernels[node.id_data.bl_idname]
            if operations.kernel_for_node(node) != kernel:
                operations.replace_node_kernel(node, kernel)
        if not selected(bank) or any(
                operations.kernel_for_node(node) != transaction.kernels[node.id_data.bl_idname]
                for node, _previous in transaction.outer_before):
            raise RuntimeError("Grade parameter selector readback did not match the staged bank")
        return {"selected_bank": bank}

    def installed(record):
        node = record["node"]
        kernel = transaction.kernels[node.id_data.bl_idname]
        state = record["state"]
        # A permitted lagging gesture/playback preview has this installed
        # signature, even when the desired settings have already advanced.
        return (state.error is None and state.applied_quality == "full"
                and state.applied_signature == kernel.get(operations.kernel_signature_key)
                and operations.kernel_for_node(node) == kernel and operations.output_bound(node))

    def deliver(candidate_bank, _errors):
        resources.publish(resource, candidate_bank, generation)
        resource.trees = transaction.kernels
        active_images = parameter_bank_images(resource.image)
        for role in PARAMETER_ROLES:
            operations.invalidate_grade_parameters(active_images[role])
        transaction.receipt_before = operations.record_compositor_bindings(users)
        delivery_errors = []
        for record in users:
            if not reader_allowed(record):
                raise RuntimeError("Grade reader changed during bank delivery")
            event_kind = ("recovery_result" if record["state"].error is not None
                          else "installation_result")
            delivery_errors.extend(operations.dispatch(record["node"], node_policy.Event(
                event_kind,
                operations.signature(record["node"].id_data.bl_idname,
                                     values, prepared.space),
                playback_preview=operations.playback_preview(record, playback_session),
            ), recovery=recovery))
        if delivery_errors:
            raise ExceptionGroup("Grade installation delivery failed", delivery_errors)
        if not complete():
            return {"complete": False}
        operations.tag_compositor_outputs(users)
        # Notification can re-enter Blender. Observe the actual bindings again
        # after all callbacks, including unchanged readers sharing this kernel.
        if not complete():
            return {"complete": False}
        verified = (resource.active_bank == candidate_bank and resource.generation == generation
                    and selected(candidate_bank, verify_bindings=True)
                    and all(installed(record) for record in readers.values()))
        return {"complete": True, "verified": verified}

    def restore_selector(bank, _errors):
        if not complete():
            raise RuntimeError("Grade readers changed before selector restoration")
        restoration_errors = []
        kernels = transaction.kernels.values()
        for kernel in kernels:
            try:
                operations.set_parameter_selector(kernel, bank)
                for key, value in ((PARAMETER_ACTIVE_BANK, old_active),
                                   (PARAMETER_GENERATION, old_generation)):
                    write_metadata(((kernel, key, value),))
            except Exception as error:
                restoration_errors.append(error)
        for record, (node, previous) in zip(users, transaction.outer_before, strict=True):
            try:
                if not reader_allowed(record):
                    raise RuntimeError("Grade reader changed before bank rollback")
                if operations.kernel_for_node(node) != previous:
                    operations.replace_node_kernel(node, previous)
            except Exception as error:
                restoration_errors.append(error)
        for entry in transaction.metadata_before:
            try:
                write_metadata((entry,))
            except Exception as error:
                restoration_errors.append(error)
        try:
            resources.restore(resource, old_active, old_generation)
            resource.trees = transaction.previous_trees
        except Exception as error:
            restoration_errors.append(error)
        if transaction.receipt_before is not None:
            try:
                operations.restore_compositor_bindings(transaction.receipt_before)
            except Exception as error:
                restoration_errors.append(error)
        selected = set()
        for kernel in kernels:
            try:
                selected.add(operations.read_parameter_selector(kernel))
            except Exception as error:
                restoration_errors.append(error)
        if selected != {bank}:
            restoration_errors.append(RuntimeError(
                f"Grade bank selector restoration readback did not match bank {bank}"
            ))
        if restoration_errors:
            raise ExceptionGroup("Grade bank selector restoration failed", restoration_errors)
        return {"selected_bank": selected.pop()}

    subscriptions = None
    additional = {}

    def fail_closed(_bank, errors):
        nonlocal subscriptions
        if subscriptions is None:
            # Observe other owners only on failure. A native reader can still
            # share our images after being assigned a different Grade.
            subscriptions = {
                pointer: (record, record.get("source"))
                for pointer, record in operations.node_stores.items()
            }
        error = errors[0] if errors else RuntimeError("Grade bank publication failed")
        installation_errors = []
        for record in readers.values():
            try:
                if not reader_allowed(record):
                    continue
                installation_errors.extend(operations.fail_installation(
                    (record,), None, error, recovery=recovery))
            except Exception as failure:
                installation_errors.append(failure)
        # A damaged active bank may still have unregistered native readers.
        # Reserve the global scan for failure and repair, never a slider update.
        live = set()
        remaining = False
        try:
            native = operations.all_grade_nodes() if current() else ()
        except Exception as failure:
            installation_errors.append(failure)
            native = ()
        for node in native:
            if not current():
                break
            pointer = node.as_pointer()
            admitted = lifecycle.admits(recovery, pointer)
            same_source = operations.source_matches(node, prepared.space)
            if admitted and same_source:
                live.add(pointer)
            kernel = operations.kernel_for_node(node)
            shares_bank = resource.banks is not None and kernel is not None and any(
                kernel.get(key) in resource.banks for key in PARAMETER_BANK_BINDINGS)
            remaining |= shares_bank
            if pointer in readers:
                continue
            previous, owner = subscriptions.get(pointer, (None, None))
            unchanged = operations.node_stores.get(pointer) is previous and (
                previous is None or previous.get("source") is owner and previous["node"] == node)
            if bank_policy.protect_native(admitted, unchanged, shares_bank,
                                          previous is not None, same_source):
                try:
                    installation_errors.extend(operations.dispatch(
                        node, node_policy.Event("installation_result", error=str(error)),
                        recovery=recovery))
                    if previous is None:
                        previous = operations.node_stores.get(pointer)
                    additional[pointer] = node, previous
                except Exception as failure:
                    installation_errors.append(failure)
        if installation_errors:
            raise ExceptionGroup("Could not establish the Grade error output",
                                 installation_errors)
        return {
            "complete": not remaining and live == readers.keys() and complete(),
            "verified": (current()
                         and all(operations.error_output_installed(record["node"])
                                 for record in readers.values())
                         and all(operations.node_stores.get(pointer) is record
                                 and operations.error_output_installed(node)
                                 for pointer, (node, record) in additional.items())),
        }

    def guarded(operation):
        def run(bank, errors):
            with resources.gate.graph_commit():
                if not current():
                    return {}
                return operation(bank, errors)
        return run

    actions = {
        "stage": stage,
        "repair": guarded(lambda bank, errors: stage(bank, errors, repair=True)),
        "select": select,
        "deliver": deliver,
        "restore_selector": guarded(restore_selector),
        # Each node's fallback consumer rechecks the gate itself and retains
        # a retry when a native reader blocks an ordinary publication.
        "fail_closed": fail_closed,
    }
    if recording is not None:
        def observe(name, action):
            return lambda bank, errors: timed(name, action, bank, errors)

        actions = {name: observe(f"publication_{name}", action) for name, action in actions.items()}
    publication = run_bank_publication(
        old_active, actions, admitted=admitted, active_valid=active_valid, current=current,
    )
    if recording is not None:
        recording.emit("grade_publication_attempt", start_ns=transaction_started,
                       end_ns=perf_counter_ns(), outcome=publication.outcome,
                       preparation_signature=preparation_signature, generation=generation)
    transaction_errors = list(publication.errors)
    if publication.outcome == "committed":
        if recording is not None:
            for record in users:
                state = record["state"]
                if (recording.matches_node(record["node"].as_pointer())
                        and state.applied_signature is not None and state.error is None):
                    recording.publication(
                        state.applied_signature, generation, desired_signature=state.desired_signature,
                        preparation_signature=preparation_signature, bank=resource.active_bank,
                        source_xy=tuple(float(value) for value in prepared.linear.settings.source_xy),
                    )
        previous = [
            tree for node, tree in transaction.outer_before
            if tree != transaction.kernels.get(node.id_data.bl_idname)
        ]
        previous.extend(
            tree for kind, tree in transaction.previous_trees.items()
            if tree != transaction.kernels.get(kind)
        )
        errors = list(operations.retire_kernels(tuple(previous))) if previous else []
        errors.extend(resources.reclaim(resource, operations.remove_parameter_image))
        transaction_errors.extend(errors)
    elif publication.outcome == "failed_closed":
        resource.trees = {}
        if not transaction_errors:
            transaction_errors.append(RuntimeError(
                "Grade bank publication ended " + publication.outcome
            ))
        previous = tuple(tree for _node, tree in transaction.outer_before)
        errors = list(operations.retire_kernels(tuple((*created, *previous))))
        errors.extend(resources.reclaim(resource, operations.remove_parameter_image))
        transaction_errors.extend(errors)
    else:
        transaction_errors.append(RuntimeError(
            "Grade bank publication could not establish a reliable output"
        ))

    diagnostic_nodes = []
    for record in tuple(operations.node_stores.values()):
        if record.get("source") != source:
            continue
        try:
            if record["node"].as_pointer():
                diagnostic_nodes.append(record["node"])
        except ReferenceError:
            continue
    failures = []
    for error in transaction_errors:
        failures.append((tuple(diagnostic_nodes), error))
        message = "recovered during" if publication.outcome == "committed" else "failed during"
        print(f"Perceptual Grade bank publication {message} publication:", error)
    return tuple(failures)
