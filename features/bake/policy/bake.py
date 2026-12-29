"""Serialized bake requests and per-node baked-output policy."""

# pg-book: technical-report/en#grade-policy.bake

from dataclasses import dataclass
from typing import Literal, Optional


MAX_ACCEPTED = 8


@dataclass(frozen=True)
class State:
    phase: Literal[
        "idle", "queued", "checking", "freezing", "frozen",
        "running", "pausing", "cancelling", "ready",
        "publishing", "activating", "restoring", "containing",
        "containment_pending", "terminal",
    ]
    signature: Optional[str] = None


@dataclass(frozen=True)
class Event:
    kind: Literal[
        "request", "advance", "prepared", "freeze", "frozen", "deferred", "phase_failed",
        "submitted", "completed", "publish", "published",
        "activated", "invalidate", "pause", "cancelled", "close",
        "restored", "contained", "retry_containment", "reset",
    ]
    signature: Optional[str] = None
    current_signature: Optional[str] = None
    successful: bool = False
    error: Optional[str] = None
    image_invalid: bool = False
    inventory_complete: bool = False
    readers_blocked: bool = False
    kernels_verified: bool = False


@dataclass(frozen=True)
class Effects:
    action: Optional[str] = None
    error: Optional[str] = None


@dataclass(frozen=True)
class Output:
    mode: Literal["live", "baked", "error"]
    error: Optional[str] = None


@dataclass(frozen=True)
class BindingEffects:
    receipt_signature: Optional[str] = None


def binding_policy(current_signature: Optional[str], artifact_valid: bool,
                   domains_match: bool) -> BindingEffects:
    """An explicit managed Image selection establishes this reader's baseline."""
    if artifact_valid and domains_match and current_signature is not None:
        return BindingEffects(current_signature)
    return BindingEffects()


def new() -> State:
    return State("idle")


def can_enqueue(accepted_count: int, node_busy: bool) -> bool:
    """Bound the caller-owned accepted-request queue and reserve one node."""
    return 0 <= accepted_count < MAX_ACCEPTED and not node_busy


def _current(state: State, event: Event) -> bool:
    return state.signature is not None and event.current_signature == state.signature


def next_turn(work: bool, publication: bool, served_publication: bool) -> Optional[str]:
    """Alternate lanes while both have demand, including recovery retries."""
    if publication and (not work or not served_publication):
        return "publish"
    return "work" if work else None


def can_overtake(known: bool, same_destination: bool, reads_previous: bool,
                 previous_reads: bool) -> bool:
    """An earlier request reserves its Image and its inputs until retirement."""
    return known and not same_destination and not reads_previous and not previous_reads


def reader_owned(same_generation: bool, expected_binding: bool, same_operation: bool) -> bool:
    """Authorize each reader write immediately before touching its RNA."""
    return same_generation and expected_binding and same_operation


def restoration_allowed(same_generation: bool, same_operation: bool,
                        complete: bool, same_readers: bool) -> bool:
    return same_generation and same_operation and complete and same_readers


def reader_verified(receipt: bool, selection: bool, binding: bool) -> bool:
    return receipt and selection and binding


def containment_verified(blocked: bool, same_generation: bool, verified: bool) -> bool:
    """An apparent successful blocking pass cannot stand in for fresh readback."""
    return blocked and same_generation and verified


def reader_retry(same_generation: bool, requeued: bool, delivered: bool) -> bool:
    """A reader callback can queue newer demand while synchronizing a branch."""
    return same_generation and (requeued or not delivered)


def step(state: State, event: Event) -> tuple[State, Effects]:
    """Authorize one request transition; the adapter executes its effects."""
    if state.phase == "terminal":
        return state, Effects()

    if event.kind == "reset":
        # A lifecycle replacement supersedes the IDs and *every* pending
        # transaction receipt, including a reset inside the blocking pass.
        # Physical helper attempts still have to retire independently.
        if state.phase in (
                "publishing", "activating", "restoring", "containing", "containment_pending"):
            return State("terminal"), Effects("discard")
        return state, Effects()

    if event.kind == "request":
        if (state.phase != "idle"
                or event.signature is None or event.signature == ""):
            return state, Effects()
        queued = State("queued", event.signature)
        return queued, Effects("enqueue")

    if event.kind == "phase_failed" and state.phase in (
            "queued", "checking", "freezing", "frozen", "ready"):
        return State("terminal"), Effects("retire", event.error)

    if event.kind == "deferred":
        if state.phase in ("queued", "checking", "freezing"):
            return State("queued", state.signature), Effects("requeue")
        if state.phase == "frozen":
            return state, Effects("requeue")
        if state.phase == "ready":
            return state, Effects("queue_publication")
        return state, Effects()

    if event.kind == "advance":
        if state.phase not in ("queued", "checking", "frozen"):
            return state, Effects()
        if not _current(state, event):
            return State("terminal"), Effects("discard")
        if state.phase == "queued":
            return state, Effects("prepare")
        if state.phase == "checking":
            return state, Effects("inspect")
        return State("running", state.signature), Effects("start")

    if event.kind == "prepared":
        if state.phase != "queued":
            return state, Effects()
        if not _current(state, event):
            return State("terminal"), Effects("discard")
        # A completed preparation only schedules a fresh inspection. No
        # readiness observation survives the turn that made it.
        return (State("checking", state.signature) if event.successful else state,
                Effects("requeue"))

    if ((event.kind == "freeze" and state.phase == "checking")
            or (event.kind == "frozen" and state.phase == "freezing")):
        if not _current(state, event):
            return State("terminal"), Effects("discard")
        if not event.kernels_verified:
            return State("queued", state.signature), Effects("requeue")
        if event.kind == "freeze":
            return State("freezing", state.signature), Effects("freeze")
        return State("frozen", state.signature), Effects("retain")

    if event.kind == "submitted" and state.phase in ("cancelling", "pausing"):
        # create_job can invoke callbacks before the native handle exists.
        return state, Effects("cancel")

    if event.kind == "pause":
        if state.phase != "running":
            return state, Effects()
        return State("pausing", state.signature), Effects("cancel")

    if event.kind == "completed":
        if state.phase not in ("running", "pausing", "cancelling"):
            return state, Effects()
        if state.phase == "cancelling":
            terminal = State("terminal")
            return terminal, Effects("discard", "Bake request cancelled")
        if not event.successful:
            error = ("Bake failed" if event.error is None else event.error)
            terminal = State("terminal")
            return terminal, Effects("retire", error)
        if not _current(state, event):
            terminal = State("terminal")
            return terminal, Effects("discard")
        ready = State("ready", state.signature)
        return ready, Effects("queue_publication")

    if event.kind == "publish":
        if state.phase != "ready":
            return state, Effects()
        if not _current(state, event):
            terminal = State("terminal")
            return terminal, Effects("discard")
        publishing = State("publishing", state.signature)
        return publishing, Effects("publish")

    if event.kind == "published":
        if state.phase != "publishing":
            return state, Effects()
        if not event.successful or not _current(state, event):
            if event.error is not None:
                error = event.error
            elif not event.successful:
                error = "Bake publication failed"
            else:
                error = "Bake inputs changed before publication"
            return State("restoring"), Effects("rollback", error)
        activating = State("activating", state.signature)
        return activating, Effects("activate")

    if event.kind == "activated":
        if state.phase != "activating":
            return state, Effects()
        if event.successful and _current(state, event):
            terminal = State("terminal")
            return terminal, Effects("retire")
        error = "Bake activation failed" if event.error is None else event.error
        return State("restoring"), Effects("rollback", error)

    if event.kind == "restored" and state.phase == "restoring":
        return ((State("terminal"), Effects("retire")) if event.successful
                else (State("containing"), Effects("contain")))

    if event.kind == "contained" and state.phase == "containing":
        if event.image_invalid and event.inventory_complete and event.readers_blocked:
            return State("terminal"), Effects("retire")
        return State("containment_pending"), Effects("retry")

    if state.phase == "containment_pending":
        if event.kind == "retry_containment":
            return State("containing"), Effects("contain")
        return state, Effects()

    if event.kind == "invalidate":
        if event.current_signature == state.signature:
            return state, Effects()
        if state.phase == "running":
            cancelling = State("cancelling", state.signature)
            return cancelling, Effects("cancel")
        if state.phase == "pausing":
            return State("cancelling", state.signature), Effects()
        if state.phase in ("queued", "checking", "freezing", "frozen", "ready"):
            terminal = State("terminal")
            return terminal, Effects("discard")
        if state.phase in ("publishing", "activating"):
            # Even if the signature later matches again, a withdrawal during
            # a native callback must roll back at that callback's receipt.
            return State(state.phase), Effects()
        return state, Effects()

    if event.kind == "cancelled":
        if state.phase == "pausing":
            if _current(state, event):
                return State("frozen", state.signature), Effects("requeue")
            return State("terminal"), Effects("discard")
        if state.phase != "cancelling":
            return state, Effects()
        terminal = State("terminal")
        return terminal, Effects("retire")

    if event.kind == "close":
        if state.phase in ("queued", "checking", "freezing", "frozen", "ready"):
            terminal = State("terminal")
            return terminal, Effects("discard")
        if state.phase in ("running", "pausing"):
            cancelling = State("cancelling", state.signature)
            return cancelling, Effects("cancel" if state.phase == "running" else None)
        if state.phase in ("publishing", "activating"):
            return State(state.phase), Effects()
        return state, Effects()

    return state, Effects()


def publish_image_validity(packed_clean: bool, metadata_verified: bool) -> bool:
    """Publish the durable schema last on both upload and restoration."""
    return packed_clean and metadata_verified


def invalidation_scope(complete: bool, matched: bool) -> Optional[str]:
    """A missing ID may have been any tracked input, including a pending request."""
    if not complete:
        return "all"
    return "matched" if matched else None


def input_change(same_ids: bool, same_route: bool, revised: bool,
                 became_dirty: bool) -> Optional[str]:
    """Reject either change for work in flight. Only source edits are durable."""
    if revised or became_dirty or (same_route and not same_ids):
        return "source"
    if not same_ids:
        return "route"
    return None


def restored_source_stale(baseline_matches: Optional[bool], pending: bool) -> bool:
    """An absent baseline cannot certify the restored pixels as fresh."""
    return pending or baseline_matches is None or not baseline_matches


def bake_toggle_available(artifact_valid: bool,
                          live_error: Optional[str] = None) -> bool:
    """A valid managed artifact remains selectable while its freshness is warned separately."""
    return live_error is None and artifact_valid


def persist_source_invalidation(has_receipt: bool, source_changed: bool) -> bool:
    """Authorize a durable invalidation marker only for a tracked source event."""
    return has_receipt and source_changed


def output_policy(use_bake: bool, artifact_valid: bool,
                  live_error: Optional[str] = None) -> Output:
    """Select output from artifact validity and live-kernel health."""
    if live_error is not None:
        return Output("error", live_error)
    if not use_bake:
        return Output("live")
    if not artifact_valid:
        return Output("error", "Bound bake Image is unavailable or invalid")
    return Output("baked")


