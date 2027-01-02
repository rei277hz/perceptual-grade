"""Scalar decisions for one transient Vectorscope scope."""

# pg-book: technical-report/en#grade-policy.vectorscope

from dataclasses import dataclass, replace
from typing import Literal, Optional


def publication(success: bool, active: bool, same_source: bool,
                exact: bool, display_newer: bool) -> Optional[str]:
    """The whole publication decision, evaluated against the live receipts."""
    if not active or not same_source:
        return None
    if not success:
        return "failure" if exact else None
    if exact:
        return "current"
    return None if display_newer else "retained"


def display_current(published: bool, revision_matches: bool, source_valid: bool) -> bool:
    return published and revision_matches and source_valid


@dataclass(frozen=True)
class ScopeState:
    # The latest generation is live exactly while a source is requested.
    # Keep the counter across release so an old ticket cannot match a reopened scope.
    generation: int = 0
    capture_signature: Optional[str] = None
    source_signature: Optional[str] = None
    analysis_signature: Optional[str] = None
    source_generation: Optional[int] = None
    # A current error belongs to this revision. Unavailable sources retain
    # their error revision even when there is no demand.
    revision: Optional[int] = None
    queued: bool = False
    active_generation: Optional[int] = None
    active_capture_signature: Optional[str] = None
    published_capture_generation: Optional[int] = None
    published_for_demand: bool = False
    failure_error: Optional[str] = None


@dataclass(frozen=True)
class SchedulerState:
    busy: bool = False


@dataclass(frozen=True)
class State:
    scope: ScopeState
    scheduler: SchedulerState


def playback_boundary(playing: bool, begin: bool, shutting_down: bool) -> Optional[bool]:
    """Change the scene once, independently of individual editor admission."""
    if playing == begin or begin and shutting_down:
        return None
    return begin


@dataclass(frozen=True)
class PlaybackDecision:
    offer_capture: bool = False
    pin_signature: Optional[str] = None
    release: bool = False
    error: Optional[str] = None


def belongs_to_source(ticket: Optional[int], source: Optional[int]) -> bool:
    """A new source starts at a fresh ticket, including after release or reset."""
    return source is not None and ticket is not None and ticket >= source


def _capture_owner(scope: ScopeState, worker_generation: Optional[int]) -> bool:
    return (
        worker_generation is not None and worker_generation == scope.active_generation
        and belongs_to_source(scope.active_generation, scope.source_generation)
        and scope.capture_signature is not None
        and scope.active_capture_signature == scope.capture_signature
    )


def playback_admission(scope: ScopeState, cached: bool = False,
                       worker_generation: Optional[int] = None,
                       previous_signature: Optional[str] = None,
                       domain_matches: bool = False, can_offer: bool = False,
                       error: Optional[str] = None) -> PlaybackDecision:
    """Select frozen pixels or the exact helper still producing them."""
    failure = error if error is not None else scope.failure_error
    if failure is not None:
        return PlaybackDecision(release=True, error=failure)
    if scope.source_generation is None or scope.capture_signature is None:
        return PlaybackDecision(release=True)
    if cached or _capture_owner(scope, worker_generation):
        return PlaybackDecision(pin_signature=scope.capture_signature)
    if previous_signature is not None and domain_matches:
        # A queued request for the newer frame must not run against this pin
        # before the first observation of the frozen input.
        return PlaybackDecision(release=True, pin_signature=previous_signature)
    if can_offer and scope.queued:
        return PlaybackDecision(offer_capture=True)
    return PlaybackDecision(release=True)


def playback_domain(domain_matches: bool) -> PlaybackDecision:
    return PlaybackDecision(release=not domain_matches)


@dataclass(frozen=True)
class CaptureObservation:
    """Fresh observations from the actual acquisition, inside the writer."""

    signature: str
    epoch: Optional[int]
    same_inputs: bool
    upstream_ready: bool


def acquire(scope: ScopeState, generation: int, epoch: int,
            observed: CaptureObservation) -> bool:
    """A queued ticket reserves a turn. Only the matching live source may be read."""
    return (
        _capture_owner(scope, generation)
        and scope.active_capture_signature == observed.signature
        and observed.epoch == epoch
        and observed.same_inputs
        and observed.upstream_ready
    )


def handoff(scope: ScopeState, generation: int, epoch: int,
            before: CaptureObservation, after: CaptureObservation) -> bool:
    """Both the read and its receipt must belong to the same current source."""
    return acquire(scope, generation, epoch, before) and acquire(scope, generation, epoch, after)


def accept_pixels(scope: ScopeState, generation: int, epoch: int, live_epoch: Optional[int],
                  pinned: Optional[str]) -> bool:
    """An immutable playback pin survives frame changes, never a reopened binding."""
    if not result_current(scope, generation):
        return False
    if pinned is not None:
        return _capture_owner(scope, generation) and pinned == scope.active_capture_signature
    return epoch == live_epoch and scope.active_capture_signature == scope.capture_signature


def appearance_generation(scope: ScopeState, generation: int, capture: str, source: str,
                          source_generation: int, analysis: str) -> Optional[int]:
    """Correlate the two Tone plots, including coalesced edits of identical settings."""
    if (scope.source_generation is None or scope.generation < generation
            or scope.capture_signature != capture or scope.source_signature != source
            or scope.source_generation != source_generation):
        return None
    if scope.analysis_signature == analysis:
        return scope.generation
    return generation


def warp_drag(dragging: bool, warmed: bool, playback: bool) -> bool:
    return dragging and warmed and not playback


def warp_trace(same_source: bool, held: Optional[int], band: Optional[int]) -> bool:
    """Every drag carries the disk. A slice belongs to exactly one ring."""
    return same_source and (held is None or held == band)


def drag_binding(same_target: bool, same_stage: bool, same_frame: bool,
                 white_current: bool, output_space: Optional[str],
                 current_space: Optional[str], compression_enabled: bool) -> bool:
    """Only active compression sliders can drag, in their original working space."""
    if not (same_target and same_stage and same_frame and white_current):
        return False
    return output_space is None or (compression_enabled and current_space == output_space)


def drag_action(kind: Literal["edit", "began", "release", "cancel"], owner: bool,
                token: Optional[int], changed: bool = False,
                original: bool = False) -> Optional[str]:
    """Reentrant callbacks can displace the press before its token arrives."""
    if not owner:
        return "retire" if kind == "began" and token is not None else None
    if kind == "cancel":
        return "cancel"
    if kind == "release":
        return "button" if token is None else "confirm"
    if token is not None:
        return "edit"
    if kind == "began":
        return "cancel"
    if not changed:
        return None
    return "begin" if original else "cancel"


@dataclass(frozen=True)
class SchedulerEvent:
    kind: Literal[
        "reconcile", "ready", "poll", "collect_cached", "analysis_started", "pause_capture",
        "playback_capture",
    ]
    task_present: bool = False
    task_configured: bool = False
    renew: bool = False
    wake: bool = False
    phase_admitted: bool = False
    cached_samples: bool = False
    dragging: bool = False
    gpu_required: bool = False
    gpu_reserved: bool = False
    capture_ready: bool = False
    worker_generation: Optional[int] = None
    ticket_generation: Optional[int] = None
    worker_matches: bool = False
    worker_is_analysis: bool = False
    analysis_done: bool = False
    playback_active: Optional[bool] = None
    playback_requested: bool = False


@dataclass(frozen=True)
class SchedulerDecision:
    register_task: bool = False
    wake_task: bool = False
    withdraw_task: bool = False
    prioritize_plot: Optional[bool] = None
    ready: bool = False
    poll_worker: bool = False
    release_gpu: bool = False
    cancel_capture: bool = False
    register_retirement: bool = False
    dispatch_playback_capture: bool = False
    set_playback_scope: Optional[bool] = None


def scheduler_decision(scope: ScopeState, event: SchedulerEvent) -> SchedulerDecision:
    """Authorize one coordinator operation from the current scope receipts."""
    if event.kind == "reconcile":
        active = scope.active_generation is not None
        queued = scope.queued and scope.source_generation is not None
        needed = active or queued and event.phase_admitted
        register = needed and (
            not event.task_present or not event.task_configured or event.renew
        )
        withdraw = not needed and event.task_present
        wake = (
            needed and event.task_present and event.task_configured
            and not event.renew and event.wake
        )
        priority = None
        if needed and (event.task_present or register):
            priority = queued and event.dragging and event.cached_samples
        playback = None
        if event.playback_active is not None and (event.task_present or register):
            playback = event.playback_active
        return SchedulerDecision(
            register_task=register,
            wake_task=wake,
            withdraw_task=withdraw,
            prioritize_plot=priority,
            set_playback_scope=playback,
        )

    owner = (
        event.worker_matches
        and
        event.worker_generation is not None
        and event.ticket_generation == event.worker_generation
        and scope.active_generation == event.worker_generation
    )
    if event.kind == "ready":
        if owner:
            return SchedulerDecision(ready=True)
        # Capture workers can be paused by the shared scheduler. CPU analysis
        # workers cannot be handed off, so another scope must wait for its
        # owner to poll and retire it.
        if (event.worker_matches and not owner) or event.worker_is_analysis:
            return SchedulerDecision()
        queued = scope.queued and scope.source_generation is not None
        return SchedulerDecision(ready=(
            queued and event.phase_admitted
            and (not event.gpu_required or event.gpu_reserved)
            and event.capture_ready
        ))
    if event.kind == "poll":
        return SchedulerDecision(poll_worker=owner)
    if event.kind == "collect_cached":
        return SchedulerDecision(poll_worker=(
            event.worker_matches and event.cached_samples and event.analysis_done
            and event.playback_active == False
            and _capture_owner(scope, event.worker_generation)
        ))
    if event.kind == "analysis_started":
        return SchedulerDecision(release_gpu=owner and event.gpu_reserved)
    if event.kind == "pause_capture":
        return SchedulerDecision(
            cancel_capture=owner,
            register_retirement=owner,
        )
    if event.kind == "playback_capture":
        queued = (
            event.playback_requested
            and event.phase_admitted
            and event.task_present and event.task_configured
            and scope.source_generation is not None
            and scope.queued
            and event.worker_generation is None
            # An offer still goes through the scheduler's fallible ready check.
            and event.gpu_required and event.gpu_reserved
        )
        return SchedulerDecision(dispatch_playback_capture=queued)
    raise ValueError("Unknown Vectorscope scheduler event")


@dataclass(frozen=True)
class Event:
    kind: Literal[
        "request", "schedule", "schedule_cached", "started", "deferred", "capture_result",
        "release", "unavailable", "reset", "playback_end", "target_result",
    ]
    capture_signature: Optional[str] = None
    source_signature: Optional[str] = None
    analysis_signature: Optional[str] = None
    cache_available: bool = False
    ticket_generation: Optional[int] = None
    success: bool = False
    error: Optional[str] = None
    ready: bool = True
    revision: int = 0
    allow_lagging: bool = True
    resume: bool = False
    playback_active: bool = False
    offered_generation: Optional[int] = None
    dragging: bool = False
    provisional: bool = False


@dataclass(frozen=True)
class Effects:
    enqueue: bool = False
    remove_queue: bool = False
    start: bool = False
    publish: bool = False
    retain_preview: bool = False
    retain_samples: bool = False
    clear: bool = False
    cancel: bool = False
    release_playback: bool = False


@dataclass(frozen=True)
class Transition:
    state: State
    effects: Effects


@dataclass(frozen=True)
class Readout:
    status: str
    error: Optional[str]
    show_plot: bool


@dataclass(frozen=True)
class EditorReadout:
    visible: bool
    input_status: str
    input_error: Optional[str]
    input_show_plot: bool
    appearance_status: str
    appearance_error: Optional[str]
    appearance_show_plot: bool


def initial_state() -> State:
    return State(ScopeState(), SchedulerState())


def cached_drag_matches(scope: ScopeState, event: Event) -> bool:
    return (
        event.dragging and event.ready and event.cache_available and not event.playback_active
        and scope.revision == event.revision and scope.generation == event.ticket_generation
        and scope.capture_signature is not None and scope.capture_signature == event.capture_signature
    )


def step(state: State, event: Event) -> Transition:
    """Apply one scoped event and return authorized effects."""
    scope = state.scope
    scheduler = state.scheduler

    if event.kind == "request":
        same_demand = (
            scope.source_generation is not None
            and scope.capture_signature == event.capture_signature
            and scope.source_signature == event.source_signature
            and scope.analysis_signature == event.analysis_signature
            and scope.revision == event.revision
        )
        same_source = (
            scope.source_signature is not None
            and scope.source_signature == event.source_signature
        )
        if same_demand:
            return Transition(State(scope, scheduler), Effects())

        generation = scope.generation + 1
        source_generation = (
            scope.source_generation
            if same_source and scope.source_generation is not None
            else generation
        )
        active_same_capture = (
            belongs_to_source(scope.active_generation, source_generation)
            and scope.active_capture_signature == event.capture_signature
        )
        enqueue = not (event.cache_available or active_same_capture)
        updated = replace(
            scope,
            generation=generation,
            capture_signature=event.capture_signature,
            source_signature=event.source_signature,
            analysis_signature=event.analysis_signature,
            source_generation=source_generation,
            revision=event.revision,
            queued=enqueue,
            published_capture_generation=(
                generation if event.cache_available else scope.published_capture_generation
            ),
            published_for_demand=event.cache_available,
            failure_error=None,
        )
        return Transition(
            State(updated, scheduler),
            Effects(
                enqueue=enqueue,
                remove_queue=scope.queued and not enqueue,
                publish=event.cache_available,
            ),
        )

    if event.kind in ("schedule", "schedule_cached"):
        if scheduler.busy:
            return Transition(state, Effects())
        if not scope.queued or scope.source_generation is None:
            return Transition(state, Effects())
        # A refresh offers the observed ticket once. A replacement keeps
        # its queue position and must earn its own admission.
        if event.kind == "schedule_cached" and not cached_drag_matches(scope, event):
            return Transition(state, Effects())
        if event.ticket_generation != scope.generation:
            return Transition(state, Effects(remove_queue=True))
        if event.playback_active:
            opening = event.offered_generation == event.ticket_generation
            frozen = (event.cache_available and event.capture_signature is not None
                      and event.capture_signature == scope.capture_signature)
            if not opening and not frozen:
                return Transition(state, Effects(release_playback=True))
        scope = replace(
            scope,
            active_generation=event.ticket_generation,
            active_capture_signature=scope.capture_signature,
        )
        scheduler = replace(scheduler, busy=True)
        return Transition(State(scope, scheduler), Effects(start=True))

    if event.kind == "started":
        if event.ticket_generation is None or scope.active_generation != event.ticket_generation:
            return Transition(state, Effects())
        remove_queue = scope.queued and scope.generation == event.ticket_generation
        if remove_queue:
            scope = replace(scope, queued=False)
        # The host can release the editor inside helper creation. At that
        # point no job existed for the original cancellation effect to reach.
        return Transition(State(scope, scheduler), Effects(
            remove_queue=remove_queue,
            cancel=not _capture_owner(scope, event.ticket_generation),
        ))

    if event.kind == "deferred":
        if event.ticket_generation is None or scope.active_generation != event.ticket_generation:
            return Transition(state, Effects())
        # Playback can finish a capture it already owns, but cannot replace
        # that capture once it retires without frozen pixels.
        release = (event.playback_active and not event.cache_available
                   and scope.source_generation is not None)
        resume = (event.resume and not release and scope.source_generation is not None
                  and not scope.queued and not scope.published_for_demand)
        scope = replace(
            scope,
            active_generation=None,
            active_capture_signature=None,
            queued=resume or scope.queued,
        )
        scheduler = replace(scheduler, busy=False)
        return Transition(State(scope, scheduler),
                          Effects(enqueue=resume, release_playback=release))

    if event.kind == "capture_result":
        active = event.ticket_generation is not None and scope.active_generation == event.ticket_generation
        exact = (
            scope.source_generation is not None
            and scope.capture_signature == scope.active_capture_signature
            and scope.revision == event.revision
            and (event.analysis_signature is None or event.analysis_signature == scope.analysis_signature)
        )
        same_source = (
            belongs_to_source(scope.active_generation, scope.source_generation)
            and (exact or event.allow_lagging)
        )
        display_newer = (
            scope.published_capture_generation is not None
            and event.ticket_generation is not None
            and scope.published_capture_generation > event.ticket_generation
        )
        decision = publication(event.success, active, same_source, exact, display_newer)
        if not active:
            return Transition(state, Effects())
        publish = decision in ("current", "retained") and not event.provisional
        retain_preview = (
            decision in ("current", "retained") and event.provisional and not display_newer
            and not event.playback_active and not scope.published_for_demand
            and scope.active_capture_signature == scope.capture_signature
        )
        published_capture_generation = scope.published_capture_generation
        if publish or retain_preview:
            published_capture_generation = event.ticket_generation
        failure_error = scope.failure_error
        if decision == "failure":
            failure_error = event.error if event.error is not None else "Vectorscope capture failed"
        remove_queue = scope.queued and scope.generation == event.ticket_generation
        # Requests for another analysis of the same pixels coalesce while the
        # worker runs. Its samples are valid even if the old reducer failed.
        resume = (
            scope.generation != event.ticket_generation
            and not scope.published_for_demand
            and not scope.queued
            and belongs_to_source(scope.active_generation, scope.source_generation)
            and scope.capture_signature == scope.active_capture_signature
            and event.analysis_signature is not None
            and event.analysis_signature != scope.analysis_signature
        )
        retain_samples = resume or (event.success and same_source)
        # A failed helper cannot be replaced during playback. Revoke an
        # empty pin even when a newer revision suppresses its error.
        release_playback = (
            event.playback_active and _capture_owner(scope, event.ticket_generation)
            and not (event.cache_available or retain_samples)
        )
        scope = replace(
            scope,
            active_generation=None,
            active_capture_signature=None,
            queued=resume or (scope.queued and not remove_queue),
            published_capture_generation=published_capture_generation,
            published_for_demand=decision == "current" if publish else scope.published_for_demand,
            failure_error=failure_error,
        )
        scheduler = replace(scheduler, busy=False)
        return Transition(
            State(scope, scheduler),
            Effects(
                remove_queue=remove_queue,
                enqueue=resume,
                publish=publish,
                retain_preview=retain_preview,
                retain_samples=retain_samples,
                release_playback=release_playback,
            ),
        )

    if event.kind == "target_result":
        # Only the retained Linear trace can acquire its separately computed target.
        if (scope.published_for_demand or scope.failure_error is not None
                or not belongs_to_source(event.ticket_generation, scope.source_generation)
                or event.ticket_generation != scope.published_capture_generation
                or event.capture_signature != scope.capture_signature
                or event.analysis_signature != scope.analysis_signature
                or event.revision != scope.revision):
            return Transition(state, Effects())
        if not event.success:
            error = event.error if event.error is not None else "White-target selection failed"
            return Transition(State(replace(scope, failure_error=error), scheduler), Effects())
        return Transition(State(replace(scope, published_for_demand=True), scheduler),
                          Effects(publish=True))

    if event.kind in ("release", "unavailable", "playback_end", "reset"):
        unavailable = event.kind == "unavailable"
        keep_display = event.kind == "playback_end"
        failure_error = event.error if event.error is not None else "Vectorscope source is unavailable"
        if (
            unavailable
            and scope.source_generation is None
            and scope.revision == event.revision
            and scope.failure_error == failure_error
        ):
            return Transition(state, Effects())
        # An outstanding worker retains its slot until its own retirement receipt.
        cleared = ScopeState(
            generation=scope.generation,
            active_generation=scope.active_generation,
            active_capture_signature=scope.active_capture_signature,
            published_capture_generation=scope.published_capture_generation if keep_display else None,
            revision=event.revision if unavailable else None,
            failure_error=failure_error if unavailable else None,
        )
        return Transition(
            State(cleared, scheduler),
            Effects(
                remove_queue=scope.queued,
                clear=not keep_display,
                cancel=scope.active_generation is not None and (
                    event.kind == "reset" or scope.source_generation is not None
                ),
            ),
        )

    raise ValueError("Unknown Vectorscope event")


def result_current(state: ScopeState, ticket_generation: int) -> bool:
    return (
        state.active_generation == ticket_generation
        and belongs_to_source(state.active_generation, state.source_generation)
    )


@dataclass(frozen=True)
class AppearanceState:
    """The Tone distribution consumes analysis receipts, never a capture slot."""

    generation: int = 0
    capture_signature: Optional[str] = None
    analysis_signature: Optional[str] = None
    source_generation: Optional[int] = None
    desired_analysis_generation: Optional[int] = None
    published_analysis_generation: Optional[int] = None
    revision: Optional[int] = None
    waiting: bool = False
    display: Optional[str] = None
    failure_error: Optional[str] = None


@dataclass(frozen=True)
class PreviewObservation:
    """Live facts for one overlay draw. No receipt survives the draw."""

    generation: int
    epoch: int
    live_epoch: Optional[int]
    revision: int
    appearance_revision: int
    exact_ticket: bool
    context_matches: bool
    settings_match: bool
    dragging: bool
    cached: bool
    admitted: bool
    playback: bool
    complete: bool
    tone: bool


def preview_allowed(scope: ScopeState, appearance: AppearanceState,
                    draw: PreviewObservation) -> bool:
    """Borrow a completed result without retiring its worker or publishing it."""
    if not (
        draw.dragging and draw.cached and draw.admitted and not draw.playback
        and draw.complete and draw.context_matches and draw.settings_match
        and draw.exact_ticket and draw.generation == scope.generation
        and _capture_owner(scope, draw.generation) and draw.epoch == draw.live_epoch
        and scope.revision == draw.revision
        and scope.failure_error is None and not scope.published_for_demand
        and (scope.published_capture_generation is None
             or scope.published_capture_generation < draw.generation)
    ):
        return False
    # Waiting for the histogram's worker is normal. Its distribution must
    # satisfy the independently observed Tone request in this same draw.
    return not draw.tone or (
        appearance.failure_error is None and appearance.revision == draw.appearance_revision
        and appearance.capture_signature == scope.capture_signature
        and appearance.source_generation == scope.source_generation
        and appearance.analysis_signature == scope.analysis_signature
        and appearance.desired_analysis_generation == draw.generation
        and (appearance.published_analysis_generation is None
             or appearance.published_analysis_generation < draw.generation)
    )


@dataclass(frozen=True)
class AppearanceEvent:
    kind: Literal["request", "result", "release", "unavailable", "reset", "playback_end"]
    capture_signature: Optional[str] = None
    analysis_signature: Optional[str] = None
    source_generation: Optional[int] = None
    analysis_generation: Optional[int] = None
    ticket_generation: Optional[int] = None
    revision: int = 0
    ready: bool = True
    success: bool = False
    error: Optional[str] = None


@dataclass(frozen=True)
class AppearanceEffects:
    action: Optional[str] = None


def new_appearance() -> AppearanceState:
    return AppearanceState()


def appearance_step(state: AppearanceState, event: AppearanceEvent
                    ) -> tuple[AppearanceState, AppearanceEffects]:
    if event.kind in ("request", "result"):
        if (event.source_generation is None or event.analysis_generation is None
                or event.capture_signature is None or event.analysis_signature is None):
            return state, AppearanceEffects()
        same_source = (
            state.capture_signature == event.capture_signature
            and state.source_generation == event.source_generation
            and state.revision == event.revision
        )
        exact = (state.desired_analysis_generation == event.analysis_generation
                 and state.analysis_signature == event.analysis_signature)
        if event.kind == "request":
            if same_source and exact:
                evaluate = state.waiting and event.ready
                return (replace(state, waiting=not event.ready),
                        AppearanceEffects("evaluate" if evaluate else None))
            requested = replace(
                state, generation=state.generation + 1,
                capture_signature=event.capture_signature,
                analysis_signature=event.analysis_signature,
                source_generation=event.source_generation,
                desired_analysis_generation=event.analysis_generation,
                revision=event.revision, waiting=not event.ready,
                display="retained" if state.display is not None else None,
                failure_error=None,
            )
            return requested, AppearanceEffects("evaluate" if event.ready else None)

        if (not same_source or state.generation != event.ticket_generation
                or state.desired_analysis_generation is None
                or event.analysis_generation > state.desired_analysis_generation
                or (state.published_analysis_generation is not None
                    and state.published_analysis_generation > event.analysis_generation)):
            return state, AppearanceEffects()
        if not event.success:
            if not exact:
                return state, AppearanceEffects()
            error = event.error if event.error is not None else "Appearance evaluation failed"
            return replace(state, waiting=False, failure_error=error), AppearanceEffects()
        published = replace(
            state, published_analysis_generation=event.analysis_generation,
            display="current" if exact else "retained",
            waiting=False if exact else state.waiting, failure_error=None,
        )
        return published, AppearanceEffects("publish")

    if event.kind == "playback_end":
        # Keep the plot but forget its analysis order across the playback boundary.
        return (AppearanceState(generation=state.generation,
                                display="retained" if state.display is not None else None),
                AppearanceEffects())
    if event.kind == "unavailable":
        error = event.error if event.error is not None else "Vectorscope source is unavailable"
        if (state.source_generation is None and state.revision == event.revision
                and state.failure_error == error):
            return state, AppearanceEffects()
        return (AppearanceState(generation=state.generation, revision=event.revision,
                                failure_error=error), AppearanceEffects("clear"))
    return AppearanceState(generation=state.generation), AppearanceEffects("clear")


def _readout(requested: bool, waiting: bool, error: Optional[str], published: bool,
             revision_matches: bool, source_valid: bool) -> Readout:
    if not source_valid or waiting:
        return Readout("updating", None, False)
    if error is not None:
        if not revision_matches:
            return Readout("updating", None, False)
        return Readout("error", error, False)
    if not requested:
        return Readout("idle", None, False)
    if not revision_matches:
        return Readout("updating", None, False)
    if display_current(published, revision_matches, source_valid):
        return Readout("current", None, True)
    return Readout("updating", None, True)


def status(state: ScopeState, revision: Optional[int], source_valid: bool) -> Readout:
    return _readout(state.source_generation is not None, False, state.failure_error,
                    state.published_for_demand, revision is None or revision == state.revision,
                    source_valid)


def appearance_status(state: AppearanceState, revision: Optional[int]) -> Readout:
    return _readout(state.source_generation is not None, state.waiting, state.failure_error,
                    state.display == "current", revision is None or revision == state.revision, True)


def playback_readout(readout: EditorReadout) -> EditorReadout:
    """A complete analysis of frozen input can only be an updating plot."""
    return replace(
        readout,
        input_status=(readout.input_status if readout.input_status == "error" else "updating"),
        appearance_status=("updating" if readout.appearance_status in
                           ("current", "retained", "preview", "idle") else readout.appearance_status),
    )


def project(input_state: ScopeState, appearance_state: AppearanceState,
            binding_matches: bool, source_valid: bool, tone: bool,
            compatible: bool, revision: Optional[int],
            appearance_revision: Optional[int]) -> EditorReadout:
    input_readout = status(input_state, revision, source_valid)
    input_show_plot = (
        compatible
        and (input_readout.status == "current" or input_readout.status == "updating")
    )
    if not binding_matches:
        return EditorReadout(False, input_readout.status, input_readout.error,
                             False, "none", None, False)
    if not tone:
        return EditorReadout(True, input_readout.status, input_readout.error,
                             input_show_plot, "none", None, False)
    retained_any = appearance_state.display is not None
    if not source_valid:
        return EditorReadout(True, input_readout.status, input_readout.error,
                             input_show_plot, "updating", None, retained_any)

    appearance_readout = appearance_status(appearance_state, appearance_revision)
    source_capture_current = belongs_to_source(
        input_state.published_capture_generation, input_state.source_generation,
    )
    if input_readout.status == "error" or appearance_readout.status == "error":
        return EditorReadout(
            True, input_readout.status, input_readout.error, input_show_plot,
            "error", (appearance_readout.error if appearance_readout.error is not None
                      else input_readout.error), False,
        )
    # An input publication can trigger a draw before its derived request is observed.
    if (appearance_readout.status == "current" and input_readout.status == "current"
            and appearance_state.source_generation == input_state.source_generation
            and appearance_state.desired_analysis_generation == input_state.generation
            and appearance_state.capture_signature == input_state.capture_signature
            and appearance_state.analysis_signature == input_state.analysis_signature):
        return EditorReadout(True, input_readout.status, input_readout.error,
                             input_show_plot, "current", None, True)
    if source_capture_current:
        return EditorReadout(True, input_readout.status, input_readout.error,
                             input_show_plot, "retained", None, retained_any)
    return EditorReadout(True, input_readout.status, input_readout.error,
                         input_show_plot, "updating", None,
                         retained_any)
