"""Scalar decisions for one transient Vectorscope scope."""

# pg-book: technical-report/en#grade-policy.vectorscope

from dataclasses import dataclass, replace
from typing import Literal, Optional


@dataclass(frozen=True)
class PublicationState:
    active: bool
    same_source: bool
    exact: bool
    display_newer: bool


@dataclass(frozen=True)
class PublicationEvent:
    success: bool


@dataclass(frozen=True)
class PublicationDecision:
    publish: bool
    current: bool
    fail: bool


@dataclass(frozen=True)
class PublicationTransition:
    state: PublicationState
    effects: PublicationDecision


def publication_step(state: PublicationState,
                     event: PublicationEvent) -> PublicationTransition:
    """Authorize a result against the current scalar receipts."""
    if not state.active or not state.same_source:
        return PublicationTransition(state, PublicationDecision(False, False, False))
    if not event.success:
        return PublicationTransition(state, PublicationDecision(False, False, state.exact))
    publish = state.exact or not state.display_newer
    return PublicationTransition(state, PublicationDecision(publish, state.exact, False))


def publication(success: bool, active: bool, same_source: bool,
                exact: bool, display_newer: bool) -> PublicationDecision:
    return publication_step(
        PublicationState(active, same_source, exact, display_newer),
        PublicationEvent(success),
    ).effects


def display_current(published: bool, revision_matches: bool, source_valid: bool) -> bool:
    return published and revision_matches and source_valid


@dataclass(frozen=True)
class ScopeState:
    generation: int = 0
    desired_generation: Optional[int] = None
    capture_signature: Optional[str] = None
    source_signature: Optional[str] = None
    analysis_signature: Optional[str] = None
    source_generation: Optional[int] = None
    desired_analysis_generation: Optional[int] = None
    published_analysis_generation: Optional[int] = None
    revision: Optional[int] = None
    queued_generation: Optional[int] = None
    active_generation: Optional[int] = None
    active_capture_signature: Optional[str] = None
    active_source_generation: Optional[int] = None
    waiting: bool = False
    published_capture_generation: Optional[int] = None
    published_current_generation: Optional[int] = None
    published_source_generation: Optional[int] = None
    failure_revision: Optional[int] = None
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


def _capture_owner(scope: ScopeState, worker_generation: Optional[int]) -> bool:
    return (
        worker_generation is not None and worker_generation == scope.active_generation
        and scope.desired_generation is not None and scope.source_generation is not None
        and scope.active_source_generation == scope.source_generation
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
    if scope.desired_generation is None or scope.capture_signature is None:
        return PlaybackDecision(release=True)
    if cached or _capture_owner(scope, worker_generation):
        return PlaybackDecision(pin_signature=scope.capture_signature)
    if previous_signature is not None and domain_matches:
        # A queued request for the newer frame must not run against this pin
        # before the first observation of the frozen input.
        return PlaybackDecision(release=True, pin_signature=previous_signature)
    if can_offer and scope.queued_generation == scope.desired_generation and not scope.waiting:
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
                  pinned: Optional[str], allow_lagging: bool) -> bool:
    """An immutable playback pin survives frame changes, never a reopened binding."""
    if not result_current(scope, generation):
        return False
    if pinned is not None:
        return _capture_owner(scope, generation) and pinned == scope.active_capture_signature
    return epoch == live_epoch and (
        allow_lagging or scope.active_capture_signature == scope.capture_signature
    )


def appearance_generation(scope: ScopeState, generation: int, capture: str, source: str,
                          source_generation: int, analysis: str) -> Optional[int]:
    """Correlate the two Tone plots, including coalesced edits of identical settings."""
    if (scope.desired_generation is None or scope.desired_generation < generation
            or scope.capture_signature != capture or scope.source_signature != source
            or scope.source_generation != source_generation):
        return None
    if scope.analysis_signature == analysis:
        return scope.desired_generation
    return generation


def drag_binding(same_target: bool, same_stage: bool, same_frame: bool,
                 white_current: bool, output_space: Optional[str],
                 current_space: Optional[str]) -> bool:
    """Output drags also require the original working space."""
    if not (same_target and same_stage and same_frame and white_current):
        return False
    return output_space is None or current_space == output_space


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
        "reconcile", "ready", "poll", "analysis_started", "pause_capture",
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
        queued = (
            scope.desired_generation is not None
            and scope.queued_generation == scope.desired_generation
        )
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
        queued = (
            scope.desired_generation is not None
            and scope.queued_generation == scope.desired_generation
            and not scope.waiting
        )
        return SchedulerDecision(ready=(
            queued and event.phase_admitted
            and (not event.gpu_required or event.gpu_reserved)
            and event.capture_ready
        ))
    if event.kind == "poll":
        return SchedulerDecision(poll_worker=owner)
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
            and scope.desired_generation is not None
            and scope.queued_generation == scope.desired_generation
            and not scope.waiting
            and event.worker_generation is None
            # An offer still goes through the scheduler's fallible ready check.
            and event.gpu_required and event.gpu_reserved
        )
        return SchedulerDecision(dispatch_playback_capture=queued)
    raise ValueError("Unknown Vectorscope scheduler event")


@dataclass(frozen=True)
class Event:
    kind: Literal[
        "request", "schedule", "started", "deferred", "capture_result",
        "derived_request", "derived_result",
        "release", "unavailable", "reset", "playback_end",
    ]
    capture_signature: Optional[str] = None
    source_signature: Optional[str] = None
    analysis_signature: Optional[str] = None
    source_generation: Optional[int] = None
    analysis_generation: Optional[int] = None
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


@dataclass(frozen=True)
class Effects:
    enqueue: bool = False
    remove_queue: bool = False
    start: bool = False
    publish: bool = False
    retain_samples: bool = False
    clear: bool = False
    cancel: bool = False
    evaluate_derived: bool = False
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


def new_publication() -> PublicationState:
    return PublicationState(False, False, False, False)


def _clear_demand(state: ScopeState) -> ScopeState:
    return replace(
        state,
        desired_generation=None,
        capture_signature=None,
        source_signature=None,
        analysis_signature=None,
        source_generation=None,
        desired_analysis_generation=None,
        revision=None,
        queued_generation=None,
        waiting=False,
    )


def step(state: State, event: Event) -> Transition:
    """Apply one scoped event and return authorized effects."""
    scope = state.scope
    scheduler = state.scheduler

    if event.kind == "request":
        same_demand = (
            scope.desired_generation is not None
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
            scope = replace(scope, waiting=not event.ready)
            return Transition(State(scope, scheduler), Effects())

        generation = scope.generation + 1
        source_generation = (
            scope.source_generation
            if same_source and scope.source_generation is not None
            else generation
        )
        active_same_capture = (
            scope.active_generation is not None
            and scope.active_source_generation == source_generation
            and scope.active_capture_signature == event.capture_signature
        )
        remove_queue = scope.queued_generation is not None
        enqueue = False
        queued_generation = scope.queued_generation
        published_capture_generation = scope.published_capture_generation
        published_current_generation = scope.published_current_generation
        published_source_generation = scope.published_source_generation
        publish = False

        if event.cache_available:
            queued_generation = None
            published_capture_generation = generation
            published_current_generation = generation
            published_source_generation = source_generation
            publish = True
        elif active_same_capture:
            queued_generation = None
        else:
            queued_generation = generation
            enqueue = True

        scope = replace(
            scope,
            generation=generation,
            desired_generation=generation,
            capture_signature=event.capture_signature,
            source_signature=event.source_signature,
            analysis_signature=event.analysis_signature,
            source_generation=source_generation,
            revision=event.revision,
            queued_generation=queued_generation,
            waiting=not event.ready,
            published_capture_generation=published_capture_generation,
            published_current_generation=published_current_generation,
            published_source_generation=published_source_generation,
            failure_revision=None,
            failure_error=None,
        )
        return Transition(
            State(scope, scheduler),
            Effects(
                enqueue=enqueue,
                remove_queue=remove_queue and (event.cache_available or active_same_capture),
                publish=publish,
            ),
        )

    if event.kind == "derived_request":
        same_demand = (
            scope.desired_generation is not None
            and scope.capture_signature == event.capture_signature
            and scope.source_signature == event.source_signature
            and scope.analysis_signature == event.analysis_signature
            and (event.source_generation is None
                 or scope.source_generation == event.source_generation)
            and (event.analysis_generation is None
                 or scope.desired_analysis_generation == event.analysis_generation)
            and scope.revision == event.revision
        )
        if same_demand:
            was_waiting = scope.waiting
            scope = replace(scope, waiting=not event.ready)
            return Transition(
                State(scope, scheduler),
                Effects(
                    evaluate_derived=was_waiting and event.ready,
                ),
            )

        generation = scope.generation + 1
        same_source = (
            scope.source_signature is not None
            and scope.source_signature == event.source_signature
            and (event.source_generation is None
                 or scope.source_generation == event.source_generation)
        )
        source_generation = event.source_generation
        if source_generation is None:
            source_generation = (
                scope.source_generation
                if same_source and scope.source_generation is not None
                else generation
            )
        analysis_generation = (
            generation if event.analysis_generation is None else event.analysis_generation
        )
        scope = replace(
            scope,
            generation=generation,
            desired_generation=generation,
            capture_signature=event.capture_signature,
            source_signature=event.source_signature,
            analysis_signature=event.analysis_signature,
            source_generation=source_generation,
            desired_analysis_generation=analysis_generation,
            revision=event.revision,
            queued_generation=None,
            waiting=not event.ready,
            failure_revision=None,
            failure_error=None,
        )
        return Transition(
            State(scope, scheduler),
            Effects(evaluate_derived=event.ready),
        )

    if event.kind == "derived_result":
        request_matches = (
            event.ticket_generation is not None
            and scope.desired_generation == event.ticket_generation
            and scope.capture_signature == event.capture_signature
            and scope.source_signature == event.source_signature
            and scope.revision == event.revision
        )
        source_matches = (
            event.source_generation is None
            or scope.source_generation == event.source_generation
        )
        analysis_generation = (
            scope.desired_analysis_generation
            if event.analysis_generation is None else event.analysis_generation
        )
        generation_matches = (
            analysis_generation is not None
            and scope.desired_analysis_generation is not None
            and analysis_generation <= scope.desired_analysis_generation
        )
        display_is_newer = (
            scope.published_analysis_generation is not None
            and analysis_generation is not None
            and scope.published_analysis_generation > analysis_generation
        )
        current_result = (
            generation_matches
            and analysis_generation == scope.desired_analysis_generation
            and scope.analysis_signature == event.analysis_signature
        )
        if (not request_matches or not source_matches or not generation_matches
                or display_is_newer or not (event.success or current_result)):
            return Transition(state, Effects())
        failure_revision = scope.failure_revision
        failure_error = scope.failure_error
        if event.success:
            failure_revision = None
            failure_error = None
            scope = replace(
                scope,
                published_capture_generation=event.ticket_generation,
                published_current_generation=(
                    event.ticket_generation if current_result else None
                ),
                published_source_generation=scope.source_generation,
                published_analysis_generation=analysis_generation,
                waiting=False if current_result else scope.waiting,
                failure_revision=None,
                failure_error=None,
            )
        else:
            failure_revision = event.revision
            failure_error = (event.error if event.error is not None
                             else "Appearance evaluation failed")
            scope = replace(
                scope,
                waiting=False,
                failure_revision=failure_revision,
                failure_error=failure_error,
            )
        return Transition(
            State(scope, scheduler),
            Effects(publish=event.success),
        )

    if event.kind == "schedule":
        if scheduler.busy or scope.waiting:
            return Transition(state, Effects())
        matching_queue = (
            event.ticket_generation is not None
            and scope.queued_generation == event.ticket_generation
            and scope.desired_generation == event.ticket_generation
        )
        if not matching_queue:
            remove_queue = (
                scope.queued_generation is not None
                and event.ticket_generation != scope.queued_generation
            )
            return Transition(state, Effects(remove_queue=remove_queue))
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
            active_source_generation=scope.source_generation,
        )
        scheduler = replace(scheduler, busy=True)
        return Transition(State(scope, scheduler), Effects(start=True))

    if event.kind == "started":
        if event.ticket_generation is None or scope.active_generation != event.ticket_generation:
            return Transition(state, Effects())
        remove_queue = scope.queued_generation == event.ticket_generation
        if remove_queue:
            scope = replace(scope, queued_generation=None)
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
                   and scope.desired_generation is not None)
        resume = (event.resume and not release and scope.desired_generation is not None
                  and scope.queued_generation is None
                  and scope.published_current_generation != scope.desired_generation)
        scope = replace(
            scope,
            active_generation=None,
            active_capture_signature=None,
            active_source_generation=None,
            queued_generation=scope.desired_generation if resume else scope.queued_generation,
        )
        scheduler = replace(scheduler, busy=False)
        return Transition(State(scope, scheduler),
                          Effects(enqueue=resume, release_playback=release))

    if event.kind == "capture_result":
        if event.ticket_generation is None or scope.active_generation != event.ticket_generation:
            return Transition(state, Effects())
        exact = (
            scope.desired_generation is not None
            and scope.capture_signature == scope.active_capture_signature
            and scope.revision == event.revision
            and (event.analysis_signature is None or event.analysis_signature == scope.analysis_signature)
        )
        same_source = (
            scope.desired_generation is not None
            and scope.source_generation == scope.active_source_generation
            and (exact or event.allow_lagging)
        )
        display_newer = (
            scope.published_capture_generation is not None
            and scope.published_capture_generation > event.ticket_generation
        )
        decision = publication_step(
            PublicationState(True, same_source, exact, display_newer),
            PublicationEvent(event.success),
        ).effects
        published_capture_generation = scope.published_capture_generation
        published_current_generation = scope.published_current_generation
        published_source_generation = scope.published_source_generation
        if decision.publish:
            published_capture_generation = event.ticket_generation
            published_source_generation = scope.active_source_generation
            published_current_generation = (
                scope.desired_generation if decision.current else None
            )
        failure_revision = scope.failure_revision
        failure_error = scope.failure_error
        if decision.fail:
            failure_revision = event.revision
            failure_error = event.error if event.error is not None else "Vectorscope capture failed"
        remove_queue = scope.queued_generation == event.ticket_generation
        # Requests for another analysis of the same pixels coalesce while the
        # worker runs. Its samples are valid even if the old reducer failed.
        resume = (
            scope.desired_generation is not None
            and scope.desired_generation != event.ticket_generation
            and scope.published_current_generation != scope.desired_generation
            and scope.queued_generation is None
            and scope.source_generation == scope.active_source_generation
            and scope.capture_signature == scope.active_capture_signature
            and event.analysis_signature is not None
            and event.analysis_signature != scope.analysis_signature
        )
        queued_generation = None if remove_queue else scope.queued_generation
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
            active_source_generation=None,
            queued_generation=scope.desired_generation if resume else queued_generation,
            published_capture_generation=published_capture_generation,
            published_current_generation=published_current_generation,
            published_source_generation=published_source_generation,
            failure_revision=failure_revision,
            failure_error=failure_error,
        )
        scheduler = replace(scheduler, busy=False)
        return Transition(
            State(scope, scheduler),
            Effects(
                remove_queue=remove_queue,
                enqueue=resume,
                publish=decision.publish,
                retain_samples=retain_samples,
                release_playback=release_playback,
            ),
        )

    if event.kind == "release" or event.kind == "unavailable" or event.kind == "playback_end":
        unavailable = event.kind == "unavailable"
        keep_display = event.kind == "playback_end"
        failure_error = event.error if event.error is not None else "Vectorscope source is unavailable"
        if (
            unavailable
            and scope.desired_generation is None
            and scope.failure_revision == event.revision
            and scope.failure_error == failure_error
        ):
            return Transition(state, Effects())
        had_demand = scope.desired_generation is not None
        active_generation = scope.active_generation
        queued_generation = scope.queued_generation
        scope = _clear_demand(scope)
        scope = replace(
            scope,
            published_capture_generation=scope.published_capture_generation if keep_display else None,
            published_current_generation=None,
            published_source_generation=None,
            published_analysis_generation=None,
            failure_revision=event.revision if unavailable else None,
            failure_error=failure_error if unavailable else None,
            active_generation=active_generation,
        )
        return Transition(
            State(scope, scheduler),
            Effects(
                remove_queue=queued_generation is not None,
                clear=not keep_display,
                cancel=had_demand and active_generation is not None,
            ),
        )

    if event.kind == "reset":
        active_generation = scope.active_generation
        queued_generation = scope.queued_generation
        scope = _clear_demand(scope)
        scope = replace(
            scope,
            published_capture_generation=None,
            published_current_generation=None,
            published_source_generation=None,
            published_analysis_generation=None,
            failure_revision=None,
            failure_error=None,
            active_generation=active_generation,
        )
        return Transition(
            State(scope, scheduler),
            Effects(
                remove_queue=queued_generation is not None,
                clear=True,
                cancel=active_generation is not None,
            ),
        )

    raise ValueError("Unknown Vectorscope event")


def result_current(state: ScopeState, ticket_generation: int) -> bool:
    return (
        state.active_generation == ticket_generation
        and state.desired_generation is not None
        and state.source_generation == state.active_source_generation
    )


def status(state: ScopeState, revision: Optional[int], source_valid: bool) -> Readout:
    if not source_valid or state.waiting:
        return Readout("updating", None, False)
    if state.failure_error is not None:
        if revision is not None and revision != state.failure_revision:
            return Readout("updating", None, False)
        return Readout("error", state.failure_error, False)
    if state.desired_generation is None:
        return Readout("idle", None, False)
    if revision is not None and revision != state.revision:
        return Readout("updating", None, False)
    current = display_current(
        state.published_current_generation == state.desired_generation,
        revision is None or revision == state.revision,
        source_valid,
    )
    if current:
        return Readout("current", None, True)
    return Readout("updating", None, True)


def playback_readout(readout: EditorReadout) -> EditorReadout:
    """A complete analysis of frozen input can only be an updating plot."""
    return replace(
        readout,
        input_status=(readout.input_status if readout.input_status == "error" else "updating"),
        appearance_status=("updating" if readout.appearance_status in
                           ("current", "retained", "preview", "idle") else readout.appearance_status),
    )


def project(input_state: ScopeState, appearance_state: ScopeState,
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
    retained_any = appearance_state.published_capture_generation is not None
    if not source_valid:
        return EditorReadout(True, input_readout.status, input_readout.error,
                             input_show_plot, "updating", None, retained_any)

    appearance_readout = status(appearance_state, appearance_revision, True)
    source_capture_current = (
        input_state.published_source_generation is not None
        and input_state.published_source_generation == input_state.source_generation
    )
    if input_readout.status == "error" or appearance_readout.status == "error":
        return EditorReadout(
            True, input_readout.status, input_readout.error, input_show_plot,
            "error", (appearance_readout.error if appearance_readout.error is not None
                      else input_readout.error), False,
        )
    if appearance_readout.status == "current":
        return EditorReadout(True, input_readout.status, input_readout.error,
                             input_show_plot, "current", None, True)
    if source_capture_current:
        return EditorReadout(True, input_readout.status, input_readout.error,
                             input_show_plot, "retained", None, retained_any)
    return EditorReadout(True, input_readout.status, input_readout.error,
                         input_show_plot, "updating", None,
                         retained_any)
