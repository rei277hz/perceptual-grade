"""Narrow host admission for publishing prepared Grade image data."""

# pg-book: technical-report/en#grade-policy.render-preflight

from contextlib import contextmanager
from collections import deque
from dataclasses import dataclass, field, replace
import threading
from typing import Literal, Optional

from ..policy import publication, render_preflight


JOBS = ("RENDER", "RENDER_PREVIEW", "OBJECT_BAKE", "COMPOSITE",
        "SHADER_COMPILATION")
MODAL_READERS = frozenset({
    "OBJECT_OT_lightprobe_cache_bake",
    "OBJECT_OT_bake_image",
})
_WRITER_ACTIONS = {
    "commit": ("reserve",),
    "graph": ("join", "reserve"),
    "confirm": ("enter",),
}


class PublicationDeferred(RuntimeError):
    """Host activity currently prevents publishing a prepared image."""


def _error_text(error):
    # Host exceptions can format RNA on demand. Never do that under a lock.
    try:
        return str(error)
    except Exception:
        return type(error).__name__


def _failure_event(error):
    return render_preflight.Event("failed", error=_error_text(error))


@dataclass(frozen=True)
class EvaluationReceipt:
    """Plain identities and generations captured at the evaluation boundary."""

    kind: str
    identity: int
    epoch: int
    snapshot: tuple[tuple[int, int], ...]
    successful: Optional[bool] = None


@dataclass(eq=False)
class RenderPreflightTicket:
    """Plain cross-thread rendezvous; it contains no Blender/RNA references."""

    state: render_preflight.State
    lease: Optional[EvaluationReceipt]
    _finished: threading.Event = field(default_factory=threading.Event)
    _error: Optional[BaseException] = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _invalidated: bool = False

    def _resolve(self, event, *, error=None):
        with self._lock:
            self.state, effects = render_preflight.step(self.state, event)
            if effects.action == "fail":
                self._error = (
                    error if error is not None
                    else RuntimeError(effects.error or "Render preflight failed")
                )
            return effects

    def _reject(self, message):
        return self._resolve(render_preflight.Event("failed", error=message),
                             error=PublicationDeferred(message))

    @property
    def failure_authorized(self):
        """Terminal outcome only. Host writes require a fresh gate effect."""
        with self._lock:
            return self.state.phase == "failed"

    def wait(self):
        if threading.current_thread() is threading.main_thread():
            raise RuntimeError("The main thread cannot wait for its render preflight timer")
        self._finished.wait()
        if self._error is not None:
            raise self._error


@dataclass(frozen=True)
class _RenderScope:
    ticket: RenderPreflightTicket
    expected_job: Optional[str]
    authority: Literal["publish", "protect"]


class PublicationGate:
    """Observe a small set of Blender activities around main-thread writes.

    Callbacks only update local counters. ``commit`` and the narrowly scoped
    ``render_preflight`` authorize quiescent image writes. These contexts are
    not universal locks against native readers Blender does not expose.
    """

    def __init__(self, bpy):
        self._bpy = bpy
        self._lock = threading.Lock()
        self._state = publication.new()
        self._evaluations = {}
        self._preflight_queue = deque()
        self._preflight_active = None
        self._preflight_scope = None

    @property
    def _committing(self):
        return self._state.writer != "idle" or self._preflight_scope is not None

    def _step_locked(self, event):
        self._state, effects = publication.step(self._state, event)
        return effects.action

    @contextmanager
    def callback(self):
        """Mark a render/compositor callback as active while it records events."""
        with self._lock:
            self._step_locked(publication.Event("callback"))
        try:
            yield
        finally:
            with self._lock:
                self._step_locked(publication.Event("returned"))

    def evaluation_started(self, kind, identity=0, *, snapshot=None):
        """Latch a render or compositor evaluation until its terminal callback."""
        if kind not in ("render", "compositor"):
            raise ValueError("Evaluation kind must be render or compositor")
        key = kind, int(identity)
        frozen = tuple(snapshot.items()) if snapshot is not None else ()
        if any(type(identity) is not int or type(generation) is not int
               for identity, generation in frozen):
            raise TypeError("Evaluation snapshots must contain plain integer identities and generations")
        with self._lock:
            self._step_locked(publication.Event("evaluation"))
            receipt = EvaluationReceipt(kind, key[1], self._state.epoch, frozen)
            self._evaluations.setdefault(key, deque()).append(receipt)
            return receipt.epoch

    def evaluation_finished(self, kind, identity=0, *, successful=True):
        """Release one matching start; unmatched finishes are ignored."""
        if kind not in ("render", "compositor"):
            raise ValueError("Evaluation kind must be render or compositor")
        key = kind, int(identity)
        with self._lock:
            receipts = self._evaluations.get(key)
            if not receipts:
                return None
            receipt = receipts.popleft()
            if not receipts:
                self._evaluations.pop(key, None)
            if kind == "render":
                self._invalidate_render_preflight_locked(receipt, successful)
            return replace(receipt, successful=bool(successful))

    def _invalidate_render_preflight_locked(self, lease, successful):
        message = ("Render ended before Grade preflight completed" if successful
                   else "Render was cancelled during Grade preflight")
        self._detach_locked("cancel", message, lease=lease)

    def _tickets_locked(self):
        tickets = tuple(self._preflight_queue)
        if self._preflight_active is not None:
            tickets += (self._preflight_active,)
        return tickets

    def _detach_locked(self, kind, message, *, lease=None):
        for ticket in self._tickets_locked():
            if self._ticket_action_locked(ticket, kind, ended=lease) == "detach":
                ticket._reject(message)
                self._deliver_locked(ticket)

    def _deliver_locked(self, ticket):
        """Consume a detach or delivery while ownership is still exclusive."""
        if self._preflight_active is ticket:
            self._preflight_active = None
        else:
            self._preflight_queue.remove(ticket)
        ticket._finished.set()

    def evaluation_active(self, kind, identity=0) -> bool:
        """Report whether this scene still has a matching native evaluation."""
        if kind not in ("render", "compositor"):
            raise ValueError("Evaluation kind must be render or compositor")
        key = kind, int(identity)
        with self._lock:
            return bool(self._evaluations.get(key))

    def _current_compositor_locked(self):
        if len(self._evaluations) != 1:
            return None
        key, receipts = next(iter(self._evaluations.items()))
        if key[0] != "compositor" or len(receipts) != 1:
            return None
        return key[1], receipts[0].epoch

    def _ticket_action_locked(self, ticket, kind, *, ended=None, worker=False,
                              failure_handled=False):
        """Sample queue identity, scope and lease together before each effect."""
        position = None
        if self._preflight_active is ticket:
            position = "active"
        elif ticket in self._preflight_queue:
            position = "queued"
        receipts = self._evaluations.get(("render", ticket.state.scene_identity), ())
        observed = ended if ended is not None else (receipts[0] if receipts else None)
        scope = self._preflight_scope
        entered = scope is not None and scope.ticket is ticket
        return render_preflight.ticket_effect(ticket.state, render_preflight.TicketEvent(
            kind, position=position,
            lease_epoch=None if ticket.lease is None else ticket.lease.epoch,
            observed_epoch=None if observed is None else observed.epoch,
            lease_conflict=len(receipts) > 1,
            occupied=self._preflight_active is not None or (scope is not None and not entered),
            blocked=bool(self._state.callbacks or len(self._evaluations) != 1
                         or self._committing and not entered),
            entered=entered, delivered=ticket._finished.is_set(),
            invalidated=ticket._invalidated, worker=worker,
            failure_handled=failure_handled,
        )).action

    def current_compositor(self):
        """Return the sole observed compositor scene and evaluation epoch."""
        with self._lock:
            return self._current_compositor_locked()

    def request_render_preflight(self, scene_identity, frame, subframe):
        """Queue one frame's demand for a correlated main-thread reconcile."""
        scene_identity = int(scene_identity)
        frame = int(frame)
        subframe = str(subframe)
        with self._lock:
            receipts = self._evaluations.get(("render", scene_identity), ())
            lease = receipts[0] if len(receipts) == 1 else None
            ticket = RenderPreflightTicket(
                render_preflight.new(scene_identity, frame, subframe), lease,
            )
            action = self._ticket_action_locked(ticket, "request")
            if action == "reject":
                ticket._reject("Render preflight requires one matching active render lease")
            elif action != "queue":
                raise PublicationDeferred("Render ticket was not authorized")
            self._preflight_queue.append(ticket)
            return ticket

    def invalidate_render_preflights(self):
        """Fence tickets issued before Blender replaces the working scene IDs."""
        with self._lock:
            for ticket in self._tickets_locked():
                if self._ticket_action_locked(ticket, "invalidate") == "invalidate":
                    ticket._invalidated = True
                    ticket._reject("Render preflight was invalidated by host lifecycle reset")

    def take_render_preflight(
            self, exact: Optional[RenderPreflightTicket] = None,
    ) -> Optional[RenderPreflightTicket]:
        """Claim the next worker ticket or the exact synchronous callback ticket."""
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Render preflight must be taken on Blender's main thread")
        with self._lock:
            ticket = exact if exact is not None else next(iter(self._preflight_queue), None)
            if ticket is None or self._ticket_action_locked(ticket, "claim") != "claim":
                return None
            self._preflight_queue.remove(ticket)
            self._preflight_active = ticket
            return ticket

    @property
    def has_render_preflight(self) -> bool:
        with self._lock:
            return bool(self._preflight_queue or self._preflight_active)

    def reset(self):
        """Clear lifecycle receipts after load/undo once host work is quiescent."""
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Publication gate reset requires Blender's main thread")
        with self._admit("reset"):
            self._detach_locked("reset", "Render preflight was invalidated by host lifecycle reset")
            return self._state.epoch

    def quiescent_since(self, epoch):
        """Check tracked activity since a reset already verified host quiescence."""
        if threading.current_thread() is not threading.main_thread():
            return False
        with self._lock:
            event = self._observation_locked("release", epoch)
            return self._step_locked(event) == "release"

    def _job_running(self, job):
        running = self._bpy.app.is_job_running(job)
        if type(running) is not bool:
            raise ValueError("Unknown Blender job status for " + job)
        return running

    def _activity_reason(self, *, render_preflight_job=None) -> Optional[str]:
        try:
            managers = tuple(self._bpy.data.window_managers)
            if (render_preflight_job is None
                    and any(manager.is_interface_locked is not False for manager in managers)):
                return "Blender interface is locked"
            for manager in managers:
                for window in tuple(manager.windows):
                    for operator in tuple(window.modal_operators):
                        if operator.bl_idname in MODAL_READERS:
                            return "Blender bake operation is active"
            for job in JOBS:
                if job == render_preflight_job:
                    continue
                if self._job_running(job):
                    return "Blender job is active: " + job
        except Exception as error:
            return "Could not inspect Blender publication state: " + _error_text(error)
        return None

    def _observation_locked(self, kind, epoch, *, clear=False, ticket=None, entering=None):
        scope = self._preflight_scope
        request = entering or "publish"
        if kind != "render" and scope is not None:
            ticket = scope.ticket
            request = scope.authority
        authority = None
        if ticket is not None:
            authority = self._ticket_action_locked(ticket, request) == request
        return publication.Event(
            kind, observed_epoch=epoch, native_clear=clear,
            evaluating=bool(self._evaluations), render_authority=authority,
            tickets=bool(self._preflight_queue or self._preflight_active is not None),
        )

    @contextmanager
    def _admit(self, kind, *, epoch=None, ticket=None, entering=None):
        """Inspect outside the lock, then consume the policy decision under it.

        Callers leave this internal context before running any Blender code.
        """
        if threading.current_thread() is not threading.main_thread():
            raise PublicationDeferred("Image publication requires Blender's main thread")
        with self._lock:
            if epoch is None:
                epoch = self._state.epoch
            event = self._observation_locked(kind, epoch, ticket=ticket, entering=entering)
            exclusion = publication.exclusion(self._state, event)
            if exclusion is not None and kind != "reset":
                raise PublicationDeferred(exclusion)
            scope = self._preflight_scope
            expected_job = scope.expected_job if scope is not None and event.render_authority else None
        if entering:
            try:
                jobs = tuple(job for job in ("RENDER", "RENDER_PREVIEW") if self._job_running(job))
            except Exception as error:
                raise PublicationDeferred("Could not inspect Blender render jobs") from error
            if len(jobs) > 1:
                raise PublicationDeferred("Could not identify one expected render job")
            # Synchronous/background renders may have no Window Manager job.
            expected_job = jobs[0] if jobs else None
        reason = self._activity_reason(render_preflight_job=expected_job)
        with self._lock:
            event = self._observation_locked(
                kind, epoch, clear=reason is None, ticket=ticket, entering=entering,
            )
            state, effects = publication.step(self._state, event)
            if effects.action not in _WRITER_ACTIONS.get(kind, (kind,)):
                raise PublicationDeferred(reason or publication.exclusion(self._state, event)
                                          or "Publication was not authorized")
            self._state = state
            yield effects.action, expected_job

    def _allowed(self, kind):
        try:
            with self._admit(kind):
                return True
        except PublicationDeferred:
            return False

    def quiescent(self) -> bool:
        """Observe reclaim readiness, including inside an ordinary commit.

        This query grants no permission to mutate host data. In particular an
        active render preflight is never a quiescent reclamation boundary.
        """
        return self._allowed("quiet")

    def retirement_allowed(self) -> bool:
        """Observe a quiescent or exclusively admitted render-preflight scope.

        A queued/taken ticket alone does not authorize retirement. The admitted
        scope records the expected render job only after preflight validation;
        the render worker is then parked behind its unfinished ticket.
        """
        return self._allowed("retire")

    def reason(self) -> Optional[str]:
        """Return why publication is blocked, or ``None`` when admitted."""
        try:
            with self._admit("check"):
                return None
        except PublicationDeferred as error:
            return str(error)

    def blocked(self) -> bool:
        return self.reason() is not None

    def graph_commit(self):
        """Recheck all readers before composing with an admitted writer."""
        return self._write("graph")

    def commit(self):
        """Admit one synchronous image publication or raise Deferred."""
        return self._write("commit")

    @contextmanager
    def _write(self, kind):
        with self._admit(kind) as (action, _):
            epoch = self._state.epoch
        if action == "join":
            yield
            return
        try:
            with self._admit("confirm", epoch=epoch):
                pass
            yield
        finally:
            with self._lock:
                self._step_locked(publication.Event("leave"))

    @contextmanager
    def render_preflight(self, ticket, *, defer=False, deliver_failure=True):
        """Admit only this render's main-thread writes.

        The Blender adapter defers failure delivery until it has reconciled
        visible output. Only a worker blocked before entry can be requeued.
        """
        if threading.current_thread() is not threading.main_thread():
            raise PublicationDeferred("Render preflight requires Blender's main thread")
        with self._lock:
            if self._preflight_active is not ticket or self._preflight_scope is not None:
                raise PublicationDeferred("Render preflight ticket is not active")

        error = None
        failure_event = None
        try:
            with self._admit("render", ticket=ticket, entering="enter") as (_, expected_job):
                self._preflight_scope = _RenderScope(ticket, expected_job, "publish")
            yield
        except BaseException as failure:
            error = failure
            failure_event = _failure_event(failure)
            raise
        finally:
            with self._lock:
                retry = (isinstance(error, PublicationDeferred)
                         and self._ticket_action_locked(ticket, "defer", worker=defer) == "requeue")
                if self._preflight_scope is not None and self._preflight_scope.ticket is ticket:
                    self._preflight_scope = None
                if retry:
                    self._preflight_active = None
                    self._preflight_queue.appendleft(ticket)
                else:
                    if self._ticket_action_locked(ticket, "fail") == "fail":
                        if failure_event is None:
                            failure_event = render_preflight.Event(
                                "failed",
                                error="Render preflight exited without an exact publication receipt",
                            )
                        ticket._resolve(failure_event, error=error)
                    if deliver_failure or ticket.state.phase == "released":
                        self._finish_locked(ticket, failure_handled=deliver_failure)

    def require_render_preflight(self, ticket):
        """Recheck authority after a potentially reentrant host operation."""
        with self._admit("render", ticket=ticket):
            pass

    def publish_render_preflight(self, ticket, *, scene_identity, frame, subframe,
                                 signature, published_signature, inventory_complete,
                                 bindings_verified):
        """Resolve the admitted ticket from the main thread's observed frame."""
        with self._admit("render", ticket=ticket):
            return ticket._resolve(render_preflight.Event(
                "published", scene_identity=scene_identity, frame=frame, subframe=subframe,
                signature=signature, published_signature=published_signature,
                inventory_complete=inventory_complete, bindings_verified=bindings_verified,
            ))

    def fail_render_preflight(self, ticket, error):
        """Settle an inline ticket when its exact dispatch could not run."""
        event = _failure_event(error)
        with self._lock:
            if self._ticket_action_locked(ticket, "fail") == "fail":
                ticket._resolve(event, error=error)

    def render_failure_current(self, ticket):
        """A terminal outcome alone never permits writing scene output."""
        if threading.current_thread() is not threading.main_thread():
            return False
        with self._lock:
            return self._ticket_action_locked(ticket, "finish") == "revoke"

    def reconcile_render_failure(self, ticket, revoke):
        """Revoke live output before waking its worker, even on callback failure."""
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Render preflight failure requires Blender's main thread")
        with self._lock:
            if ticket.state.phase != "failed":
                return
            action = self._ticket_action_locked(ticket, "finish")
            if action == "deliver":
                self._deliver_locked(ticket)
        if action == "revoke":
            try:
                with self._admit("render", ticket=ticket, entering="protect") as (_, expected_job):
                    self._preflight_scope = _RenderScope(ticket, expected_job, "protect")
                try:
                    revoke(self, ticket)
                finally:
                    with self._lock:
                        self._preflight_scope = None
            finally:
                self.finish_render_preflight_failure(ticket)

    def _finish_locked(self, ticket, *, failure_handled):
        if self._ticket_action_locked(
                ticket, "finish", failure_handled=failure_handled) != "deliver":
            return False
        self._deliver_locked(ticket)
        return True

    def finish_render_preflight_failure(self, ticket):
        """Deliver a terminal failure after the adapter attempts revocation."""
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Render preflight failure requires Blender's main thread")
        with self._lock:
            if ticket.state.phase != "failed":
                return False
            return self._finish_locked(ticket, failure_handled=True)
