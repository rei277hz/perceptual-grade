"""Consume one reader transaction within one synchronous graph admission."""

from ...runtime.publication import PublicationDeferred
from .policy import delivery


def publish(gate, *, owned, write, verify, bind, notify, restore, changed=True):
    """A failed write requests fail-closed delivery from the enclosing node owner."""
    state = delivery.new()
    start = "adopt" if write is None else "begin"
    if not changed:
        return delivery.step(state, delivery.Event(start, owned(), changed=False))[1].action
    entered = False
    try:
        with gate.graph_commit():
            entered = True
            state, effect = delivery.step(
                state, delivery.Event(start, owned(), admitted=True, changed=changed))
            rollback = None
            error = None
            while effect.action in ("write", "verify", "deliver"):
                delivering = effect.action == "deliver"
                verified = False
                try:
                    if effect.action == "write":
                        write()
                    elif delivering:
                        rollback = bind()
                        if owned() and (write is not None or rollback):
                            notify()
                    if owned():
                        verified = verify()
                except Exception as failure:
                    error = failure
                state, effect = delivery.step(state, delivery.Event(
                    "delivered" if delivering else "checked", owned(),
                    failed=error is not None, verified=verified,
                ))
            if effect.action == "rollback_and_close" and rollback:
                restore(rollback)
            if effect.action in ("fail_closed", "rollback_and_close"):
                raise RuntimeError("Could not verify Grade reader delivery" if error is None
                                   else str(error)) from error
            return effect.action
    except PublicationDeferred:
        if entered:
            raise
        return delivery.step(state, delivery.Event(start, owned(), changed=changed))[1].action
