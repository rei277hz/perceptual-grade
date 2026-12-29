"""Scheduler ownership for host-polled Grade preparation work."""


_CONSISTENCY_PREFIX = ("grade-consistency",)
_RETIREMENT_TASK = ("grade", "preparation-retirement")


def consistency_task_key(source):
    return (*_CONSISTENCY_PREFIX, source)


def release_source(source, runtime, scheduler):
    if runtime is not None:
        runtime.forget(source)
    if scheduler is not None:
        scheduler.withdraw(consistency_task_key(source))


def observe_orphaned_work(runtime, scheduler):
    if scheduler is None:
        return
    if runtime is None:
        scheduler.withdraw(_RETIREMENT_TASK)
        return
    polling = runtime.host_retirement()
    if polling.delay_ms is not None:
        resources = ("gpu",) if polling.reserve_gpu else ()
        if (not scheduler.has(_RETIREMENT_TASK)
                or scheduler.resources(_RETIREMENT_TASK) != resources):
            scheduler.submit(
                _RETIREMENT_TASK,
                "lifecycle",
                lambda: _advance_orphaned_work(runtime),
                resources=resources,
            )
    elif scheduler.has(_RETIREMENT_TASK):
        scheduler.withdraw(_RETIREMENT_TASK)


def _advance_orphaned_work(runtime):
    runtime.poll_orphaned_host_work()
    delay = runtime.host_retirement().delay_ms
    return None if delay is None else delay / 1000.0


__all__ = (
    "consistency_task_key",
    "observe_orphaned_work",
    "release_source",
)
