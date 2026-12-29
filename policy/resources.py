"""Adoption and synchronous retirement of generated host resources."""

# pg-book: technical-report/en#grade-policy.resources

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class Adoption:
    owner_matches: bool
    node_matches: bool
    space_matches: bool
    complete: bool
    image_valid: bool
    active: int
    generation: int
    # The first reader establishes the shared pair and selection together.
    image_agrees: Optional[bool] = None
    expected_active: Optional[int] = None
    expected_generation: Optional[int] = None


def may_adopt(observation: Adoption) -> bool:
    if (not observation.owner_matches or not observation.node_matches
            or not observation.space_matches or not observation.complete
            or not observation.image_valid or observation.active not in (0, 1)
            or observation.generation < 0):
        return False
    if observation.image_agrees is None:
        return observation.expected_active is None and observation.expected_generation is None
    return (observation.image_agrees
            and observation.active == observation.expected_active
            and observation.generation == observation.expected_generation)


@dataclass(frozen=True)
class Kernel:
    """Native graph observations. Only direct Grades have parameter banks."""

    owned: bool
    valid: bool
    stack: bool
    signature: Optional[str]
    quality: Optional[str]
    parameter: Optional[str] = None
    active_parameter: Optional[str] = None


def kernel_status(kernel: Kernel, desired: Optional[str], preparation: Optional[str],
                  previous: Optional[str] = None, restoring: bool = False) -> Optional[str]:
    """Classify a candidate before recording it as applied or using its output."""
    if (not kernel.owned or not kernel.valid or desired is None
            or kernel.signature is None or kernel.quality not in ("full", "preview")):
        return None
    if not kernel.stack:
        if (kernel.quality != "full" or kernel.parameter is None
                or kernel.parameter != kernel.active_parameter):
            return None
    if kernel.signature == desired:
        # A disagreement on this graph cannot be excused as an older frame.
        if not kernel.stack and kernel.parameter != preparation:
            return None
        if kernel.quality == "full":
            return "current"
        return "preview"
    if kernel.signature == previous or (restoring and not kernel.stack):
        return "preview"
    return None


@dataclass(frozen=True)
class State:
    phase: Literal["disposal", "retirement", "fence", "detach", "observe",
                   "retain", "evict", "recheck", "remove", "terminal"]


@dataclass(frozen=True)
class Event:
    """Receipt for the sole resource operation currently running synchronously."""

    failed: bool = False
    live: bool = False
    owned: bool = False
    users: int = 0
    protected: bool = False
    retain_for_undo: bool = False


@dataclass(frozen=True)
class Effects:
    action: Optional[str] = None


def new_disposal() -> State:
    return State("disposal")


def new_retirement() -> State:
    return State("retirement")


def eligible(event: Event) -> bool:
    return (event.live and event.owned and event.users == 0
            and not event.protected and not event.retain_for_undo)


def step(state: State, event: Event) -> tuple[State, Effects]:
    if state.phase == "disposal":
        return State("fence"), Effects("fence")
    if state.phase == "retirement":
        return State("observe"), Effects("observe")
    if state.phase == "fence":
        if event.failed:
            return State("terminal"), Effects()
        return State("detach"), Effects("detach")
    if state.phase == "detach":
        # A partially detached resource is still protected by fresh user counts.
        return State("observe"), Effects("observe")
    if state.phase == "observe":
        if event.failed:
            return State("terminal"), Effects()
        if event.live and event.owned and event.retain_for_undo:
            return State("retain"), Effects("retain")
        if not event.live or eligible(event):
            return State("evict"), Effects("evict")
        return State("terminal"), Effects()
    if state.phase == "retain":
        return State("terminal"), Effects()
    if state.phase == "evict":
        if event.failed:
            return State("terminal"), Effects()
        return State("recheck"), Effects("recheck")
    if state.phase == "recheck":
        if not event.failed and eligible(event):
            return State("remove"), Effects("remove")
        return State("terminal"), Effects()
    if state.phase == "remove":
        return State("terminal"), Effects()
    return state, Effects()
