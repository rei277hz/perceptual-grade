"""Reduce a batch of source observations before reusing Gizmo pixels."""

# pg-book: technical-report/en#grade-policy.vectorscope

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class State:
    impact: Literal["clean", "route", "pixels"] = "clean"


@dataclass(frozen=True)
class Event:
    kind: Literal[
        "incomplete", "image", "geometry", "mesh", "semantic", "settings",
        "frame", "playback_end", "apply",
    ]
    output_only: bool = False
    shader: bool = False
    render_layers: bool = False
    mesh_matches: bool = False
    input_tree: bool = False
    owner: bool = False
    coverage_invariant: bool = False
    input_graph_covered: bool = False
    playing: bool = False
    tone: bool = False


@dataclass(frozen=True)
class Effects:
    invalidate: Optional[str] = None
    appearance: bool = False


def new() -> State:
    return State()


def replace_inputs(same_ids: Optional[bool]) -> bool:
    """Retire the previous capture and its playback pin when live IDs change."""
    return same_ids is not None and not same_ids


def output_only(pointer: Optional[int], used_as_input: bool) -> Optional[int]:
    """An output also used by the sampled graph must remain observable."""
    return None if used_as_input else pointer


def object_update(transform: Optional[bool], geometry: Optional[bool],
                  simple_mesh: bool) -> Optional[str]:
    """A plain mesh reports its own geometry. Material edits also tag its object."""
    if geometry is None or (geometry and not simple_mesh):
        return "geometry"
    if transform is None or transform:
        return "semantic"
    return None


def _impact(event: Event) -> State:
    if event.kind in ("incomplete", "playback_end"):
        return State("pixels")
    if event.kind == "frame":
        return State() if event.playing else State("pixels")
    if event.kind == "settings":
        return State("route")
    if event.output_only:
        return State()
    if event.kind == "image":
        return State("pixels")
    if not event.shader and not event.render_layers:
        return State()
    if event.kind == "mesh":
        return State() if event.mesh_matches else State("pixels")
    if event.kind == "geometry":
        # The route contains transforms and modifier settings, but cannot
        # witness all evaluated geometry (for example, a shape key weight).
        return State("pixels")
    if event.shader:
        if event.coverage_invariant and (event.input_tree or event.owner):
            return State()
    elif event.input_graph_covered and event.input_tree:
        return State()
    return State("route")


def step(state: State, event: Event) -> tuple[State, Effects]:
    """Accumulate the strongest change and invalidate each plot once per batch."""
    if event.kind == "apply":
        if state.impact == "clean":
            return new(), Effects()
        return new(), Effects(state.impact, appearance=event.tone)
    change = _impact(event)
    if state.impact == "pixels" or change.impact == "clean":
        return state, Effects()
    return change, Effects()


def reusable(same_capture: bool, same_source: bool, same_generation: bool,
             same_analysis: bool) -> bool:
    """A changed revision can reuse a completed analysis after a fresh route scan."""
    return same_capture and same_source and same_generation and same_analysis


def retain_on_close(shader: bool, current: bool, cached: bool, playing: bool,
                    verifiable: bool) -> bool:
    return shader and current and cached and not playing and verifiable


def discard_closed(complete: bool, dependency_changed: bool) -> bool:
    return not complete or dependency_changed


def reopen_epoch(epoch: int, same_capture: bool, same_domain: bool, same_watch: bool,
                 cached: bool, playing: bool, ready: bool) -> Optional[int]:
    """Only an uninterrupted observation can carry the raw pixel key across release."""
    if same_capture and same_domain and same_watch and cached and not playing and ready:
        return epoch
    return None
