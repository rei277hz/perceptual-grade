"""Host data for the verified compositor probe phases."""

from ..policy.compositor_probe import FRAMES_PER_PHASE, PHASE_COUNT

WARMUP_FRAMES = 5
MEASURED_FRAMES = FRAMES_PER_PHASE - WARMUP_FRAMES
_CONDITIONS = (
    ("live_connected", False, None),
    ("live_isolated", False, "baked"),
    ("baked_connected", True, None),
    ("baked_isolated", True, "live"),
)
PHASES = tuple(
    {
        "pass_index": pass_index,
        "condition": condition,
        "use_bake": use_bake,
        "disconnect_branch": disconnect_branch,
    }
    for pass_index in range(1, 1 + PHASE_COUNT // len(_CONDITIONS))
    for condition, use_bake, disconnect_branch in (
        _CONDITIONS[(position + pass_index - 1) % len(_CONDITIONS)]
        for position in range(len(_CONDITIONS))
    )
)


def phase(index):
    return PHASES[index]
