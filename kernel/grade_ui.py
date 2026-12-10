"""Shared Grade field inventories for UI, animation, capture and bake state."""

from .settings import APPEARANCE_LIMITS, OUTPUT_LIMITS
from .settings import AppearanceSettings, OutputSettings
from .warp6 import FIELD_RANGES, Warp6Settings


WARP_ANCHOR_FIELDS = tuple(
    f"warp_{field}_{anchor}"
    for field in FIELD_RANGES
    for anchor in range(6)
)
ADAPTANCE_FIELDS = ("adaptance_half_influence_saturation",) + tuple(
    f"adaptance_{axis}_{tone}"
    for tone in range(4)
    for axis in ("a", "b")
)
STAGE2_FIELDS = ADAPTANCE_FIELDS + ("warp_half_influence_saturation",) + WARP_ANCHOR_FIELDS
APPEARANCE_FIELDS = tuple(APPEARANCE_LIMITS)
OUTPUT_FIELDS = tuple(OUTPUT_LIMITS) + ("saturation_compression",)
GRADE_FIELDS = STAGE2_FIELDS + APPEARANCE_FIELDS + OUTPUT_FIELDS
STAGE2_DEFAULTS = {
    **{name: 0.0 for name in WARP_ANCHOR_FIELDS},
    "warp_half_influence_saturation": Warp6Settings.half_influence_saturation,
    **{name: 0.0 for name in ADAPTANCE_FIELDS if name != "adaptance_half_influence_saturation"},
    "adaptance_half_influence_saturation": 0.25,
}
GRADE_DEFAULTS = {
    **STAGE2_DEFAULTS,
    **{name: getattr(AppearanceSettings(), name) for name in APPEARANCE_FIELDS},
    **{name: getattr(OutputSettings(), name) for name in OUTPUT_FIELDS},
}
