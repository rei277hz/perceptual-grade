"""Shared Grade field inventories for UI, animation, capture and bake state."""

from .settings import APPEARANCE_LIMITS, OUTPUT_LIMITS
from .settings import AppearanceSettings, OutputSettings
from .warp6 import FIELD_RANGES, Warp6Settings


WARP_ANCHOR_FIELDS = tuple(
    f"warp_{field}_{anchor}"
    for field in FIELD_RANGES
    for anchor in range(6)
)
ADAPTANCE_FIELDS = tuple(
    f"adaptance_{axis}_{tone}"
    for tone in range(4)
    for axis in ("a", "b")
)
WARP_ADAPTANCE_FIELDS = ADAPTANCE_FIELDS + ("warp_neutral_protection",) + WARP_ANCHOR_FIELDS
APPEARANCE_FIELDS = tuple(APPEARANCE_LIMITS)
OUTPUT_FIELDS = ("limit_to_gamut", *OUTPUT_LIMITS)
GRADE_FIELDS = WARP_ADAPTANCE_FIELDS + APPEARANCE_FIELDS
WARP_ADAPTANCE_DEFAULTS = {
    **{f"warp_{field}_{anchor}": value
       for field in FIELD_RANGES
       for anchor, value in enumerate(getattr(Warp6Settings(), field))},
    "warp_neutral_protection": Warp6Settings.neutral_protection,
    **{name: 0.0 for name in ADAPTANCE_FIELDS},
}
GRADE_DEFAULTS = {
    **WARP_ADAPTANCE_DEFAULTS,
    **{name: getattr(AppearanceSettings(), name) for name in APPEARANCE_FIELDS},
}
OUTPUT_DEFAULTS = {name: getattr(OutputSettings(), name) for name in OUTPUT_FIELDS}
OUTPUT_INPUTS = {name: "Output " + name.replace("_", " ").title() for name in OUTPUT_FIELDS}
