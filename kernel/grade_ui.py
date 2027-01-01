"""Shared Grade field inventories for UI, animation, capture and bake state."""

from .settings import APPEARANCE_LIMITS, OUTPUT_LIMITS
from .settings import AppearanceSettings, OutputSettings
from .warp6 import FIELD_RANGES, Warp6Settings


WARP_ANCHOR_FIELDS = tuple(
    f"warp_{field}_{anchor}"
    for field in FIELD_RANGES
    for anchor in range(6)
)
TONING_FIELDS = tuple(
    f"toning_{axis}_{tone}"
    for tone in range(5)
    for axis in ("a", "b")
)
WARP_TONING_FIELDS = TONING_FIELDS + ("warp_neutral_protection",) + WARP_ANCHOR_FIELDS
APPEARANCE_FIELDS = tuple(APPEARANCE_LIMITS)
OUTPUT_FIELDS = ("compression_enabled", *OUTPUT_LIMITS, "clip_negative")
GRADE_FIELDS = WARP_TONING_FIELDS + APPEARANCE_FIELDS
WARP_TONING_DEFAULTS = {
    **{f"warp_{field}_{anchor}": value
       for field in FIELD_RANGES
       for anchor, value in enumerate(getattr(Warp6Settings(), field))},
    "warp_neutral_protection": Warp6Settings.neutral_protection,
    **{name: 0.0 for name in TONING_FIELDS},
}
GRADE_DEFAULTS = {
    **WARP_TONING_DEFAULTS,
    **{name: getattr(AppearanceSettings(), name) for name in APPEARANCE_FIELDS},
}
OUTPUT_DEFAULTS = {name: getattr(OutputSettings(), name) for name in OUTPUT_FIELDS}
# The private graph receives the coefficient derived from the switch and both sliders.
OUTPUT_INPUTS = {
    "protection": "Output Protection",
    "compression_coefficient": "Output Compression Coefficient",
    "compression_density": "Output Compression Density",
    "clip_negative": "Output Clip Negative",
}
