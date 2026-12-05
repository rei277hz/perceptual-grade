"""Fixed runtime field layouts; offline audits own accuracy certification.

``tools.audit_fields`` checks the retained scalar corpus and reports lower-grid
failure witnesses. Web toes retain their authorized 0.05-code HDR worsening
layout; its scalar/local precision remains diagnostic. Compact Adaptance uses
a denser fixed grid for strict extreme-grade final-output acceptance with 3A.
The retained safety and final-output checks still
apply. Adaptance always uses its single compact field, including stronger
calibrated gains.
Receipts remain external evidence, not a claim over the continuous domain.
Runtime never chooses a resolution from authored values.
"""
from types import MappingProxyType

LAYOUT_SCHEMA = 20
TONE_CELLS = 256
WEB_PARAMETER_ROWS = 29
WEB_SCALE_ROW = WEB_PARAMETER_ROWS
WEB_SEGMENT_CELLS = 2048
# Hue and chroma each have a block of RGBA cubic coefficients indexed by height and angle.
WEB_GRID_HUE_CELLS = WEB_SEGMENT_CELLS
WEB_GRID_HEIGHT_CELLS = 95
ADAPTANCE_LOOKUP_CELLS = 256
SCALE_INTEGRAL_LOOKUP_CELLS = 255
ADAPTANCE_SEGMENT_CELLS = 256
FIELD_LATTICE = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288)
WEB_TOE_CANDIDATES = tuple(range(256, 2049, 256))
FIELD_CELLS = MappingProxyType({
    # Extreme combined chroma/scale controls need finer height interpolation
    # to stay inside the complete native RGB accuracy gate.
    'Web parameters': 2048,
    'Web toes': 1536,
    # Near a zero cardinal endpoint, small absolute log interpolation errors
    # can shift reflected H after a very large Web chroma request. The retained
    # strict extreme-grade output corpus requires this fixed compact grid.
    'Adaptance parameters': 16384,
})
WEB_PARAMETER_SEGMENTS = FIELD_CELLS['Web parameters'] // WEB_SEGMENT_CELLS
WEB_GRID_ROW = WEB_PARAMETER_ROWS * WEB_PARAMETER_SEGMENTS + 3


def supported_cells(name):
    """Supported offline grids for one role; small grids belong only to toes."""
    if name not in FIELD_CELLS:
        raise ValueError('Unknown Color field role: '+name)
    if name == 'Web toes':
        return tuple(sorted(set(WEB_TOE_CANDIDATES + FIELD_LATTICE)))
    if name == 'Adaptance parameters':
        return tuple(sorted((3072, *FIELD_LATTICE)))
    return FIELD_LATTICE


def segment_cells(name, cells):
    if name == 'Adaptance parameters':
        return min(cells, ADAPTANCE_SEGMENT_CELLS)
    if name == 'Web parameters':
        return min(cells, WEB_SEGMENT_CELLS)
    return min(cells, 8192)


def packed_shape(name, semantic_rows):
    """Return the invariant RGBA image shape for a runtime Color field."""
    cells = FIELD_CELLS[name]
    segment = segment_cells(name, cells)
    rows = semantic_rows*(cells//segment)
    if name == 'Web parameters':
        rows = max(rows, WEB_GRID_ROW + 2*(WEB_GRID_HEIGHT_CELLS + 1))
    if name == 'Adaptance parameters':
        rows += SCALE_INTEGRAL_LOOKUP_CELLS + 1
    return (1 << (rows-1).bit_length(), segment+1, 4)
