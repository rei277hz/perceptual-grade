"""Runtime metadata keys for template-backed Grade kernels.

The graph emitter owns the topology; these keys are the small persistent
contract needed by publication and recovery after the emitter leaves the
installed extension.
"""

PARAMETER_IMAGE = "_perceptual_grade_parameter_schema"
PARAMETER_BANK_BINDINGS = (
    "_perceptual_grade_parameter_bank_0",
    "_perceptual_grade_parameter_bank_1",
)
PARAMETER_ACTIVE_BANK = "_perceptual_grade_parameter_active_bank"
PARAMETER_GENERATION = "_perceptual_grade_parameter_generation"
PARAMETER_SELECTOR = "_perceptual_grade_parameter_selector"
PARAMETER_READER = "_perceptual_grade_parameter_reader"
PARAMETER_READER_BANK = "_perceptual_grade_parameter_reader_bank"
PARAMETER_READER_ROLE = "_perceptual_grade_parameter_reader_role"
PARAMETER_ROLE = "_perceptual_grade_parameter_role"

TEMPLATE_SCHEMA = "perceptual-grade-node-template-v30"
TEMPLATE_KIND = "_perceptual_grade_template_kind"
TEMPLATE_VARIANT = "_perceptual_grade_template_variant"
