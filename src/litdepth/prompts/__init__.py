"""Prompt template parsing, arm construction, and scrubbing."""

from litdepth.prompts.arms import (
    ARM_IDS,
    ARM_SPECS,
    ArmBuilder,
    ArmError,
    ArmSpec,
    PerturbationSpec,
    RenderedArm,
)
from litdepth.prompts.classes import class_phrase, class_vocabulary, coarse_classes
from litdepth.prompts.pairing import Pairing, PairingError, build_pairing
from litdepth.prompts.paraphrase import (
    ParaphraseRecord,
    ParaphraseValidator,
    load_paraphrases,
)
from litdepth.prompts.scrub import (
    DEFAULT_PLACEHOLDERS,
    LeakageReport,
    Scrubber,
    ScrubResult,
    audit_leakage,
)
from litdepth.prompts.template import (
    CELLGEMMA_E4B,
    GENETIC_PREFIX,
    ParsedOutput,
    PromptTemplate,
    TemplateVerificationError,
    load_preamble,
    parse_output,
    top_genes,
    verify_template,
)

__all__ = [
    "ARM_IDS",
    "ARM_SPECS",
    "ArmBuilder",
    "ArmError",
    "ArmSpec",
    "PerturbationSpec",
    "RenderedArm",
    "Pairing",
    "PairingError",
    "build_pairing",
    "class_phrase",
    "class_vocabulary",
    "coarse_classes",
    "ParaphraseRecord",
    "ParaphraseValidator",
    "load_paraphrases",
    "DEFAULT_PLACEHOLDERS",
    "LeakageReport",
    "Scrubber",
    "ScrubResult",
    "audit_leakage",
    "CELLGEMMA_E4B",
    "GENETIC_PREFIX",
    "ParsedOutput",
    "PromptTemplate",
    "TemplateVerificationError",
    "load_preamble",
    "parse_output",
    "top_genes",
    "verify_template",
]
