"""CellGemma wrapper, baselines and comparison models (PROJECT_SPEC.md §7)."""

from litdepth.models.base import (
    FeatureProvider,
    PerturbationPredictor,
    Prediction,
    RidgeOperator,
)
from litdepth.models.cellgemma import (
    CellGemmaConfig,
    CellGemmaPredictor,
    DecoderNotVerifiedError,
    DecoderSpec,
    ExpressionDecoder,
    audit_decoder_inputs,
    decoder_features,
    verify_decoder_numerics,
)
from litdepth.models.feature_models import (
    CoexpressionFeatures,
    CuratedFeatures,
    FeatureModel,
    StringFeatures,
)
from litdepth.models.hf_backend import HFBackend, StubBackend, VLLMBackend
from litdepth.models.mean_shift import MeanShiftBaseline

__all__ = [
    "FeatureProvider",
    "PerturbationPredictor",
    "Prediction",
    "RidgeOperator",
    "CellGemmaConfig",
    "CellGemmaPredictor",
    "DecoderNotVerifiedError",
    "DecoderSpec",
    "ExpressionDecoder",
    "audit_decoder_inputs",
    "decoder_features",
    "verify_decoder_numerics",
    "CoexpressionFeatures",
    "CuratedFeatures",
    "FeatureModel",
    "StringFeatures",
    "HFBackend",
    "StubBackend",
    "VLLMBackend",
    "MeanShiftBaseline",
]
