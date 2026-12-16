"""Mixed-effects fitting, matched-bin analysis, LDS and power."""

from litdepth.stats.lds import (
    DEFAULT_COVARIATES,
    LDSResult,
    compute_lds,
    lds_by_group,
)
from litdepth.stats.matched_bins import (
    BinComparison,
    MatchedBinResult,
    compare_with_regression,
    matched_bin_comparison,
)
from litdepth.stats.mixed_effects import (
    PRIMARY_FORMULA,
    MixedEffectsResult,
    fit_mixed_effects,
    holm_correct,
)
from litdepth.stats.power import (
    PowerResult,
    pilot_variance,
    power_for_n,
    required_perturbations,
    sampling_variance_inflation,
)

__all__ = [
    "DEFAULT_COVARIATES",
    "LDSResult",
    "compute_lds",
    "lds_by_group",
    "BinComparison",
    "MatchedBinResult",
    "compare_with_regression",
    "matched_bin_comparison",
    "PRIMARY_FORMULA",
    "MixedEffectsResult",
    "fit_mixed_effects",
    "holm_correct",
    "PowerResult",
    "pilot_variance",
    "power_for_n",
    "required_perturbations",
    "sampling_variance_inflation",
]
