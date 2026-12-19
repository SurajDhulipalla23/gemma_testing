"""Metrics, the cell-eval bridge, bootstrap, caching and the resumable runner."""

from litdepth.eval.bootstrap import (
    BootstrapResult,
    bootstrap_ci,
    bootstrap_difference,
    paired_bootstrap,
)
from litdepth.eval.cache import CacheKey, GenerationCache, cache_key
from litdepth.eval.cell_eval_bridge import (
    CellEvalResult,
    cell_eval_available,
    compute_cell_eval_metrics,
)
from litdepth.eval.gate1 import PIPELINE_INVARIANTS, evaluate_pipeline_invariants
from litdepth.eval.metrics import (
    DEFAULT_K_VALUES,
    MetricResult,
    direction_accuracy,
    evaluate_predictions,
    pearson_delta,
    pearson_per_perturbation,
    top_k_overlap,
)
from litdepth.eval.runner import ArmSweep, CachedBackend, SweepError, SweepResult

__all__ = [
    "BootstrapResult",
    "bootstrap_ci",
    "bootstrap_difference",
    "paired_bootstrap",
    "PIPELINE_INVARIANTS",
    "evaluate_pipeline_invariants",
    "CacheKey",
    "GenerationCache",
    "cache_key",
    "CellEvalResult",
    "cell_eval_available",
    "compute_cell_eval_metrics",
    "DEFAULT_K_VALUES",
    "MetricResult",
    "direction_accuracy",
    "evaluate_predictions",
    "pearson_delta",
    "pearson_per_perturbation",
    "top_k_overlap",
    "ArmSweep",
    "CachedBackend",
    "SweepError",
    "SweepResult",
]
