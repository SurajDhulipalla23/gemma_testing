"""Gate 1b — the pipeline-integrity invariants.

Gate 1 originally asked for two model-card Pearson Δ values reproduced to tolerance.
Those numbers turned out to be unreachable: the splits behind them are unpublished, and
the Nadig/Replogle one is unreconstructible because its test partition is defined partly
by the VCC and Norman test sets (``docs/SPLITS.md``, deviations §26). Restated, gate 1
asks instead whether the pipeline is *wired correctly*, which is what the reproduction
was really standing in for.

The invariants below are relations, not absolute values, so they survive the loss of a
comparable split. They are preregistered here before any scoring run, per standing rule
1. What they must never do is overlap the experiment: nothing here compares the scramble
arm to the stock arm, because that contrast *is* the hypothesis. Gating on it would make
a genuine null result -- the model ignoring the description -- look like a broken
pipeline, and would let a broken pipeline look like a finding.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from litdepth.eval.bootstrap import bootstrap_difference

__all__ = ["PIPELINE_INVARIANTS", "evaluate_pipeline_invariants"]

#: Documentation of what gate 1b asserts, in the order it is reported.
PIPELINE_INVARIANTS: tuple[tuple[str, str], ...] = (
    (
        "stock_beats_baseline",
        "The stock arm scores above the mean-shift baseline, with a paired bootstrap "
        "interval on the difference that excludes zero. The card reports CellGemma "
        "above the baseline on 32 of 32 settings, so the direction is reproducible "
        "even where the magnitude is not.",
    ),
    (
        "stock_below_upper_bound",
        "The stock arm scores below the empirical upper bound. A score at or above it "
        "means the metric is being computed against its own input.",
    ),
    (
        "placeholder_not_below_baseline",
        "The anonymised arm scores no worse than the baseline, within tolerance. The "
        "mean-shift prior is supplied verbatim in every prompt, so a model that is "
        "handed it cannot do worse than it unless the prompt is malformed. This is the "
        "invariant that catches a broken assembly, and it holds whatever the gene "
        "description does.",
    ),
)


def evaluate_pipeline_invariants(
    series: Mapping[str, Mapping[str, float]],
    *,
    tolerance: float = 0.03,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20260101,
) -> dict[str, Any]:
    """Evaluate gate 1b against per-perturbation scores.

    Parameters
    ----------
    series
        ``{name: {pert_id: score}}`` for at least ``stock``, ``placeholder``,
        ``baseline`` and ``upper_bound``. Scores are per perturbation, on one frozen
        split, under the gene set pinned by §4.1a.
    tolerance
        How far below the baseline the anonymised arm may fall before the prompt is
        judged malformed.

    Returns a report with ``passed`` and one entry per invariant. Missing series make
    the gate fail with a reason rather than raise: a gate that errors out is
    indistinguishable, in a log, from a gate that was never run.
    """
    required = ("stock", "placeholder", "baseline", "upper_bound")
    missing = [k for k in required if not series.get(k)]
    if missing:
        return {
            "gate": "1b",
            "passed": False,
            "reason": f"missing or empty score series: {missing}",
            "required": list(required),
        }

    shared = set.intersection(*(set(series[k]) for k in required))
    if not shared:
        return {
            "gate": "1b",
            "passed": False,
            "reason": "no perturbation is present in all four series",
            "n_per_series": {k: len(series[k]) for k in required},
        }

    units = sorted(shared)

    def mean_of(name: str) -> float:
        return float(np.nanmean([series[name][u] for u in units]))

    means = {name: mean_of(name) for name in required}

    vs_baseline = bootstrap_difference(
        {u: series["stock"][u] for u in units},
        {u: series["baseline"][u] for u in units},
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
    )
    placeholder_vs_baseline = bootstrap_difference(
        {u: series["placeholder"][u] for u in units},
        {u: series["baseline"][u] for u in units},
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
    )

    checks = [
        {
            "invariant": "stock_beats_baseline",
            "passed": bool(vs_baseline.estimate > 0 and vs_baseline.excludes_zero),
            "difference": vs_baseline.estimate,
            "ci": [vs_baseline.lower, vs_baseline.upper],
            "excludes_zero": vs_baseline.excludes_zero,
        },
        {
            "invariant": "stock_below_upper_bound",
            "passed": bool(means["stock"] < means["upper_bound"]),
            "stock": means["stock"],
            "upper_bound": means["upper_bound"],
        },
        {
            "invariant": "placeholder_not_below_baseline",
            "passed": bool(placeholder_vs_baseline.estimate >= -tolerance),
            "difference": placeholder_vs_baseline.estimate,
            "ci": [placeholder_vs_baseline.lower, placeholder_vs_baseline.upper],
            "tolerance": tolerance,
        },
    ]

    return {
        "gate": "1b",
        "name": "pipeline ordering invariants on the frozen split",
        "passed": all(c["passed"] for c in checks),
        "n_perturbations": len(units),
        "means": means,
        "checks": checks,
        "tolerance": tolerance,
        "not_gated_on": (
            "the scramble and paraphrase contrasts: those are the experiment, and "
            "gating on them would confound a null result with a broken pipeline"
        ),
    }
