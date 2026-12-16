"""Power analysis for the arm x depth interaction (PROJECT_SPEC.md §6.3, Phase 2).

    Power analysis before running: estimate the number of perturbations needed to detect
    an interaction of plausible size, using variance from a 100-perturbation pilot.

Two things make this non-standard and are handled explicitly:

1. **Arms are paired.** Each perturbation is evaluated under every arm, so the contrast
   of interest is a within-perturbation difference. Its variance is the variance of the
   *difference*, which the pilot measures directly and which is usually far smaller than
   the between-perturbation variance of either arm alone. Using the wrong one inflates
   the required n by a large factor.
2. **Generation is stochastic.** The model card's settings sample at temperature 0.7, so
   each generation is a draw. :func:`sampling_variance_inflation` converts a measured
   per-generation spread into the effective n penalty, which is how the pilot decides
   ``n_samples`` rather than guessing it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "PowerResult",
    "required_perturbations",
    "power_for_n",
    "pilot_variance",
    "sampling_variance_inflation",
]


@dataclass
class PowerResult:
    """Required sample size, or achieved power, for the interaction contrast."""

    effect_size: float
    sd_difference: float
    alpha: float
    power: float
    n_required: int | None = None
    n_available: int | None = None
    achieved_power: float | None = None
    paired: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "effect_size": self.effect_size,
            "sd_difference": self.sd_difference,
            "alpha": self.alpha,
            "target_power": self.power,
            "n_required": self.n_required,
            "n_available": self.n_available,
            "achieved_power": self.achieved_power,
            "paired": self.paired,
            "notes": self.notes,
        }


def _z(p: float) -> float:
    """Standard normal quantile, via the error function."""
    # scipy is a dependency, but keeping this local avoids importing it for one call.
    from statistics import NormalDist

    return NormalDist().inv_cdf(p)


def required_perturbations(
    effect_size: float,
    sd_difference: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    two_sided: bool = True,
    n_arms_in_family: int = 1,
) -> PowerResult:
    """Perturbations needed to detect a paired arm difference of ``effect_size``.

    ``sd_difference`` is the standard deviation of the per-perturbation difference
    between the two arms, as measured in the pilot — not the standard deviation of
    either arm's accuracy.

    ``n_arms_in_family`` applies a Bonferroni-style alpha split, matching the Holm
    correction across the arm family that §6.3 preregisters. Holm is uniformly more
    powerful than Bonferroni, so this is conservative by design.
    """
    if effect_size == 0:
        raise ValueError("effect_size must be non-zero")
    if sd_difference <= 0:
        raise ValueError("sd_difference must be positive")

    adjusted_alpha = alpha / max(n_arms_in_family, 1)
    z_alpha = _z(1 - adjusted_alpha / 2) if two_sided else _z(1 - adjusted_alpha)
    z_beta = _z(power)

    n = ((z_alpha + z_beta) * sd_difference / abs(effect_size)) ** 2
    n_required = int(math.ceil(n))

    notes: list[str] = []
    if n_arms_in_family > 1:
        notes.append(
            f"alpha split across {n_arms_in_family} arm comparisons "
            f"(Bonferroni {adjusted_alpha:.4g}); Holm will be at least this powerful"
        )
    return PowerResult(
        effect_size=effect_size,
        sd_difference=sd_difference,
        alpha=alpha,
        power=power,
        n_required=n_required,
        notes=notes,
    )


def power_for_n(
    n: int,
    effect_size: float,
    sd_difference: float,
    *,
    alpha: float = 0.05,
    two_sided: bool = True,
    n_arms_in_family: int = 1,
) -> PowerResult:
    """Power achieved at a given number of perturbations."""
    from statistics import NormalDist

    if n < 2:
        raise ValueError("n must be at least 2")
    if sd_difference <= 0:
        raise ValueError("sd_difference must be positive")

    adjusted_alpha = alpha / max(n_arms_in_family, 1)
    z_alpha = _z(1 - adjusted_alpha / 2) if two_sided else _z(1 - adjusted_alpha)
    ncp = abs(effect_size) * math.sqrt(n) / sd_difference
    achieved = float(1 - NormalDist().cdf(z_alpha - ncp))

    return PowerResult(
        effect_size=effect_size,
        sd_difference=sd_difference,
        alpha=alpha,
        power=achieved,
        n_available=n,
        achieved_power=achieved,
    )


def pilot_variance(
    per_perturbation_a: dict[str, float],
    per_perturbation_b: dict[str, float],
) -> dict[str, float]:
    """Measure the paired-difference spread between two arms from pilot data.

    Returns the mean difference, its standard deviation, and — importantly — the ratio
    of paired to unpaired standard deviation, which quantifies how much the within-
    perturbation design is buying.
    """
    units = sorted(set(per_perturbation_a) & set(per_perturbation_b))
    if len(units) < 3:
        raise ValueError(f"need at least 3 shared perturbations, got {len(units)}")

    a = np.array([per_perturbation_a[u] for u in units], dtype=float)
    b = np.array([per_perturbation_b[u] for u in units], dtype=float)
    diff = a - b
    finite = diff[np.isfinite(diff)]
    if finite.size < 3:
        raise ValueError("too few finite paired differences")

    sd_paired = float(finite.std(ddof=1))
    sd_unpaired = float(math.sqrt(np.nanvar(a, ddof=1) + np.nanvar(b, ddof=1)))
    return {
        "n_shared": len(units),
        "mean_difference": float(np.nanmean(finite)),
        "sd_difference": sd_paired,
        "sd_unpaired": sd_unpaired,
        "pairing_gain": sd_unpaired / sd_paired if sd_paired > 0 else float("inf"),
        "mean_a": float(np.nanmean(a)),
        "mean_b": float(np.nanmean(b)),
    }


def sampling_variance_inflation(
    per_generation_values: Sequence[float],
    *,
    n_samples: int,
    between_perturbation_variance: float,
) -> dict[str, float]:
    """How much stochastic generation inflates the needed perturbation count.

    Given repeated generations for a *single* (perturbation, arm, cell), the spread
    across them is sampling noise, which averaging over ``n_samples`` reduces by
    ``1/n_samples``. The residual sits on top of the between-perturbation variance, so
    the required perturbation count scales by

        1 + (sampling_variance / n_samples) / between_perturbation_variance

    Both variances must be measured on the *same* metric scale (per-perturbation Pearson
    delta, normally) or the ratio is meaningless.
    """
    values = np.asarray([v for v in per_generation_values if np.isfinite(v)], dtype=float)
    if values.size < 2:
        raise ValueError("need at least 2 generations to estimate sampling spread")
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    if between_perturbation_variance <= 0:
        raise ValueError(
            "between_perturbation_variance must be positive; measure it from the pilot's "
            "per-perturbation metric values on the same scale"
        )

    sampling_var = float(values.var(ddof=1))
    residual = sampling_var / n_samples
    inflation = 1.0 + residual / between_perturbation_variance
    return {
        "n_generations_observed": float(values.size),
        "sampling_sd": math.sqrt(sampling_var),
        "n_samples": float(n_samples),
        "residual_sampling_variance": residual,
        "between_perturbation_variance": between_perturbation_variance,
        "variance_inflation": inflation,
        "n_samples_for_10pct_inflation": float(
            math.ceil(sampling_var / (0.1 * between_perturbation_variance))
            if between_perturbation_variance > 0
            else float("inf")
        ),
    }
