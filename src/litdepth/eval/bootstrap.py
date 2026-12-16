"""Bootstrap confidence intervals over perturbations.

PROJECT_SPEC.md §6.3: bootstrap over **perturbations**, not cells — cells within a
perturbation are not independent, so resampling them would understate the interval,
sometimes by a lot.

Arm comparisons use :func:`paired_bootstrap`, which resamples the *same* perturbations
for every arm in a replicate. Independent bootstraps per arm would discard the pairing
that makes arm contrasts precise, inflating the interval on exactly the quantity the
study is about (arm 1 minus arm 4).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["BootstrapResult", "bootstrap_ci", "paired_bootstrap", "bootstrap_difference"]


@dataclass(frozen=True)
class BootstrapResult:
    """A point estimate with a percentile bootstrap interval."""

    estimate: float
    lower: float
    upper: float
    n_boot: int
    n_units: int
    alpha: float = 0.05
    seed: int = 0

    @property
    def excludes_zero(self) -> bool:
        return (self.lower > 0) or (self.upper < 0)

    def to_dict(self) -> dict[str, object]:
        return {
            "estimate": self.estimate,
            "ci_lower": self.lower,
            "ci_upper": self.upper,
            "alpha": self.alpha,
            "n_boot": self.n_boot,
            "n_units": self.n_units,
            "excludes_zero": self.excludes_zero,
            "seed": self.seed,
        }


def _percentile_ci(draws: np.ndarray, alpha: float) -> tuple[float, float]:
    finite = draws[np.isfinite(draws)]
    if finite.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(finite, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def bootstrap_ci(
    values: Mapping[str, float] | Sequence[float],
    *,
    statistic: Callable[[np.ndarray], float] = np.nanmean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20260101,
) -> BootstrapResult:
    """Percentile bootstrap over independent units (one value per perturbation)."""
    arr = np.asarray(
        list(values.values()) if isinstance(values, Mapping) else list(values), dtype=float
    )
    if arr.size == 0:
        raise ValueError("no values to bootstrap")

    rng = np.random.default_rng(seed)
    n = arr.size
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        draws[b] = statistic(arr[rng.integers(0, n, size=n)])

    lower, upper = _percentile_ci(draws, alpha)
    return BootstrapResult(
        estimate=float(statistic(arr)),
        lower=lower,
        upper=upper,
        n_boot=n_boot,
        n_units=n,
        alpha=alpha,
        seed=seed,
    )


def paired_bootstrap(
    per_arm_values: Mapping[str, Mapping[str, float]],
    *,
    statistic: Callable[[np.ndarray], float] = np.nanmean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20260101,
    require_complete: bool = True,
) -> dict[str, BootstrapResult]:
    """Bootstrap every arm on a shared resample of perturbations.

    Parameters
    ----------
    per_arm_values
        ``{arm_id: {pert_id: value}}``.
    require_complete
        When true (default), restrict to perturbations present in *every* arm. An
        unbalanced comparison across arms would confound arm effects with which
        perturbations each arm happened to cover — and arms do drop perturbations
        (a missing paraphrase, no pairing partner), so this is a live risk.
    """
    if not per_arm_values:
        raise ValueError("no arms supplied")

    arms = sorted(per_arm_values)
    id_sets = [set(per_arm_values[a]) for a in arms]
    units = sorted(set.intersection(*id_sets) if require_complete else set.union(*id_sets))
    if not units:
        raise ValueError(
            "no perturbations are common to all arms; arm coverage differs. "
            "Investigate which arms dropped which perturbations before relaxing "
            "require_complete."
        )

    matrix = np.array(
        [[per_arm_values[a].get(u, np.nan) for u in units] for a in arms], dtype=float
    )

    rng = np.random.default_rng(seed)
    n = len(units)
    draws = np.empty((len(arms), n_boot), dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        for i in range(len(arms)):
            draws[i, b] = statistic(matrix[i, idx])

    out: dict[str, BootstrapResult] = {}
    for i, arm in enumerate(arms):
        lower, upper = _percentile_ci(draws[i], alpha)
        out[arm] = BootstrapResult(
            estimate=float(statistic(matrix[i])),
            lower=lower,
            upper=upper,
            n_boot=n_boot,
            n_units=n,
            alpha=alpha,
            seed=seed,
        )
    return out


def bootstrap_difference(
    values_a: Mapping[str, float],
    values_b: Mapping[str, float],
    *,
    statistic: Callable[[np.ndarray], float] = np.nanmean,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20260101,
) -> BootstrapResult:
    """Paired bootstrap of ``statistic(a) - statistic(b)`` over shared perturbations.

    This is the estimator for the central contrast, arm 1 minus arm 4.
    """
    units = sorted(set(values_a) & set(values_b))
    if not units:
        raise ValueError("no perturbations in common between the two arms")

    a = np.array([values_a[u] for u in units], dtype=float)
    b = np.array([values_b[u] for u in units], dtype=float)

    rng = np.random.default_rng(seed)
    n = len(units)
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        draws[i] = statistic(a[idx]) - statistic(b[idx])

    lower, upper = _percentile_ci(draws, alpha)
    return BootstrapResult(
        estimate=float(statistic(a) - statistic(b)),
        lower=lower,
        upper=upper,
        n_boot=n_boot,
        n_units=n,
        alpha=alpha,
        seed=seed,
    )
