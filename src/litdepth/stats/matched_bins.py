"""Effect-size-matched paired comparison (PROJECT_SPEC.md §4.3).

    Run the headline analysis **twice**: once as covariate-adjusted regression, once as
    an effect-size-matched paired comparison (bin perturbations into deciles of true
    effect magnitude, compare literature-rich vs literature-thin genes *within* bin).
    If the two disagree, report both and say so.

:func:`matched_bin_comparison` is the second of those. :func:`compare_with_regression`
performs the disagreement check itself, so "we checked and they agreed" is a computed
claim rather than an assertion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["BinComparison", "MatchedBinResult", "matched_bin_comparison", "compare_with_regression"]


@dataclass
class BinComparison:
    """Rich vs thin within one effect-size bin."""

    bin_index: int
    effect_size_low: float
    effect_size_high: float
    n_rich: int
    n_thin: int
    mean_rich: float
    mean_thin: float

    @property
    def difference(self) -> float:
        return self.mean_rich - self.mean_thin

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin": self.bin_index,
            "effect_size_low": self.effect_size_low,
            "effect_size_high": self.effect_size_high,
            "n_rich": self.n_rich,
            "n_thin": self.n_thin,
            "mean_rich": self.mean_rich,
            "mean_thin": self.mean_thin,
            "difference": self.difference,
        }


@dataclass
class MatchedBinResult:
    """Pooled rich-minus-thin difference across effect-size bins."""

    difference: float
    ci_lower: float
    ci_upper: float
    n_bins_used: int
    n_bins_skipped: int
    bins: list[BinComparison] = field(default_factory=list)
    depth_column: str = ""
    metric_column: str = ""
    rich_quantile: float = 0.75
    thin_quantile: float = 0.25
    notes: list[str] = field(default_factory=list)

    @property
    def excludes_zero(self) -> bool:
        return (self.ci_lower > 0) or (self.ci_upper < 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched_difference": self.difference,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "excludes_zero": self.excludes_zero,
            "n_bins_used": self.n_bins_used,
            "n_bins_skipped": self.n_bins_skipped,
            "depth_column": self.depth_column,
            "metric_column": self.metric_column,
            "bins": [b.to_dict() for b in self.bins],
            "notes": self.notes,
        }


def matched_bin_comparison(
    frame: Any,
    *,
    metric_column: str = "metric_delta",
    depth_column: str = "log_pub_count",
    effect_size_column: str = "effect_size",
    n_bins: int = 10,
    rich_quantile: float = 0.75,
    thin_quantile: float = 0.25,
    min_per_side: int = 3,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20260101,
) -> MatchedBinResult:
    """Compare literature-rich with literature-thin genes *within* effect-size bins.

    Rich/thin thresholds are taken **globally** (from the whole frame), not per bin, so
    that "rich" means the same thing in every bin. Per-bin thresholds would redefine the
    contrast in each bin and make the pooled difference uninterpretable.

    The pooled difference weights bins by their harmonic mean count, which is the
    precision weighting appropriate to a difference of two means, and is bootstrapped
    over perturbations.
    """
    import pandas as pd

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    for col in (metric_column, depth_column, effect_size_column):
        if col not in frame.columns:
            raise ValueError(f"column {col!r} not in frame; have {list(frame.columns)}")

    data = (
        frame[[metric_column, depth_column, effect_size_column]]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
    )
    notes: list[str] = []
    dropped = len(frame) - len(data)
    if dropped:
        notes.append(f"{dropped} of {len(frame)} rows dropped for missing values")
    if len(data) < n_bins * 2 * min_per_side:
        notes.append(
            f"only {len(data)} complete rows for {n_bins} bins x 2 sides x {min_per_side} "
            "minimum; many bins will be skipped"
        )

    rich_cut = float(data[depth_column].quantile(rich_quantile))
    thin_cut = float(data[depth_column].quantile(thin_quantile))
    if rich_cut <= thin_cut:
        raise ValueError(
            f"depth quantiles do not separate ({thin_quantile}->{thin_cut}, "
            f"{rich_quantile}->{rich_cut}); the depth axis has too little spread here"
        )

    try:
        data["_bin"] = pd.qcut(data[effect_size_column], q=n_bins, labels=False, duplicates="drop")
    except ValueError as exc:
        raise ValueError(
            f"could not bin {effect_size_column!r} into {n_bins} quantiles: {exc}"
        ) from exc

    bins: list[BinComparison] = []
    skipped = 0
    for bin_index, sub in data.groupby("_bin", sort=True):
        rich = sub.loc[sub[depth_column] >= rich_cut, metric_column].to_numpy(dtype=float)
        thin = sub.loc[sub[depth_column] <= thin_cut, metric_column].to_numpy(dtype=float)
        if len(rich) < min_per_side or len(thin) < min_per_side:
            skipped += 1
            continue
        bins.append(
            BinComparison(
                bin_index=int(bin_index),
                effect_size_low=float(sub[effect_size_column].min()),
                effect_size_high=float(sub[effect_size_column].max()),
                n_rich=len(rich),
                n_thin=len(thin),
                mean_rich=float(rich.mean()),
                mean_thin=float(thin.mean()),
            )
        )

    if not bins:
        raise ValueError(
            f"every effect-size bin was skipped (needed >= {min_per_side} rich and thin "
            "perturbations per bin). The matched analysis is underpowered at this n; "
            "report that rather than lowering min_per_side silently."
        )

    weights = np.array([2 / (1 / b.n_rich + 1 / b.n_thin) for b in bins], dtype=float)
    diffs = np.array([b.difference for b in bins], dtype=float)
    pooled = float(np.average(diffs, weights=weights))

    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    per_bin_values = [
        (
            data.loc[
                (data["_bin"] == b.bin_index) & (data[depth_column] >= rich_cut), metric_column
            ].to_numpy(float),
            data.loc[
                (data["_bin"] == b.bin_index) & (data[depth_column] <= thin_cut), metric_column
            ].to_numpy(float),
        )
        for b in bins
    ]
    for i in range(n_boot):
        resampled = []
        for rich, thin in per_bin_values:
            r = rich[rng.integers(0, len(rich), size=len(rich))]
            t = thin[rng.integers(0, len(thin), size=len(thin))]
            resampled.append(r.mean() - t.mean())
        draws[i] = float(np.average(resampled, weights=weights))

    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return MatchedBinResult(
        difference=pooled,
        ci_lower=float(lo),
        ci_upper=float(hi),
        n_bins_used=len(bins),
        n_bins_skipped=skipped,
        bins=bins,
        depth_column=depth_column,
        metric_column=metric_column,
        rich_quantile=rich_quantile,
        thin_quantile=thin_quantile,
        notes=notes,
    )


def compare_with_regression(
    matched: MatchedBinResult,
    lds_slope: float,
    lds_ci: tuple[float, float],
) -> dict[str, Any]:
    """Check whether the two analyses agree, as §4.3 requires.

    They "agree" when both point in the same direction and each estimate is compatible
    with the other's interval. Disagreement is not an error — it is a result to report
    openly — so this returns a verdict rather than raising.
    """
    same_sign = np.sign(matched.difference) == np.sign(lds_slope)
    matched_in_lds = lds_ci[0] <= matched.difference <= lds_ci[1]
    lds_in_matched = matched.ci_lower <= lds_slope <= matched.ci_upper
    agree = bool(same_sign and (matched_in_lds or lds_in_matched))

    return {
        "agree": agree,
        "same_direction": bool(same_sign),
        "matched_difference": matched.difference,
        "matched_ci": [matched.ci_lower, matched.ci_upper],
        "lds_slope": lds_slope,
        "lds_ci": list(lds_ci),
        "matched_within_lds_ci": bool(matched_in_lds),
        "lds_within_matched_ci": bool(lds_in_matched),
        "verdict": (
            "Adjusted regression and effect-size-matched comparison agree."
            if agree
            else (
                "DISAGREEMENT between adjusted regression and matched bins. "
                "PROJECT_SPEC.md §4.3 requires reporting both and saying so explicitly; "
                "do not pick the more favourable one."
            )
        ),
    }
