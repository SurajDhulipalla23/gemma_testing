"""The literature-depth slope (LDS) — the novel object this project produces.

PROJECT_SPEC.md §1.1:

    **Literature-depth slope (LDS):** the slope of a model's predictive accuracy
    regressed on the log literature depth of the perturbed gene, after adjusting for
    true effect size, baseline expression, and essentiality.

A model with high mean accuracy and a steep LDS is a literature retriever. A model with
lower mean accuracy and a flat LDS is more useful for novel-target work. Current
benchmarks cannot distinguish these two, and they rank the first above the second.

Two decisions are made explicit here because they determine whether slopes are
comparable across models:

1. **The accuracy variable is the delta over the mean-shift baseline**, not raw
   accuracy (§6.1). The baseline is in the prompt, so a raw slope partly measures how
   the baseline's own quality varies with literature depth.
2. **The depth variable is standardised** before fitting. Slopes per standard deviation
   of depth are comparable across axes (annotation year vs log publication count) and
   across datasets; slopes per raw unit are not.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["LDSResult", "compute_lds", "DEFAULT_COVARIATES", "lds_by_group"]

#: Confounders adjusted for by default (§4.3). Columns absent from the frame are
#: skipped, and which ones were actually used is recorded on the result — an LDS
#: "adjusted" for covariates that were silently missing would be a different quantity
#: wearing the same name.
DEFAULT_COVARIATES: tuple[str, ...] = (
    "effect_size",
    "baseline_expression",
    "gene_effect",
    "log1p_string_degree",
)


@dataclass
class LDSResult:
    """A fitted literature-depth slope with its interval and diagnostics."""

    slope: float
    std_error: float
    ci_lower: float
    ci_upper: float
    n: int
    depth_column: str
    metric_column: str
    covariates_used: tuple[str, ...] = ()
    covariates_missing: tuple[str, ...] = ()
    intercept: float = float("nan")
    r_squared: float = float("nan")
    standardized_depth: bool = True
    p_value: float | None = None
    group: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def is_flat(self) -> bool:
        """True when the interval contains zero — no detectable literature dependence."""
        return self.ci_lower <= 0.0 <= self.ci_upper

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "lds_slope": self.slope,
            "lds_std_error": self.std_error,
            "lds_ci_lower": self.ci_lower,
            "lds_ci_upper": self.ci_upper,
            "lds_is_flat": self.is_flat,
            "n_perturbations": self.n,
            "depth_column": self.depth_column,
            "metric_column": self.metric_column,
            "covariates_used": list(self.covariates_used),
            "covariates_missing": list(self.covariates_missing),
            "intercept": self.intercept,
            "r_squared": self.r_squared,
            "standardized_depth": self.standardized_depth,
            "p_value": self.p_value,
            "notes": self.notes,
        }


def compute_lds(
    frame: Any,
    *,
    metric_column: str = "metric_delta",
    depth_column: str = "log_pub_count",
    covariates: Sequence[str] = DEFAULT_COVARIATES,
    weights_column: str | None = "n_cells",
    standardize_depth: bool = True,
    alpha: float = 0.05,
    group: str = "",
) -> LDSResult:
    """Fit the literature-depth slope by weighted least squares.

    One row per perturbation. ``weights_column`` supplies precision weights (cells per
    perturbation, §4.3); pass ``None`` for an unweighted fit.

    Uses heteroskedasticity-robust (HC3) standard errors: accuracy variance is not
    constant across literature depth — thin genes have noisier estimates — and the
    classical standard error on the slope would be optimistic as a result.
    """
    import pandas as pd
    import statsmodels.api as sm

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    for required in (metric_column, depth_column):
        if required not in frame.columns:
            raise ValueError(f"column {required!r} not in frame; have {list(frame.columns)}")

    used = [c for c in covariates if c in frame.columns]
    missing = tuple(c for c in covariates if c not in frame.columns)

    cols = [metric_column, depth_column, *used]
    if weights_column and weights_column in frame.columns:
        cols.append(weights_column)
    data = frame[cols].apply(pd.to_numeric, errors="coerce").dropna()

    notes: list[str] = []
    if missing:
        notes.append(f"covariates absent from the frame and NOT adjusted for: {list(missing)}")
    dropped = len(frame) - len(data)
    if dropped:
        notes.append(f"{dropped} of {len(frame)} rows dropped for missing values")

    # A covariate with no variance in this subset contributes nothing but makes the
    # design rank-deficient, so the slope stops being uniquely determined. This is not
    # hypothetical: within a single stratum (say, all-Tdark genes) essentiality or hub
    # degree can easily be constant. Drop such covariates and say which.
    constant = [c for c in used if float(data[c].std()) <= 1e-12]
    if constant:
        used = [c for c in used if c not in constant]
        notes.append(
            f"covariates dropped for zero variance in this group (rank deficiency): {constant}"
        )

    if len(data) < len(used) + 3:
        raise ValueError(
            f"too few complete rows ({len(data)}) to fit a slope with {len(used)} covariates"
        )

    depth = data[depth_column].to_numpy(dtype=float)
    depth_sd = float(depth.std())
    if standardize_depth:
        if depth_sd <= 1e-12:
            raise ValueError(
                f"{depth_column!r} has zero variance in this group; the slope is not "
                "identified. Widen the depth range before fitting."
            )
        depth_used = (depth - depth.mean()) / depth_sd
    else:
        depth_used = depth

    X = np.column_stack([depth_used, *[data[c].to_numpy(dtype=float) for c in used]])
    X = sm.add_constant(X, has_constant="add")
    y = data[metric_column].to_numpy(dtype=float)

    if weights_column and weights_column in data.columns:
        w = data[weights_column].to_numpy(dtype=float)
        w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
        model = sm.WLS(y, X, weights=w).fit(cov_type="HC3")
        notes.append(f"precision-weighted by {weights_column!r}")
    else:
        model = sm.OLS(y, X).fit(cov_type="HC3")

    ci = model.conf_int(alpha=alpha)
    return LDSResult(
        slope=float(model.params[1]),
        std_error=float(model.bse[1]),
        ci_lower=float(ci[1][0]),
        ci_upper=float(ci[1][1]),
        n=int(len(data)),
        depth_column=depth_column,
        metric_column=metric_column,
        covariates_used=tuple(used),
        covariates_missing=missing,
        intercept=float(model.params[0]),
        r_squared=float(model.rsquared),
        standardized_depth=standardize_depth,
        p_value=float(model.pvalues[1]),
        group=group,
        notes=notes,
    )


def lds_by_group(
    frame: Any,
    *,
    group_column: str = "arm_id",
    **kwargs: Any,
) -> dict[str, LDSResult]:
    """Fit an LDS per group (arm, or model class for the §6.2 second panel).

    Groups that cannot be fitted are reported in the returned mapping's absence rather
    than raising, so one degenerate arm does not abort the whole figure; the caller
    should compare keys against the expected set.
    """
    import pandas as pd

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if group_column not in frame.columns:
        raise ValueError(f"group column {group_column!r} not in frame")

    out: dict[str, LDSResult] = {}
    for key, sub in frame.groupby(group_column, sort=True):
        try:
            out[str(key)] = compute_lds(sub, group=str(key), **kwargs)
        except ValueError:
            continue
    return out
