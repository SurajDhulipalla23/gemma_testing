"""The preregistered statistical model (PROJECT_SPEC.md §6.3).

    metric ~ arm * log_literature_depth
           + effect_size + baseline_expression + essentiality + hub_degree
           + (1 | gene) + (1 | dataset)

The ``arm x log_literature_depth`` interaction is the preregistered primary coefficient.

A statistical note on ``(1 | dataset)``
--------------------------------------
The spec writes dataset as a random intercept, but this study has **three** datasets
(Replogle/Nadig, VCC, Norman). A variance component estimated from three levels is
badly determined and routinely collapses to a boundary estimate of zero, which then
understates the standard errors on everything that varies between datasets. Standard
practice is to treat a factor with so few levels as **fixed**.

``dataset_effect="fixed"`` is therefore the default here, with ``"random"`` available
for the spec-literal fit. Both are reported, and the choice is recorded in
``prereg/deviations.md``. Note also that statsmodels' ``MixedLM`` supports only one
grouping factor natively; crossed gene and dataset random effects require the
variance-components construction, which is implemented but is slow at the gene counts
this study reaches.

P-values are reported secondarily and corrected across the arm family with Holm (§6.3).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

__all__ = [
    "MixedEffectsResult",
    "fit_mixed_effects",
    "holm_correct",
    "PRIMARY_FORMULA",
    "DatasetEffect",
]

DatasetEffect = Literal["fixed", "random", "none"]

#: The spec's formula, as a human-readable record for the preregistration.
PRIMARY_FORMULA = (
    "metric ~ arm * log_literature_depth + effect_size + baseline_expression + "
    "essentiality + hub_degree + (1 | gene) + (1 | dataset)"
)


@dataclass
class MixedEffectsResult:
    """A fitted mixed model plus the interaction coefficients that matter."""

    formula: str
    n_obs: int
    n_groups: int
    converged: bool
    params: dict[str, float] = field(default_factory=dict)
    std_errors: dict[str, float] = field(default_factory=dict)
    conf_int: dict[str, tuple[float, float]] = field(default_factory=dict)
    p_values: dict[str, float] = field(default_factory=dict)
    interactions: dict[str, dict[str, float]] = field(default_factory=dict)
    holm_adjusted: dict[str, float] = field(default_factory=dict)
    dataset_effect: str = "fixed"
    group_variance: float | None = None
    notes: list[str] = field(default_factory=list)
    summary_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "formula": self.formula,
            "n_obs": self.n_obs,
            "n_groups": self.n_groups,
            "converged": self.converged,
            "dataset_effect": self.dataset_effect,
            "group_variance": self.group_variance,
            "interactions": self.interactions,
            "holm_adjusted_p": self.holm_adjusted,
            "notes": self.notes,
        }


def holm_correct(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjustment across a family of tests.

    Adjusted values are enforced to be monotone in the sorted order, as Holm requires;
    without that enforcement a later test can appear more significant than an earlier
    one with a smaller raw p-value.
    """
    items = [(k, v) for k, v in p_values.items() if v is not None and np.isfinite(v)]
    if not items:
        return {}
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, (key, p) in enumerate(items):
        value = min(1.0, (m - i) * p)
        running = max(running, value)
        adjusted[key] = running
    return adjusted


def fit_mixed_effects(
    frame: Any,
    *,
    metric_column: str = "metric_delta",
    depth_column: str = "log_literature_depth",
    arm_column: str = "arm_id",
    gene_column: str = "gene",
    dataset_column: str = "dataset",
    covariates: Sequence[str] = (
        "effect_size",
        "baseline_expression",
        "essentiality",
        "hub_degree",
    ),
    reference_arm: str = "1",
    dataset_effect: DatasetEffect = "fixed",
    standardize_depth: bool = True,
    maxiter: int = 200,
) -> MixedEffectsResult:
    """Fit the preregistered model.

    Random intercepts for ``gene`` are the grouping factor. ``dataset`` enters as fixed
    effects by default (see the module docstring), as random via variance components
    when ``dataset_effect="random"``, or is omitted when there is a single dataset.
    """
    import pandas as pd
    import statsmodels.formula.api as smf

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")

    required = [metric_column, depth_column, arm_column, gene_column]
    for col in required:
        if col not in frame.columns:
            raise ValueError(f"column {col!r} not in frame; have {list(frame.columns)}")

    used_covariates = [c for c in covariates if c in frame.columns]
    missing_covariates = [c for c in covariates if c not in frame.columns]

    cols = [*required, *used_covariates]
    has_dataset = dataset_column in frame.columns
    if has_dataset:
        cols.append(dataset_column)

    data = frame[cols].copy()
    for col in [metric_column, depth_column, *used_covariates]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna()

    notes: list[str] = []
    if missing_covariates:
        notes.append(f"covariates absent and NOT adjusted for: {missing_covariates}")
    dropped = len(frame) - len(data)
    if dropped:
        notes.append(f"{dropped} of {len(frame)} rows dropped for missing values")

    if data.empty:
        raise ValueError("no complete rows to fit")

    # Drop zero-variance covariates: they make the design rank-deficient, which in
    # statsmodels surfaces as an opaque "Singular matrix" rather than as a diagnosis.
    constant = [c for c in used_covariates if float(data[c].std()) <= 1e-12]
    if constant:
        used_covariates = [c for c in used_covariates if c not in constant]
        notes.append(f"covariates dropped for zero variance (rank deficiency): {constant}")

    if standardize_depth:
        sd = float(data[depth_column].std())
        if sd <= 1e-12:
            raise ValueError(
                f"{depth_column!r} has zero variance; the interaction is not identified"
            )
        data["_depth"] = (data[depth_column] - data[depth_column].mean()) / sd
        notes.append(f"{depth_column!r} standardised (slope is per SD of depth)")
    else:
        data["_depth"] = data[depth_column]

    arms_present = sorted(data[arm_column].astype(str).unique())
    if reference_arm not in arms_present:
        raise ValueError(
            f"reference arm {reference_arm!r} absent; arms present: {arms_present}. "
            "Arm 1 is the reference condition and must be in the fit."
        )
    data["_arm"] = pd.Categorical(
        data[arm_column].astype(str),
        categories=[reference_arm, *[a for a in arms_present if a != reference_arm]],
    )

    n_datasets = data[dataset_column].nunique() if has_dataset else 1
    terms = ["_arm * _depth", *used_covariates]

    effective_dataset_effect = dataset_effect
    if not has_dataset or n_datasets < 2:
        effective_dataset_effect = "none"
        if has_dataset:
            notes.append(f"single dataset ({n_datasets}); dataset term omitted")
    elif dataset_effect == "fixed":
        terms.append(f"C({dataset_column})")
        notes.append(
            f"dataset entered as FIXED effects ({n_datasets} levels); a variance "
            "component from so few levels is poorly determined"
        )

    formula = f"{metric_column} ~ " + " + ".join(terms)

    vc_formula = None
    if effective_dataset_effect == "random":
        vc_formula = {"dataset": f"0 + C({dataset_column})"}
        notes.append(
            "dataset entered as a random variance component (spec-literal); check "
            "whether the estimate is at the zero boundary before interpreting it"
        )

    model = smf.mixedlm(formula, data, groups=data[gene_column].astype(str), vc_formula=vc_formula)
    try:
        fit = model.fit(maxiter=maxiter, reml=True)
        converged = bool(getattr(fit, "converged", True))
    except Exception as exc:  # noqa: BLE001 - report, don't crash the analysis
        raise RuntimeError(f"mixed model failed to fit: {exc!r}. Formula: {formula}") from exc

    if not converged:
        notes.append("model did NOT converge; treat coefficients as unreliable")

    params = {str(k): float(v) for k, v in fit.params.items()}
    bse = {str(k): float(v) for k, v in fit.bse.items()}
    pvals = {str(k): float(v) for k, v in fit.pvalues.items()}
    ci_frame = fit.conf_int()
    conf = {str(idx): (float(row.iloc[0]), float(row.iloc[1])) for idx, row in ci_frame.iterrows()}

    # The primary coefficients: every arm x depth interaction.
    interactions: dict[str, dict[str, float]] = {}
    for name, value in params.items():
        if ":" in name and "_depth" in name and "_arm" in name:
            arm = name.split("_arm")[1].split("]")[0].lstrip("[T.")
            interactions[arm or name] = {
                "estimate": value,
                "std_error": bse.get(name, float("nan")),
                "ci_lower": conf.get(name, (float("nan"), float("nan")))[0],
                "ci_upper": conf.get(name, (float("nan"), float("nan")))[1],
                "p_value": pvals.get(name, float("nan")),
            }

    holm = holm_correct({k: v["p_value"] for k, v in interactions.items()})

    group_variance = (
        float(fit.cov_re.iloc[0, 0])
        if getattr(fit, "cov_re", None) is not None and len(fit.cov_re)
        else None
    )
    if group_variance is not None and group_variance <= 1e-8:
        notes.append(
            "the per-gene variance component is at the zero boundary, so the random "
            "intercept is absorbing nothing. Check that genes genuinely repeat across "
            "rows; with one observation per gene the term is not identified and the "
            "fixed-effect standard errors should be read as ordinary OLS errors."
        )

    return MixedEffectsResult(
        formula=formula,
        n_obs=int(len(data)),
        n_groups=int(data[gene_column].nunique()),
        converged=converged,
        params=params,
        std_errors=bse,
        conf_int=conf,
        p_values=pvals,
        interactions=interactions,
        holm_adjusted=holm,
        dataset_effect=effective_dataset_effect,
        group_variance=group_variance,
        notes=notes,
        summary_text=str(fit.summary()),
    )
