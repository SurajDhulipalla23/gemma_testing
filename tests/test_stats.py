"""Statistics: the LDS metric, the mixed model, matched bins, and power.

The centrepiece is :class:`TestLDSRecoversPlantedSlope`. LDS is the project's novel
contribution; if it cannot recover a slope that was deliberately planted in synthetic
data — including when a confounder is deliberately entangled with depth — then every
number the paper reports about it is unfounded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from litdepth.stats import (
    compute_lds,
    fit_mixed_effects,
    holm_correct,
    lds_by_group,
    matched_bin_comparison,
    pilot_variance,
    power_for_n,
    required_perturbations,
    sampling_variance_inflation,
)
from litdepth.stats.matched_bins import compare_with_regression


def make_frame(
    *,
    n: int = 600,
    slope: float = 0.08,
    confound_strength: float = 0.0,
    noise: float = 0.05,
    seed: int = 7,
    arms: tuple[str, ...] = ("1",),
) -> pd.DataFrame:
    """Synthetic per-perturbation metrics with a planted depth slope.

    ``confound_strength`` couples ``effect_size`` to depth, so that an *unadjusted* fit
    would overstate the slope. The adjusted fit should still recover ``slope``.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for arm in arms:
        depth = rng.normal(0.0, 1.0, size=n)
        effect = 1.0 + confound_strength * depth + rng.normal(0, 0.3, size=n)
        arm_slope = slope if arm == "1" else 0.0
        metric = 0.10 + arm_slope * depth + 0.20 * effect + rng.normal(0, noise, size=n)
        for i in range(n):
            rows.append(
                {
                    "pert_id": f"p{i:04d}",
                    "arm_id": arm,
                    "gene": f"G{i:04d}",
                    "dataset": "synthetic",
                    "metric_delta": metric[i],
                    "depth_std": depth[i],
                    "effect_size": effect[i],
                    "baseline_expression": rng.normal(2.0, 0.5),
                    "n_cells": int(rng.integers(30, 300)),
                }
            )
    return pd.DataFrame(rows)


class TestLDSRecoversPlantedSlope:
    def test_recovers_the_planted_per_unit_slope_exactly(self):
        """With standardisation off, the fitted slope is the planted per-unit slope."""
        frame = make_frame(slope=0.08, confound_strength=0.0)
        result = compute_lds(
            frame,
            depth_column="depth_std",
            covariates=("effect_size", "baseline_expression"),
            weights_column=None,
            standardize_depth=False,
        )
        assert result.ci_lower <= 0.08 <= result.ci_upper

    def test_standardised_slope_is_per_sd_of_observed_depth(self):
        """A standardised slope is per SD of depth, so it equals slope x sample SD.

        This is not a nuisance: it is the whole reason slopes are standardised, since
        only per-SD slopes are comparable across depth axes and datasets.
        """
        frame = make_frame(slope=0.08, confound_strength=0.0)
        expected = 0.08 * float(frame["depth_std"].std())
        result = compute_lds(
            frame,
            depth_column="depth_std",
            covariates=("effect_size", "baseline_expression"),
            weights_column=None,
        )
        assert result.ci_lower <= expected <= result.ci_upper

    def test_recovers_slope_despite_a_confounder_tied_to_depth(self):
        """The central methodological risk: depth correlated with true effect size."""
        frame = make_frame(slope=0.08, confound_strength=0.9)
        expected = 0.08 * float(frame["depth_std"].std())

        unadjusted = compute_lds(
            frame, depth_column="depth_std", covariates=(), weights_column=None
        )
        adjusted = compute_lds(
            frame,
            depth_column="depth_std",
            covariates=("effect_size", "baseline_expression"),
            weights_column=None,
        )
        # The confounder inflates the naive slope...
        assert unadjusted.slope > adjusted.slope + 0.05
        # ...while adjustment recovers the planted value.
        assert adjusted.ci_lower <= expected <= adjusted.ci_upper

    def test_flat_when_no_slope_was_planted(self):
        frame = make_frame(slope=0.0, confound_strength=0.0)
        result = compute_lds(
            frame,
            depth_column="depth_std",
            covariates=("effect_size", "baseline_expression"),
            weights_column=None,
        )
        assert result.is_flat

    def test_standardisation_rescales_the_slope_predictably(self):
        frame = make_frame(slope=0.08)
        frame["depth_scaled"] = frame["depth_std"] * 10.0
        a = compute_lds(frame, depth_column="depth_std", covariates=(), weights_column=None)
        b = compute_lds(frame, depth_column="depth_scaled", covariates=(), weights_column=None)
        # Standardised slopes are invariant to a linear rescaling of the depth axis.
        assert a.slope == pytest.approx(b.slope, abs=1e-6)

    def test_unstandardised_slope_tracks_the_raw_unit(self):
        frame = make_frame(slope=0.08)
        result = compute_lds(
            frame,
            depth_column="depth_std",
            covariates=(),
            weights_column=None,
            standardize_depth=False,
        )
        assert result.standardized_depth is False


class TestLDSRobustness:
    def test_drops_zero_variance_covariates(self):
        frame = make_frame(n=120)
        frame["essentiality"] = 0.0
        result = compute_lds(
            frame,
            depth_column="depth_std",
            covariates=("effect_size", "essentiality"),
            weights_column=None,
        )
        assert "essentiality" not in result.covariates_used
        assert any("zero variance" in n for n in result.notes)

    def test_records_missing_covariates(self):
        frame = make_frame(n=120)
        result = compute_lds(
            frame,
            depth_column="depth_std",
            covariates=("effect_size", "not_a_column"),
            weights_column=None,
        )
        assert result.covariates_missing == ("not_a_column",)
        assert any("NOT adjusted for" in n for n in result.notes)

    def test_zero_variance_depth_is_rejected(self):
        frame = make_frame(n=60)
        frame["depth_std"] = 1.0
        with pytest.raises(ValueError, match="zero variance"):
            compute_lds(frame, depth_column="depth_std", covariates=(), weights_column=None)

    def test_missing_metric_column_is_rejected(self):
        with pytest.raises(ValueError, match="not in frame"):
            compute_lds(make_frame(n=60), metric_column="nope", depth_column="depth_std")

    def test_precision_weighting_runs_and_is_recorded(self):
        result = compute_lds(
            make_frame(n=200), depth_column="depth_std", covariates=(), weights_column="n_cells"
        )
        assert any("precision-weighted" in n for n in result.notes)

    def test_too_few_rows_is_rejected(self):
        with pytest.raises(ValueError, match="too few complete rows"):
            compute_lds(make_frame(n=3), depth_column="depth_std", covariates=("effect_size",))


class TestLDSByGroup:
    def test_per_arm_slopes_separate_signal_from_null(self):
        frame = make_frame(n=400, slope=0.12, arms=("1", "4"))
        results = lds_by_group(
            frame,
            group_column="arm_id",
            depth_column="depth_std",
            covariates=("effect_size",),
            weights_column=None,
        )
        assert set(results) == {"1", "4"}
        assert not results["1"].is_flat
        assert results["4"].is_flat


class TestHolm:
    def test_monotone_and_bounded(self):
        adjusted = holm_correct({"a": 0.001, "b": 0.02, "c": 0.04, "d": 0.9})
        assert adjusted["a"] <= adjusted["b"] <= adjusted["c"] <= adjusted["d"]
        assert all(0 <= v <= 1 for v in adjusted.values())

    def test_smallest_p_scaled_by_family_size(self):
        assert holm_correct({"a": 0.01, "b": 0.5})["a"] == pytest.approx(0.02)

    def test_enforces_monotonicity(self):
        # Without the running max, 0.02*3=0.06 would exceed 0.03*2=0.06 inconsistently.
        adjusted = holm_correct({"a": 0.02, "b": 0.021, "c": 0.9})
        assert adjusted["b"] >= adjusted["a"]

    def test_ignores_nan(self):
        assert "b" not in holm_correct({"a": 0.01, "b": float("nan")})

    def test_empty(self):
        assert holm_correct({}) == {}


class TestMixedEffects:
    def test_fits_and_finds_the_arm_interaction(self):
        frame = make_frame(n=150, slope=0.3, arms=("1", "4"))
        result = fit_mixed_effects(
            frame,
            depth_column="depth_std",
            covariates=("effect_size",),
            reference_arm="1",
        )
        assert result.n_obs == 300
        assert "4" in result.interactions
        assert result.holm_adjusted

    def test_missing_reference_arm_is_rejected(self):
        frame = make_frame(n=80, arms=("4",))
        with pytest.raises(ValueError, match="reference arm"):
            fit_mixed_effects(frame, depth_column="depth_std", reference_arm="1")

    def test_single_dataset_omits_the_dataset_term(self):
        frame = make_frame(n=120, arms=("1", "4"))
        result = fit_mixed_effects(frame, depth_column="depth_std", covariates=("effect_size",))
        assert result.dataset_effect == "none"
        assert any("single dataset" in n for n in result.notes)

    def test_multiple_datasets_enter_as_fixed_effects(self):
        frame = make_frame(n=120, arms=("1", "4"))
        frame.loc[frame.index % 2 == 0, "dataset"] = "other"
        result = fit_mixed_effects(
            frame, depth_column="depth_std", covariates=("effect_size",), dataset_effect="fixed"
        )
        assert result.dataset_effect == "fixed"
        assert "C(dataset)" in result.formula


class TestMatchedBins:
    def test_detects_a_planted_difference(self):
        frame = make_frame(n=600, slope=0.25, confound_strength=0.0)
        result = matched_bin_comparison(
            frame, depth_column="depth_std", n_bins=5, min_per_side=5, n_boot=300
        )
        assert result.n_bins_used > 0
        assert result.difference > 0
        assert result.excludes_zero

    def test_reports_no_difference_when_none_exists(self):
        frame = make_frame(n=600, slope=0.0, confound_strength=0.0)
        result = matched_bin_comparison(
            frame, depth_column="depth_std", n_bins=5, min_per_side=5, n_boot=300
        )
        assert not result.excludes_zero

    def test_refuses_rather_than_lowering_its_own_threshold(self):
        frame = make_frame(n=20)
        with pytest.raises(ValueError, match="underpowered"):
            matched_bin_comparison(
                frame, depth_column="depth_std", n_bins=10, min_per_side=5, n_boot=50
            )

    def test_agreement_check_detects_concordance(self):
        frame = make_frame(n=600, slope=0.25)
        matched = matched_bin_comparison(
            frame, depth_column="depth_std", n_bins=5, min_per_side=5, n_boot=300
        )
        lds = compute_lds(
            frame, depth_column="depth_std", covariates=("effect_size",), weights_column=None
        )
        check = compare_with_regression(matched, lds.slope, (lds.ci_lower, lds.ci_upper))
        assert check["same_direction"]

    def test_agreement_check_flags_disagreement_loudly(self):
        frame = make_frame(n=400, slope=0.25)
        matched = matched_bin_comparison(
            frame, depth_column="depth_std", n_bins=5, min_per_side=5, n_boot=200
        )
        check = compare_with_regression(matched, -0.9, (-1.0, -0.8))
        assert not check["agree"]
        assert "DISAGREEMENT" in check["verdict"]


class TestPower:
    def test_required_n_grows_with_noise(self):
        quiet = required_perturbations(0.05, 0.10).n_required
        noisy = required_perturbations(0.05, 0.20).n_required
        assert noisy > quiet
        # Variance scales with the square of the SD.
        assert noisy == pytest.approx(4 * quiet, rel=0.05)

    def test_family_correction_increases_required_n(self):
        single = required_perturbations(0.05, 0.15, n_arms_in_family=1).n_required
        family = required_perturbations(0.05, 0.15, n_arms_in_family=9).n_required
        assert family > single

    def test_power_and_sample_size_are_consistent(self):
        n = required_perturbations(0.05, 0.15, power=0.8).n_required
        assert power_for_n(n, 0.05, 0.15).achieved_power == pytest.approx(0.8, abs=0.02)

    def test_zero_effect_is_rejected(self):
        with pytest.raises(ValueError, match="non-zero"):
            required_perturbations(0.0, 0.1)

    def test_pilot_variance_shows_the_pairing_gain(self):
        rng = np.random.default_rng(3)
        shared = rng.normal(0, 1.0, 100)
        a = {f"p{i}": shared[i] + 0.1 for i in range(100)}
        b = {f"p{i}": shared[i] for i in range(100)}
        stats = pilot_variance(a, b)
        assert stats["mean_difference"] == pytest.approx(0.1, abs=1e-9)
        # Perfectly correlated arms: pairing removes essentially all the variance.
        assert stats["pairing_gain"] > 100

    def test_sampling_inflation_falls_with_more_samples(self):
        draws = [0.1, 0.3, 0.2, 0.25, 0.15]
        one = sampling_variance_inflation(draws, n_samples=1, between_perturbation_variance=0.01)
        four = sampling_variance_inflation(draws, n_samples=4, between_perturbation_variance=0.01)
        assert one["variance_inflation"] > four["variance_inflation"] > 1.0

    def test_sampling_inflation_requires_a_positive_reference_variance(self):
        with pytest.raises(ValueError, match="must be positive"):
            sampling_variance_inflation([0.1, 0.2], n_samples=1, between_perturbation_variance=0.0)
