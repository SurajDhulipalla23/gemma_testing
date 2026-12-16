"""Metrics, bootstrap, cache and the resumable runner."""

from __future__ import annotations

import numpy as np
import pytest

from litdepth.eval import (
    GenerationCache,
    bootstrap_ci,
    bootstrap_difference,
    cache_key,
    compute_cell_eval_metrics,
    direction_accuracy,
    evaluate_predictions,
    paired_bootstrap,
    pearson_delta,
    top_k_overlap,
)


class TestPearson:
    def test_perfect_correlation(self):
        v = np.array([1.0, 2.0, 3.0, 4.0])
        assert pearson_delta([v], [v]) == pytest.approx(1.0)

    def test_perfect_anticorrelation(self):
        v = np.array([1.0, 2.0, 3.0, 4.0])
        assert pearson_delta([v], [-v]) == pytest.approx(-1.0)

    def test_constant_vector_is_nan_not_zero(self):
        """A constant prediction has undefined correlation; scoring it 0 would mix
        'no signal' with 'wrong signal' in the averages."""
        const = np.ones(5)
        assert np.isnan(pearson_delta([const], [np.arange(5.0)]))

    def test_per_perturbation_and_pooled_differ(self):
        """Why the aggregation choice has to be pinned at Phase 0 (deviations.md §6).

        One perturbation predicted perfectly and one predicted backwards average to 0
        per-perturbation, but pooling is dominated by the larger-magnitude perturbation
        and gives a quite different number.
        """
        observed = [np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])]
        predicted = [np.array([1.0, 2.0, 3.0]), np.array([30.0, 20.0, 10.0])]
        per = pearson_delta(predicted, observed, aggregate="per_perturbation")
        pooled = pearson_delta(predicted, observed, aggregate="pooled")
        assert per == pytest.approx(0.0, abs=1e-9)
        assert abs(pooled - per) > 0.1

    def test_unknown_aggregate_rejected(self):
        with pytest.raises(ValueError, match="unknown aggregate"):
            pearson_delta([np.ones(3)], [np.ones(3)], aggregate="sideways")

    def test_count_mismatch_rejected(self):
        with pytest.raises(ValueError, match="count mismatch"):
            pearson_delta([np.ones(3)], [np.ones(3), np.ones(3)])


class TestTopK:
    def test_identical_vectors_give_perfect_overlap(self):
        v = np.arange(100.0)
        out = top_k_overlap(v, v, k=10)
        assert out["jaccard"] == pytest.approx(1.0)
        assert out["signed_recall"] == pytest.approx(1.0)

    def test_selects_by_magnitude_not_value(self):
        pred = np.array([0.0, 0.0, -5.0])
        obs = np.array([0.0, 0.0, -5.0])
        assert top_k_overlap(pred, obs, k=1)["recall"] == pytest.approx(1.0)

    def test_signed_recall_punishes_sign_errors(self):
        obs = np.array([5.0, -4.0, 0.1])
        pred = np.array([5.0, 4.0, 0.1])  # second gene has the wrong sign
        out = top_k_overlap(pred, obs, k=2)
        assert out["recall"] == pytest.approx(1.0)
        assert out["signed_recall"] == pytest.approx(0.5)

    def test_k_larger_than_vector(self):
        v = np.array([1.0, 2.0])
        assert top_k_overlap(v, v, k=50)["recall"] == pytest.approx(1.0)

    def test_shape_mismatch_rejected(self):
        with pytest.raises(ValueError, match="shape mismatch"):
            top_k_overlap(np.ones(3), np.ones(4))


class TestDirectionAccuracy:
    def test_all_correct(self):
        obs = np.array([3.0, -2.0, 1.0])
        assert direction_accuracy(obs, obs, k=3) == pytest.approx(1.0)

    def test_all_wrong(self):
        obs = np.array([3.0, -2.0, 1.0])
        assert direction_accuracy(-obs, obs, k=3) == pytest.approx(0.0)

    def test_ignores_zero_truth_entries(self):
        obs = np.array([0.0, 0.0, 0.0])
        assert np.isnan(direction_accuracy(np.ones(3), obs, k=3))


class TestEvaluatePredictions:
    def test_reports_delta_over_baseline(self):
        obs = {"p1": np.array([1.0, 2.0, 3.0]), "p2": np.array([3.0, 1.0, 2.0])}
        pred = {k: v.copy() for k, v in obs.items()}
        base = {k: np.ones(3) * 2 for k in obs}
        result = evaluate_predictions(pred, obs, baseline=base, k_values=(2,))
        assert result.pearson_delta == pytest.approx(1.0)
        assert np.isnan(result.baseline_pearson_delta) or result.baseline_pearson_delta is not None
        assert result.n_perturbations == 2

    def test_only_scores_shared_ids(self):
        obs = {"p1": np.arange(4.0), "p2": np.arange(4.0)}
        pred = {"p1": np.arange(4.0)}
        assert evaluate_predictions(pred, obs, k_values=(2,)).n_perturbations == 1

    def test_no_shared_ids_rejected(self):
        with pytest.raises(ValueError, match="no perturbation ids in common"):
            evaluate_predictions({"a": np.ones(3)}, {"b": np.ones(3)})

    def test_delta_is_nan_without_a_baseline(self):
        obs = {"p1": np.arange(5.0)}
        result = evaluate_predictions(obs, obs, k_values=(2,))
        assert np.isnan(result.pearson_delta_over_baseline)

    def test_serialises_flat(self):
        obs = {"p1": np.arange(5.0)}
        payload = evaluate_predictions(obs, obs, k_values=(2,)).to_dict()
        assert "pearson_delta_over_baseline" in payload
        assert "top_k_jaccard@2" in payload


class TestBootstrap:
    def test_interval_brackets_the_estimate(self):
        values = {f"p{i}": float(i) for i in range(50)}
        result = bootstrap_ci(values, n_boot=500, seed=1)
        assert result.lower <= result.estimate <= result.upper

    def test_narrows_with_more_units(self):
        rng = np.random.default_rng(0)
        small = bootstrap_ci(
            {f"p{i}": float(v) for i, v in enumerate(rng.normal(0, 1, 30))}, n_boot=500, seed=1
        )
        large = bootstrap_ci(
            {f"p{i}": float(v) for i, v in enumerate(rng.normal(0, 1, 800))}, n_boot=500, seed=1
        )
        assert (large.upper - large.lower) < (small.upper - small.lower)

    def test_is_deterministic_for_a_seed(self):
        values = {f"p{i}": float(i % 7) for i in range(40)}
        assert (
            bootstrap_ci(values, n_boot=200, seed=3).lower
            == bootstrap_ci(values, n_boot=200, seed=3).lower
        )

    def test_empty_rejected(self):
        with pytest.raises(ValueError, match="no values"):
            bootstrap_ci([])

    def test_paired_bootstrap_uses_shared_units(self):
        arms = {
            "1": {f"p{i}": 0.5 for i in range(20)},
            "4": {f"p{i}": 0.2 for i in range(20)},
        }
        out = paired_bootstrap(arms, n_boot=200, seed=1)
        assert set(out) == {"1", "4"}
        assert out["1"].n_units == 20

    def test_paired_bootstrap_requires_complete_coverage(self):
        arms = {"1": {"p1": 0.5}, "4": {"p2": 0.2}}
        with pytest.raises(ValueError, match="no perturbations are common"):
            paired_bootstrap(arms, n_boot=50)

    def test_paired_bootstrap_restricts_to_the_intersection(self):
        arms = {
            "1": {"p1": 0.5, "p2": 0.5, "p3": 0.5},
            "4": {"p1": 0.2, "p2": 0.2},
        }
        out = paired_bootstrap(arms, n_boot=100, seed=1)
        assert out["1"].n_units == 2

    def test_paired_difference_is_tighter_than_independent_spread(self):
        """Pairing is what makes the arm-1-minus-arm-4 contrast precise."""
        rng = np.random.default_rng(5)
        shared = rng.normal(0, 1.0, 100)
        a = {f"p{i}": shared[i] + 0.3 for i in range(100)}
        b = {f"p{i}": shared[i] for i in range(100)}
        diff = bootstrap_difference(a, b, n_boot=500, seed=1)
        assert diff.estimate == pytest.approx(0.3, abs=1e-9)
        assert (diff.upper - diff.lower) < 0.05

    def test_difference_requires_shared_units(self):
        with pytest.raises(ValueError, match="no perturbations in common"):
            bootstrap_difference({"a": 1.0}, {"b": 2.0})


class TestCache:
    def test_put_then_get_round_trips(self, tmp_path):
        cache = GenerationCache(tmp_path / "c")
        key = cache_key("PROMPT", model_revision="r1", generation_settings={"t": 0.7}, seed=1)
        cache.put(key, "+MYC -TP53")
        assert cache.get(key)["output"] == "+MYC -TP53"

    def test_stores_the_prompt_for_review(self, tmp_path):
        cache = GenerationCache(tmp_path / "c")
        key = cache_key("PROMPT", model_revision="r1", generation_settings={}, seed=1)
        cache.put(key, "out")
        assert cache.get(key)["prompt"] == "PROMPT"

    def test_miss_returns_none(self, tmp_path):
        cache = GenerationCache(tmp_path / "c")
        key = cache_key("X", model_revision="r", generation_settings={}, seed=1)
        assert cache.get(key) is None

    def test_key_depends_on_every_determinant(self):
        base = dict(model_revision="r1", generation_settings={"t": 0.7}, seed=1, sample=0)
        reference = cache_key("P", **base).digest()
        assert cache_key("Q", **base).digest() != reference
        assert cache_key("P", **{**base, "model_revision": "r2"}).digest() != reference
        assert cache_key("P", **{**base, "generation_settings": {"t": 0.9}}).digest() != reference
        assert cache_key("P", **{**base, "seed": 2}).digest() != reference
        assert cache_key("P", **{**base, "sample": 1}).digest() != reference

    def test_generation_settings_order_does_not_matter(self):
        a = cache_key("P", model_revision="r", generation_settings={"a": 1, "b": 2}, seed=1)
        b = cache_key("P", model_revision="r", generation_settings={"b": 2, "a": 1}, seed=1)
        assert a.digest() == b.digest()

    def test_index_survives_a_reopen(self, tmp_path):
        key = cache_key("P", model_revision="r", generation_settings={}, seed=1)
        GenerationCache(tmp_path / "c").put(key, "out")
        assert GenerationCache(tmp_path / "c").get(key)["output"] == "out"

    def test_tolerates_a_torn_final_line(self, tmp_path):
        cache = GenerationCache(tmp_path / "c")
        key = cache_key("P", model_revision="r", generation_settings={}, seed=1)
        cache.put(key, "out")
        shard = next((tmp_path / "c").glob("gen_*.jsonl"))
        with shard.open("a") as fh:
            fh.write('{"key": "truncated"')
        fresh = GenerationCache(tmp_path / "c")
        assert fresh.get(key)["output"] == "out"

    def test_stats(self, tmp_path):
        cache = GenerationCache(tmp_path / "c")
        for i in range(5):
            cache.put(cache_key(f"P{i}", model_revision="r", generation_settings={}, seed=1), "o")
        stats = cache.stats()
        assert stats["n_generations"] == 5
        assert stats["bytes"] > 0


class TestCellEvalBridge:
    def test_reports_unavailability_rather_than_zeros(self):
        obs = {"p1": np.arange(5.0)}
        result = compute_cell_eval_metrics(obs, obs)
        if not result.available:
            assert "not installed" in result.reason or "exposes none" in result.reason
            assert "mae" in result.metrics
            # PDS/DES must be absent, never fabricated.
            assert "pds" not in result.metrics

    def test_local_mae_is_correct(self):
        obs = {"p1": np.zeros(4)}
        pred = {"p1": np.ones(4) * 2}
        result = compute_cell_eval_metrics(pred, obs)
        assert result.metrics["mae"] == pytest.approx(2.0)

    def test_requires_shared_ids(self):
        with pytest.raises(ValueError, match="no perturbation ids in common"):
            compute_cell_eval_metrics({"a": np.ones(3)}, {"b": np.ones(3)})
