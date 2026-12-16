"""Models: the ridge estimator, the decoder reconstruction, and the Phase 0 gate."""

from __future__ import annotations

import numpy as np
import pytest

from litdepth.data import make_synthetic_dataset
from litdepth.data.datasets import DatasetError, Perturbation
from litdepth.models import (
    CoexpressionFeatures,
    CuratedFeatures,
    DecoderNotVerifiedError,
    DecoderSpec,
    ExpressionDecoder,
    FeatureModel,
    MeanShiftBaseline,
    RidgeOperator,
    StringFeatures,
    audit_decoder_inputs,
    decoder_features,
    verify_decoder_numerics,
)
from litdepth.prompts.template import parse_output


def make_decoder(*, verified: bool = True, combine: str = "concat", seed: int = 0):
    rng = np.random.default_rng(seed)
    spec = DecoderSpec(name="test", input_dim=12, hidden_dims=(8,))
    in_dim = 13 if combine == "concat" else 12
    weights = {
        "net.0.weight": rng.normal(0, 0.3, (8, in_dim)),
        "net.0.bias": np.zeros(8),
        "net.1.weight": rng.normal(0, 0.3, (1, 8)),
        "net.1.bias": np.zeros(1),
    }
    return ExpressionDecoder(spec, combine=combine, verified=verified, weights=weights)


class TestRidgeOperator:
    def test_recovers_a_linear_map(self):
        rng = np.random.default_rng(0)
        F = rng.normal(size=(200, 5))
        W = rng.normal(size=(5, 3))
        Y = F @ W
        model = RidgeOperator(alpha=1e-8).fit(F, Y)
        assert np.allclose(model.predict_one(F[0]), Y[0], atol=1e-4)

    def test_missing_features_fall_back_to_the_training_mean(self):
        rng = np.random.default_rng(1)
        F = rng.normal(size=(50, 4))
        Y = rng.normal(size=(50, 6))
        model = RidgeOperator(alpha=1.0).fit(F, Y)
        assert np.allclose(model.predict_one(None), Y.mean(axis=0))

    def test_constant_feature_does_not_explode(self):
        rng = np.random.default_rng(2)
        F = np.hstack([rng.normal(size=(40, 2)), np.ones((40, 1))])
        Y = rng.normal(size=(40, 3))
        prediction = RidgeOperator(alpha=1.0).fit(F, Y).predict_one(F[0])
        assert np.all(np.isfinite(prediction))

    def test_requires_fitting(self):
        with pytest.raises(RuntimeError, match="not fitted"):
            RidgeOperator().predict_one(np.ones(3))

    def test_rejects_row_mismatch(self):
        with pytest.raises(ValueError, match="row mismatch"):
            RidgeOperator().fit(np.ones((4, 2)), np.ones((3, 2)))

    def test_rejects_wrong_feature_dim_at_predict(self):
        model = RidgeOperator().fit(np.ones((5, 3)) + np.eye(5, 3), np.ones((5, 2)))
        with pytest.raises(ValueError, match="feature dim"):
            model.predict_one(np.ones(7))

    def test_negative_alpha_rejected(self):
        with pytest.raises(ValueError, match="non-negative"):
            RidgeOperator(alpha=-1.0)


class TestMeanShiftBaseline:
    def test_predicts_the_mean_of_training_perturbations(self, dataset):
        model = MeanShiftBaseline().fit(dataset)
        expected = np.vstack([p.true_lfc for p in dataset.perturbations]).mean(axis=0)
        assert np.allclose(model.predict(dataset.perturbations[0], dataset).lfc, expected)

    def test_is_identical_for_every_perturbation(self, dataset):
        model = MeanShiftBaseline().fit(dataset)
        a = model.predict(dataset.perturbations[0], dataset).lfc
        b = model.predict(dataset.perturbations[-1], dataset).lfc
        assert np.allclose(a, b)

    def test_falls_back_to_shipped_mean_delta_global(self, dataset):
        model = MeanShiftBaseline()
        assert np.allclose(model.shift_for(dataset), dataset.mean_delta_global)

    def test_records_the_training_count(self, dataset):
        model = MeanShiftBaseline().fit(dataset)
        assert model.n_train == len(dataset)

    def test_refuses_to_fit_on_nothing(self, dataset):
        with pytest.raises(ValueError, match="zero perturbations"):
            MeanShiftBaseline().fit(dataset, [])


class TestFeatureModels:
    def test_coexpression_features_have_the_declared_dim(self, dataset):
        provider = CoexpressionFeatures(dataset, n_anchors=16)
        assert provider.features(dataset.genes[0]).shape == (provider.dim,)

    def test_coexpression_needs_control_cells(self, dataset):
        dataset.control_cells = None
        with pytest.raises(ValueError, match="per-cell control expression"):
            CoexpressionFeatures(dataset)

    def test_unknown_gene_has_no_features(self, dataset):
        assert CoexpressionFeatures(dataset, n_anchors=8).features("NOT_A_GENE") is None

    def test_string_features_missing_for_absent_genes(self):
        provider = StringFeatures({"A": ["B"], "B": ["A"]}, dim=4)
        assert provider.features("A") is not None
        assert provider.features("ZZZ") is None

    def test_missing_rate_is_tracked(self, dataset):
        """A knowledge source with no row for thin genes must be visible as such."""
        provider = StringFeatures({g: [dataset.genes[0]] for g in dataset.genes[:4]}, dim=4)
        model = FeatureModel(provider, alpha=1.0)
        model.fit(dataset.perturbations[:4])
        for pert in dataset.perturbations:
            model.predict(pert, dataset)
        assert 0.0 < model.missing_rate < 1.0

    def test_refuses_to_fit_without_enough_featured_perturbations(self, dataset):
        model = FeatureModel(StringFeatures({}, dim=4), alpha=1.0)
        with pytest.raises(ValueError, match="have features"):
            model.fit(dataset.perturbations)

    def test_curated_features_flag_missingness(self):
        import pandas as pd

        strata = pd.DataFrame(
            {
                "symbol": ["A", "B", "C"],
                "log_pub_count": [1.0, np.nan, 3.0],
                "depth_year": [1990, 2000, 2010],
            }
        )
        provider = CuratedFeatures(strata, columns=("log_pub_count", "depth_year"))
        # 2 value columns + 2 missing indicators.
        assert provider.dim == 4
        assert provider.features("B")[2] == 1.0  # log_pub_count was missing
        assert provider.features("A")[2] == 0.0

    def test_curated_features_reject_unknown_columns(self):
        import pandas as pd

        with pytest.raises(ValueError, match="none of the requested"):
            CuratedFeatures(pd.DataFrame({"symbol": ["A"]}), columns=("nope",))

    def test_combos_are_skipped_when_fitting(self, dataset):
        combo = Perturbation(
            pert_id="combo",
            genes=(dataset.genes[0], dataset.genes[1]),
            true_lfc=np.zeros(len(dataset.genes)),
            n_cells=10,
        )
        model = FeatureModel(CoexpressionFeatures(dataset, n_anchors=8), alpha=1.0)
        model.fit([*dataset.perturbations, combo])
        assert model.operator.n_train_ == len(dataset.perturbations)


class TestDecoderFeatures:
    def test_feature_shape_and_layout(self):
        parsed = parse_output("+A +B -C", ["A", "B", "C"])
        indices, features = decoder_features(parsed, ["A", "B", "C"])
        assert features.shape == (3, 12)
        # [is_up, rank, len(up), len(down)]
        assert list(features[0][:4]) == [1.0, 0.0, 2.0, 1.0]
        assert list(features[1][:4]) == [1.0, 1.0, 2.0, 1.0]
        assert list(features[2][:4]) == [0.0, 0.0, 2.0, 1.0]
        assert set(indices.tolist()) == {0, 1, 2}

    def test_task_one_hot_is_the_mean_global_task(self):
        parsed = parse_output("+A", ["A"])
        _, features = decoder_features(parsed, ["A"])
        assert list(features[0][4:]) == [0.0] * 7 + [1.0]

    def test_genes_outside_the_universe_are_dropped(self):
        parsed = parse_output("+A +ZZZ", ["A"])
        indices, _ = decoder_features(parsed, ["A"])
        assert len(indices) == 1

    def test_duplicates_keep_the_first_occurrence(self):
        parsed = parse_output("+A +A", ["A"])
        indices, features = decoder_features(parsed, ["A"])
        assert len(indices) == 1
        assert features[0][1] == 0.0

    def test_empty_output(self):
        indices, features = decoder_features(parse_output(""), ["A"])
        assert indices.size == 0
        assert features.shape == (0, 12)


class TestDecoderGate:
    def test_unverified_decoder_refuses_to_run(self):
        decoder = make_decoder(verified=False)
        with pytest.raises(DecoderNotVerifiedError, match="reconstruction"):
            decoder.forward(np.zeros((1, 12)), np.zeros(1))

    def test_verified_decoder_runs(self):
        out = make_decoder().forward(np.zeros((2, 12)), np.zeros(2))
        assert out.shape == (2,)

    def test_to_lfc_leaves_unlisted_genes_at_the_baseline(self):
        decoder = make_decoder()
        genes = ["A", "B", "C"]
        ctrl = np.array([1.0, 2.0, 3.0])
        mdg = np.zeros(3)
        lfc = decoder.to_lfc(
            parse_output("+A", genes), genes=genes, control_expr=ctrl, mean_delta_global=mdg
        )
        # baseline == ctrl here, so an unlisted gene has zero LFC.
        assert lfc[1] == pytest.approx(0.0)
        assert lfc[2] == pytest.approx(0.0)

    def test_to_lfc_rejects_a_shape_mismatch(self):
        decoder = make_decoder()
        with pytest.raises(ValueError, match="gene universe"):
            decoder.to_lfc(parse_output("+A", ["A"]), genes=["A"], control_expr=np.ones(3))

    def test_verification_identifies_the_matching_wiring(self):
        truth = make_decoder(verified=True, combine="concat", seed=4)
        cases = []
        rng = np.random.default_rng(9)
        for _ in range(3):
            features = rng.normal(size=(5, 12))
            control = np.abs(rng.normal(size=5))
            cases.append(
                {
                    "features": features,
                    "control_expression": control,
                    "expected": truth.forward(features, control),
                }
            )
        # Same weights, but we guessed the wiring wrong; the verifier must find it.
        candidate = make_decoder(verified=False, combine="concat", seed=4)
        candidate.combine = "scale"
        report = verify_decoder_numerics(candidate, cases)
        assert report["verified"]
        assert report["combine"] == "concat"
        assert candidate.verified

    def test_verification_fails_loudly_when_nothing_matches(self):
        candidate = make_decoder(verified=False, seed=1)
        cases = [
            {
                "features": np.zeros((2, 12)),
                "control_expression": np.zeros(2),
                "expected": np.array([123.0, 456.0]),
            }
        ]
        report = verify_decoder_numerics(candidate, cases)
        assert not report["verified"]
        assert "Do not proceed" in report["conclusion"]
        assert not candidate.verified

    def test_verification_requires_cases(self):
        with pytest.raises(ValueError, match="no reference cases"):
            verify_decoder_numerics(make_decoder(verified=False), [])

    def test_invalid_combine_mode_rejected(self):
        with pytest.raises(ValueError, match="combine must be one of"):
            ExpressionDecoder(DecoderSpec("t", 12, (8,)), combine="sideways")


class TestSideChannelAudit:
    def test_records_the_phase0_finding(self):
        audit = audit_decoder_inputs()
        assert audit["gene_identity_is_an_input"] is False
        assert audit["side_channel_present"] is True
        assert audit["side_channel_name"] == "control_expression"
        assert audit["side_channel_carries_gene_identity"] is False

    def test_notes_the_load_bearing_condition(self):
        assert "byte-identical across arms" in audit_decoder_inputs()["design_implication"]

    def test_reports_numeric_verification_state(self):
        assert audit_decoder_inputs(make_decoder(verified=True))["verified_numerically"] is True
        assert audit_decoder_inputs(make_decoder(verified=False))["verified_numerically"] is False


class TestDatasetGuards:
    def test_decoder_crossing_is_blocked(self):
        dataset = make_synthetic_dataset(n_genes=10, n_perturbations=2, name="norman")
        dataset.decoder = "norman"
        with pytest.raises(DatasetError, match="do not transfer"):
            dataset.check_decoder("vcc")

    def test_matching_decoder_is_allowed(self):
        dataset = make_synthetic_dataset(n_genes=10, n_perturbations=2, name="norman")
        dataset.decoder = "norman"
        dataset.check_decoder("norman")

    def test_unknown_split_raises_rather_than_returning_everything(self, dataset):
        with pytest.raises(DatasetError, match="no split"):
            dataset.split("not_a_split")

    def test_baseline_vector_is_clamped_at_zero(self, dataset):
        dataset.mean_delta_global = -np.ones(len(dataset.genes)) * 1e6
        assert np.all(dataset.baseline_vector() >= 0)

    def test_lfc_shape_is_validated(self):
        from litdepth.data.datasets import PerturbationDataset

        with pytest.raises(DatasetError, match="true_lfc shape"):
            PerturbationDataset(
                name="bad",
                genes=("A", "B"),
                perturbations=[Perturbation(pert_id="x", genes=("A",), true_lfc=np.zeros(5))],
                control_mean=np.zeros(2),
            )

    def test_effect_size_is_the_l2_norm(self):
        pert = Perturbation(pert_id="x", genes=("A",), true_lfc=np.array([3.0, 4.0]))
        assert pert.effect_size == pytest.approx(5.0)

    def test_combo_gene_accessor_guards(self):
        pert = Perturbation(pert_id="x", genes=("A", "B"), true_lfc=np.zeros(2))
        assert pert.is_combo
        with pytest.raises(DatasetError, match="use .genes"):
            _ = pert.gene
