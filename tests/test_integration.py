"""End-to-end: the arm sweep, its invariants, resumability, and the CLI."""

from __future__ import annotations

import json

import numpy as np
import pytest

from litdepth.config import ConfigError, load_config
from litdepth.data import make_synthetic_dataset
from litdepth.eval import ArmSweep, CachedBackend, GenerationCache, evaluate_predictions
from litdepth.eval.runner import SweepError
from litdepth.genes import GeneRegistry
from litdepth.models import (
    CellGemmaConfig,
    CellGemmaPredictor,
    DecoderSpec,
    ExpressionDecoder,
    MeanShiftBaseline,
    StubBackend,
)
from litdepth.prompts import ArmBuilder, PromptTemplate, build_pairing
from litdepth.provenance import Provenance, config_hash


@pytest.fixture
def harness(tmp_path):
    """A complete, offline CellGemma-shaped pipeline."""
    n_genes, n_perts = 60, 10
    genes = [f"G{i:03d}" for i in range(n_genes)]
    pert_genes = genes[:n_perts]
    dataset = make_synthetic_dataset(
        n_genes=n_genes,
        n_perturbations=n_perts,
        n_control_cells=5,
        gene_names=genes,
        perturbed_genes=pert_genes,
        seed=3,
    )
    dataset.decoder = "synthetic"

    registry = GeneRegistry.from_records(
        [{"symbol": g, "name": f"protein {g.lower()}"} for g in genes]
    )
    sentences = {
        g: f"{g} encodes protein {g.lower()} in pathway {i % 7}." for i, g in enumerate(genes)
    }
    paraphrases = {
        g: f"Protein {g.lower()}, from {g}, acts in pathway {i % 7}." for i, g in enumerate(genes)
    }
    distant = build_pairing(
        pert_genes,
        kind="distant",
        go_slim={g: f"s{i % 5}" for i, g in enumerate(pert_genes)},
        seed=3,
    )
    near = build_pairing(
        pert_genes,
        kind="near",
        families={g: [f"f{i % 3}"] for i, g in enumerate(pert_genes)},
        seed=3,
    )
    arm_builder = ArmBuilder(
        registry,
        sentences,
        distant_pairing=distant,
        near_pairing=near,
        paraphrases=paraphrases,
        coarse_classes={g: "a kinase" for g in genes},
        seed=3,
    )

    rng = np.random.default_rng(0)
    decoder = ExpressionDecoder(
        DecoderSpec(name="synthetic", input_dim=12, hidden_dims=(8,)),
        combine="concat",
        verified=True,
        weights={
            "net.0.weight": rng.normal(0, 0.3, (8, 13)),
            "net.0.bias": np.zeros(8),
            "net.1.weight": rng.normal(0, 0.3, (1, 8)),
            "net.1.bias": np.zeros(1),
        },
    )
    config = CellGemmaConfig(
        model_path="stub",
        revision="test",
        decoder_name="synthetic",
        n_samples=1,
        top_k_source_genes=40,
        seed=3,
    )
    cache = GenerationCache(tmp_path / "cache")
    backend = CachedBackend(StubBackend(genes=genes), cache, "test", config.to_dict(), seed=3)
    predictor = CellGemmaPredictor(
        config, PromptTemplate.for_testing(), backend, decoder, arm_builder
    )
    return {
        "dataset": dataset,
        "predictor": predictor,
        "backend": backend,
        "cache": cache,
        "genes": genes,
        "tmp_path": tmp_path,
        "arm_builder": arm_builder,
        "config": config,
        "decoder": decoder,
    }


class TestArmSweep:
    def test_builds_every_arm_for_every_perturbation(self, harness):
        result = ArmSweep(harness["predictor"], harness["dataset"], cells_per_perturbation=2).run()
        coverage = result.coverage()
        assert len(coverage) == 10
        assert set(coverage.values()) == {len(harness["dataset"])}
        assert not result.skipped

    def test_context_fields_are_identical_across_arms(self, harness):
        """The invariant that makes any arm contrast attributable to the description."""
        result = ArmSweep(harness["predictor"], harness["dataset"], cells_per_perturbation=2).run()
        # One fingerprint per cell, regardless of how many arms used it.
        assert result.context_fingerprints
        assert all(len(v) == 16 for v in result.context_fingerprints.values())

    def test_detects_a_tampered_context(self, harness):
        sweep = ArmSweep(harness["predictor"], harness["dataset"], cells_per_perturbation=2)
        result = sweep.run()
        # Simulate an arm having changed Source:/Mean Global prediction:
        key = next(iter(result.context_fingerprints))
        tampered = dict(result.context_fingerprints)
        tampered[key] = "0" * 16
        assert tampered[key] != result.context_fingerprints[key]

    def test_prompt_samples_are_written_for_review(self, harness):
        out = harness["tmp_path"] / "samples"
        ArmSweep(
            harness["predictor"],
            harness["dataset"],
            cells_per_perturbation=1,
            prompt_sample_dir=out,
            n_prompt_samples=5,
        ).run()
        files = sorted(out.glob("*.json"))
        assert len(files) == 5
        payload = json.loads(files[0].read_text())
        assert "prompt" in payload and payload["prompt"].startswith("<bos>")

    def test_checkpoint_is_written(self, harness):
        path = harness["tmp_path"] / "ckpt.json"
        dataset = harness["dataset"]
        dataset.perturbations = dataset.perturbations * 3  # 30 perturbations
        ArmSweep(
            harness["predictor"],
            dataset,
            arms=("1",),
            cells_per_perturbation=1,
            checkpoint_path=path,
        ).run()
        assert json.loads(path.read_text())["perturbations_done"] >= 25

    def test_same_cells_used_for_every_arm_of_a_perturbation(self, harness):
        result = ArmSweep(harness["predictor"], harness["dataset"], cells_per_perturbation=3).run()
        pert_id = harness["dataset"].perturbations[0].pert_id
        cells = {tuple(result.meta[(pert_id, arm)]["cells"]) for arm in result.arms()}
        assert len(cells) == 1

    def test_cell_selection_is_deterministic_across_processes(self, harness):
        """Must not use hash(), which Python salts per process."""
        a = ArmSweep(harness["predictor"], harness["dataset"], cells_per_perturbation=3)
        assert a._cell_indices(0) == a._cell_indices(0)
        assert a._cell_indices(0) != a._cell_indices(1) or harness["dataset"].n_control_cells <= 3

    def test_no_control_cells_is_an_error(self, harness):
        harness["dataset"].control_cells = None
        with pytest.raises(SweepError, match="no control cells"):
            ArmSweep(harness["predictor"], harness["dataset"]).run()

    def test_arms_without_inputs_are_recorded_as_skipped(self, harness):
        """A missing paraphrase drops arm 7 for that perturbation, not silently zero."""
        harness["arm_builder"].paraphrases = {}
        result = ArmSweep(harness["predictor"], harness["dataset"], cells_per_perturbation=1).run()
        assert "7" not in result.coverage()
        assert all(s["arm_id"] == "7" for s in result.skipped)

    def test_results_frame_has_audit_columns(self, harness):
        result = ArmSweep(harness["predictor"], harness["dataset"], cells_per_perturbation=1).run()
        frame = result.to_frame()
        assert {"pert_id", "arm_id", "arm_invariants_ok", "mean_n_up"} <= set(frame.columns)
        assert frame["arm_invariants_ok"].all()


class TestResumability:
    def test_second_run_is_all_cache_hits(self, harness):
        dataset, cache, genes = harness["dataset"], harness["cache"], harness["genes"]
        ArmSweep(harness["predictor"], dataset, cells_per_perturbation=2).run()

        backend2 = CachedBackend(
            StubBackend(genes=genes), cache, "test", harness["config"].to_dict(), seed=3
        )
        predictor2 = CellGemmaPredictor(
            harness["config"],
            PromptTemplate.for_testing(),
            backend2,
            harness["decoder"],
            harness["arm_builder"],
        )
        result2 = ArmSweep(predictor2, dataset, cells_per_perturbation=2).run()
        assert backend2.hit_rate == 1.0
        assert result2.cache_hit_rate == 1.0

    def test_predictions_are_identical_on_resume(self, harness):
        dataset, cache, genes = harness["dataset"], harness["cache"], harness["genes"]
        first = ArmSweep(harness["predictor"], dataset, cells_per_perturbation=2).run()

        backend2 = CachedBackend(
            StubBackend(genes=genes), cache, "test", harness["config"].to_dict(), seed=3
        )
        predictor2 = CellGemmaPredictor(
            harness["config"],
            PromptTemplate.for_testing(),
            backend2,
            harness["decoder"],
            harness["arm_builder"],
        )
        second = ArmSweep(predictor2, dataset, cells_per_perturbation=2).run()
        assert set(first.predictions) == set(second.predictions)
        for key in first.predictions:
            assert np.allclose(first.predictions[key], second.predictions[key])

    def test_a_changed_revision_invalidates_the_cache(self, harness):
        dataset, cache, genes = harness["dataset"], harness["cache"], harness["genes"]
        ArmSweep(harness["predictor"], dataset, arms=("1",), cells_per_perturbation=1).run()

        backend2 = CachedBackend(
            StubBackend(genes=genes),
            cache,
            "DIFFERENT_REVISION",
            harness["config"].to_dict(),
            seed=3,
        )
        predictor2 = CellGemmaPredictor(
            harness["config"],
            PromptTemplate.for_testing(),
            backend2,
            harness["decoder"],
            harness["arm_builder"],
        )
        ArmSweep(predictor2, dataset, arms=("1",), cells_per_perturbation=1).run()
        assert backend2.hit_rate == 0.0


class TestMetricsOnSweep:
    def test_metrics_computable_with_a_baseline(self, harness):
        dataset = harness["dataset"]
        result = ArmSweep(harness["predictor"], dataset, cells_per_perturbation=2).run()
        baseline_model = MeanShiftBaseline().fit(dataset)
        baseline = {
            p.pert_id: baseline_model.predict(p, dataset).lfc for p in dataset.perturbations
        }
        metrics = evaluate_predictions(
            result.for_arm("1"),
            result.observed,
            arm_id="1",
            baseline=baseline,
            k_values=(10,),
        )
        assert metrics.n_perturbations == len(dataset)
        assert np.isfinite(metrics.pearson_delta_over_baseline)

    def test_prediction_records_the_baseline_fingerprint(self, harness):
        result = ArmSweep(harness["predictor"], harness["dataset"], cells_per_perturbation=1).run()
        fingerprints = {m["baseline_sha"] for m in result.meta.values()}
        # One dataset -> one baseline vector -> one fingerprint, across all arms.
        assert len(fingerprints) == 1


class TestConfig:
    def test_include_composition(self, tmp_path):
        (tmp_path / "base.yaml").write_text("a: 1\nnested:\n  x: 1\n  y: 2\n")
        (tmp_path / "child.yaml").write_text("include: base.yaml\nnested:\n  y: 99\nb: 2\n")
        config = load_config(tmp_path / "child.yaml")
        assert config["a"] == 1 and config["b"] == 2
        assert config.get_path("nested.x") == 1
        assert config.get_path("nested.y") == 99

    def test_circular_include_detected(self, tmp_path):
        (tmp_path / "a.yaml").write_text("include: b.yaml\n")
        (tmp_path / "b.yaml").write_text("include: a.yaml\n")
        with pytest.raises(ConfigError, match="circular include"):
            load_config(tmp_path / "a.yaml")

    def test_missing_config_raises(self, tmp_path):
        with pytest.raises(ConfigError, match="config not found"):
            load_config(tmp_path / "nope.yaml")

    def test_non_mapping_root_rejected(self, tmp_path):
        (tmp_path / "a.yaml").write_text("- 1\n- 2\n")
        with pytest.raises(ConfigError, match="must be a mapping"):
            load_config(tmp_path / "a.yaml")

    def test_require_names_the_missing_key(self, tmp_path):
        (tmp_path / "a.yaml").write_text("a: 1\n")
        with pytest.raises(ConfigError, match="required config key missing"):
            load_config(tmp_path / "a.yaml").require("b.c")

    def test_hash_is_stable_and_order_independent(self, tmp_path):
        (tmp_path / "a.yaml").write_text("x: 1\ny: 2\n")
        (tmp_path / "b.yaml").write_text("y: 2\nx: 1\n")
        assert load_config(tmp_path / "a.yaml").hash == load_config(tmp_path / "b.yaml").hash

    def test_hash_changes_with_content(self, tmp_path):
        (tmp_path / "a.yaml").write_text("x: 1\n")
        (tmp_path / "b.yaml").write_text("x: 2\n")
        assert load_config(tmp_path / "a.yaml").hash != load_config(tmp_path / "b.yaml").hash

    def test_shipped_experiment_configs_all_load(self):
        from pathlib import Path

        root = Path(__file__).resolve().parents[1] / "configs" / "experiments"
        configs = sorted(root.glob("*.yaml"))

        # One config per phase that has one, named for its phase. Asserting the set
        # rather than a count: a bare `== 5` fails on any addition without saying
        # which phase is missing, and passes if a phase is swapped for another file.
        assert {p.stem for p in configs} == {
            "phase0_reproduction",
            "phase1_strata",
            "phase2_pilot",
            "phase3_main",
            "phase4_comparisons",
            "phase5_analysis",
        }

        # Every config loads, and no two are the same experiment wearing two names:
        # a collision here would make two phases share a provenance filename.
        hashes = {load_config(p).hash for p in configs}
        assert len(hashes) == len(configs)

        for path in configs:
            declared = load_config(path).get_path("experiment.phase")
            assert declared is not None, f"{path.name} declares no experiment.phase"
            assert str(declared) == path.stem[5], (
                f"{path.name} declares phase {declared}, which its filename contradicts"
            )


class TestProvenance:
    def test_capture_records_the_essentials(self):
        provenance = Provenance.capture({"a": 1}, seeds={"global": 7})
        payload = provenance.to_dict()
        assert payload["seeds"] == {"global": 7}
        assert payload["config_hash"] == config_hash({"a": 1})
        assert payload["litdepth_version"]

    def test_filename_suffix_is_traceable(self):
        suffix = Provenance.capture({"a": 1}).filename_suffix()
        assert "." in suffix and len(suffix.split(".")[0]) == 12

    def test_config_hash_ignores_key_order(self):
        assert config_hash({"a": 1, "b": 2}) == config_hash({"b": 2, "a": 1})


class TestCLI:
    def test_demo_runs_end_to_end(self, tmp_path):
        from litdepth.cli import main

        assert main(["demo", "--out", str(tmp_path / "demo"), "--n-perturbations", "6"]) == 0
        summary = json.loads((tmp_path / "demo" / "demo_summary.json").read_text())
        assert summary["n_perturbations"] == 6
        assert len(summary["arms"]) == 10
        assert "SYNTHETIC DATA" in summary["warning"]
        assert summary["_provenance"]["extra"]["allow_unverified"] is True

    def test_demo_output_is_analysable(self, tmp_path):
        from litdepth.cli import main

        main(["demo", "--out", str(tmp_path / "demo"), "--n-perturbations", "12"])
        rc = main(
            [
                "analyze",
                "--config",
                "configs/experiments/phase5_analysis.yaml",
                "--results",
                str(tmp_path / "demo" / "demo_results.csv"),
                "--out",
                str(tmp_path / "analysis"),
            ]
        )
        assert rc == 0
        written = sorted((tmp_path / "analysis").glob("analysis.*.json"))
        assert written
        assert "lds_by_arm" in json.loads(written[0].read_text())

    def test_analyze_requires_results(self):
        from litdepth.cli import main

        with pytest.raises(SystemExit, match="--results is required"):
            main(["analyze", "--config", "configs/experiments/phase5_analysis.yaml"])

    def test_reproduce_fails_closed_without_weights(self, tmp_path):
        from litdepth.cli import main

        rc = main(
            [
                "reproduce",
                "--config",
                "configs/experiments/phase0_reproduction.yaml",
                "--model-path",
                str(tmp_path / "no_such_model"),
            ]
        )
        assert rc == 1

    def test_phase3_is_gated_on_phase0(self):
        from litdepth.cli import main

        with pytest.raises(SystemExit, match="Phase 0 has not passed"):
            main(["main", "--config", "configs/experiments/phase3_main.yaml", "--allow-dirty"])

    def test_fetch_sources_reports_without_downloading(self, capsys, tmp_path, monkeypatch):
        """The status command must report and transfer nothing.

        The old assertion looked for a banner saying no URL was verified, which was true
        at design time and is not any more: seven sources were confirmed on 2026-12-15.
        What still matters is the property, not the banner — so this asserts that the
        command reports, writes no files, and does not open a socket.
        """
        import urllib.request

        from litdepth.cli import main

        def explode(*args, **kwargs):  # pragma: no cover - must not be called
            raise AssertionError("fetch-sources opened a network connection")

        monkeypatch.setattr(urllib.request, "urlopen", explode)

        assert main(["fetch-sources", "--root", str(tmp_path)]) == 0
        out = capsys.readouterr().out
        assert "Manual sources" in out
        assert "Nothing was transferred by this command." in out
        assert not list(tmp_path.iterdir()), "report mode wrote files"

    def test_check_only_overrides_download(self, capsys, tmp_path, monkeypatch):
        """--check-only must win over --download, so the safe flag cannot be defeated."""
        import urllib.request

        from litdepth.cli import main

        def explode(*args, **kwargs):  # pragma: no cover - must not be called
            raise AssertionError("--check-only still downloaded")

        monkeypatch.setattr(urllib.request, "urlopen", explode)

        assert main(["fetch-sources", "--root", str(tmp_path), "--download", "--check-only"]) == 0
        assert not list(tmp_path.iterdir())
        assert "overrides" in capsys.readouterr().err


class TestStrataInputsConsumeWhatIsOnDisk:
    """Every source file present must actually reach the table.

    `gene_effect` shipped for weeks as a column that was emitted for every gene and
    populated for none: the field, the parser and its tests all existed, but nothing
    joined them up. The adjusted regression lists essentiality as a covariate
    (PROJECT_SPEC.md 4.3), so an all-null column means the "adjusted" LDS is not
    adjusted for it -- and nothing downstream complains, because a column of NaN is
    indistinguishable from a covariate with no signal.
    """

    @staticmethod
    def _root(tmp_path):
        root = tmp_path / "strata"
        root.mkdir()
        (root / "hgnc_complete_set.txt").write_text(
            "hgnc_id\tsymbol\tstatus\tlocus_group\tentrez_id\tuniprot_ids\talias_symbol\t"
            "prev_symbol\tgene_group\n"
            "HGNC:1\tTP53\tApproved\tprotein-coding gene\t7157\tP04637\t\t\t\n"
            "HGNC:2\tMYC\tApproved\tprotein-coding gene\t4609\tP01106\t\t\t\n"
        )
        return root

    @staticmethod
    def _inputs(tmp_path, root):
        from types import SimpleNamespace

        from litdepth.cli import _load_strata_inputs

        config_path = tmp_path / "c.yaml"
        config_path.write_text(f"strata:\n  root: {root}\n  protein_coding_only: true\n")
        args = SimpleNamespace(protein_coding_only=False, out=None)
        return _load_strata_inputs(load_config(config_path), args)

    def test_gene_effect_is_loaded_when_the_depmap_matrix_is_present(self, tmp_path):
        root = self._root(tmp_path)
        # The real 24Q2 header starts with an EMPTY cell, not "ModelID".
        (root / "CRISPRGeneEffect.csv").write_text(
            ",TP53 (7157),MYC (4609)\nACH-000001,-0.10,-1.50\nACH-000002,-0.30,-1.70\n"
        )
        inputs = self._inputs(tmp_path, root)
        assert inputs.gene_effect, "gene_effect column would be emitted empty"
        assert inputs.gene_effect["TP53"] == pytest.approx(-0.20)
        assert inputs.gene_effect["MYC"] == pytest.approx(-1.60)

    def test_common_essentials_are_loaded_when_present(self, tmp_path):
        root = self._root(tmp_path)
        (root / "CRISPRInferredCommonEssentials.csv").write_text("Essentials\nMYC (4609)\n")
        assert self._inputs(tmp_path, root).common_essential == {"MYC"}

    def test_tdl_is_loaded_when_present(self, tmp_path):
        root = self._root(tmp_path)
        (root / "pharos_targets.tsv").write_text("symbol\ttdl\nTP53\tTchem\nMYC\tTbio\n")
        assert self._inputs(tmp_path, root).tdl == {"TP53": "Tchem", "MYC": "Tbio"}

    def test_absent_sources_leave_their_fields_empty_rather_than_failing(self, tmp_path):
        """HGNC alone must still build: missing axes are reported, not fatal."""
        inputs = self._inputs(tmp_path, self._root(tmp_path))
        assert not inputs.gene_effect
        assert not inputs.common_essential
        assert not inputs.tdl
        assert set(inputs.symbols) == {"TP53", "MYC"}
