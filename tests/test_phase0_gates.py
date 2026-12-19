"""Gate 1a must be able to fail.

A gate that cannot fail is decoration. These tests build the fault it exists to catch
-- an arm's text restructuring the prompt around it -- and check it is reported.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_phase0_cpu.py"

HGNC_HEADER = "hgnc_id\tsymbol\tname\tlocus_group\n"
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "to the perturbation, and map it to the true final expression."
)


def _load_script():
    spec = importlib.util.spec_from_file_location("verify_phase0_cpu", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify = _load_script()

from litdepth.eval import evaluate_pipeline_invariants as verify_gate1b  # noqa: E402


@pytest.fixture
def hgnc(tmp_path: Path) -> Path:
    rows = [
        ("HGNC:1", "AAAA", "alpha protein", "protein-coding gene"),
        ("HGNC:2", "BBBB", "beta protein", "protein-coding gene"),
        ("HGNC:3", "CCCC", "gamma protein", "protein-coding gene"),
    ]
    p = tmp_path / "hgnc.txt"
    p.write_text(HGNC_HEADER + "".join("\t".join(r) + "\n" for r in rows))
    return p


def _model_root(tmp_path: Path, sentences: dict[str, str]) -> Path:
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "preamble.txt").write_text(PREAMBLE)
    (root / "kg_sentences.json").write_text(json.dumps(sentences))
    return root


class TestGate1aFieldInvariance:
    def test_passes_on_clean_sentences(self, tmp_path: Path, hgnc: Path) -> None:
        root = _model_root(
            tmp_path,
            {
                "AAAA": "AAAA encodes a kinase that regulates the cycle.",
                "BBBB": "BBBB encodes a transporter active in the membrane.",
                "CCCC": "CCCC encodes a ligase acting on substrates.",
            },
        )
        result = verify.gate1a_field_invariance(root, hgnc)
        assert result["passed"] is True
        assert result["n_violations"] == 0
        assert result["n_genes_checked"] == 3
        # The arms that need a pairing or paraphrases are reported, not silently passed.
        assert set(result["arms_never_built"]) == {"5a", "5b", "6", "7", "9"}

    def test_catches_a_field_label_inside_a_sentence(self, tmp_path: Path, hgnc: Path) -> None:
        """A sentence carrying 'Source:' makes the label ambiguous in the rendered prompt."""
        root = _model_root(
            tmp_path,
            {
                "AAAA": "AAAA encodes a kinase. Source: this text impersonates a field.",
                "BBBB": "BBBB encodes a transporter active in the membrane.",
                "CCCC": "CCCC encodes a ligase acting on substrates.",
            },
        )
        result = verify.gate1a_field_invariance(root, hgnc)
        assert result["passed"] is False
        assert result["n_violations"] > 0
        faults = [v.get("fault", "") for v in result["violations"]]
        assert any("Source:" in f and "inside the description" in f for f in faults)

    def test_catches_a_block_separator_inside_a_sentence(self, tmp_path: Path, hgnc: Path) -> None:
        """A sentence carrying the block separator restructures the prompt silently."""
        root = _model_root(
            tmp_path,
            {
                "AAAA": "AAAA encodes a kinase.\n\nMean Global prediction: spliced in.",
                "BBBB": "BBBB encodes a transporter active in the membrane.",
                "CCCC": "CCCC encodes a ligase acting on substrates.",
            },
        )
        result = verify.gate1a_field_invariance(root, hgnc)
        assert result["passed"] is False
        assert result["n_violations"] > 0

    def test_reports_skipped_when_sentences_are_absent(self, tmp_path: Path, hgnc: Path) -> None:
        root = tmp_path / "bare"
        root.mkdir()
        result = verify.gate1a_field_invariance(root, hgnc)
        assert result["passed"] is None
        assert "kg_sentences.json" in result["reason"]

    def test_reports_skipped_without_hgnc(self, tmp_path: Path) -> None:
        root = _model_root(tmp_path, {"AAAA": "AAAA encodes a kinase."})
        result = verify.gate1a_field_invariance(root, None)
        assert result["passed"] is None
        assert "HGNC" in result["reason"]

    def test_is_deterministic(self, tmp_path: Path, hgnc: Path) -> None:
        root = _model_root(
            tmp_path,
            {
                "AAAA": "AAAA encodes a kinase that regulates the cycle.",
                "BBBB": "BBBB encodes a transporter active in the membrane.",
                "CCCC": "CCCC encodes a ligase acting on substrates.",
            },
        )
        first = verify.gate1a_field_invariance(root, hgnc, n_genes=2)
        second = verify.gate1a_field_invariance(root, hgnc, n_genes=2)
        assert first["arms_built"] == second["arms_built"]
        assert first["n_genes_checked"] == second["n_genes_checked"]


class TestGate1bPipelineInvariants:
    """Each invariant must fail on its own, or the gate is three-quarters decoration."""

    @staticmethod
    def _series(stock: float, placeholder: float, baseline: float, upper: float, n: int = 60):
        import numpy as np

        rng = np.random.default_rng(7)
        units = [f"P{i:03d}" for i in range(n)]
        # A shared per-perturbation offset, so the series are genuinely paired.
        offset = rng.normal(0.0, 0.02, size=n)
        return {
            "stock": {u: stock + offset[i] for i, u in enumerate(units)},
            "placeholder": {u: placeholder + offset[i] for i, u in enumerate(units)},
            "baseline": {u: baseline + offset[i] for i, u in enumerate(units)},
            "upper_bound": {u: upper + offset[i] for i, u in enumerate(units)},
        }

    def test_passes_on_a_healthy_pipeline(self) -> None:
        report = verify_gate1b(self._series(0.52, 0.36, 0.34, 0.95))
        assert report["passed"] is True
        assert [c["invariant"] for c in report["checks"]] == [
            "stock_beats_baseline",
            "stock_below_upper_bound",
            "placeholder_not_below_baseline",
        ]
        assert report["n_perturbations"] == 60

    def test_fails_when_the_stock_arm_does_not_beat_the_baseline(self) -> None:
        report = verify_gate1b(self._series(0.34, 0.34, 0.34, 0.95))
        assert report["passed"] is False
        failed = [c["invariant"] for c in report["checks"] if not c["passed"]]
        assert "stock_beats_baseline" in failed

    def test_fails_when_the_metric_is_saturated(self) -> None:
        """Scoring at or above the upper bound means the metric sees its own input."""
        report = verify_gate1b(self._series(0.96, 0.40, 0.34, 0.95))
        assert report["passed"] is False
        failed = [c["invariant"] for c in report["checks"] if not c["passed"]]
        assert "stock_below_upper_bound" in failed

    def test_fails_when_the_anonymised_arm_falls_below_the_baseline(self) -> None:
        """The mean-shift prior is in the prompt, so falling under it means malformed."""
        report = verify_gate1b(self._series(0.52, 0.10, 0.34, 0.95))
        assert report["passed"] is False
        failed = [c["invariant"] for c in report["checks"] if not c["passed"]]
        assert "placeholder_not_below_baseline" in failed

    def test_tolerance_absorbs_a_small_shortfall(self) -> None:
        report = verify_gate1b(self._series(0.52, 0.32, 0.34, 0.95), tolerance=0.03)
        assert report["passed"] is True
        tight = verify_gate1b(self._series(0.52, 0.32, 0.34, 0.95), tolerance=0.005)
        assert tight["passed"] is False

    def test_missing_series_fails_rather_than_raising(self) -> None:
        full = self._series(0.52, 0.36, 0.34, 0.95)
        del full["upper_bound"]
        report = verify_gate1b(full)
        assert report["passed"] is False
        assert "upper_bound" in report["reason"]

    def test_disjoint_series_fails_rather_than_raising(self) -> None:
        full = self._series(0.52, 0.36, 0.34, 0.95)
        full["baseline"] = {"OTHER": 0.3}
        report = verify_gate1b(full)
        assert report["passed"] is False
        assert "no perturbation is present in all four" in report["reason"]

    def test_does_not_gate_on_the_scramble_contrast(self) -> None:
        """The scramble/stock contrast is the hypothesis; gating on it would confound."""
        names = [
            c["invariant"] for c in verify_gate1b(self._series(0.52, 0.36, 0.34, 0.95))["checks"]
        ]
        assert not any("scramble" in n or "paraphrase" in n for n in names)
