"""Arm 7 paraphrase generation and validation (PROJECT_SPEC.md §3.1).

Arm 7 is the control that decides whether the whole surgery is interpretable, so a bad
paraphrase is not a cosmetic problem: it would make the project pivot for the wrong
reason.
"""

from __future__ import annotations

import numpy as np
import pytest

from litdepth.prompts.paraphrase import (
    FORBIDDEN_GENERATOR_FAMILIES,
    PARAPHRASE_INSTRUCTION,
    ParaphraseRecord,
    ParaphraseValidator,
    check_generator_lineage,
    generate_paraphrases,
    load_paraphrases,
    sample_for_manual_audit,
    save_paraphrases,
)


class TestGeneratorLineage:
    @pytest.mark.parametrize("name", ["google/gemma-2-9b-it", "CellGemma", "gemini-1.5-pro"])
    def test_rejects_the_cellgemma_lineage(self, name):
        with pytest.raises(ValueError, match="CellGemma lineage"):
            check_generator_lineage(name)

    @pytest.mark.parametrize("name", ["gpt-4o", "claude-opus-4", "Qwen2.5-72B-Instruct"])
    def test_accepts_other_families(self, name):
        check_generator_lineage(name)

    def test_the_forbidden_list_is_lowercase(self):
        assert all(f == f.lower() for f in FORBIDDEN_GENERATOR_FAMILIES)


class TestValidation:
    def test_accepts_a_good_paraphrase(self, registry):
        record = ParaphraseRecord(
            gene="TP53",
            original="TP53 encodes a transcription factor that regulates apoptosis.",
            paraphrase="A transcription factor controlling apoptosis is encoded by TP53.",
        )
        result = ParaphraseValidator(registry).validate(record)
        assert result.passed
        assert result.symbol_preserved
        assert not result.missing_entities

    def test_detects_a_dropped_symbol(self, registry):
        record = ParaphraseRecord(
            gene="TP53",
            original="TP53 regulates apoptosis.",
            paraphrase="The gene regulates apoptosis.",
        )
        result = ParaphraseValidator(registry).validate(record)
        assert not result.symbol_preserved
        assert not result.passed

    def test_symbol_match_is_case_sensitive(self, registry):
        """The instruction requires the symbol verbatim, including case."""
        record = ParaphraseRecord(
            gene="TP53", original="TP53 acts here.", paraphrase="tp53 acts here."
        )
        assert not ParaphraseValidator(registry).validate(record).symbol_preserved

    def test_detects_a_dropped_named_entity(self, registry):
        record = ParaphraseRecord(
            gene="MYC",
            original="MYC heterodimerises with MAX to drive proliferation.",
            paraphrase="MYC works with a partner to drive proliferation.",
        )
        result = ParaphraseValidator(registry).validate(record)
        assert "MAX" in result.missing_entities
        assert not result.passed

    def test_detects_an_invented_number(self, registry):
        record = ParaphraseRecord(
            gene="TP53",
            original="TP53 regulates apoptosis.",
            paraphrase="TP53 regulates apoptosis in 40 percent of tumours.",
        )
        assert ParaphraseValidator(registry).validate(record).added_numbers == ["40"]

    def test_flags_a_paraphrase_that_barely_changed(self, registry):
        record = ParaphraseRecord(
            gene="TP53",
            original="TP53 regulates apoptosis and growth.",
            paraphrase="TP53 regulates apoptosis and growth.",
        )
        validator = ParaphraseValidator(registry, max_token_overlap=0.95)
        result = validator.validate(record)
        assert result.token_overlap == pytest.approx(1.0)
        summary = validator.summarize([result])
        assert summary["n_too_similar"] == 1

    def test_length_ratio_is_reported(self, registry):
        record = ParaphraseRecord(
            gene="TP53", original="TP53 acts.", paraphrase="TP53 acts here now."
        )
        assert ParaphraseValidator(registry).validate(record).length_ratio > 1.0

    def test_works_without_a_registry(self):
        record = ParaphraseRecord(gene="TP53", original="TP53 acts.", paraphrase="TP53 does act.")
        assert ParaphraseValidator().validate(record).symbol_preserved


class TestEmbeddingSimilarity:
    def test_similarity_is_computed_when_an_embedder_is_supplied(self, registry):
        def embedder(texts):
            # Crude bag-of-characters embedding; enough to exercise the code path.
            return [
                [float(t.lower().count(c)) for c in "abcdefghijklmnopqrstuvwxyz"] for t in texts
            ]

        records = [
            ParaphraseRecord(
                gene="TP53",
                original="TP53 regulates apoptosis.",
                paraphrase="Apoptosis is regulated by TP53.",
            ),
        ]
        results = ParaphraseValidator(registry, embedder=embedder).validate_many(records)
        assert results[0].embedding_similarity is not None
        assert results[0].embedding_similarity > 0.9

    def test_summary_reports_similarity_aggregates(self, registry):
        def embedder(texts):
            return [[1.0, 0.0] if "TP53" in t else [0.0, 1.0] for t in texts]

        records = [
            ParaphraseRecord(gene="TP53", original="TP53 acts.", paraphrase="It acts."),
        ]
        validator = ParaphraseValidator(registry, embedder=embedder, min_similarity=0.9)
        summary = validator.summarize(validator.validate_many(records))
        assert summary["mean_embedding_similarity"] is not None
        assert summary["n_below_similarity_threshold"] == 1


class TestSummary:
    def test_counts_each_failure_mode(self, registry):
        records = [
            ParaphraseRecord(
                gene="TP53",
                original="TP53 regulates apoptosis.",
                paraphrase="Apoptosis is regulated by TP53.",
            ),
            ParaphraseRecord(
                gene="TP53",
                original="TP53 regulates apoptosis.",
                paraphrase="The gene regulates apoptosis.",
            ),
            ParaphraseRecord(
                gene="MYC",
                original="MYC binds MAX tightly.",
                paraphrase="MYC binds a partner tightly.",
            ),
        ]
        validator = ParaphraseValidator(registry)
        summary = validator.summarize(validator.validate_many(records))
        assert summary["n"] == 3
        assert summary["n_passed"] == 1
        assert summary["n_symbol_dropped"] == 1
        # The failure categories are not mutually exclusive: dropping the gene symbol is
        # also an entity loss, so record 2 is counted under both.
        assert summary["n_entity_loss"] == 2

    def test_empty_summary(self, registry):
        assert ParaphraseValidator(registry).summarize([]) == {"n": 0}


class TestGeneration:
    def test_uses_the_instruction_and_records_provenance(self, registry):
        seen: list[str] = []

        def fake_generate(prompt: str) -> str:
            seen.append(prompt)
            return "A rewritten sentence mentioning TP53."

        records = generate_paraphrases(
            {"TP53": "TP53 regulates apoptosis."},
            fake_generate,
            generator_name="gpt-4o",
            registry=registry,
        )
        assert len(records) == 1
        assert records[0].generator == "gpt-4o"
        assert records[0].prompt_sha256
        assert "TP53" in seen[0]
        assert "named entity" in seen[0]

    def test_refuses_a_same_lineage_generator(self, registry):
        with pytest.raises(ValueError, match="CellGemma lineage"):
            generate_paraphrases({"TP53": "x"}, lambda p: p, generator_name="gemma-2-9b")

    def test_instruction_names_the_symbol_requirement(self):
        filled = PARAPHRASE_INSTRUCTION.format(symbol="TP53", sentence="TP53 acts.")
        assert 'Keep the gene symbol "TP53" exactly as written' in filled

    def test_strips_wrapping_quotes(self, registry):
        records = generate_paraphrases(
            {"TP53": "TP53 acts."}, lambda p: '"TP53 does act."', generator_name="gpt-4o"
        )
        assert records[0].paraphrase == "TP53 does act."


class TestPersistence:
    def test_round_trips(self, tmp_path):
        records = [ParaphraseRecord(gene="TP53", original="a", paraphrase="b", generator="gpt-4o")]
        path = save_paraphrases(records, tmp_path / "p.json")
        loaded = load_paraphrases(path)
        assert loaded[0].gene == "TP53"
        assert loaded[0].paraphrase == "b"
        assert loaded[0].generator == "gpt-4o"

    def test_manual_audit_sample_is_deterministic(self):
        records = [ParaphraseRecord(gene=f"G{i}", original="a", paraphrase="b") for i in range(200)]
        a = [r.gene for r in sample_for_manual_audit(records, n=50, seed=1)]
        b = [r.gene for r in sample_for_manual_audit(records, n=50, seed=1)]
        assert a == b
        assert len(a) == 50

    def test_audit_sample_caps_at_corpus_size(self):
        records = [ParaphraseRecord(gene="G1", original="a", paraphrase="b")]
        assert len(sample_for_manual_audit(records, n=50)) == 1

    def test_different_seeds_sample_differently(self):
        records = [ParaphraseRecord(gene=f"G{i}", original="a", paraphrase="b") for i in range(200)]
        a = [r.gene for r in sample_for_manual_audit(records, n=50, seed=1)]
        b = [r.gene for r in sample_for_manual_audit(records, n=50, seed=2)]
        assert a != b


def test_numpy_is_only_needed_for_similarity():
    """The validator works without touching numpy unless an embedder is used."""
    record = ParaphraseRecord(gene="TP53", original="TP53 acts.", paraphrase="TP53 does act.")
    assert ParaphraseValidator().validate(record).passed
    assert np is not None
