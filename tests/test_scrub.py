"""Gene-name scrubbing and leakage measurement (PROJECT_SPEC.md §3.1)."""

from __future__ import annotations

import pytest

from litdepth.genes import GeneRegistry
from litdepth.prompts.scrub import (
    COMMON_WORD_ALIASES,
    DEFAULT_PLACEHOLDERS,
    Scrubber,
    audit_leakage,
)


class TestScrubbing:
    def test_removes_symbol_aliases_and_protein_name(self, scrubber, sentences):
        result = scrubber.scrub(sentences["TP53"], "TP53")
        assert "TP53" not in result.text
        assert "tumor protein p53" not in result.text
        assert result.clean

    def test_case_insensitive(self, scrubber):
        result = scrubber.scrub("tp53 and Tp53 and TP53 all appear.", "TP53")
        assert "tp53" not in result.text.lower()
        assert result.n_replacements == 3

    def test_word_boundary_protects_longer_symbols(self, scrubber):
        """TP53 must not be stripped out of TP53BP1, which is a different gene."""
        result = scrubber.scrub("TP53BP1 is distinct from the target.", "TP53")
        assert "TP53BP1" in result.text

    def test_handles_hyphenated_symbols(self, scrubber):
        result = scrubber.scrub("NKX2-1 drives lung development.", "NKX2-1")
        assert "NKX2-1" not in result.text
        assert result.clean

    def test_longest_identifier_replaced_first(self, scrubber):
        """Replacing TP53 before 'tumor protein p53' would leave a dangling fragment."""
        result = scrubber.scrub("The gene tumor protein p53 acts here.", "TP53")
        assert "protein" not in result.text or "tumor" not in result.text

    def test_collapses_adjacent_placeholders(self, scrubber):
        result = scrubber.scrub("TP53 P53 LFS1 are the same gene.", "TP53")
        assert f"{result.placeholder} {result.placeholder}" not in result.text

    def test_accepts_an_alias_as_the_gene_argument(self, scrubber, sentences):
        assert scrubber.scrub(sentences["TP53"], "P53").gene == "TP53"

    def test_unknown_gene_raises(self, scrubber):
        with pytest.raises(KeyError, match="cannot scrub safely"):
            scrubber.scrub("Some sentence.", "NOT_A_GENE")

    def test_custom_placeholder(self, scrubber, sentences):
        result = scrubber.scrub(sentences["TP53"], "TP53", placeholder="[MASKED_GENE]")
        assert "[MASKED_GENE]" in result.text

    def test_all_default_placeholders_work(self, scrubber, sentences):
        for placeholder in DEFAULT_PLACEHOLDERS:
            result = scrubber.scrub(sentences["TP53"], "TP53", placeholder=placeholder)
            assert placeholder in result.text
            assert result.clean

    def test_records_matched_terms(self, scrubber, sentences):
        result = scrubber.scrub(sentences["TP53"], "TP53")
        assert "TP53" in result.matched_terms


class TestCommonWordAliases:
    def test_the_official_symbol_is_always_scrubbed(self, scrubber, sentences):
        """SET is a common word, but it is also the official symbol, so it must go."""
        result = scrubber.scrub(sentences["SET"], "SET")
        assert "SET" not in result.text

    def test_a_common_word_alias_of_another_gene_is_not_mangled(self, registry):
        """MAX as MYC's alias must not blank the word 'maximum' or a stray 'max'."""
        scrubber = Scrubber(registry)
        text = "The maximal response was reached; MYC drives it."
        result = scrubber.scrub(text, "MYC")
        assert "maximal" in result.text

    def test_common_word_list_is_upper_case(self):
        assert all(word == word.upper() for word in COMMON_WORD_ALIASES)

    def test_caps_only_alias_is_scrubbed_in_symbol_case(self, registry):
        records = [{"symbol": "GENEX", "name": "gene x", "alias_symbols": ["REST"]}]
        scrubber = Scrubber(GeneRegistry.from_records(records))
        result = scrubber.scrub("REST is the alias; the rest is prose.", "GENEX")
        assert "REST" not in result.text
        assert "the rest is prose" in result.text
        assert "REST" in result.skipped_common_words or result.n_replacements >= 1


class TestLeakageAudit:
    def test_clean_corpus_reports_zero_identifier_leakage(self, scrubber, sentences):
        results = scrubber.scrub_many(sentences)
        report = audit_leakage(results)
        assert report.identifier_leakage_rate == 0.0
        assert report.n_sentences == len(sentences)

    def test_detects_a_surviving_identifier(self, registry):
        """A gene whose alias is not in the registry leaks, and must be reported."""
        records = [{"symbol": "ABC1", "name": "alpha beta complex 1"}]
        scrubber = Scrubber(GeneRegistry.from_records(records))
        result = scrubber.scrub("ABC1 is also known as XYZ9.", "ABC1")
        # XYZ9 is an unknown alias, so it survives; that is leakage by construction.
        assert "XYZ9" in result.text
        report = audit_leakage({"ABC1": result})
        assert report.n_with_unique_token >= 1

    def test_unique_token_rate_flags_residual_identifiability(self, scrubber, sentences):
        """Li-Fraumeni identifies TP53 even with every name removed (§3.1)."""
        report = audit_leakage(scrubber.scrub_many(sentences))
        assert report.unique_token_rate > 0
        assert "TP53" in report.unique_token_examples

    def test_report_serialises(self, scrubber, sentences):
        payload = audit_leakage(scrubber.scrub_many(sentences)).to_dict()
        assert {"identifier_leakage_rate", "unique_token_rate"} <= set(payload)

    def test_empty_corpus(self):
        report = audit_leakage({})
        assert report.n_sentences == 0
        assert report.identifier_leakage_rate == 0.0


class TestScrubMany:
    def test_skips_genes_missing_from_the_registry(self, scrubber, sentences):
        extended = {**sentences, "NOT_A_GENE": "Some unrelated sentence."}
        results = scrubber.scrub_many(extended)
        assert "NOT_A_GENE" not in results
        assert len(results) == len(sentences)
