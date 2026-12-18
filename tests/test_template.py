"""Prompt template: the format whose silent mismatch would invalidate everything."""

from __future__ import annotations

import numpy as np
import pytest

from litdepth.prompts.template import (
    CELLGEMMA_E4B,
    GENETIC_PREFIX,
    PREAMBLE_PREFIX,
    PREAMBLE_SUFFIX,
    PromptTemplate,
    TemplateVerificationError,
    extract_preamble_from_text,
    load_preamble,
    parse_output,
    top_genes,
    verify_template,
)


class TestPreambleIntegrity:
    """The preamble must come from the model distribution, never from a guess."""

    def test_rejects_empty_preamble(self):
        with pytest.raises(TemplateVerificationError, match="preamble is empty"):
            PromptTemplate(preamble="   ")

    def test_rejects_wrong_prefix(self):
        with pytest.raises(TemplateVerificationError, match="does not start with"):
            PromptTemplate(preamble=f"Predict the response. {PREAMBLE_SUFFIX}")

    def test_rejects_wrong_suffix(self):
        with pytest.raises(TemplateVerificationError, match="does not end with"):
            PromptTemplate(preamble=f"{PREAMBLE_PREFIX} to the thing.")

    def test_accepts_recorded_fragments(self):
        text = f"{PREAMBLE_PREFIX} in some documented way {PREAMBLE_SUFFIX}"
        assert PromptTemplate(preamble=text).preamble == text

    def test_load_preamble_refuses_to_guess(self, tmp_path):
        with pytest.raises(TemplateVerificationError, match="could not recover"):
            load_preamble(tmp_path)

    def test_load_preamble_from_file(self, tmp_path):
        text = f"{PREAMBLE_PREFIX} to the data {PREAMBLE_SUFFIX}"
        (tmp_path / "preamble.txt").write_text(text + "\n")
        assert load_preamble(tmp_path) == text

    def test_extract_from_readme_assignment(self):
        text = f'PREAMBLE = "{PREAMBLE_PREFIX} to the data {PREAMBLE_SUFFIX}"'
        got = extract_preamble_from_text(text)
        assert got is not None and got.startswith(PREAMBLE_PREFIX)

    def test_preamble_hash_is_stable(self, template):
        assert template.preamble_sha256 == PromptTemplate.for_testing().preamble_sha256


class TestPreambleExtraction:
    """Regression tests for the real model card's ``PREAMBLE = ( ... )`` shape.

    The card writes the preamble as a parenthesised implicit concatenation of five
    string literals inside a fenced code block. An earlier regex implementation matched
    only the first literal, fell through to a span search between the recorded prefix
    and suffix, and returned that span *including the source syntax joining the
    literals* — closing quote, newline, indentation, opening quote. Measured against the
    real card, that span was 336 characters where the correct string is 308: 28
    characters of injected syntax.

    The dangerous part is that the corrupted string **starts with the recorded prefix
    and ends with the recorded suffix**, so it passed every check this module makes. It
    would have been used silently in a preamble the card says to use word for word,
    confounding all nine arms identically and invisibly. That is the exact failure
    standing rule #3 exists to prevent, so it gets its own tests.
    """

    #: The shape the real card uses, reduced to a fixture.
    CARD = f'''Some prose in the model card.

```python
PREAMBLE = (
    "{PREAMBLE_PREFIX}"
    " transcriptionally to the perturbation under the stated conditions."
    " The dataset-wide average is in 'Mean Global prediction:'."
    " Predict the residual relative"
    " {PREAMBLE_SUFFIX}"
)
```

More prose after the block.
'''

    def test_joins_implicit_concatenation(self):
        got = extract_preamble_from_text(self.CARD)
        assert got is not None
        assert got.startswith(PREAMBLE_PREFIX)
        assert got.endswith(PREAMBLE_SUFFIX)

    def test_carries_no_source_syntax(self):
        """The regression itself: no quotes, newlines or indentation runs."""
        got = extract_preamble_from_text(self.CARD)
        assert '"' not in got
        assert "\n" not in got
        assert "    " not in got

    def test_result_is_usable_as_a_preamble(self):
        """A recovered preamble must survive the strict constructor check."""
        got = extract_preamble_from_text(self.CARD)
        assert PromptTemplate(preamble=got).preamble == got

    def test_handles_triple_quoted_form(self):
        text = f'PREAMBLE = """{PREAMBLE_PREFIX} mid {PREAMBLE_SUFFIX}"""'
        assert extract_preamble_from_text(text) == f"{PREAMBLE_PREFIX} mid {PREAMBLE_SUFFIX}"

    def test_handles_explicit_plus_concatenation(self):
        """``ast.literal_eval`` rejects a BinOp, so the folder handles ``+`` itself."""
        text = f'PREAMBLE = ("{PREAMBLE_PREFIX} mid " + "{PREAMBLE_SUFFIX}")'
        assert extract_preamble_from_text(text) == f"{PREAMBLE_PREFIX} mid {PREAMBLE_SUFFIX}"

    def test_prefers_the_code_block_over_a_prose_span(self):
        """Prose that paraphrases the preamble must not win over the real assignment."""
        text = (
            f"The preamble reads {PREAMBLE_PREFIX} roughly like this {PREAMBLE_SUFFIX}\n\n"
            "```python\n"
            f'PREAMBLE = "{PREAMBLE_PREFIX} exactly like this {PREAMBLE_SUFFIX}"\n'
            "```\n"
        )
        assert (
            extract_preamble_from_text(text)
            == f"{PREAMBLE_PREFIX} exactly like this {PREAMBLE_SUFFIX}"
        )

    def test_refuses_a_computed_preamble(self):
        """A name or call is not a fixed string; guessing at it is worse than failing."""
        assert extract_preamble_from_text("PREAMBLE = SOME_OTHER_CONSTANT") is None
        assert extract_preamble_from_text("PREAMBLE = build_preamble(cfg)") is None

    def test_refuses_a_span_carrying_an_fstring_placeholder(self):
        text = f'PREAMBLE = f"{PREAMBLE_PREFIX} {{placeholder}} {PREAMBLE_SUFFIX}"'
        assert extract_preamble_from_text(text) is None

    def test_accepts_a_clean_prose_span_as_a_last_resort(self):
        """With no assignment at all, a single-line prose span is still usable."""
        text = f"The fixed preamble is: {PREAMBLE_PREFIX} and the middle {PREAMBLE_SUFFIX} Use it verbatim."
        got = extract_preamble_from_text(text)
        assert got == f"{PREAMBLE_PREFIX} and the middle {PREAMBLE_SUFFIX}"

    def test_returns_none_when_the_fragments_are_absent(self):
        assert extract_preamble_from_text("nothing about preambles here") is None

    def test_load_preamble_reads_the_card_shape_from_a_readme(self, tmp_path):
        """End to end: a snapshot with only README.md must still yield the preamble.

        The real snapshot ships no preamble.txt, so this is the path Phase 0 depends on.
        """
        (tmp_path / "README.md").write_text(self.CARD)
        got = load_preamble(tmp_path)
        assert got.startswith(PREAMBLE_PREFIX)
        assert got.endswith(PREAMBLE_SUFFIX)
        assert '"' not in got and "\n" not in got


class TestRendering:
    def test_recorded_structure_matches(self, template):
        for key, expected in CELLGEMMA_E4B.items():
            assert getattr(template, key) == expected

    def test_field_order_and_separators(self, template):
        prompt = template.render(f"{GENETIC_PREFIX} a sentence.", ["AAA", "BBB"], ["CCC"])
        expected = (
            f"{template.preamble}\n\n"
            f"{GENETIC_PREFIX} a sentence.\n\n"
            "Source: AAA BBB\n\n"
            "Mean Global prediction: CCC\n"
            "Target: "
        )
        assert prompt == expected

    def test_ends_with_target_and_trailing_space(self, template):
        prompt = template.render("x", ["A"], ["B"])
        assert prompt.endswith("Target: ")

    def test_chat_wrapper(self, template):
        wrapped = template.wrap_chat("BODY")
        assert wrapped == "<bos><|turn>user\nBODY<turn|>\n<|turn>model\n"

    def test_round_trip_recovers_fields(self, template):
        prompt = template.render("PERT TEXT", ["A", "B"], ["C", "D"])
        fields = template.split_fields(prompt)
        assert fields["perturbation"] == "PERT TEXT"
        assert fields["source"] == "A B"
        assert fields["mean_global"] == "C D"
        assert fields["preamble"] == template.preamble

    def test_empty_perturbation_text_rejected(self, template):
        with pytest.raises(ValueError, match="non-empty"):
            template.render("", ["A"], ["B"])

    def test_verify_template_passes(self, template):
        assert verify_template(template)["source_label"] == "Source:"

    def test_verify_detects_structural_drift(self, template):
        drifted = PromptTemplate.for_testing(source_label="source:")
        with pytest.raises(TemplateVerificationError, match="source_label"):
            verify_template(drifted)

    def test_verify_detects_byte_difference_from_reference(self, template):
        genes = ["AAA", "BBB", "CCC"]
        reference = template.render(f"{GENETIC_PREFIX} test sentence.", genes, genes) + " "
        with pytest.raises(TemplateVerificationError, match="byte-identical"):
            verify_template(template, reference_render=reference, sample_genes=genes)


class TestTopGenes:
    def test_ranks_descending_and_uppercases(self):
        assert top_genes([1.0, 5.0, 3.0], ["a", "b", "c"], k=3) == ["B", "C", "A"]

    def test_excludes_non_positive(self):
        assert top_genes([2.0, 0.0, -1.0], ["a", "b", "c"], k=5) == ["A"]

    def test_truncates_to_k(self):
        assert len(top_genes([5, 4, 3, 2, 1], list("abcde"), k=2)) == 2

    def test_ties_are_broken_the_way_the_reference_breaks_them(self):
        """Not stably -- the reference's own way.

        The card ranks with ``np.argsort(v)[::-1]``: an ascending sort, reversed. Equal
        values therefore come back in *descending* index order, the opposite of a stable
        descending sort. This looks like a detail and is not: real control cells have
        ~6,200 positive genes over ~130 distinct values, so ties decide most of the
        top-1,000 list (prereg/deviations.md §20).
        """
        reference = ["C", "B", "A"]
        assert top_genes([1.0, 1.0, 1.0], ["a", "b", "c"], k=3) == reference

    def test_matches_the_reference_implementation_on_tied_data(self):
        """Differential test against the card's expression, not against a restatement."""
        rng = np.random.default_rng(0)
        for _ in range(50):
            counts = rng.integers(0, 4, size=200)
            values = np.log1p(counts).astype(np.float32)
            genes = [f"G{i}" for i in range(200)]
            expected = [genes[i] for i in np.argsort(values)[::-1] if values[i] > 0][:100]
            assert top_genes(values, genes, k=100) == [g.upper() for g in expected]

    def test_length_mismatch_rejected(self):
        with pytest.raises(ValueError, match="length mismatch"):
            top_genes([1.0, 2.0], ["a"], k=1)

    def test_rejects_2d(self):
        with pytest.raises(ValueError, match="1-D"):
            top_genes(np.ones((2, 2)), ["a", "b"], k=1)


class TestParseOutput:
    def test_signs_and_order(self):
        parsed = parse_output("+MYC -TP53 +KRAS")
        assert parsed.up == ["MYC", "KRAS"]
        assert parsed.down == ["TP53"]

    def test_uppercases(self):
        assert parse_output("+myc").up == ["MYC"]

    def test_drops_tokens_outside_universe(self):
        parsed = parse_output("+MYC +NOTAGENE", ["MYC"])
        assert parsed.up == ["MYC"]
        assert parsed.dropped == ["+NOTAGENE"]

    def test_drops_unsigned_tokens(self):
        parsed = parse_output("MYC +TP53")
        assert parsed.up == ["TP53"]
        assert parsed.dropped == ["MYC"]

    def test_bare_sign_is_dropped(self):
        assert parse_output("+ -").dropped == ["+", "-"]

    def test_ranks_report_position_within_own_list(self):
        ranks = parse_output("+A +B -C").ranks()
        assert ranks["A"] == (0, True)
        assert ranks["B"] == (1, True)
        assert ranks["C"] == (0, False)

    def test_empty_output(self):
        parsed = parse_output("")
        assert parsed.n_total == 0
