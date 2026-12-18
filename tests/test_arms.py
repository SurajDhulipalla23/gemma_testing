"""The nine arms and their defining invariants (PROJECT_SPEC.md §3)."""

from __future__ import annotations

import pytest

from litdepth.prompts.arms import (
    ANON_SYMBOL_POOL,
    ARM_IDS,
    ArmBuilder,
    ArmError,
    PerturbationSpec,
)
from litdepth.prompts.template import GENETIC_PREFIX


@pytest.fixture
def pert():
    return PerturbationSpec(gene="TP53", kg_sentence="")


def body_of(text: str) -> str:
    assert text.startswith(GENETIC_PREFIX)
    return text[len(GENETIC_PREFIX) :].strip()


class TestAllArms:
    def test_all_nine_build(self, arm_builder, pert):
        built = arm_builder.build_all(pert)
        assert set(built) == set(ARM_IDS)

    def test_every_arm_passes_its_invariants(self, arm_builder, pert):
        for arm_id, arm in arm_builder.build_all(pert).items():
            assert arm.ok, f"arm {arm_id} failed invariants: {arm.invariants}"

    def test_every_arm_has_the_prefix(self, arm_builder, pert):
        for arm in arm_builder.build_all(pert).values():
            assert arm.perturbation_text.startswith(GENETIC_PREFIX)

    def test_arms_are_mutually_distinct(self, arm_builder, pert):
        texts = {a.perturbation_text for a in arm_builder.build_all(pert).values()}
        # 10 constructions must give 10 different strings, or two "arms" are one arm.
        assert len(texts) == len(ARM_IDS)

    def test_unknown_arm_rejected(self, arm_builder, pert):
        with pytest.raises(ArmError, match="unknown arm"):
            arm_builder.build("99", pert)


class TestArm1Full:
    def test_is_the_sentence_verbatim(self, arm_builder, sentences, pert):
        arm = arm_builder.build("1", pert)
        assert arm.perturbation_text == f"{GENETIC_PREFIX} {sentences['TP53']}"

    def test_missing_sentence_raises(self, registry):
        builder = ArmBuilder(registry, {})
        with pytest.raises(ArmError, match="no knowledge-graph sentence"):
            builder.build("1", PerturbationSpec(gene="TP53", kg_sentence=""))


class TestArm2SymbolOnly:
    def test_is_just_the_symbol(self, arm_builder, pert):
        assert arm_builder.build("2", pert).perturbation_text == f"{GENETIC_PREFIX} TP53"

    def test_uses_canonical_symbol_for_an_alias(self, arm_builder):
        arm = arm_builder.build("2", PerturbationSpec(gene="P53", kg_sentence=""))
        assert body_of(arm.perturbation_text) == "TP53"


class TestArm3SentenceOnly:
    def test_symbol_and_protein_name_are_gone(self, arm_builder, pert):
        body = body_of(arm_builder.build("3", pert).perturbation_text)
        assert "TP53" not in body
        assert "tumor protein p53" not in body

    def test_placeholder_present(self, arm_builder, pert):
        arm = arm_builder.build("3", pert)
        assert arm.placeholder in arm.perturbation_text

    def test_non_identity_content_survives(self, arm_builder, pert):
        body = body_of(arm_builder.build("3", pert).perturbation_text)
        assert "apoptosis" in body
        assert "Li-Fraumeni" in body


class TestArm4Anonymized:
    def test_no_gene_identity(self, arm_builder, pert):
        body = body_of(arm_builder.build("4", pert).perturbation_text)
        assert "TP53" not in body
        assert "p53" not in body.lower()

    def test_placeholder_is_the_whole_body(self, arm_builder, pert):
        assert body_of(arm_builder.build("4", pert).perturbation_text) in ANON_SYMBOL_POOL

    def test_same_placeholder_for_every_gene(self, arm_builder):
        """Per-gene placeholders would leak bits of identity (deviations.md §5)."""
        bodies = {
            body_of(
                arm_builder.build("4", PerturbationSpec(gene=g, kg_sentence="")).perturbation_text
            )
            for g in ("TP53", "MYC", "KRAS", "SET", "MAX", "NKX2-1")
        }
        assert len(bodies) == 1

    def test_explicit_placeholder_is_honoured(self, registry, sentences):
        builder = ArmBuilder(registry, sentences, anon_symbol="ENTITY_X")
        arm = builder.build("4", PerturbationSpec(gene="TP53", kg_sentence=""))
        assert body_of(arm.perturbation_text) == "ENTITY_X"


class TestMismatchArms:
    def test_5a_has_our_symbol_and_partner_content(self, arm_builder, pert, sentences):
        arm = arm_builder.build("5a", pert)
        body = body_of(arm.perturbation_text)
        assert "TP53" in body
        assert arm.partner_gene is not None
        assert arm.partner_gene not in body
        # The content is the partner's, not ours.
        assert "apoptosis" not in body

    def test_5b_has_partner_symbol_and_our_content(self, arm_builder, pert):
        arm = arm_builder.build("5b", pert)
        body = body_of(arm.perturbation_text)
        assert arm.partner_gene in body
        assert "TP53" not in body
        assert "apoptosis" in body

    def test_missing_pairing_raises(self, registry, sentences):
        builder = ArmBuilder(registry, sentences)
        with pytest.raises(ArmError, match="pairing not supplied"):
            builder.build("5a", PerturbationSpec(gene="TP53", kg_sentence=""))

    def test_9_uses_a_same_family_partner(self, arm_builder):
        from tests.conftest import FAMILIES

        arm = arm_builder.build("9", PerturbationSpec(gene="MYC", kg_sentence=""))
        assert arm.partner_gene is not None
        assert set(FAMILIES["MYC"]) & set(FAMILIES[arm.partner_gene])
        assert "MYC" in body_of(arm.perturbation_text)

    def test_9_unbuildable_for_a_gene_with_no_family_peer(self, arm_builder):
        """A gene with no near neighbour is dropped from arm 9, not paired arbitrarily."""
        with pytest.raises(ArmError, match="no near partner"):
            arm_builder.build("9", PerturbationSpec(gene="KRAS", kg_sentence=""))

    def test_build_all_skips_unbuildable_arms(self, arm_builder):
        built = arm_builder.build_all(PerturbationSpec(gene="KRAS", kg_sentence=""))
        assert "9" not in built
        assert "1" in built


class TestArm6FamilyTruncated:
    def test_coarse_class_only(self, arm_builder, pert):
        body = body_of(arm_builder.build("6", pert).perturbation_text)
        assert body.endswith("is a transcription factor.")
        assert "TP53" not in body

    def test_missing_coarse_class_raises(self, registry, sentences):
        builder = ArmBuilder(registry, sentences)
        with pytest.raises(ArmError, match="no coarse class"):
            builder.build("6", PerturbationSpec(gene="TP53", kg_sentence=""))


class TestControlArms:
    def test_7_preserves_the_symbol(self, arm_builder, pert):
        assert "TP53" in body_of(arm_builder.build("7", pert).perturbation_text)

    def test_7_differs_from_arm_1(self, arm_builder, pert):
        assert (
            arm_builder.build("7", pert).perturbation_text
            != arm_builder.build("1", pert).perturbation_text
        )

    def test_7_refuses_to_fall_back_to_the_original(self, registry, sentences):
        """The control must never silently become a copy of arm 1."""
        builder = ArmBuilder(registry, sentences)
        with pytest.raises(ArmError, match="Arm 7 is the control"):
            builder.build("7", PerturbationSpec(gene="TP53", kg_sentence=""))

    def test_8_preserves_the_token_multiset(self, arm_builder, sentences, pert):
        body = body_of(arm_builder.build("8", pert).perturbation_text)
        assert sorted(body.split()) == sorted(sentences["TP53"].split())

    def test_8_changes_the_order(self, arm_builder, sentences, pert):
        body = body_of(arm_builder.build("8", pert).perturbation_text)
        assert body != sentences["TP53"]

    def test_8_is_deterministic(self, arm_builder, pert):
        assert (
            arm_builder.build("8", pert).perturbation_text
            == arm_builder.build("8", pert).perturbation_text
        )


class TestCombinations:
    def test_combo_emits_multiple_entries_and_flags_the_separator(self, arm_builder):
        spec = PerturbationSpec(gene="TP53", kg_sentence="", partners_in_combo=("MYC",))
        arm = arm_builder.build("1", spec)
        assert arm.perturbation_text.count(GENETIC_PREFIX) == 2
        assert any("UNVERIFIED" in note for note in arm.notes)


class _UnderscoreTokenizer:
    """Splits on underscores. Stands in for a real tokenizer's piece count."""

    def encode(self, text, add_special_tokens=False):  # noqa: ARG002
        return list(range(len(text.split("_"))))


class TestPlaceholderTokenization:
    """Phase 0 gate 8. The check has to carry the gene baseline, not just the counts."""

    def test_reports_token_counts(self, arm_builder):
        report = arm_builder.check_placeholder_tokenization(_UnderscoreTokenizer())
        assert "GENE_A7" in report["placeholders"]
        assert report["placeholders"]["GENE_A7"]["n_tokens"] == 2

    def test_requires_an_encoder(self, arm_builder):
        with pytest.raises(TypeError, match="encode"):
            arm_builder.check_placeholder_tokenization(object())

    def test_reference_genes_give_the_comparison(self, arm_builder):
        """A placeholder's piece count means nothing without the gene baseline."""

        class SingleTokenGenes:
            def encode(self, text, add_special_tokens=False):  # noqa: ARG002
                return [0] if "_" not in text else list(range(len(text.split("_"))))

        report = arm_builder.check_placeholder_tokenization(
            SingleTokenGenes(), reference_genes=["TP53", "MYC", "EGFR"]
        )
        summary = report["summary"]
        assert summary["reference_single_token_rate"] == 1.0
        assert summary["median_gene_tokens"] == 1
        assert "GENE_X" in summary["placeholders_longer_than_a_gene"]

    def test_length_matched_placeholders_are_identified(self, arm_builder):
        report = arm_builder.check_placeholder_tokenization(_UnderscoreTokenizer())
        # "XXXX" carries no underscore, so this stand-in makes it one token.
        assert "XXXX" in report["summary"]["length_matched"]

    def test_warns_when_nothing_is_length_matched(self, arm_builder):
        class AlwaysMultiToken:
            def encode(self, text, add_special_tokens=False):  # noqa: ARG002
                return [0, 1, 2]

        report = arm_builder.check_placeholder_tokenization(AlwaysMultiToken())
        assert report["summary"]["length_matched"] == []
        assert "cannot separate" in report["summary"]["warning"]

    def test_the_pool_still_spans_token_length(self):
        """Guards the reason XXXX is in the pool at all.

        If every placeholder again becomes multi-token on the real tokenizer, arms 3/4/6
        confound identity removal with a length change and the sensitivity analysis
        required by PROJECT_SPEC.md §3.1 cannot tell them apart.
        """
        from litdepth.prompts.scrub import DEFAULT_PLACEHOLDERS

        assert len(DEFAULT_PLACEHOLDERS) >= 3, "the spec requires at least three"
        assert "XXXX" in DEFAULT_PLACEHOLDERS
