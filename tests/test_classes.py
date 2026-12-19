"""Arm 6's coarse class phrases (``litdepth.prompts.classes``).

Arm 6 renders ``Gene knockdown: <placeholder> is <coarse class>.`` and asks whether
coarse knowledge suffices. Three ways that can go wrong quietly:

* **The class names the gene.** A class held by one gene is the gene in other words, and
  arm 6 becomes arm 1. The size floor is the guard, and it is sized by how many genes
  *have* the category -- not by how many were assigned it, which is a different number
  and would reject the broadest categories of all.
* **The gene loses its arm.** A gene whose most specific category is too small should
  fall back to a broader one of its own, not drop out.
* **The prompt stops being a sentence.** GO names are index entries;
  ``GENE_A7 is catalytic activity, acting on a protein.`` is not English, and a model's
  response to a malformed sentence is a finding about malformed sentences.

No gene data here; the ontologies and categories are invented.
"""

from __future__ import annotations

import pytest

from litdepth.prompts.classes import (
    MIN_CLASS_GENES,
    PHRASE_OVERRIDES,
    class_phrase,
    class_vocabulary,
    coarse_classes,
)
from litdepth.strata.obo import parse_obo
from tests.test_obo import write_obo


@pytest.fixture
def ontology(tmp_path):
    return parse_obo(
        write_obo(
            tmp_path / "go.obo",
            [
                {"id": "GO:1000", "name": "catalytic activity", "namespace": "molecular_function"},
                {
                    "id": "GO:1100",
                    "name": "kinase activity",
                    "namespace": "molecular_function",
                    "is_a": "GO:1000",
                },
                {"id": "GO:1200", "name": "DNA binding", "namespace": "molecular_function"},
                {"id": "GO:2000", "name": "signaling", "namespace": "biological_process"},
            ],
        )
    )


class TestPhrasing:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("kinase activity", "a protein with kinase activity"),
            ("DNA binding", "a protein that binds DNA"),
            ("oxidoreductase activity", "a protein with oxidoreductase activity"),
        ],
    )
    def test_the_rule_produces_a_predicate(self, name, expected):
        assert class_phrase(name) == expected

    def test_overrides_win_over_the_rule(self):
        assert class_phrase("transporter activity") == "a transporter"
        assert "catalytic activity, acting on a protein" in PHRASE_OVERRIDES

    def test_plural_nouns_where_the_rule_would_say_the_singular(self):
        """"binds histone" and "binds lipid" read wrong; both are overridden."""
        assert class_phrase("histone binding") == "a protein that binds histones"
        assert class_phrase("lipid binding") == "a protein that binds lipids"

    def test_an_empty_name_gives_an_empty_phrase(self):
        assert class_phrase("") == ""
        assert class_phrase(None) == ""  # type: ignore[arg-type]

    def test_every_phrase_completes_the_arm_6_sentence(self, ontology):
        """What actually goes into the prompt, for every class the slim can give."""
        vocabulary = class_vocabulary(ontology, ["GO:1000", "GO:1100", "GO:1200"], aspect="F")
        for phrase in vocabulary.values():
            sentence = f"GENE_A7 is {phrase}."
            assert sentence.startswith("GENE_A7 is a") or sentence.startswith("GENE_A7 is an")
            assert not sentence.endswith(" .")
            assert "  " not in sentence

    def test_process_names_become_involvement_not_identity(self, ontology):
        """"is signaling" is wrong; "is a protein involved in signaling" is not."""
        vocabulary = class_vocabulary(ontology, ["GO:2000"], aspect="P")
        assert vocabulary["GO:2000"] == "a protein involved in signaling"

    def test_unknown_terms_are_left_out_of_the_vocabulary(self, ontology):
        assert class_vocabulary(ontology, ["GO:9999999"], aspect="F") == {}


def _by_aspect(f=None, p=None):
    out = {}
    if f:
        out["F"] = {g: frozenset(c) for g, c in f.items()}
    if p:
        out["P"] = {g: frozenset(c) for g, c in p.items()}
    return out


class TestClassAssignment:
    def test_picks_the_most_specific_adequately_populated_category(self, ontology):
        genes = {f"G{i}": {"GO:1000", "GO:1100"} for i in range(MIN_CLASS_GENES)}
        classes, report = coarse_classes(_by_aspect(f=genes), ontology)
        assert classes["G0"] == "a protein with kinase activity"
        assert report["n_backed_off_to_a_broader_class"] == 0

    def test_backs_off_when_the_specific_category_is_too_small(self, ontology):
        """One gene has a rare specific category; it gets the broad one, not nothing."""
        genes = {f"G{i}": {"GO:1000"} for i in range(MIN_CLASS_GENES)}
        genes["G0"] = frozenset({"GO:1000", "GO:1100"})
        classes, report = coarse_classes(_by_aspect(f=genes), ontology)
        assert classes["G0"] == "a protein with catalytic activity"
        assert report["n_backed_off_to_a_broader_class"] == 1
        assert report["n_genes_with_no_usable_class"] == 0

    def test_a_category_nobody_else_has_is_refused(self, ontology):
        """A class of one names the gene. Better no arm 6 than a identifying one."""
        classes, report = coarse_classes(_by_aspect(f={"G0": {"GO:1100"}}), ontology)
        assert classes == {}
        assert report["n_genes_with_no_usable_class"] == 1

    def test_class_size_counts_genes_holding_the_category(self, ontology):
        """Not genes assigned it: a broad category is assigned rarely and held widely.

        Sizing by assignment would reject the broadest categories and take arm 6 away
        from the genes whose annotation is coarsest.
        """
        genes = {f"G{i}": {"GO:1000", "GO:1100"} for i in range(MIN_CLASS_GENES)}
        _classes, report = coarse_classes(_by_aspect(f=genes), ontology)
        # Every gene is assigned the kinase class, yet the catalytic class is "big".
        assert report["class_sizes"]["catalytic activity"] == MIN_CLASS_GENES
        assert report["class_sizes"]["kinase activity"] == MIN_CLASS_GENES

    def test_function_is_preferred_over_process(self, ontology):
        n = MIN_CLASS_GENES
        f = {f"G{i}": {"GO:1200"} for i in range(n)}
        p = {f"G{i}": {"GO:2000"} for i in range(n)}
        classes, report = coarse_classes(_by_aspect(f=f, p=p), ontology)
        assert classes["G0"] == "a protein that binds DNA"
        assert report["aspect_counts"] == {"F": n, "P": 0}

    def test_process_is_the_fallback_when_there_is_no_function(self, ontology):
        n = MIN_CLASS_GENES
        f = {f"G{i}": {"GO:1200"} for i in range(n)}
        p = {f"X{i}": {"GO:2000"} for i in range(n)}
        classes, report = coarse_classes(_by_aspect(f=f, p=p), ontology)
        assert classes["X0"] == "a protein involved in signaling"
        assert report["aspect_counts"] == {"F": n, "P": n}

    def test_no_class_ever_names_a_gene(self, ontology):
        n = MIN_CLASS_GENES
        genes = {f"G{i}": {"GO:1000"} for i in range(n)}
        classes, _ = coarse_classes(_by_aspect(f=genes), ontology)
        for gene, phrase in classes.items():
            assert gene not in phrase

    def test_an_empty_input_gives_an_empty_result(self, ontology):
        classes, report = coarse_classes({}, ontology)
        assert classes == {}
        assert report["n_genes_with_class"] == 0
