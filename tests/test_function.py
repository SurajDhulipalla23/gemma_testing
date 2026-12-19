"""Gene function annotations for the arm inputs (``litdepth.strata.function``).

Three decisions in that module are the kind that look like details and change the
experiment, so each has a test that fails if it is reverted:

* **All evidence codes, not experimental ones.** Everywhere else the GAF is filtered to
  experimental evidence. Here that filter halves coverage and removes the
  literature-thin genes preferentially -- the stratum the slope is estimated over.
* **``NOT`` annotations are not function.** A negated annotation says the gene does *not*
  do this; counting it would put a gene in the one category it is documented to be
  outside of.
* **Broad terms are not families.** ``protein binding`` is annotated to over ten thousand
  genes, so admitting it as an arm-9 family label would make the "same-family partner" an
  arbitrary gene -- which is arm 5a.

The GAF rows and the ontologies here are invented; no gene data is read.
"""

from __future__ import annotations

import pytest

from litdepth.strata.function import (
    DEFAULT_MAX_LABEL_GENES,
    family_labels,
    most_specific,
    read_function_annotations,
    specific_mf_labels,
)
from litdepth.strata.obo import parse_obo
from tests.test_obo import write_obo


@pytest.fixture
def ontology(tmp_path):
    """root -> broad -> narrow, in molecular_function, plus a process branch."""
    return parse_obo(
        write_obo(
            tmp_path / "go.obo",
            [
                {"id": "GO:0003674", "name": "molecular_function", "namespace": "molecular_function"},
                {"id": "GO:0008150", "name": "biological_process", "namespace": "biological_process"},
                {
                    "id": "GO:1000",
                    "name": "catalytic activity",
                    "namespace": "molecular_function",
                    "is_a": "GO:0003674",
                },
                {
                    "id": "GO:1100",
                    "name": "kinase activity",
                    "namespace": "molecular_function",
                    "is_a": "GO:1000",
                },
                {
                    "id": "GO:2000",
                    "name": "signaling",
                    "namespace": "biological_process",
                    "is_a": "GO:0008150",
                },
            ],
        )
    )


SLIM = {"GO:0003674", "GO:0008150", "GO:1000", "GO:2000"}


def gaf(tmp_path, rows):
    """GAF 2.2 rows as (symbol, go_id, evidence, aspect, date, qualifier)."""
    from tests.test_strata import write_gaf

    path = tmp_path / "goa.gaf"
    write_gaf(path, rows)
    return path


class TestEvidenceCodes:
    def test_all_codes_are_read_by_default(self, tmp_path, ontology):
        """The default here is the opposite of the depth axes', deliberately."""
        path = gaf(
            tmp_path,
            [
                ("AAA", "GO:1100", "IEA", "F", "20200101", ""),
                ("BBB", "GO:1100", "IDA", "F", "20200101", ""),
            ],
        )
        ann = read_function_annotations(path, ontology, SLIM)
        assert set(ann.slim) == {"AAA", "BBB"}

    def test_restricting_to_experimental_drops_the_iea_only_genes(self, tmp_path, ontology):
        """What the module refuses to do by default, and why: AAA is the thin gene."""
        path = gaf(
            tmp_path,
            [
                ("AAA", "GO:1100", "IEA", "F", "20200101", ""),
                ("BBB", "GO:1100", "IDA", "F", "20200101", ""),
            ],
        )
        ann = read_function_annotations(
            path, ontology, SLIM, evidence_codes=["IDA", "IMP", "IPI", "IGI", "IEP", "EXP"]
        )
        assert set(ann.slim) == {"BBB"}


class TestNegation:
    def test_not_annotations_are_skipped_and_counted(self, tmp_path, ontology):
        path = gaf(
            tmp_path,
            [
                ("AAA", "GO:1100", "IDA", "F", "20200101", "NOT"),
                ("AAA", "GO:2000", "IDA", "P", "20200101", ""),
            ],
        )
        ann = read_function_annotations(path, ontology, SLIM)
        assert ann.n_negated_skipped == 1
        # Only the process annotation survives, so the gene is not a kinase.
        assert ann.slim["AAA"] == frozenset({"GO:2000"})


class TestSlimRollUp:
    def test_a_specific_term_rolls_up_to_its_slim_ancestor(self, tmp_path, ontology):
        path = gaf(tmp_path, [("AAA", "GO:1100", "IDA", "F", "20200101", "")])
        ann = read_function_annotations(path, ontology, SLIM)
        assert ann.slim["AAA"] == frozenset({"GO:1000"})

    def test_aspect_roots_are_excluded(self, tmp_path, ontology):
        """Every annotated gene reaches its root; a root is not a category."""
        path = gaf(tmp_path, [("AAA", "GO:1100", "IDA", "F", "20200101", "")])
        ann = read_function_annotations(path, ontology, SLIM)
        assert "GO:0003674" not in ann.slim["AAA"]

    def test_aspects_are_pooled_and_also_kept_apart(self, tmp_path, ontology):
        path = gaf(
            tmp_path,
            [
                ("AAA", "GO:1100", "IDA", "F", "20200101", ""),
                ("AAA", "GO:2000", "IDA", "P", "20200101", ""),
            ],
        )
        ann = read_function_annotations(path, ontology, SLIM)
        assert ann.slim["AAA"] == frozenset({"GO:1000", "GO:2000"})
        assert ann.slim_by_aspect["F"]["AAA"] == frozenset({"GO:1000"})
        assert ann.slim_by_aspect["P"]["AAA"] == frozenset({"GO:2000"})

    def test_a_term_outside_the_ontology_is_counted_not_crashed_on(self, tmp_path, ontology):
        path = gaf(tmp_path, [("AAA", "GO:9999999", "IDA", "F", "20200101", "")])
        ann = read_function_annotations(path, ontology, SLIM)
        assert ann.n_unknown_terms == 1
        assert "AAA" not in ann.slim

    def test_the_universe_filter_is_applied(self, tmp_path, ontology):
        path = gaf(
            tmp_path,
            [
                ("AAA", "GO:1100", "IDA", "F", "20200101", ""),
                ("ZZZ", "GO:1100", "IDA", "F", "20200101", ""),
            ],
        )
        ann = read_function_annotations(path, ontology, SLIM, universe=["AAA"])
        assert set(ann.slim) == {"AAA"}

    def test_coverage_is_over_the_universe_not_the_annotated(self, tmp_path, ontology):
        path = gaf(tmp_path, [("AAA", "GO:1100", "IDA", "F", "20200101", "")])
        ann = read_function_annotations(path, ontology, SLIM)
        assert ann.coverage(["AAA", "BBB", "CCC", "DDD"]) == 0.25
        assert ann.coverage([]) == 0.0

    def test_molecular_function_terms_are_kept_unreduced(self, tmp_path, ontology):
        """Arm 9's labels need the annotated term, not its slim ancestor."""
        path = gaf(tmp_path, [("AAA", "GO:1100", "IDA", "F", "20200101", "")])
        ann = read_function_annotations(path, ontology, SLIM)
        assert ann.mf_terms["AAA"] == frozenset({"GO:1100"})
        assert ann.mf_term_genes["GO:1100"] == 1


class TestFamilyLabels:
    def _annotations(self, tmp_path, ontology, n_sharing: int):
        rows = [(f"G{i}", "GO:1100", "IDA", "F", "20200101", "") for i in range(n_sharing)]
        return read_function_annotations(gaf(tmp_path, rows), ontology, SLIM)

    def test_a_term_held_by_one_gene_is_not_a_family(self, tmp_path, ontology):
        ann = self._annotations(tmp_path, ontology, 1)
        assert specific_mf_labels(ann) == {}

    def test_a_term_held_by_two_genes_is(self, tmp_path, ontology):
        ann = self._annotations(tmp_path, ontology, 2)
        assert set(specific_mf_labels(ann)) == {"G0", "G1"}

    def test_a_term_held_by_too_many_genes_is_a_vocabulary_word(self, tmp_path, ontology):
        """The protein-binding problem: a label everyone has is not a family."""
        ann = self._annotations(tmp_path, ontology, DEFAULT_MAX_LABEL_GENES + 1)
        assert specific_mf_labels(ann) == {}
        assert set(specific_mf_labels(ann, max_genes=DEFAULT_MAX_LABEL_GENES + 1))

    def test_hgnc_groups_are_namespaced_so_they_cannot_collide(self, tmp_path, ontology):
        ann = self._annotations(tmp_path, ontology, 2)
        labels = family_labels(ann, {"G0": ["Kinases"], "G1": ["Kinases"]})
        assert "HGNC:Kinases" in labels["G0"]
        assert "GO:1100" in labels["G0"]

    def test_a_one_gene_hgnc_group_is_dropped(self, tmp_path, ontology):
        ann = self._annotations(tmp_path, ontology, 2)
        labels = family_labels(ann, {"G0": ["Lonely"], "G1": ["Kinases", "Also"]})
        assert "HGNC:Lonely" not in labels.get("G0", frozenset())

    def test_gene_groups_alone_are_enough(self, tmp_path, ontology):
        ann = self._annotations(tmp_path, ontology, 1)
        labels = family_labels(ann, {"AAA": ["Kinases"], "BBB": ["Kinases"]})
        assert labels["AAA"] == frozenset({"HGNC:Kinases"})

    def test_blank_group_names_are_ignored(self, tmp_path, ontology):
        ann = self._annotations(tmp_path, ontology, 1)
        assert family_labels(ann, {"AAA": ["", "  "], "BBB": [""]}) == {}


class TestMostSpecific:
    def test_prefers_the_deepest_term(self, ontology):
        assert most_specific(["GO:1000", "GO:1100"], ontology) == "GO:1100"

    def test_ties_break_on_weight_then_id(self, ontology):
        # GO:1000 and GO:2000 are both depth 1.
        assert most_specific(["GO:1000", "GO:2000"], ontology, weights={"GO:2000": 5}) == "GO:2000"
        assert most_specific(["GO:1000", "GO:2000"], ontology) == "GO:2000"

    def test_unknown_terms_are_ignored(self, ontology):
        assert most_specific(["GO:9999999"], ontology) is None
        assert most_specific([], ontology) is None

    def test_is_deterministic_regardless_of_input_order(self, ontology):
        a = most_specific(["GO:1000", "GO:2000"], ontology)
        b = most_specific(["GO:2000", "GO:1000"], ontology)
        assert a == b
