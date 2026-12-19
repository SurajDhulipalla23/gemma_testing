"""All ten arms render, end to end, from inputs built by the real code path.

This is the test that would have failed for the whole life of the project before the arm
inputs existed. ``tests/test_arms.py`` checks each arm's construction given its inputs;
nothing checked that the inputs could be produced, and in fact nothing produced them --
the pairings and classes lived only inside ``litdepth demo``, over synthetic genes, with
every coarse class hardcoded. Gate 1a honestly recorded five of the ten arms as never
built.

So this file builds the inputs the way ``scripts/build_arm_inputs.py`` does -- GAF and
ontology to slim categories, categories and a STRING graph to a distant pairing, family
labels to a near pairing, categories to class phrases -- and then renders all ten arms
for every gene and checks each arm's own invariant.

Fixtures are invented: a six-gene ontology and six made-up sentences. No gene data is
read, and arm 7's paraphrases are written by hand rather than generated.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from litdepth.genes import GeneRecord, GeneRegistry
from litdepth.prompts.arms import ARM_IDS, ArmBuilder, ArmError, PerturbationSpec
from litdepth.prompts.classes import coarse_classes
from litdepth.prompts.pairing import build_pairing
from litdepth.strata.function import family_labels, read_function_annotations
from litdepth.strata.obo import parse_obo
from tests.test_obo import write_obo
from tests.test_strata import write_gaf

REPO_ROOT = Path(__file__).resolve().parents[1]

GENES = ["AAA1", "BBB2", "CCC3", "DDD4", "EEE5", "FFF6"]

# Invented sentences, each naming its own gene, as the real corpus does.
SENTENCES = {
    "AAA1": "AAA1 speeds up a reaction inside the cell.",
    "BBB2": "BBB2 speeds up a different reaction in the cytosol.",
    "CCC3": "CCC3 attaches to the double helix near a promoter.",
    "DDD4": "DDD4 attaches to the double helix at 3 sites.",
    "EEE5": "EEE5 passes a message from the surface inward.",
    "FFF6": "FFF6 passes a similar message to the nucleus.",
}

PARAPHRASES = {
    "AAA1": "A reaction in the cell is accelerated by AAA1.",
    "BBB2": "In the cytosol, a different reaction is accelerated by BBB2.",
    "CCC3": "Close to a promoter, CCC3 binds the double helix.",
    "DDD4": "At 3 sites, DDD4 binds the double helix.",
    "EEE5": "A message is relayed inward from the surface by EEE5.",
    "FFF6": "A similar message is relayed to the nucleus by FFF6.",
}

# Two genes per category, so every category clears a size floor of two, and the pairs
# that must be distant (a catalytic gene vs a binding gene) exist.
CATEGORIES = {
    "AAA1": "GO:1000",
    "BBB2": "GO:1000",
    "CCC3": "GO:1200",
    "DDD4": "GO:1200",
    "EEE5": "GO:2000",
    "FFF6": "GO:2000",
}
SLIM = {"GO:0003674", "GO:0008150", "GO:1000", "GO:1200", "GO:2000"}


def _load_gate_script():
    spec = importlib.util.spec_from_file_location(
        "verify_phase0_cpu", REPO_ROOT / "scripts" / "verify_phase0_cpu.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def registry():
    return GeneRegistry(
        [
            GeneRecord(symbol=g, name=f"{g} protein", locus_group="protein-coding gene")
            for g in GENES
        ]
    )


@pytest.fixture
def ontology(tmp_path):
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
                    "id": "GO:1200",
                    "name": "DNA binding",
                    "namespace": "molecular_function",
                    "is_a": "GO:0003674",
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


@pytest.fixture
def annotations(tmp_path, ontology):
    """The GAF -> slim pipeline, run for real over the invented annotations."""
    gaf = tmp_path / "goa.gaf"
    write_gaf(
        gaf,
        [(gene, term, "IEA", "F" if term != "GO:2000" else "P", "20200101", "")
         for gene, term in CATEGORIES.items()],
    )
    return read_function_annotations(gaf, ontology, SLIM, universe=GENES)


@pytest.fixture
def inputs(annotations, ontology):
    """Everything arms 5a, 5b, 6 and 9 need, built the way the script builds it."""
    # A STRING graph where the two genes of a category are neighbours, so the distance
    # constraint and the category constraint agree about who is close.
    graph = {
        "AAA1": {"BBB2"},
        "BBB2": {"AAA1"},
        "CCC3": {"DDD4"},
        "DDD4": {"CCC3"},
        "EEE5": {"FFF6"},
        "FFF6": {"EEE5"},
    }
    distant = build_pairing(
        GENES, kind="distant", seed=1, go_slim=annotations.slim, string_graph=graph
    )
    families = family_labels(
        annotations,
        {"AAA1": ["Enzymes"], "BBB2": ["Enzymes"], "CCC3": ["Binders"], "DDD4": ["Binders"],
         "EEE5": ["Relays"], "FFF6": ["Relays"]},
    )
    near = build_pairing(GENES, kind="near", seed=1, families=families)
    classes, _report = coarse_classes(annotations.slim_by_aspect, ontology, min_class_genes=2)
    return distant, near, classes


class TestTheInputsThemselves:
    def test_every_gene_gets_a_distant_partner(self, inputs):
        distant, _near, _classes = inputs
        assert set(distant.partners) == set(GENES)
        assert not distant.unverified, "every gene here has a category, so nothing is unverified"

    def test_a_distant_partner_shares_no_category(self, inputs, annotations):
        distant, _near, _classes = inputs
        for gene, partner in distant.partners.items():
            assert annotations.slim[gene].isdisjoint(annotations.slim[partner])

    def test_a_near_partner_shares_a_family(self, inputs):
        _distant, near, _classes = inputs
        for gene, partner in near.partners.items():
            assert partner != gene
            # Same category means same family here, by construction of the fixture.
            assert CATEGORIES[gene] == CATEGORIES[partner]

    def test_every_gene_gets_a_class(self, inputs):
        _distant, _near, classes = inputs
        assert set(classes) == set(GENES)


class TestAllTenArmsRender:
    def _builder(self, registry, inputs, *, with_paraphrases=True):
        distant, near, classes = inputs
        return ArmBuilder(
            registry=registry,
            sentences=SENTENCES,
            distant_pairing=distant,
            near_pairing=near,
            coarse_classes=classes,
            paraphrases=PARAPHRASES if with_paraphrases else None,
        )

    def test_all_ten_arms_build_for_every_gene(self, registry, inputs):
        builder = self._builder(registry, inputs)
        for gene in GENES:
            rendered = builder.build_all(PerturbationSpec(gene=gene, kg_sentence=SENTENCES[gene]))
            assert set(rendered) == set(ARM_IDS), f"{gene} is missing an arm"
            for arm_id, arm in rendered.items():
                assert arm.perturbation_text, f"arm {arm_id} rendered empty for {gene}"
                assert arm.ok, f"arm {arm_id} broke its invariant for {gene}: {arm.invariants}"

    def test_the_four_new_arms_are_the_ones_that_needed_inputs(self, registry, inputs):
        builder = self._builder(registry, inputs)
        gene = "AAA1"
        pert = PerturbationSpec(gene=gene, kg_sentence=SENTENCES[gene])
        for arm_id in ("5a", "5b", "9"):
            assert builder.build(arm_id, pert).partner_gene, f"arm {arm_id} recorded no partner"
        assert "catalytic" in builder.build("6", pert).perturbation_text

    def test_arm_7_refuses_without_a_paraphrase(self, registry, inputs):
        """The honest failure: no paraphrase means no arm 7, not a silent arm 1."""
        builder = self._builder(registry, inputs, with_paraphrases=False)
        with pytest.raises(ArmError):
            builder.build("7", PerturbationSpec(gene="AAA1", kg_sentence=SENTENCES["AAA1"]))

    def test_arm_6_does_not_name_the_gene(self, registry, inputs):
        builder = self._builder(registry, inputs)
        for gene in GENES:
            text = builder.build("6", PerturbationSpec(gene=gene, kg_sentence=SENTENCES[gene]))
            assert gene not in text.perturbation_text


class TestGateLoader:
    """``scripts/verify_phase0_cpu.py`` reads the inputs off disk; absent is absent."""

    def test_missing_directory_yields_nothing_and_says_so(self, tmp_path):
        gate = _load_gate_script()
        extras, found = gate._load_arm_inputs(tmp_path / "nope")
        assert extras == {}
        assert found == {
            "distant_pairing": False,
            "near_pairing": False,
            "coarse_classes": False,
            "paraphrases": False,
        }

    def test_a_missing_pairing_is_never_replaced_by_an_empty_one(self, tmp_path, inputs):
        """An empty pairing would let arms 5a/5b/9 render against a pairing of nobody."""
        gate = _load_gate_script()
        distant, _near, _classes = inputs
        distant.save(tmp_path / "distant_pairing.json")
        extras, found = gate._load_arm_inputs(tmp_path)
        assert "distant_pairing" in extras
        assert "near_pairing" not in extras
        assert found["near_pairing"] is False

    def test_what_is_present_round_trips(self, tmp_path, inputs):
        gate = _load_gate_script()
        distant, near, classes = inputs
        distant.save(tmp_path / "distant_pairing.json")
        near.save(tmp_path / "near_pairing.json")
        import json

        (tmp_path / "coarse_classes.json").write_text(json.dumps(classes))
        extras, found = gate._load_arm_inputs(tmp_path)
        assert all(found[k] for k in ("distant_pairing", "near_pairing", "coarse_classes"))
        assert extras["distant_pairing"].partners == distant.partners
        assert extras["coarse_classes"] == classes
