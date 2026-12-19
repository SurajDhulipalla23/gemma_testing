"""Seeded gene pairings for arms 5a/5b and 9 (PROJECT_SPEC.md §3.1)."""

from __future__ import annotations

import random

import pytest

from litdepth.prompts.pairing import (
    Pairing,
    PairingError,
    build_pairing,
    neighbourhood_within,
)


@pytest.fixture
def balanced_genes():
    genes = [f"G{i:03d}" for i in range(120)]
    slim = {g: f"slim{i % 4}" for i, g in enumerate(genes)}
    families = {g: [f"fam{i % 10}"] for i, g in enumerate(genes)}
    return genes, slim, families


class TestNeighbourhood:
    def test_radius_zero_is_self_only(self):
        assert neighbourhood_within({"A": ["B"]}, "A", 0) == {"A"}

    def test_radius_one(self):
        assert neighbourhood_within({"A": ["B"], "B": ["A", "C"]}, "A", 1) == {"A", "B"}

    def test_radius_two_reaches_further(self):
        graph = {"A": ["B"], "B": ["A", "C"], "C": ["B"]}
        assert neighbourhood_within(graph, "A", 2) == {"A", "B", "C"}

    def test_isolated_node(self):
        assert neighbourhood_within({}, "A", 3) == {"A"}


class TestDistantPairing:
    def test_full_coverage_on_a_balanced_set(self, balanced_genes):
        genes, slim, _ = balanced_genes
        pairing = build_pairing(genes, kind="distant", go_slim=slim, seed=1)
        assert pairing.coverage == 1.0
        assert not pairing.unmatched

    def test_respects_the_go_slim_constraint(self, balanced_genes):
        genes, slim, _ = balanced_genes
        pairing = build_pairing(genes, kind="distant", go_slim=slim, seed=1)
        assert all(slim[a] != slim[b] for a, b in pairing.partners.items())

    def test_no_self_pairs(self, balanced_genes):
        genes, slim, _ = balanced_genes
        pairing = build_pairing(genes, kind="distant", go_slim=slim, seed=1)
        assert all(a != b for a, b in pairing.partners.items())

    def test_each_gene_is_used_as_a_target_at_most_once(self, balanced_genes):
        genes, slim, _ = balanced_genes
        pairing = build_pairing(genes, kind="distant", go_slim=slim, seed=1)
        values = list(pairing.partners.values())
        assert len(values) == len(set(values))

    def test_respects_string_distance(self):
        genes = [f"G{i:02d}" for i in range(40)]
        rng = random.Random(0)
        graph = {g: rng.sample(genes, 3) for g in genes}
        slim = {g: f"s{i % 5}" for i, g in enumerate(genes)}
        pairing = build_pairing(
            genes,
            kind="distant",
            go_slim=slim,
            string_graph=graph,
            min_string_distance=3,
            seed=2,
        )
        for a, b in pairing.partners.items():
            assert b not in neighbourhood_within(graph, a, 2)

    def test_is_deterministic_for_a_seed(self, balanced_genes):
        genes, slim, _ = balanced_genes
        a = build_pairing(genes, kind="distant", go_slim=slim, seed=5)
        b = build_pairing(genes, kind="distant", go_slim=slim, seed=5)
        assert a.partners == b.partners

    def test_different_seeds_give_different_pairings(self, balanced_genes):
        genes, slim, _ = balanced_genes
        a = build_pairing(genes, kind="distant", go_slim=slim, seed=5)
        b = build_pairing(genes, kind="distant", go_slim=slim, seed=6)
        assert a.partners != b.partners

    def test_genes_with_unknown_slim_are_paired_but_flagged(self):
        """An uncategorised gene stays eligible, and the pair says so.

        Excluding these is the superficially safe choice. Measured on the real universe
        it deletes most of the literature-thin stratum from arms 5a/5b, because having
        no GO annotation at all *is* what being literature-thin looks like. They are
        kept on the STRING constraint alone and recorded.
        """
        genes = ["A", "B", "C", "D"]
        pairing = build_pairing(genes, kind="distant", go_slim={"A": "x", "B": "y"}, seed=1)
        assert "C" in pairing.partners or "C" in set(pairing.partners.values())
        assert pairing.unverified, "an unverifiable pair must be recorded, not silent"
        for gene in pairing.unverified:
            assert pairing.unverified[gene] == ["different_go_slim_category"]
        # Only pairs touching an uncategorised gene are flagged, and C and D are the
        # uncategorised ones -- so every flag must involve one of them.
        for gene in pairing.unverified:
            assert gene in {"C", "D"} or pairing.partners[gene] in {"C", "D"}

    def test_unverified_category_can_be_switched_off(self):
        """The strict reading is still available, for the sensitivity analysis."""
        genes = ["A", "B", "C", "D"]
        pairing = build_pairing(
            genes,
            kind="distant",
            go_slim={"A": "x", "B": "y"},
            seed=1,
            allow_unverified_category=False,
        )
        assert set(pairing.partners) <= {"A", "B"}
        assert "C" in pairing.unmatched
        assert not pairing.unverified

    def test_categories_may_be_sets_and_must_be_disjoint(self):
        """A gene has several categories; "different" means sharing none of them."""
        genes = ["A", "B", "C"]
        slim = {"A": {"x", "y"}, "B": {"y", "z"}, "C": {"w"}}
        pairing = build_pairing(genes, kind="distant", go_slim=slim, seed=1)
        # A and B share category y, so they may never be paired with each other.
        assert pairing.partners.get("A") != "B"
        assert pairing.partners.get("B") != "A"
        assert not pairing.unverified

    def test_unverified_survives_a_round_trip(self, tmp_path):
        genes = ["A", "B", "C", "D"]
        pairing = build_pairing(genes, kind="distant", go_slim={"A": "x", "B": "y"}, seed=1)
        path = pairing.save(tmp_path / "p.json")
        from litdepth.prompts.pairing import Pairing

        assert Pairing.load(path).unverified == pairing.unverified

    def test_symmetric_mode_is_mutual(self, balanced_genes):
        genes, slim, _ = balanced_genes
        pairing = build_pairing(genes, kind="distant", go_slim=slim, seed=1, symmetric=True)
        assert pairing.is_symmetric()

    def test_infeasible_constraint_leaves_genes_unmatched(self):
        """A skewed category distribution bounds how many pairs can exist at all."""
        genes = ["A", "B", "C", "D", "E"]
        slim = {"A": "x", "B": "x", "C": "x", "D": "x", "E": "y"}
        pairing = build_pairing(genes, kind="distant", go_slim=slim, seed=1)
        # Only one gene is in category y, so at most two pairs are possible.
        assert len(pairing.partners) <= 2
        assert pairing.unmatched


class TestNearPairing:
    def test_shares_a_family_label(self, balanced_genes):
        genes, _, families = balanced_genes
        pairing = build_pairing(genes, kind="near", families=families, seed=1)
        for a, b in pairing.partners.items():
            assert set(families[a]) & set(families[b])

    def test_requires_families(self):
        with pytest.raises(PairingError, match="requires family labels"):
            build_pairing(["A", "B"], kind="near")

    def test_singleton_family_is_unmatched(self):
        pairing = build_pairing(
            ["A", "B", "C"],
            kind="near",
            families={"A": ["f1"], "B": ["f1"], "C": ["lonely"]},
            seed=1,
        )
        assert "C" in pairing.unmatched


class TestPairingObject:
    def test_require_raises_with_guidance(self, balanced_genes):
        genes, slim, _ = balanced_genes
        pairing = build_pairing(genes, kind="distant", go_slim=slim, seed=1)
        with pytest.raises(PairingError, match="must be dropped"):
            pairing.require("NOT_A_GENE")

    def test_round_trips_through_disk(self, tmp_path, balanced_genes):
        genes, slim, _ = balanced_genes
        pairing = build_pairing(genes, kind="distant", go_slim=slim, seed=1)
        path = pairing.save(tmp_path / "pairing.json")
        loaded = Pairing.load(path)
        assert loaded.partners == pairing.partners
        assert loaded.seed == pairing.seed
        assert loaded.kind == pairing.kind

    def test_rejects_too_few_genes(self):
        with pytest.raises(PairingError, match="at least 2 genes"):
            build_pairing(["A"], kind="distant")

    def test_rejects_unknown_kind(self):
        with pytest.raises(PairingError, match="unknown pairing kind"):
            build_pairing(["A", "B"], kind="sideways")

    def test_symbols_are_uppercased(self):
        pairing = build_pairing(
            ["tp53", "myc"], kind="distant", go_slim={"TP53": "a", "MYC": "b"}, seed=1
        )
        assert set(pairing.partners) <= {"TP53", "MYC"}
