"""The OBO reader (``litdepth.strata.obo``).

Two things in here are easy to get wrong and invisible once wrong:

* **Which edges count as "parent".** GO encodes ``part_of`` as a ``relationship:`` line,
  not as ``is_a``. Miss it and a term's ancestors are a subset of the truth, so it rolls
  up to fewer slim categories than it should -- and the pairing constraint it feeds
  becomes *looser*, silently, in the direction that admits bad pairs.
* **Obsolete terms.** ``go-basic`` detaches them from the graph, so keeping them makes
  isolated nodes that map to no category at all.

No gene data appears here; the ontologies are invented.
"""

from __future__ import annotations

import gzip

import pytest

from litdepth.strata.obo import (
    ASPECT_ROOTS,
    OboError,
    load_slim_ids,
    map_to_slim,
    parse_obo,
    slim_lookup,
)

HEADER = "format-version: 1.2\nontology: test\n\n"


def write_obo(path, terms, *, header=HEADER):
    """``terms`` is a list of dicts of OBO field -> value or list of values."""
    chunks = [header]
    for term in terms:
        lines = ["[Term]"]
        for key, value in term.items():
            for item in value if isinstance(value, list) else [value]:
                lines.append(f"{key}: {item}")
        chunks.append("\n".join(lines) + "\n")
    path.write_text("\n".join(chunks))
    return path


@pytest.fixture
def tiny(tmp_path):
    """root -> mid -> leaf by is_a, plus a part_of branch and an obsolete term."""
    return write_obo(
        tmp_path / "go.obo",
        [
            {"id": "GO:0003674", "name": "molecular_function", "namespace": "molecular_function"},
            {
                "id": "GO:0000100",
                "name": "catalytic activity",
                "namespace": "molecular_function",
                "is_a": "GO:0003674",
            },
            {
                "id": "GO:0000200",
                "name": "kinase activity",
                "namespace": "molecular_function",
                "is_a": "GO:0000100",
                "alt_id": "GO:0009999",
            },
            {
                "id": "GO:0000300",
                "name": "a component",
                "namespace": "cellular_component",
                "relationship": "part_of GO:0000100",
            },
            {
                "id": "GO:0000400",
                "name": "dead term",
                "namespace": "molecular_function",
                "is_obsolete": "true",
            },
        ],
    )


class TestParsing:
    def test_reads_terms_names_and_namespaces(self, tiny):
        onto = parse_obo(tiny)
        assert len(onto) == 4  # the obsolete one is dropped
        assert onto.name_of("GO:0000200") == "kinase activity"
        assert onto.terms["GO:0000200"].namespace == "molecular_function"

    def test_drops_obsolete_terms_by_default(self, tiny):
        assert "GO:0000400" not in parse_obo(tiny).terms
        assert "GO:0000400" in parse_obo(tiny, keep_obsolete=True).terms

    def test_alt_ids_resolve_to_the_primary(self, tiny):
        onto = parse_obo(tiny)
        assert onto.resolve("GO:0009999") == "GO:0000200"
        assert onto.name_of("GO:0009999") == "kinase activity"
        assert "GO:0009999" in onto

    def test_strips_trailing_comments_from_edges(self, tmp_path):
        path = tmp_path / "c.obo"
        path.write_text(
            HEADER
            + "[Term]\nid: GO:1\nname: a\n\n"
            + "[Term]\nid: GO:2\nname: b\nis_a: GO:1 ! a\n"
        )
        onto = parse_obo(path)
        assert onto.terms["GO:2"].parents == frozenset({"GO:1"})

    def test_an_html_error_page_is_rejected_with_an_explanation(self, tmp_path):
        path = tmp_path / "not.obo"
        path.write_text("<!DOCTYPE html><html><body>404</body></html>")
        with pytest.raises(OboError, match="no \\[Term\\] stanzas"):
            parse_obo(path)

    def test_reads_gzipped_files(self, tmp_path):
        path = tmp_path / "go.obo.gz"
        with gzip.open(path, "wt") as fh:
            fh.write(HEADER + "[Term]\nid: GO:1\nname: a\nnamespace: molecular_function\n")
        assert parse_obo(path).name_of("GO:1") == "a"

    def test_an_alias_never_shadows_a_real_term(self, tmp_path):
        """A term listing another live term as its alt_id must not hide it."""
        path = write_obo(
            tmp_path / "go.obo",
            [
                {"id": "GO:1", "name": "real"},
                {"id": "GO:2", "name": "other", "alt_id": "GO:1"},
            ],
        )
        onto = parse_obo(path)
        assert onto.resolve("GO:1") == "GO:1"
        assert onto.name_of("GO:1") == "real"


class TestAncestors:
    def test_walks_is_a_to_the_root(self, tiny):
        onto = parse_obo(tiny)
        assert onto.ancestors("GO:0000200") == frozenset(
            {"GO:0000200", "GO:0000100", "GO:0003674"}
        )

    def test_part_of_is_a_parent_edge_too(self, tiny):
        """The thing that is silently wrong if `relationship:` is ignored."""
        onto = parse_obo(tiny)
        assert "GO:0000100" in onto.ancestors("GO:0000300")

    def test_include_self_can_be_switched_off(self, tiny):
        onto = parse_obo(tiny)
        assert "GO:0000200" not in onto.ancestors("GO:0000200", include_self=False)

    def test_an_unknown_term_gives_nothing_rather_than_raising(self, tiny):
        """A GAF may cite a term a later ontology release retired."""
        assert parse_obo(tiny).ancestors("GO:9999999") == frozenset()

    def test_a_cycle_does_not_hang(self, tmp_path):
        path = write_obo(
            tmp_path / "go.obo",
            [
                {"id": "GO:1", "name": "a", "is_a": "GO:2"},
                {"id": "GO:2", "name": "b", "is_a": "GO:1"},
            ],
        )
        onto = parse_obo(path)
        assert onto.ancestors("GO:1") == frozenset({"GO:1", "GO:2"})
        assert onto.depth("GO:1") >= 0


class TestDepth:
    def test_depth_is_the_longest_path_to_a_root(self, tmp_path):
        """A term reachable by both a short and a long path is as deep as the long one.

        Shortest-path depth would flatten exactly the deep branches this ranks.
        """
        path = write_obo(
            tmp_path / "go.obo",
            [
                {"id": "GO:0", "name": "root"},
                {"id": "GO:1", "name": "a", "is_a": "GO:0"},
                {"id": "GO:2", "name": "b", "is_a": "GO:1"},
                {"id": "GO:3", "name": "c", "is_a": ["GO:0", "GO:2"]},
            ],
        )
        onto = parse_obo(path)
        assert onto.depth("GO:0") == 0
        assert onto.depth("GO:3") == 3

    def test_unknown_term_has_depth_minus_one(self, tiny):
        assert parse_obo(tiny).depth("GO:9999999") == -1


class TestSlim:
    def test_load_slim_ids_can_filter_by_namespace(self, tiny):
        assert load_slim_ids(tiny, namespace="cellular_component") == {"GO:0000300"}
        assert len(load_slim_ids(tiny)) == 5  # keeps obsolete: a slim is a list of ids

    def test_an_empty_namespace_is_an_error_not_an_empty_set(self, tiny):
        with pytest.raises(OboError, match="no terms in namespace"):
            load_slim_ids(tiny, namespace="biological_process")

    def test_map_to_slim_rolls_a_specific_term_up(self, tiny):
        onto = parse_obo(tiny)
        assert map_to_slim(["GO:0000200"], onto, {"GO:0000100"}) == {"GO:0000100"}

    def test_the_aspect_roots_are_excluded_by_default(self, tiny):
        """Every annotated gene reaches its aspect root, so a root is not a category."""
        onto = parse_obo(tiny)
        slim = {"GO:0003674", "GO:0000100"}
        assert map_to_slim(["GO:0000200"], onto, slim) == {"GO:0000100"}
        assert "GO:0003674" in ASPECT_ROOTS

    def test_slim_lookup_names_the_terms(self, tiny):
        onto = parse_obo(tiny)
        assert slim_lookup(onto, ["GO:0000100", "GO:9999999"]) == {
            "GO:0000100": "catalytic activity"
        }
