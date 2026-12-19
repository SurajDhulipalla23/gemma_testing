"""Strata table assembly, parsers and sanity checks (PROJECT_SPEC.md §4)."""

from __future__ import annotations

import gzip
import json

import numpy as np
import pytest

from litdepth.genes import GeneRegistry
from litdepth.strata import (
    StrataInputs,
    build_strata_table,
    first_experimental_annotation_year,
    load_common_essentials,
    load_entrez_symbol_map,
    load_kg_sentences,
    load_tdl,
    publication_counts,
    sanity_check_strata,
)
from litdepth.strata.build import DEPTH_AXIS_ORIENTATION
from litdepth.strata.depmap import gene_effect_scores, parse_depmap_gene_header
from litdepth.strata.descriptions import describe_sentences, load_wikicrow_index
from litdepth.strata.goa import go_slim_categories
from litdepth.strata.pharos import TDL_LEVELS, tdl_is_thin
from litdepth.strata.sources import SOURCES, source_path
from litdepth.strata.string_db import build_graph, load_string_aliases


def write_gaf(path, rows):
    """Minimal GAF 2.2 writer: 17 columns, '!' comments."""
    lines = ["!gaf-version: 2.2"]
    for symbol, go_id, evidence, aspect, date, qualifier in rows:
        cols = [""] * 17
        cols[0], cols[1], cols[2] = "UniProtKB", "P00000", symbol
        cols[3], cols[4], cols[5] = qualifier, go_id, "PMID:1"
        cols[6], cols[8] = evidence, aspect
        cols[12], cols[13] = "taxon:9606", date
        lines.append("\t".join(cols))
    path.write_text("\n".join(lines) + "\n")


class TestGOA:
    def test_takes_the_earliest_experimental_year(self, tmp_path):
        path = tmp_path / "goa.gaf"
        write_gaf(
            path,
            [
                ("TP53", "GO:1", "IDA", "F", "20100101", ""),
                ("TP53", "GO:2", "IMP", "P", "19900101", ""),
                ("MYC", "GO:3", "IPI", "F", "20050101", ""),
            ],
        )
        years = first_experimental_annotation_year(path)
        assert years == {"TP53": 1990, "MYC": 2005}

    def test_ignores_non_experimental_evidence(self, tmp_path):
        path = tmp_path / "goa.gaf"
        write_gaf(
            path,
            [
                ("TP53", "GO:1", "IEA", "F", "19800101", ""),
                ("TP53", "GO:2", "IDA", "F", "20000101", ""),
            ],
        )
        assert first_experimental_annotation_year(path)["TP53"] == 2000

    def test_high_throughput_excluded_by_default(self, tmp_path):
        path = tmp_path / "goa.gaf"
        write_gaf(path, [("X1", "GO:1", "HTP", "F", "20150101", "")])
        assert "X1" not in first_experimental_annotation_year(path)
        assert "X1" in first_experimental_annotation_year(path, include_high_throughput=True)

    def test_negated_annotations_count_by_default(self, tmp_path):
        path = tmp_path / "goa.gaf"
        write_gaf(path, [("X1", "GO:1", "IDA", "F", "19950101", "NOT")])
        assert first_experimental_annotation_year(path)["X1"] == 1995
        assert "X1" not in first_experimental_annotation_year(path, exclude_negated=True)

    def test_filters_by_taxon(self, tmp_path):
        path = tmp_path / "goa.gaf"
        write_gaf(path, [("X1", "GO:1", "IDA", "F", "19950101", "")])
        assert first_experimental_annotation_year(path, taxon="taxon:10090") == {}

    def test_skips_malformed_dates(self, tmp_path):
        path = tmp_path / "goa.gaf"
        write_gaf(path, [("X1", "GO:1", "IDA", "F", "notadate", "")])
        assert first_experimental_annotation_year(path) == {}

    def test_reads_gzip(self, tmp_path):
        plain = tmp_path / "goa.gaf"
        write_gaf(plain, [("TP53", "GO:1", "IDA", "F", "19900101", "")])
        gz = tmp_path / "goa.gaf.gz"
        gz.write_bytes(gzip.compress(plain.read_bytes()))
        assert first_experimental_annotation_year(gz)["TP53"] == 1990

    def test_go_slim_picks_a_single_category(self, tmp_path):
        path = tmp_path / "goa.gaf"
        write_gaf(
            path,
            [
                ("TP53", "GO:1", "IDA", "F", "19900101", ""),
                ("TP53", "GO:1", "IPI", "F", "19910101", ""),
                ("TP53", "GO:2", "IDA", "F", "19920101", ""),
            ],
        )
        assert go_slim_categories(path)["TP53"] == "GO:1"


class TestGene2PubMed:
    def test_counts_distinct_pmids(self, tmp_path):
        path = tmp_path / "g2p.tsv"
        path.write_text(
            "#tax_id\tGeneID\tPubMed_ID\n"
            "9606\t7157\t111\n9606\t7157\t111\n9606\t7157\t222\n9606\t4609\t333\n"
            "10090\t12345\t444\n"
        )
        counts = publication_counts(path, entrez_to_symbol={"7157": "TP53", "4609": "MYC"})
        assert counts == {"TP53": 2, "MYC": 1}

    def test_censoring_requires_a_pmid_year_map(self, tmp_path):
        path = tmp_path / "g2p.tsv"
        path.write_text("#tax_id\tGeneID\tPubMed_ID\n9606\t7157\t111\n")
        with pytest.raises(ValueError, match="requires pmid_years"):
            publication_counts(path, entrez_to_symbol={"7157": "TP53"}, censor_before_year=2000)

    def test_censoring_applies_the_cutoff(self, tmp_path):
        path = tmp_path / "g2p.tsv"
        path.write_text("#tax_id\tGeneID\tPubMed_ID\n9606\t7157\t111\n9606\t7157\t222\n")
        counts = publication_counts(
            path,
            entrez_to_symbol={"7157": "TP53"},
            censor_before_year=2000,
            pmid_years={"111": 1995, "222": 2005},
        )
        assert counts == {"TP53": 1}

    def test_entrez_symbol_map(self, tmp_path):
        path = tmp_path / "gene_info"
        path.write_text("#tax_id\tGeneID\tSymbol\n9606\t7157\tTP53\n10090\t1\tTrp53\n")
        assert load_entrez_symbol_map(path) == {"7157": "TP53"}


class TestPharos:
    def test_detects_columns_in_a_tsv(self, tmp_path):
        path = tmp_path / "pharos.tsv"
        path.write_text("Symbol\tTDL\nTP53\tTclin\nC1ORF1\tTdark\n")
        assert load_tdl(path) == {"TP53": "Tclin", "C1ORF1": "Tdark"}

    def test_accepts_csv_and_alternative_headers(self, tmp_path):
        path = tmp_path / "pharos.csv"
        path.write_text("sym,Target Development Level\nTP53,Tclin\n")
        assert load_tdl(path)["TP53"] == "Tclin"

    def test_accepts_graphql_json(self, tmp_path):
        path = tmp_path / "pharos.json"
        path.write_text(
            json.dumps({"data": {"targets": {"targets": [{"sym": "MYC", "tdl": "Tbio"}]}}})
        )
        assert load_tdl(path) == {"MYC": "Tbio"}

    def test_missing_columns_raise_with_guidance(self, tmp_path):
        path = tmp_path / "pharos.tsv"
        path.write_text("foo\tbar\n1\t2\n")
        with pytest.raises(ValueError, match="could not find symbol and TDL"):
            load_tdl(path)

    def test_tdark_is_thin_and_missing_is_none(self):
        assert tdl_is_thin("Tdark") is True
        assert tdl_is_thin("Tclin") is False
        assert tdl_is_thin(None) is None
        assert tdl_is_thin("nonsense") is None

    def test_levels_ordered_best_characterised_first(self):
        assert TDL_LEVELS[0] == "Tclin" and TDL_LEVELS[-1] == "Tdark"


class TestDepMap:
    def test_parses_gene_headers(self):
        assert parse_depmap_gene_header("TP53 (7157)") == ("TP53", "7157")
        assert parse_depmap_gene_header("TP53") == ("TP53", None)

    def test_common_essentials_skips_the_header(self, tmp_path):
        path = tmp_path / "ess.csv"
        path.write_text("Essentials\nTP53 (7157)\nMYC (4609)\n")
        assert load_common_essentials(path) == {"TP53", "MYC"}

    def test_empty_file_raises(self, tmp_path):
        path = tmp_path / "ess.csv"
        path.write_text("")
        with pytest.raises(ValueError, match="empty"):
            load_common_essentials(path)

    def test_gene_effect_means_across_lines(self, tmp_path):
        path = tmp_path / "effect.csv"
        path.write_text("ModelID,TP53 (7157),MYC (4609)\nACH-1,-1.0,-2.0\nACH-2,-3.0,NA\n")
        scores = gene_effect_scores(path)
        assert scores["TP53"] == pytest.approx(-2.0)
        assert scores["MYC"] == pytest.approx(-2.0)

    def test_gene_effect_restricted_to_cell_lines(self, tmp_path):
        path = tmp_path / "effect.csv"
        path.write_text("ModelID,TP53 (7157)\nACH-1,-1.0\nACH-2,-3.0\n")
        assert gene_effect_scores(path, cell_lines=["ACH-1"])["TP53"] == pytest.approx(-1.0)

    def test_unknown_genes_raise(self, tmp_path):
        path = tmp_path / "effect.csv"
        path.write_text("ModelID,TP53 (7157)\nACH-1,-1.0\n")
        with pytest.raises(ValueError, match="none of the requested genes"):
            gene_effect_scores(path, genes=["NOTAGENE"])


class TestString:
    def test_aliases_and_thresholded_graph(self, tmp_path):
        info = tmp_path / "info.txt"
        info.write_text(
            "string_protein_id\tpreferred_name\n9606.A\tTP53\n9606.B\tMYC\n9606.C\tKRAS\n"
        )
        links = tmp_path / "links.txt"
        links.write_text("protein1 protein2 combined_score\n9606.A 9606.B 900\n9606.A 9606.C 100\n")
        aliases = load_string_aliases(info)
        graph = build_graph(links, aliases=aliases, threshold=700)
        assert graph["TP53"] == {"MYC"}
        assert "KRAS" not in graph

    def test_restrict_to_drops_outside_edges(self, tmp_path):
        info = tmp_path / "info.txt"
        info.write_text("string_protein_id\tpreferred_name\n9606.A\tTP53\n9606.B\tMYC\n")
        links = tmp_path / "links.txt"
        links.write_text("protein1 protein2 combined_score\n9606.A 9606.B 900\n")
        graph = build_graph(
            links, aliases=load_string_aliases(info), threshold=700, restrict_to=["TP53"]
        )
        assert graph == {}

    def test_empty_alias_file_raises(self, tmp_path):
        info = tmp_path / "info.txt"
        info.write_text("string_protein_id\tpreferred_name\n")
        with pytest.raises(ValueError, match="parsed 0 STRING aliases"):
            load_string_aliases(info)


class TestDescriptions:
    def test_loads_a_flat_mapping(self, tmp_path):
        path = tmp_path / "kg.json"
        path.write_text(json.dumps({"TP53": "a sentence"}))
        assert load_kg_sentences(path) == {"TP53": "a sentence"}

    def test_loads_a_record_list(self, tmp_path):
        path = tmp_path / "kg.json"
        path.write_text(json.dumps([{"gene": "TP53", "sentence": "a sentence"}]))
        assert load_kg_sentences(path) == {"TP53": "a sentence"}

    def test_unparseable_shape_raises_rather_than_returning_empty(self, tmp_path):
        path = tmp_path / "kg.json"
        path.write_text(json.dumps({"TP53": 12345}))
        with pytest.raises(ValueError, match="could not parse"):
            load_kg_sentences(path)

    def test_genes_with_no_description_are_kept(self):
        stats = describe_sentences({"A": "one two three"}, universe=["A", "B"])
        by_symbol = {s.symbol: s for s in stats}
        assert by_symbol["A"].has_description and by_symbol["A"].n_tokens == 3
        assert not by_symbol["B"].has_description and by_symbol["B"].n_tokens == 0

    def test_uses_the_model_tokenizer_when_given(self):
        stats = describe_sentences({"A": "one two three"}, tokenize=lambda t: list(t))
        assert stats[0].tokenizer == "model"
        assert stats[0].n_tokens == len("one two three")

    def test_absent_wikicrow_returns_empty(self, tmp_path):
        assert load_wikicrow_index(tmp_path / "nope") == {}


class TestSources:
    def test_a_verified_source_carries_its_evidence(self):
        """Nothing is trusted on faith: `verified` must be substantiated, not asserted.

        This replaces an earlier test that required *every* source to be unverified,
        which encoded the state at design time rather than a property worth holding. The
        six automatable URLs plus kg_sentences were confirmed on 2026-12-15 (HEAD,
        following redirects, 200 with a plausible Content-Length), so the invariant that
        still matters is that a verified source says when it was checked and what size
        it was, and an unverified one makes no such claim.

        Note what `verified` does *not* mean: that the file parsed. Format is checked
        when a parser first reads it, not here.
        """
        for source in SOURCES.values():
            if source.verified:
                assert source.url, f"{source.key} is verified but has no URL"
                assert source.verified_on, f"{source.key} is verified but undated"
                assert source.size_bytes, f"{source.key} is verified but has no size"
            else:
                assert not source.verified_on, (
                    f"{source.key} is unverified but carries a verification date"
                )

    def test_sources_without_a_url_are_marked_manual(self):
        """A source with no URL has to tell the reader how to get it by hand."""
        for source in SOURCES.values():
            if source.url is None:
                assert source.manual, f"{source.key} has no URL but is not marked manual"

    def test_manual_sources_have_instructions(self):
        for source in SOURCES.values():
            if source.manual:
                assert source.notes, f"{source.key} is manual but has no notes"

    def test_source_path_uses_the_root(self):
        assert str(source_path("hgnc", "data/x")).endswith("hgnc_complete_set.txt")


class TestStrataTable:
    def test_left_join_keeps_genes_missing_from_an_axis(self):
        df = build_strata_table(
            StrataInputs(symbols=["A", "B"], pub_count={"A": 10}), primary_axis="log_pub_count"
        )
        assert len(df) == 2
        assert df.set_index("symbol").loc["B", "pub_count"] is None or np.isnan(
            float(df.set_index("symbol").loc["B", "log_pub_count"])
        )

    def test_literature_depth_is_the_primary_axis_oriented_deep_upward(self):
        """depth_year is thin-upward, so literature_depth must be its negation.

        Asserting ``== 1999`` here is what let the sign bug survive: it reads as
        "the column was copied", which is true of an inverted copy too.
        """
        df = build_strata_table(
            StrataInputs(symbols=["A"], first_annotation_year={"A": 1999}),
            primary_axis="depth_year",
        )
        assert df.loc[0, "depth_year"] == 1999
        assert df.loc[0, "literature_depth"] == -1999
        assert df.attrs["primary_axis"] == "depth_year"
        assert df.attrs["literature_depth_orientation"] == -1

    def test_unknown_primary_axis_rejected(self):
        with pytest.raises(ValueError, match="not a column"):
            build_strata_table(StrataInputs(symbols=["A"]), primary_axis="nope")

    def test_no_symbols_rejected(self):
        with pytest.raises(ValueError, match="no symbols"):
            build_strata_table(StrataInputs(symbols=[]))

    def test_wikicrow_is_null_when_unavailable(self):
        df = build_strata_table(StrataInputs(symbols=["A"]), primary_axis="depth_year")
        assert df.loc[0, "wikicrow_present"] is None

    def test_censored_columns_appear_when_requested(self):
        df = build_strata_table(
            StrataInputs(
                symbols=["A"], pub_count={"A": 5}, pub_count_censored={"A": 2}, censor_year=2015
            ),
            primary_axis="log_pub_count",
        )
        assert "pub_count_before_2015" in df.columns

    def test_tdark_flag_is_derived(self):
        df = build_strata_table(
            StrataInputs(symbols=["A", "B"], tdl={"A": "Tdark", "B": "Tclin"}),
            primary_axis="tdl_rank",
        )
        by_symbol = df.set_index("symbol")
        assert bool(by_symbol.loc["A", "is_tdark"]) is True
        assert bool(by_symbol.loc["B", "is_tdark"]) is False


class TestSanityChecks:
    def _frame(self, n=200, seed=0):
        rng = np.random.default_rng(seed)
        deep = ["TP53", "MYC", "EGFR", "KRAS"]
        orfs = [f"C{i}ORF{i}" for i in range(1, 31)]
        others = [f"GENE{i}" for i in range(n)]
        symbols = deep + orfs + others
        year, pubs, degree, tdl = {}, {}, {}, {}
        for s in symbols:
            if s in deep:
                y, p, d, t = (
                    rng.integers(1975, 1990),
                    rng.integers(5000, 20000),
                    rng.integers(300, 900),
                    "Tclin",
                )
            elif s in orfs:
                y, p, d, t = (
                    rng.integers(2012, 2022),
                    rng.integers(0, 3),
                    rng.integers(0, 4),
                    "Tdark",
                )
            else:
                y, p, d, t = (
                    rng.integers(1995, 2012),
                    rng.integers(20, 400),
                    rng.integers(5, 120),
                    "Tbio",
                )
            year[s], pubs[s], degree[s], tdl[s] = int(y), int(p), int(d), t
        # Sentence length is related to publication count but not a function of it;
        # making it monotone in pub_count would trip the collinearity check, correctly.
        sentences = {s: "x" * int(max(1, pubs[s] * 0.2 + rng.integers(0, 400))) for s in symbols}
        # Axis 5, with the real corpus's shape: deep genes get long articles, and a few
        # articles come back empty -- skewed towards the deep genes, as they are in the
        # release, because generation fails on the genes with the most to synthesise.
        wikicrow = {s: int(max(1, pubs[s] * 1.5 + rng.integers(0, 3000))) for s in symbols}
        empty = {"MYC", "GENE3"}
        wikicrow = {s: n for s, n in wikicrow.items() if s not in empty}
        return build_strata_table(
            StrataInputs(
                symbols=symbols,
                first_annotation_year=year,
                pub_count=pubs,
                string_degree=degree,
                tdl=tdl,
                kg_sentences=sentences,
                wikicrow_chars=wikicrow,
                wikicrow_empty=empty,
                wikicrow_available=True,
            ),
            primary_axis="depth_year",
        )

    def test_passes_on_a_realistic_table(self):
        assert sanity_check_strata(self._frame()).ok

    def test_orf_genes_are_thinner_than_deep_genes(self):
        checks = sanity_check_strata(self._frame()).spot_checks["_orf_vs_deep"]
        assert checks["orf_median_log_pub_count"] < checks["deep_median_log_pub_count"]

    def test_detects_a_misjoined_publication_axis(self):
        df = self._frame()
        # Invert the axis: ORF genes now look better studied than TP53.
        df["log_pub_count"] = -df["log_pub_count"]
        report = sanity_check_strata(df)
        assert not report.ok
        assert any("mis-joined" in w for w in report.warnings)

    def test_detects_near_collinear_axes(self):
        df = self._frame()
        df["log_pub_count"] = df["string_degree"].astype(float)
        report = sanity_check_strata(df)
        assert any("collinear" in w for w in report.warnings)

    def test_warns_on_low_coverage(self):
        df = self._frame()
        df.loc[df.index[10:], "depth_year"] = None
        assert any("covers only" in w for w in sanity_check_strata(df).warnings)

    def test_warns_when_a_spot_check_gene_is_absent(self):
        df = build_strata_table(
            StrataInputs(symbols=["A"], pub_count={"A": 1}), primary_axis="log_pub_count"
        )
        assert any("TP53" in w for w in sanity_check_strata(df).warnings)


class TestGeneRegistry:
    def test_resolves_aliases_to_canonical_symbols(self, registry):
        assert registry.canonical("P53") == "TP53"
        assert registry.canonical("c-Myc") == "MYC"

    def test_canonical_symbol_wins_over_someone_elses_alias(self):
        records = [
            {"symbol": "MAX", "name": "MYC associated factor X"},
            {"symbol": "OTHER", "name": "other", "alias_symbols": ["MAX"]},
        ]
        assert GeneRegistry.from_records(records).canonical("MAX") == "MAX"

    def test_identifiers_are_longest_first(self, registry):
        identifiers = registry["TP53"].identifiers()
        assert identifiers == sorted(identifiers, key=len, reverse=True)

    def test_unknown_symbol_resolves_to_none(self, registry):
        assert registry.resolve("NOPE") is None

    def test_round_trips_through_json(self, registry, tmp_path):
        path = registry.to_json(tmp_path / "genes.json")
        reloaded = GeneRegistry.from_json(path)
        assert reloaded.symbols == registry.symbols
        assert reloaded["TP53"].alias_symbols == registry["TP53"].alias_symbols

    def test_hgnc_parsing(self, tmp_path):
        path = tmp_path / "hgnc.txt"
        path.write_text(
            "hgnc_id\tsymbol\tname\talias_symbol\tprev_symbol\tlocus_group\n"
            "HGNC:11998\tTP53\ttumor protein p53\tP53|LFS1\tTRP53\tprotein-coding gene\n"
            "HGNC:1\tMIR1\tmicroRNA 1\t\t\tnon-coding RNA\n"
        )
        registry = GeneRegistry.from_hgnc(path)
        assert registry.canonical("LFS1") == "TP53"
        assert len(GeneRegistry.from_hgnc(path, protein_coding_only=True)) == 1

    def test_hgnc_requires_a_symbol_column(self, tmp_path):
        path = tmp_path / "hgnc.txt"
        path.write_text("foo\tbar\n1\t2\n")
        with pytest.raises(ValueError, match="missing required columns"):
            GeneRegistry.from_hgnc(path)


class TestDepthAxisOrientation:
    """The sign of the LDS depends entirely on these (PROJECT_SPEC.md 1.1).

    A steep positive LDS is the spec's definition of a literature retriever, so
    ``literature_depth`` has to rise with literature, whichever axis is primary.
    Two of the three candidate axes run the other way.
    """

    def test_every_orientation_is_plus_or_minus_one(self):
        assert set(DEPTH_AXIS_ORIENTATION.values()) <= {-1, 1}

    def test_the_thin_upward_axes_are_negated(self):
        # depth_year: a later first annotation means less literature.
        # tdl_rank: Tclin=0 (best characterised) .. Tdark=3 (least).
        assert DEPTH_AXIS_ORIENTATION["depth_year"] == -1
        assert DEPTH_AXIS_ORIENTATION["tdl_rank"] == -1

    def test_the_deep_upward_axes_are_not_negated(self):
        for axis in ("log_pub_count", "kg_sentence_chars", "string_degree"):
            assert DEPTH_AXIS_ORIENTATION[axis] == 1

    @pytest.mark.parametrize("primary", ["depth_year", "tdl_rank", "log_pub_count"])
    def test_a_deeper_gene_always_scores_higher(self, primary):
        """The invariant that matters, stated once per candidate primary axis."""
        thin, deep = {
            "depth_year": ({"first_annotation_year": {"A": 2020, "B": 1990}}, None),
            "tdl_rank": ({"tdl": {"A": "Tdark", "B": "Tclin"}}, None),
            "log_pub_count": ({"pub_count": {"A": 1, "B": 10_000}}, None),
        }[primary]
        df = build_strata_table(
            StrataInputs(symbols=["A", "B"], **thin), primary_axis=primary
        ).set_index("symbol")
        # A is the literature-thin gene in every case above; B is the deep one.
        assert df.loc["B", "literature_depth"] > df.loc["A", "literature_depth"]

    def test_an_axis_with_no_recorded_orientation_is_refused(self):
        """Better to fail than to guess a direction and invert the headline number."""
        inputs = StrataInputs(symbols=["A"], n_experimental_annotations={"A": 3})
        df = build_strata_table(inputs, primary_axis="n_experimental_annotations")
        assert df.loc[0, "literature_depth"] == 3

        saved = DEPTH_AXIS_ORIENTATION.pop("n_experimental_annotations")
        try:
            with pytest.raises(ValueError, match="no orientation recorded"):
                build_strata_table(inputs, primary_axis="n_experimental_annotations")
        finally:
            DEPTH_AXIS_ORIENTATION["n_experimental_annotations"] = saved


class TestUnavailableVersusEmpty:
    """A source nobody downloaded and a source that failed to parse both show 0%.

    Treating them alike is what made `make strata` exit non-zero on the known
    Pharos gap, which trains people to ignore the gate. They are separated.
    """

    @staticmethod
    def _table(n=40, **kwargs):
        symbols = [f"GENE{i}" for i in range(n)]
        return build_strata_table(
            StrataInputs(
                symbols=symbols,
                first_annotation_year={s: 2000 + i % 20 for i, s in enumerate(symbols)},
                pub_count={s: i for i, s in enumerate(symbols)},
                **kwargs,
            ),
            primary_axis="depth_year",
        )

    def test_an_unloaded_axis_is_unavailable_not_a_warning(self):
        report = sanity_check_strata(self._table(), loaded_axes={"depth_year", "log_pub_count"})
        assert "tdl_rank" in report.unavailable
        assert not any("tdl_rank" in w for w in report.warnings)
        # Not `report.ok`: the synthetic symbols trip the unrelated C#orf# spot-check
        # warning. The claim here is narrower -- no *coverage* warning for this axis.
        assert not any("covers only" in w or "parse failure" in w for w in report.warnings)
        assert not report.complete, "but the table is still not complete"

    def test_a_loaded_but_empty_axis_warns_as_a_parse_failure(self):
        """The case that must not be swallowed by the fix above."""
        report = sanity_check_strata(
            self._table(), loaded_axes={"depth_year", "log_pub_count", "tdl_rank"}
        )
        assert "tdl_rank" not in report.unavailable
        assert any("parse failure" in w and "tdl_rank" in w for w in report.warnings)
        assert not report.ok

    def test_default_treats_every_axis_as_loaded(self):
        """Conservative default: silence requires an explicit claim about sources."""
        report = sanity_check_strata(self._table())
        assert report.unavailable == []
        assert any("tdl_rank" in w for w in report.warnings)

    def test_a_partially_covered_axis_still_warns_on_coverage(self):
        symbols = [f"GENE{i}" for i in range(40)]
        df = build_strata_table(
            StrataInputs(
                symbols=symbols,
                first_annotation_year={s: 2000 for s in symbols[:4]},  # 10% coverage
                pub_count={s: i for i, s in enumerate(symbols)},
            ),
            primary_axis="depth_year",
        )
        report = sanity_check_strata(df, loaded_axes={"depth_year", "log_pub_count"})
        assert any("covers only" in w and "depth_year" in w for w in report.warnings)
        assert "depth_year" not in report.unavailable

    def test_report_serialises_both_fields(self):
        payload = sanity_check_strata(self._table(), loaded_axes={"depth_year"}).to_dict()
        assert "unavailable" in payload and "complete" in payload
        assert payload["complete"] is False


class TestDescriptionAvailabilityIsNotImputed:
    """No description is not a zero-length description (PROJECT_SPEC.md 4.1 axis 4)."""

    def test_absent_description_is_nan_not_zero(self):
        df = build_strata_table(
            StrataInputs(symbols=["HAS", "LACKS"], kg_sentences={"HAS": "abc"}),
            primary_axis="log_pub_count",
        ).set_index("symbol")
        assert df.loc["HAS", "kg_sentence_chars"] == 3
        assert np.isnan(df.loc["LACKS", "kg_sentence_chars"])
        assert bool(df.loc["HAS", "has_kg_sentence"]) is True
        assert bool(df.loc["LACKS", "has_kg_sentence"]) is False

    def test_an_empty_description_is_zero_length_not_absent(self):
        """The distinction the NaN exists to preserve, from the other side."""
        df = build_strata_table(
            StrataInputs(symbols=["EMPTY"], kg_sentences={"EMPTY": ""}),
            primary_axis="log_pub_count",
        ).set_index("symbol")
        assert df.loc["EMPTY", "kg_sentence_chars"] == 0
        assert bool(df.loc["EMPTY", "has_kg_sentence"]) is True

    def test_coverage_now_reflects_availability(self):
        """Previously 100%: len("") == 0 is a number, so notna() was always true."""
        symbols = [f"G{i}" for i in range(10)]
        df = build_strata_table(
            StrataInputs(
                symbols=symbols,
                kg_sentences={s: "abc" for s in symbols[:6]},
                pub_count={s: i for i, s in enumerate(symbols)},
                first_annotation_year={s: 2000 + i for i, s in enumerate(symbols)},
            ),
            primary_axis="depth_year",
        )
        report = sanity_check_strata(df, loaded_axes={"depth_year", "log_pub_count"})
        assert report.coverage["kg_sentence_chars"] == 0.6
