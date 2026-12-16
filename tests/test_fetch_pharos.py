"""Tests for scripts/fetch_pharos.py -- the UniProt -> HGNC-symbol TDL join.

TDL is the headline stratum, so the failure that matters is a table that is short
but looks complete. Pharos rows arrive ordered by TDL, so any truncation is biased
toward Tdark rather than random, which would move the headline figure in the exact
direction the project is testing for. These tests pin the join, the conflict
handling and the drift check.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "fetch_pharos", REPO_ROOT / "scripts" / "fetch_pharos.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch_pharos = _load_script()

HGNC_HEADER = "hgnc_id\tsymbol\tstatus\tlocus_group\tuniprot_ids\n"


def write_hgnc(path: Path, rows):
    path.write_text(HGNC_HEADER + "".join("\t".join(r) + "\n" for r in rows))
    return path


def write_mapping(path: Path, rows):
    path.write_text(
        "UniProt_accession\tPharos_target\tTDL\n" + "".join(f"{a}\t{a}\t{t}\n" for a, t in rows)
    )
    return path


class TestAccessionToSymbol:
    def test_pipe_separated_accessions_all_map(self, tmp_path):
        hgnc = write_hgnc(
            tmp_path / "h.tsv",
            [("HGNC:1", "TP53", "Approved", "protein-coding gene", "P04637|Q9ABC1")],
        )
        mapping = fetch_pharos.load_accession_to_symbol(hgnc)
        assert mapping == {"P04637": "TP53", "Q9ABC1": "TP53"}

    def test_withdrawn_and_non_coding_genes_are_excluded(self, tmp_path):
        hgnc = write_hgnc(
            tmp_path / "h.tsv",
            [
                ("HGNC:1", "GOOD", "Approved", "protein-coding gene", "P1"),
                ("HGNC:2", "GONE", "Entry Withdrawn", "protein-coding gene", "P2"),
                ("HGNC:3", "RNA1", "Approved", "non-coding RNA", "P3"),
            ],
        )
        assert fetch_pharos.load_accession_to_symbol(hgnc) == {"P1": "GOOD"}

    def test_all_loci_keeps_non_coding_genes(self, tmp_path):
        hgnc = write_hgnc(
            tmp_path / "h.tsv",
            [("HGNC:3", "RNA1", "Approved", "non-coding RNA", "P3")],
        )
        out = fetch_pharos.load_accession_to_symbol(hgnc, protein_coding_only=False)
        assert out == {"P3": "RNA1"}


class TestJoin:
    def test_joins_accessions_to_symbols(self, tmp_path):
        mapping = write_mapping(tmp_path / "m.tsv", [("P1", "Tclin"), ("P2", "Tdark")])
        out, stats = fetch_pharos.join_tdl(mapping, {"P1": "A", "P2": "B"})
        assert out == {"A": "Tclin", "B": "Tdark"}
        assert stats["rows"] == 2

    def test_unmapped_accessions_are_counted_not_guessed(self, tmp_path):
        mapping = write_mapping(tmp_path / "m.tsv", [("P1", "Tclin"), ("UNKNOWN", "Tdark")])
        out, stats = fetch_pharos.join_tdl(mapping, {"P1": "A"})
        assert out == {"A": "Tclin"}
        assert stats["unmapped_accession"] == 1

    def test_an_unrecognised_tdl_is_rejected(self, tmp_path):
        """A format change upstream must not become a silent stratum value."""
        mapping = write_mapping(tmp_path / "m.tsv", [("P1", "Tbogus"), ("P2", "Tbio")])
        out, stats = fetch_pharos.join_tdl(mapping, {"P1": "A", "P2": "B"})
        assert out == {"B": "Tbio"}
        assert stats["bad_tdl"] == 1

    def test_conflicting_tdls_for_one_symbol_keep_the_first_and_are_counted(self, tmp_path):
        mapping = write_mapping(tmp_path / "m.tsv", [("P1", "Tclin"), ("P2", "Tdark")])
        out, stats = fetch_pharos.join_tdl(mapping, {"P1": "SAME", "P2": "SAME"})
        assert out == {"SAME": "Tclin"}
        assert stats["symbol_conflict"] == 1

    def test_a_changed_upstream_header_fails_loudly(self, tmp_path):
        bad = tmp_path / "m.tsv"
        bad.write_text("accession\tlevel\nP1\tTclin\n")
        with pytest.raises(SystemExit, match="missing column"):
            fetch_pharos.join_tdl(bad, {"P1": "A"})


class TestOutput:
    def test_the_loader_accepts_what_this_script_writes(self, tmp_path):
        from litdepth.strata.pharos import load_tdl

        path = tmp_path / "pharos_targets.tsv"
        fetch_pharos.write_tsv({"TP53": "Tbio", "ABC1": "Tdark"}, path)
        assert path.read_text().splitlines()[0] == "symbol\ttdl"
        assert load_tdl(path) == {"TP53": "Tbio", "ABC1": "Tdark"}

    def test_rows_are_sorted_so_reruns_diff_cleanly(self, tmp_path):
        path = tmp_path / "p.tsv"
        fetch_pharos.write_tsv({"ZZZ": "Tbio", "AAA": "Tdark"}, path)
        names = [line.split("\t")[0] for line in path.read_text().splitlines()[1:]]
        assert names == sorted(names)

    def test_missing_inputs_exit_nonzero_without_writing(self, tmp_path, capsys):
        out = tmp_path / "nope.tsv"
        assert fetch_pharos.main(["--root", str(tmp_path), "--out", str(out)]) == 1
        assert not out.exists()
        assert "fetch-sources" in capsys.readouterr().err


class TestPinnedRelease:
    def test_pinned_counts_sum_to_the_full_target_universe(self):
        """20,412 is the target count Pharos itself reports; a short file is detectable."""
        assert sum(fetch_pharos.PINNED_COUNTS.values()) == 20412

    def test_every_pinned_level_is_a_valid_tdl(self):
        assert set(fetch_pharos.PINNED_COUNTS) == set(fetch_pharos.VALID_TDL)


class TestEndToEnd:
    def test_main_joins_and_reports(self, tmp_path, capsys):
        write_hgnc(
            tmp_path / "hgnc_complete_set.txt",
            [
                ("HGNC:1", "TP53", "Approved", "protein-coding gene", "P04637"),
                ("HGNC:2", "DARKG", "Approved", "protein-coding gene", "Q11111"),
            ],
        )
        write_mapping(
            tmp_path / "PharosTCRD_UniProt_Mapping.tsv",
            [("P04637", "Tclin"), ("Q11111", "Tdark"), ("NOPE", "Tbio")],
        )
        out = tmp_path / "pharos_targets.tsv"
        assert fetch_pharos.main(["--root", str(tmp_path), "--out", str(out)]) == 0
        body = out.read_text()
        assert "TP53\tTclin" in body and "DARKG\tTdark" in body
        captured = capsys.readouterr().out
        assert "2 symbol -> TDL" in captured
        assert "no protein-coding HGNC gene 1" in captured
