"""Axis 5: the WikiCrow reference corpus.

WikiCrow is the one literature-depth axis that measures what the model was *shown*
rather than what exists: the CellGemma technical report lists it as 10% of the
pretraining mixture. Two things about it are easy to get wrong and expensive to get
wrong, so both are pinned here by tests that fail on the planted fault rather than
merely passing on clean input:

1. **Length is characters, not bytes.** ``Path.stat().st_size`` is the obvious
   implementation and is wrong wherever an article carries a non-ASCII character.
2. **A zero-length article is absent, not short.** 672 of the 19,249 articles in the
   release are empty, and MYC is among them, so they are generation failures rather
   than thin genes. Coding them as length 0 would enter one of the best-studied genes
   in biology into the regression as maximally literature-thin.

No gene article text appears in this file; the fixtures are synthetic.
"""

from __future__ import annotations

import json

import pytest

from litdepth.strata.build import DEPTH_AXIS_ORIENTATION, build_strata_table, sanity_check_strata
from litdepth.strata.descriptions import (
    WIKICROW_MIN_CHARS,
    load_wikicrow_empty,
    load_wikicrow_index,
)
from litdepth.strata.sources import SOURCES

pd = pytest.importorskip("pandas")


def _corpus(tmp_path, articles: dict[str, str]):
    root = tmp_path / "wikicrow2"
    root.mkdir()
    for symbol, text in articles.items():
        (root / f"{symbol}.txt").write_text(text, encoding="utf-8")
    return root


def _index(tmp_path, rows: list[tuple[str, int]], *, header: str = "symbol\tn_chars\tn_bytes\tmd5"):
    path = tmp_path / "wikicrow2_index.tsv"
    lines = [header]
    for symbol, n_chars in rows:
        lines.append(f"{symbol}\t{n_chars}\t{n_chars}\tdeadbeef")
    path.write_text("\n".join(lines) + "\n")
    return path


class TestLengthIsCharactersNotBytes:
    def test_corpus_counts_characters_for_non_ascii(self, tmp_path):
        # 40 characters, 50 bytes in UTF-8. st_size would say 50.
        text = "Café" * 10
        assert len(text) == 40
        assert len(text.encode("utf-8")) == 50
        root = _corpus(tmp_path, {"GENEA": text})
        assert load_wikicrow_index(root) == {"GENEA": 40}

    def test_corpus_counts_characters_for_ascii(self, tmp_path):
        root = _corpus(tmp_path, {"GENEA": "x" * 123})
        assert load_wikicrow_index(root) == {"GENEA": 123}


class TestEmptyArticlesAreAbsent:
    def test_zero_length_article_is_omitted(self, tmp_path):
        root = _corpus(tmp_path, {"DEEP": "x" * 500, "EMPTY": ""})
        index = load_wikicrow_index(root)
        assert index == {"DEEP": 500}
        assert "EMPTY" not in index

    def test_one_character_article_is_kept(self, tmp_path):
        # The threshold excludes empty, not short: a genuinely short article is signal.
        root = _corpus(tmp_path, {"TINY": "x"})
        assert load_wikicrow_index(root) == {"TINY": 1}
        assert WIKICROW_MIN_CHARS == 1

    def test_empty_article_reads_as_not_present_in_the_table(self, tmp_path):
        """The MYC case: present in the bucket, empty, and so null in the table.

        A zero here rather than a null is the failure this guards. ``literature_depth``
        is deep-upward, so a zero-length description is the thinnest possible value,
        and the genes it would be wrong about are the best-studied ones.
        """
        root = _corpus(tmp_path, {"DEEP": "x" * 500, "EMPTY": ""})
        index = load_wikicrow_index(root)
        df = build_strata_table(
            StrataInputsFactory(symbols=["DEEP", "EMPTY"], wikicrow_chars=index),
            primary_axis="depth_year",
        ).set_index("symbol")
        assert bool(df.loc["DEEP", "wikicrow_present"]) is True
        assert bool(df.loc["EMPTY", "wikicrow_present"]) is False
        assert df.loc["DEEP", "wikicrow_chars"] == 500
        assert pd.isna(df.loc["EMPTY", "wikicrow_chars"])


class TestEmptyIsNotAbsent:
    """The three states must stay apart.

    Measured on the real release: the 672 empty articles are *deeper* than average
    (median log1p PMIDs 4.41 against 4.03, p=7.8e-10), because generation failed on the
    genes with the most literature to synthesise. The 206 genes with no object at all
    run the other way and are genuinely thin. Pooling them, or reading either as a short
    article, would point the axis at the wrong genes.
    """

    def test_empty_set_is_read_from_the_corpus(self, tmp_path):
        root = _corpus(tmp_path, {"DEEP": "x" * 500, "MYCLIKE": ""})
        assert load_wikicrow_empty(root) == {"MYCLIKE"}

    def test_empty_set_is_read_from_the_index(self, tmp_path):
        path = _index(tmp_path, [("DEEP", 500), ("MYCLIKE", 0)])
        assert load_wikicrow_empty(path) == {"MYCLIKE"}
        assert load_wikicrow_index(path) == {"DEEP": 500}

    def test_index_round_trips_the_three_states(self, tmp_path):
        """An index that drops empty rows cannot distinguish empty from absent."""
        path = _index(tmp_path, [("DEEP", 500), ("MYCLIKE", 0)])
        df = build_strata_table(
            StrataInputsFactory(
                symbols=["DEEP", "MYCLIKE", "NEVERSEEN"],
                wikicrow_chars=load_wikicrow_index(path),
                wikicrow_empty=load_wikicrow_empty(path),
            ),
            primary_axis="depth_year",
        ).set_index("symbol")
        assert df.loc["DEEP", "wikicrow_status"] == "article"
        assert df.loc["MYCLIKE", "wikicrow_status"] == "empty"
        assert df.loc["NEVERSEEN", "wikicrow_status"] == "absent"
        # All three agree on length: only the status column tells them apart.
        assert df.loc["DEEP", "wikicrow_chars"] == 500
        assert pd.isna(df.loc["MYCLIKE", "wikicrow_chars"])
        assert pd.isna(df.loc["NEVERSEEN", "wikicrow_chars"])

    def test_status_is_null_when_the_corpus_is_unavailable(self):
        df = build_strata_table(StrataInputsFactory(symbols=["A"]), primary_axis="depth_year")
        assert df.loc[0, "wikicrow_status"] is None


class TestIndexTable:
    def test_reads_the_derived_index(self, tmp_path):
        path = _index(tmp_path, [("TP53", 13200), ("C10ORF105", 758)])
        assert load_wikicrow_index(path) == {"TP53": 13200, "C10ORF105": 758}

    def test_index_without_lengths_is_rejected(self, tmp_path):
        path = _index(tmp_path, [], header="symbol")
        with pytest.raises(ValueError, match="no 'n_chars' column"):
            load_wikicrow_index(path)

    def test_index_without_symbols_is_rejected(self, tmp_path):
        path = _index(tmp_path, [], header="gene\tn_chars")
        with pytest.raises(ValueError, match="no 'symbol' column"):
            load_wikicrow_index(path)

    def test_index_omits_empty_rows(self, tmp_path):
        path = _index(tmp_path, [("DEEP", 500), ("EMPTY", 0)])
        assert load_wikicrow_index(path) == {"DEEP": 500}

    def test_json_mapping_of_text(self, tmp_path):
        path = tmp_path / "wikicrow.json"
        path.write_text(json.dumps({"geneа": "", "GENEB": "x" * 7}))
        assert load_wikicrow_index(path) == {"GENEB": 7}


class TestOrientationAndSanity:
    def test_wikicrow_chars_is_deep_upward(self):
        """A longer article means more literature, so the axis needs sign +1.

        Without an entry here, selecting it as ``primary_axis`` raises rather than
        silently inverting the LDS -- but the entry must still be the right sign.
        """
        assert DEPTH_AXIS_ORIENTATION["wikicrow_chars"] == +1

    def test_selecting_wikicrow_as_primary_axis_keeps_the_sign(self, tmp_path):
        root = _corpus(tmp_path, {"DEEP": "x" * 900, "THIN": "x" * 10})
        df = build_strata_table(
            StrataInputsFactory(
                symbols=["DEEP", "THIN"], wikicrow_chars=load_wikicrow_index(root)
            ),
            primary_axis="wikicrow_chars",
        ).set_index("symbol")
        assert df.loc["DEEP", "literature_depth"] > df.loc["THIN", "literature_depth"]
        assert df.attrs["literature_depth_orientation"] == +1

    def test_unavailable_axis_is_reported_not_warned(self):
        df = build_strata_table(StrataInputsFactory(symbols=["A"] * 1), primary_axis="depth_year")
        report = sanity_check_strata(df, loaded_axes=set())
        assert "wikicrow_chars" in report.unavailable
        assert not any("wikicrow" in w for w in report.warnings)

    def test_loaded_but_empty_axis_warns(self):
        """0% coverage on a *loaded* axis is a parse failure, and must not read as
        'the corpus was never downloaded'."""
        df = build_strata_table(StrataInputsFactory(symbols=["A"]), primary_axis="depth_year")
        report = sanity_check_strata(df, loaded_axes={"wikicrow_chars"})
        assert any("wikicrow_chars" in w and "parse failure" in w for w in report.warnings)
        assert "wikicrow_chars" not in report.unavailable


class TestRejectedRelease:
    def test_the_2023_release_is_recorded_as_rejected(self):
        """Guard against re-adoption.

        The 2023 release predates the model, which makes it look like the safer pick.
        Its famous-gene articles are 217-character boilerplate stubs, so it carries no
        depth signal at all (median 232 B for famous genes against 236 B for C#orf#).
        """
        v1 = SOURCES["wikicrow"]
        assert "REJECTED" in v1.purpose
        assert v1.required_for == (), "the rejected release must power no axis"
        assert not v1.verified

    def test_the_2024_release_powers_the_axis(self):
        v2 = SOURCES["wikicrow2_corpus"]
        assert "axis:wikicrow_presence" in v2.required_for
        assert v2.verified and v2.url is not None
        assert SOURCES["wikicrow2_index"].required_for == ("axis:wikicrow_presence",)


def StrataInputsFactory(**kwargs):  # noqa: N802 - reads as a constructor at call sites
    """``StrataInputs`` with ``wikicrow_available`` implied by the mapping being non-empty.

    Mirrors what ``cli._load_strata_inputs`` does, so these tests exercise the same
    availability rule the pipeline uses rather than a parallel one.
    """
    from litdepth.strata.build import StrataInputs

    kwargs.setdefault("wikicrow_available", bool(kwargs.get("wikicrow_chars")))
    return StrataInputs(**kwargs)
