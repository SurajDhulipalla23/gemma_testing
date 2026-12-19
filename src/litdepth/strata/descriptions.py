"""Description availability and length (axis 4), and reference-corpus presence (axis 5).

PROJECT_SPEC.md §4.1:

* axis 4 — whether the gene has a RefSeq/UniProt summary at all, and its token length.
  "Genes with no summary are the sharpest test case."
* axis 5 — whether the gene appears in the WikiCrow corpus and the length of its entry,
  *if the corpus is accessible*.

A third quantity is added here because it is strictly more relevant than either: the
length of the gene's **knowledge-graph sentence from the model's own**
``kg_sentences.json``. That is the literature the model is actually handed at inference,
so it is the description axis the arms directly manipulate.

Token length is measured with the model tokenizer when one is supplied, and in
whitespace words otherwise; which was used is recorded, since the two are not
comparable.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DescriptionStats",
    "load_kg_sentences",
    "describe_sentences",
    "load_gene_info_descriptions",
    "load_wikicrow_index",
    "WIKICROW_MIN_CHARS",
    "load_wikicrow_empty",
]


def _open(path: str | Path):
    p = Path(path)
    return gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else open(p, encoding="utf-8")


@dataclass(frozen=True)
class DescriptionStats:
    symbol: str
    has_description: bool
    n_chars: int
    n_tokens: int
    tokenizer: str  # "model" | "whitespace"

    def to_dict(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "has_description": self.has_description,
            "n_chars": self.n_chars,
            "n_tokens": self.n_tokens,
            "description_tokenizer": self.tokenizer,
        }


def load_kg_sentences(path: str | Path) -> dict[str, str]:
    """Load the model's ``kg_sentences.json``: gene symbol -> sentence.

    Accepts either a flat ``{"TP53": "..."}`` mapping or a list of records carrying
    symbol/sentence fields, since the exact shape is not documented on the model card.
    Raises if neither shape is found, rather than returning an empty mapping that would
    silently make every arm unbuildable.
    """
    with _open(path) as fh:
        payload = json.load(fh)

    out: dict[str, str] = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, str):
                out[str(key).upper()] = value
            elif isinstance(value, Mapping):
                text = value.get("sentence") or value.get("text") or value.get("description")
                if isinstance(text, str):
                    out[str(key).upper()] = text
    elif isinstance(payload, list):
        for rec in payload:
            if not isinstance(rec, Mapping):
                continue
            symbol = rec.get("gene") or rec.get("symbol") or rec.get("name")
            text = rec.get("sentence") or rec.get("text") or rec.get("description")
            if isinstance(symbol, str) and isinstance(text, str):
                out[symbol.upper()] = text

    if not out:
        raise ValueError(
            f"could not parse any gene -> sentence pairs from {path}. "
            "Inspect the file's top-level shape and extend load_kg_sentences; do not "
            "proceed with an empty sentence map."
        )
    return out


def describe_sentences(
    sentences: Mapping[str, str],
    *,
    universe: Mapping[str, object] | list[str] | None = None,
    tokenize: Callable[[str], list[int] | list[str]] | None = None,
) -> list[DescriptionStats]:
    """Length statistics per gene, including genes with no description at all.

    ``universe`` is the full set of genes to report on; genes present there but absent
    from ``sentences`` are emitted with ``has_description=False`` and zero length. That
    is deliberate: the no-summary genes are the sharpest test case and must not vanish
    through an inner join.
    """
    tokenizer_name = "model" if tokenize is not None else "whitespace"

    keys: list[str]
    if universe is None:
        keys = sorted(sentences)
    elif isinstance(universe, list):
        keys = sorted({str(k).upper() for k in universe})
    else:
        keys = sorted({str(k).upper() for k in universe.keys()})

    out: list[DescriptionStats] = []
    for symbol in keys:
        text = sentences.get(symbol)
        if not text:
            out.append(DescriptionStats(symbol, False, 0, 0, tokenizer_name))
            continue
        n_tokens = len(tokenize(text)) if tokenize is not None else len(text.split())
        out.append(DescriptionStats(symbol, True, len(text), n_tokens, tokenizer_name))
    return out


def load_gene_info_descriptions(path: str | Path, *, tax_id: str = "9606") -> dict[str, str]:
    """symbol -> NCBI gene description from ``Homo_sapiens.gene_info.gz``.

    This is the one-line description field, not a RefSeq summary paragraph. It is a
    weaker version of axis 4 and is labelled as such in the strata table; use a real
    RefSeq/UniProt summary dump when one is available.
    """
    out: dict[str, str] = {}
    with _open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            if tax_id and parts[0].strip() != tax_id:
                continue
            symbol, description = parts[2].strip().upper(), parts[8].strip()
            if symbol and description and description != "-":
                out[symbol] = description
    return out


#: Articles at or below this many characters are read as *absent* rather than short.
#: wikicrow2 ships 672 zero-byte articles; MYC is one of them, which settles what they
#: are -- generation failures, not literature-thin genes. Coding them as length 0 would
#: enter one of the best-studied genes in biology into the regression as maximally thin.
#: Absent instead means ``wikicrow_present`` is False and ``wikicrow_chars`` is null, so
#: CuratedFeatureModel mean-imputes it and raises its missing-value indicator.
WIKICROW_MIN_CHARS = 1


def load_wikicrow_index(
    root: str | Path, *, min_chars: int = WIKICROW_MIN_CHARS
) -> dict[str, int]:
    """symbol -> entry length in **characters**, from a WikiCrow corpus or index.

    Accepts three shapes, so the strata builder does not care which one is on disk:

    * an index TSV with ``symbol`` and ``n_chars`` columns, as written by
      ``scripts/fetch_wikicrow.py`` (the cheap path -- one small file);
    * a corpus directory of one ``<SYMBOL>.txt`` per gene (the raw path, read and
      counted);
    * a single JSON mapping of symbol to text or to a length.

    Returns an empty mapping when nothing is present, so callers report axis 5 as
    unavailable rather than inferring that no gene has an entry (PROJECT_SPEC.md §4.1
    axis 5 is conditional on accessibility).

    Length is in characters, never bytes. ``Path.stat().st_size`` would be bytes, which
    differs from character count wherever an article carries a non-ASCII character, and
    the axis is a length of text rather than a length of file.

    Articles of ``min_chars`` or fewer characters are omitted entirely -- see
    ``WIKICROW_MIN_CHARS``. Omission, not a zero, is what makes the distinction visible
    downstream.
    """
    p = Path(root)
    if not p.exists():
        return {}

    if p.is_file():
        if p.suffix.lower() in {".tsv", ".csv"}:
            return _load_wikicrow_index_table(p, min_chars=min_chars)
        payload = json.loads(_open(p).read())
        if not isinstance(payload, dict):
            return {}
        out: dict[str, int] = {}
        for key, value in payload.items():
            n = len(value) if isinstance(value, str) else int(value or 0)
            if n >= min_chars:
                out[str(key).upper()] = n
        return out

    out = {}
    for child in sorted(p.iterdir()):
        if not (child.is_file() and child.suffix.lower() in {".md", ".txt"}):
            continue
        # Read rather than stat: st_size is bytes, and the axis is a text length.
        n = len(child.read_text(encoding="utf-8", errors="replace"))
        if n >= min_chars:
            out[child.stem.upper()] = n
    return out


def _load_wikicrow_index_table(path: Path, *, min_chars: int) -> dict[str, int]:
    """Read the derived ``symbol``/``n_chars`` index written by the fetch script."""
    import csv

    with _open(path) as fh:
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        reader = csv.DictReader(fh, delimiter=delimiter)
        if reader.fieldnames is None or "symbol" not in reader.fieldnames:
            raise ValueError(
                f"{path} has no 'symbol' column (saw {reader.fieldnames}); it is not a "
                "WikiCrow index. Rebuild it with `make fetch-wikicrow`."
            )
        if "n_chars" not in reader.fieldnames:
            raise ValueError(
                f"{path} has no 'n_chars' column (saw {reader.fieldnames}). An index "
                "without lengths cannot carry the axis; rebuild it with "
                "`make fetch-wikicrow`."
            )
        out: dict[str, int] = {}
        for row in reader:
            symbol = (row.get("symbol") or "").strip().upper()
            raw = (row.get("n_chars") or "").strip()
            if not symbol or not raw:
                continue
            n = int(raw)
            if n >= min_chars:
                out[symbol] = n
    return out


def load_wikicrow_empty(root: str | Path) -> set[str]:
    """Symbols whose WikiCrow object exists but holds nothing.

    Kept apart from "no object at all", because the two mean opposite things. Measured
    on the 2024 release against the published strata table: the 672 empty articles are
    *deeper* than average (median log1p PMIDs 4.41 against 4.03, Mann-Whitney
    p=7.8e-10; Tdark share 14.3% against 23.4%), consistent with generation failing on
    the genes with the most literature to synthesise -- MYC is empty. The 206 genes with
    no object at all run the other way (median first annotation 2022, modal TDL Tdark),
    and are genuinely thin.

    So neither group can be read as "short article", and they cannot be pooled either.
    ``wikicrow_status`` keeps all three states distinct in the table.
    """
    p = Path(root)
    if not p.exists():
        return set()
    if p.is_file():
        if p.suffix.lower() not in {".tsv", ".csv"}:
            return set()
        import csv as _csv

        with _open(p) as fh:
            reader = _csv.DictReader(fh, delimiter="\t" if p.suffix.lower() == ".tsv" else ",")
            if not reader.fieldnames or "n_chars" not in reader.fieldnames:
                return set()
            return {
                (row.get("symbol") or "").strip().upper()
                for row in reader
                if (row.get("n_chars") or "").strip() == "0"
            }
    return {
        child.stem.upper()
        for child in p.iterdir()
        if child.is_file() and child.suffix.lower() in {".md", ".txt"} and child.stat().st_size == 0
    }
