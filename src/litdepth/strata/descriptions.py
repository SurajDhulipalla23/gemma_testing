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


def load_wikicrow_index(root: str | Path) -> dict[str, int]:
    """symbol -> entry length in characters, from a WikiCrow corpus directory.

    Expects one file per gene (``<SYMBOL>.md`` / ``.txt``) or a single JSON mapping.
    Returns an empty mapping when the corpus is absent; callers must then report axis 5
    as unavailable rather than inferring absence of an entry from absence of the corpus
    (PROJECT_SPEC.md §4.1 axis 5 is conditional on accessibility).
    """
    p = Path(root)
    if not p.exists():
        return {}
    if p.is_file():
        payload = json.loads(_open(p).read())
        if isinstance(payload, dict):
            return {
                str(k).upper(): len(v) if isinstance(v, str) else int(v or 0)
                for k, v in payload.items()
            }
        return {}

    out: dict[str, int] = {}
    for child in p.iterdir():
        if child.is_file() and child.suffix.lower() in {".md", ".txt", ".json"}:
            out[child.stem.upper()] = child.stat().st_size
    return out
