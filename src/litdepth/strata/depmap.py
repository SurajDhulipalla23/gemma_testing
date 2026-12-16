"""DepMap: essentiality confounder (PROJECT_SPEC.md §4.3).

Two quantities:

* ``common_essential`` — the DepMap common-essential flag, used as a stratum.
* ``gene_effect`` — mean Chronos gene effect across cell lines (more negative = more
  essential), used as a covariate. A line-specific value is preferable where the
  perturbation dataset's cell line is present in DepMap, so
  :func:`gene_effect_scores` takes an optional cell-line restriction.

DepMap column headers are ``"SYMBOL (ENTREZID)"``; the entrez id is stripped and kept
separately so symbols can be reconciled with HGNC.
"""

from __future__ import annotations

import csv
import gzip
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

__all__ = [
    "parse_depmap_gene_header",
    "load_common_essentials",
    "gene_effect_scores",
]

_HEADER_RE = re.compile(r"^(?P<symbol>[^(]+?)\s*(?:\((?P<entrez>\d+)\))?$")


def _open(path: str | Path):
    p = Path(path)
    return (
        gzip.open(p, "rt", encoding="utf-8", newline="")
        if p.suffix == ".gz"
        else open(p, encoding="utf-8", newline="")
    )


def parse_depmap_gene_header(header: str) -> tuple[str, str | None]:
    """``"TP53 (7157)"`` -> ``("TP53", "7157")``."""
    m = _HEADER_RE.match(header.strip())
    if not m:
        return header.strip().upper(), None
    return m.group("symbol").strip().upper(), m.group("entrez")


def load_common_essentials(path: str | Path) -> set[str]:
    """Symbols flagged common-essential.

    Accepts the one-column ``CRISPRInferredCommonEssentials.csv`` (header ``Essentials``)
    and any single-column variant of it.
    """
    out: set[str] = set()
    with _open(path) as fh:
        reader = csv.reader(fh)
        rows = list(reader)
    if not rows:
        raise ValueError(f"empty DepMap common-essentials file: {path}")

    _HEADER_WORDS = {"ESSENTIALS", "GENE", "SYMBOL", "GENE_NAME", "GENENAME"}
    for row in rows:
        if not row or not row[0].strip():
            continue
        symbol, _ = parse_depmap_gene_header(row[0])
        # Skips the header row wherever it appears, without guessing at its position.
        if symbol and symbol not in _HEADER_WORDS:
            out.add(symbol)
    if not out:
        raise ValueError(f"parsed 0 common-essential genes from {path}")
    return out


def gene_effect_scores(
    path: str | Path,
    *,
    genes: Iterable[str] | None = None,
    cell_lines: Sequence[str] | None = None,
) -> dict[str, float]:
    """symbol -> mean gene effect score across cell lines.

    Parameters
    ----------
    genes
        Restrict to these symbols (cheaper; the matrix is ~1000 x 18000).
    cell_lines
        Restrict to these DepMap IDs (``ACH-000001``) or cell line names, matched
        against the first column. When the perturbation dataset's own line is present,
        prefer it over the cross-line mean.

    The file is streamed row-wise, so memory stays proportional to the number of genes
    requested rather than to the matrix.
    """
    wanted = {g.upper() for g in genes} if genes is not None else None
    lines_wanted = {str(c).strip().upper() for c in cell_lines} if cell_lines else None

    with _open(path) as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"empty DepMap gene effect file: {path}") from exc

        symbols: list[str | None] = [None]
        keep_idx: list[int] = []
        for i, col in enumerate(header[1:], start=1):
            symbol, _ = parse_depmap_gene_header(col)
            symbols.append(symbol)
            if wanted is None or symbol in wanted:
                keep_idx.append(i)

        if not keep_idx:
            raise ValueError(
                f"none of the requested genes appear in {path}; "
                "check that symbols are current HGNC symbols"
            )

        totals = {i: 0.0 for i in keep_idx}
        counts = {i: 0 for i in keep_idx}

        for row in reader:
            if not row:
                continue
            if lines_wanted is not None and row[0].strip().upper() not in lines_wanted:
                continue
            for i in keep_idx:
                if i >= len(row):
                    continue
                raw = row[i].strip()
                if not raw or raw.upper() in {"NA", "NAN", ""}:
                    continue
                try:
                    totals[i] += float(raw)
                except ValueError:
                    continue
                counts[i] += 1

    out: dict[str, float] = {}
    for i in keep_idx:
        if counts[i]:
            symbol = symbols[i]
            if symbol:
                out[symbol] = totals[i] / counts[i]
    return out
