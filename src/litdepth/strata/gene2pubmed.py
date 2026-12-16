"""NCBI gene2pubmed: publication count per gene (axis 2).

PROJECT_SPEC.md §4.1 axis 2: count of distinct PMIDs per gene, ``log1p``-transformed,
plus a date-censored variant (publications before a given year) for the temporal
analysis.

Note on the censored variant: ``gene2pubmed`` carries no publication dates, so the
censored count requires a separate PMID -> year map. Rather than silently returning the
uncensored count, :func:`publication_counts` raises unless such a map is supplied. An
uncensored count presented as censored would quietly break the temporal analysis.
"""

from __future__ import annotations

import gzip
from collections import defaultdict
from collections.abc import Iterator, Mapping
from pathlib import Path

__all__ = [
    "iter_gene2pubmed",
    "publication_counts",
    "load_entrez_symbol_map",
    "load_pmid_years",
]

_TAX_HUMAN = "9606"


def _open(path: str | Path):
    p = Path(path)
    return gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else open(p, encoding="utf-8")


def iter_gene2pubmed(path: str | Path, *, tax_id: str = _TAX_HUMAN) -> Iterator[tuple[str, str]]:
    """Yield ``(entrez_id, pmid)`` pairs for one taxon."""
    with _open(path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            if tax_id and parts[0].strip() != tax_id:
                continue
            gene_id, pmid = parts[1].strip(), parts[2].strip()
            if gene_id and pmid:
                yield gene_id, pmid


def load_entrez_symbol_map(path: str | Path, *, tax_id: str = _TAX_HUMAN) -> dict[str, str]:
    """Entrez GeneID -> official symbol, from ``Homo_sapiens.gene_info.gz``."""
    mapping: dict[str, str] = {}
    with _open(path) as fh:
        header: list[str] | None = None
        for line in fh:
            if line.startswith("#"):
                header = line.lstrip("#").rstrip("\n").split("\t")
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            if tax_id and parts[0].strip() != tax_id:
                continue
            gene_id, symbol = parts[1].strip(), parts[2].strip()
            if gene_id and symbol and symbol != "-":
                mapping[gene_id] = symbol.upper()
        del header
    return mapping


def load_pmid_years(path: str | Path) -> dict[str, int]:
    """PMID -> publication year from a two-column TSV/CSV (``pmid``, ``year``).

    Build this from a PubMed baseline dump or an Entrez ``esummary`` harvest; it is not
    distributed with ``gene2pubmed``.
    """
    years: dict[str, int] = {}
    with _open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            sep = "\t" if "\t" in line else ","
            parts = [p.strip() for p in line.split(sep)]
            if len(parts) < 2 or not parts[0].isdigit() or not parts[1][:4].isdigit():
                continue
            years[parts[0]] = int(parts[1][:4])
    return years


def publication_counts(
    gene2pubmed_path: str | Path,
    *,
    entrez_to_symbol: Mapping[str, str],
    tax_id: str = _TAX_HUMAN,
    censor_before_year: int | None = None,
    pmid_years: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """symbol -> number of distinct PMIDs.

    Parameters
    ----------
    censor_before_year
        When set, count only publications strictly before this year. Requires
        ``pmid_years``; raises otherwise rather than returning an uncensored count.
    """
    if censor_before_year is not None and not pmid_years:
        raise ValueError(
            "censor_before_year requires pmid_years: gene2pubmed carries no dates. "
            "Build a PMID->year map (load_pmid_years) or drop the censored variant. "
            "Returning uncensored counts here would silently invalidate the temporal "
            "analysis (PROJECT_SPEC.md §4.2)."
        )

    per_gene: dict[str, set[str]] = defaultdict(set)
    for gene_id, pmid in iter_gene2pubmed(gene2pubmed_path, tax_id=tax_id):
        symbol = entrez_to_symbol.get(gene_id)
        if symbol is None:
            continue
        if censor_before_year is not None:
            year = pmid_years.get(pmid) if pmid_years else None
            if year is None or year >= censor_before_year:
                continue
        per_gene[symbol].add(pmid)
    return {symbol: len(pmids) for symbol, pmids in per_gene.items()}
