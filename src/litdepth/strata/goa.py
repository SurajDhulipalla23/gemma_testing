"""GOA human: first experimental GO annotation date — the PRIMARY literature-depth axis.

PROJECT_SPEC.md §4.1 axis 1: from the GOA human GAF file, the earliest ``Date`` field
for an annotation carrying an experimental evidence code. Used as a year. This is the
closest available proxy for "when did anyone know what this gene does".
"""

from __future__ import annotations

import gzip
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "EXPERIMENTAL_EVIDENCE_CODES",
    "HIGH_THROUGHPUT_CODES",
    "GoaAnnotation",
    "iter_gaf",
    "first_experimental_annotation_year",
    "annotation_year_table",
    "go_slim_categories",
]

#: Evidence codes counted as experimental (PROJECT_SPEC.md §4.1).
EXPERIMENTAL_EVIDENCE_CODES: frozenset[str] = frozenset({"EXP", "IDA", "IPI", "IMP", "IGI", "IEP"})

#: High-throughput equivalents. NOT included by default: a gene first annotated by a
#: genome-wide screen is precisely the "nobody wrote a review about it" case this study
#: is about, and folding these in would erase the distinction. Exposed so the choice is
#: visible and testable as a sensitivity analysis.
HIGH_THROUGHPUT_CODES: frozenset[str] = frozenset({"HTP", "HDA", "HMP", "HGI", "HEP"})

# GAF 2.2 column indices (0-based).
_COL_SYMBOL = 2
_COL_QUALIFIER = 3
_COL_GO_ID = 4
_COL_EVIDENCE = 6
_COL_ASPECT = 8
_COL_SYNONYMS = 10
_COL_TAXON = 12
_COL_DATE = 13
_N_COLS = 15  # GAF 2.x has 17; some writers emit 15. Require at least this many.


@dataclass(frozen=True)
class GoaAnnotation:
    symbol: str
    go_id: str
    evidence: str
    aspect: str  # P (process), F (function), C (component)
    date: str  # YYYYMMDD
    qualifier: str = ""
    taxon: str = ""

    @property
    def year(self) -> int:
        return int(self.date[:4])

    @property
    def is_negated(self) -> bool:
        return "NOT" in self.qualifier.upper()


def _open(path: str | Path):
    p = Path(path)
    return gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else open(p, encoding="utf-8")


def iter_gaf(
    path: str | Path,
    *,
    taxon: str = "taxon:9606",
    evidence_codes: Iterable[str] | None = None,
) -> Iterator[GoaAnnotation]:
    """Stream a GAF file, yielding annotations that pass the filters.

    The file is ~10M lines, so this never materialises it. Malformed short rows are
    skipped and counted by the caller if it cares; a date that is not 8 digits is
    skipped rather than coerced.
    """
    wanted = {c.upper() for c in evidence_codes} if evidence_codes is not None else None
    with _open(path) as fh:
        for line in fh:
            if not line or line.startswith("!"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < _N_COLS:
                continue
            if taxon and taxon not in parts[_COL_TAXON]:
                continue
            evidence = parts[_COL_EVIDENCE].strip().upper()
            if wanted is not None and evidence not in wanted:
                continue
            date = parts[_COL_DATE].strip()
            if len(date) != 8 or not date.isdigit():
                continue
            symbol = parts[_COL_SYMBOL].strip()
            if not symbol:
                continue
            yield GoaAnnotation(
                symbol=symbol.upper(),
                go_id=parts[_COL_GO_ID].strip(),
                evidence=evidence,
                aspect=parts[_COL_ASPECT].strip(),
                date=date,
                qualifier=parts[_COL_QUALIFIER].strip(),
                taxon=parts[_COL_TAXON].strip(),
            )


def first_experimental_annotation_year(
    path: str | Path,
    *,
    evidence_codes: Iterable[str] = EXPERIMENTAL_EVIDENCE_CODES,
    include_high_throughput: bool = False,
    exclude_negated: bool = False,
    taxon: str = "taxon:9606",
) -> dict[str, int]:
    """symbol -> earliest year of an experimental GO annotation.

    Parameters
    ----------
    exclude_negated
        Drop ``NOT`` annotations. Default False: establishing that a gene does *not* do
        something is still experimental knowledge about that gene, so it counts toward
        literature depth.
    """
    codes = set(evidence_codes)
    if include_high_throughput:
        codes |= HIGH_THROUGHPUT_CODES

    earliest: dict[str, int] = {}
    for ann in iter_gaf(path, taxon=taxon, evidence_codes=codes):
        if exclude_negated and ann.is_negated:
            continue
        year = ann.year
        current = earliest.get(ann.symbol)
        if current is None or year < current:
            earliest[ann.symbol] = year
    return earliest


def annotation_year_table(
    path: str | Path,
    *,
    evidence_codes: Iterable[str] = EXPERIMENTAL_EVIDENCE_CODES,
    taxon: str = "taxon:9606",
) -> object:
    """Per-gene annotation summary as a DataFrame.

    Columns: ``symbol``, ``first_experimental_annotation_year``,
    ``n_experimental_annotations``, ``n_distinct_go_terms``,
    ``latest_experimental_annotation_year``.
    """
    import pandas as pd

    first: dict[str, int] = {}
    last: dict[str, int] = {}
    counts: dict[str, int] = defaultdict(int)
    terms: dict[str, set[str]] = defaultdict(set)

    for ann in iter_gaf(path, taxon=taxon, evidence_codes=evidence_codes):
        y = ann.year
        s = ann.symbol
        counts[s] += 1
        terms[s].add(ann.go_id)
        if s not in first or y < first[s]:
            first[s] = y
        if s not in last or y > last[s]:
            last[s] = y

    return pd.DataFrame(
        {
            "symbol": list(first),
            "first_experimental_annotation_year": [first[s] for s in first],
            "latest_experimental_annotation_year": [last[s] for s in first],
            "n_experimental_annotations": [counts[s] for s in first],
            "n_distinct_go_terms": [len(terms[s]) for s in first],
        }
    ).sort_values("symbol", ignore_index=True)


def go_slim_categories(
    path: str | Path,
    *,
    aspect: str = "F",
    taxon: str = "taxon:9606",
    evidence_codes: Iterable[str] | None = None,
) -> dict[str, str]:
    """symbol -> a single coarse GO category, for the distant-pairing constraint.

    This is a *pragmatic* slim: the most frequently co-occurring GO term for the gene in
    the chosen aspect, used only to require that two paired genes differ. It is not a
    substitute for a real GO slim mapping (``goslim_generic``); when an official slim
    file is available, prefer it and pass the result to
    :func:`litdepth.prompts.pairing.build_pairing` directly.
    """
    per_gene: dict[str, defaultdict[str, int]] = defaultdict(lambda: defaultdict(int))
    for ann in iter_gaf(path, taxon=taxon, evidence_codes=evidence_codes):
        if aspect and ann.aspect != aspect:
            continue
        per_gene[ann.symbol][ann.go_id] += 1
    return {
        symbol: max(sorted(terms), key=lambda t: (terms[t], t))
        for symbol, terms in per_gene.items()
        if terms
    }
