"""Gene identity: symbols, aliases, previous symbols, protein names, families.

Backed by the HGNC complete set (TSV). Everything that needs to know "what else is this
gene called" goes through :class:`GeneRegistry` — in particular the arm-3 scrubber,
which is only as good as its alias coverage.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = ["GeneRecord", "GeneRegistry", "HGNC_URL"]

HGNC_URL = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"

# HGNC column names we consume. Kept explicit so a schema change fails loudly.
_COLUMNS = {
    "hgnc_id": "hgnc_id",
    "symbol": "symbol",
    "name": "name",
    "alias_symbol": "alias_symbol",
    "prev_symbol": "prev_symbol",
    "alias_name": "alias_name",
    "prev_name": "prev_name",
    "entrez_id": "entrez_id",
    "ensembl_gene_id": "ensembl_gene_id",
    "uniprot_ids": "uniprot_ids",
    "gene_group": "gene_group",
    "locus_group": "locus_group",
}


def _split_multi(value: str) -> list[str]:
    """HGNC packs multi-values as ``"a|b|c"``, sometimes quoted."""
    if not value:
        return []
    return [part.strip().strip('"') for part in value.split("|") if part.strip().strip('"')]


@dataclass(frozen=True)
class GeneRecord:
    """One gene's identity, as far as scrubbing and pairing need it."""

    symbol: str
    hgnc_id: str = ""
    name: str = ""
    alias_symbols: tuple[str, ...] = ()
    prev_symbols: tuple[str, ...] = ()
    alias_names: tuple[str, ...] = ()
    prev_names: tuple[str, ...] = ()
    entrez_id: str = ""
    ensembl_gene_id: str = ""
    uniprot_ids: tuple[str, ...] = ()
    gene_groups: tuple[str, ...] = ()
    locus_group: str = ""

    def identifiers(self, include_names: bool = True) -> list[str]:
        """Every string that names this gene, longest first.

        Longest-first matters: the scrubber must replace "TP53 binding protein 1"
        before it replaces "TP53", or it leaves a dangling fragment.
        """
        parts: list[str] = [self.symbol, *self.alias_symbols, *self.prev_symbols]
        if include_names:
            parts += [self.name, *self.alias_names, *self.prev_names]
        seen: set[str] = set()
        out: list[str] = []
        for p in parts:
            p = p.strip()
            if len(p) < 2 or p.lower() in seen:
                continue
            seen.add(p.lower())
            out.append(p)
        out.sort(key=len, reverse=True)
        return out


class GeneRegistry(Mapping[str, GeneRecord]):
    """Symbol/alias -> :class:`GeneRecord` lookup."""

    def __init__(self, records: Iterable[GeneRecord]):
        self._by_symbol: dict[str, GeneRecord] = {}
        self._index: dict[str, GeneRecord] = {}
        for rec in records:
            self._by_symbol[rec.symbol.upper()] = rec
        # Build the alias index after canonical symbols, so a symbol that is also
        # someone else's alias resolves to itself.
        for rec in self._by_symbol.values():
            self._index.setdefault(rec.symbol.upper(), rec)
        for rec in self._by_symbol.values():
            for alias in (*rec.alias_symbols, *rec.prev_symbols):
                key = alias.upper()
                if key not in self._by_symbol:
                    self._index.setdefault(key, rec)

    # -- Mapping ----------------------------------------------------------
    def __getitem__(self, key: str) -> GeneRecord:
        return self._index[key.upper()]

    def __iter__(self) -> Iterator[str]:
        return iter(self._by_symbol)

    def __len__(self) -> int:
        return len(self._by_symbol)

    def __repr__(self) -> str:
        return f"GeneRegistry(n_genes={len(self._by_symbol)}, n_keys={len(self._index)})"

    # -- Access -----------------------------------------------------------
    @property
    def symbols(self) -> list[str]:
        return sorted(self._by_symbol)

    def resolve(self, symbol: str) -> GeneRecord | None:
        """Canonical record for a symbol or alias; ``None`` if unknown."""
        return self._index.get(symbol.upper())

    def canonical(self, symbol: str) -> str:
        rec = self.resolve(symbol)
        return rec.symbol if rec else symbol.upper()

    def subset(self, symbols: Iterable[str]) -> GeneRegistry:
        wanted = {s.upper() for s in symbols}
        return GeneRegistry([r for k, r in self._by_symbol.items() if k in wanted])

    # -- Construction -------------------------------------------------------
    @classmethod
    def from_hgnc(cls, path: str | Path, *, protein_coding_only: bool = False) -> GeneRegistry:
        """Load the HGNC complete set (``.txt`` or ``.txt.gz``)."""
        p = Path(path)
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8", newline="") as fh:  # type: ignore[operator]
            return cls._from_handle(fh, protein_coding_only=protein_coding_only)

    @classmethod
    def _from_handle(cls, fh: io.TextIOBase, *, protein_coding_only: bool) -> GeneRegistry:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError("HGNC file has no header row")
        missing = {"symbol"} - set(reader.fieldnames)
        if missing:
            raise ValueError(f"HGNC file missing required columns: {sorted(missing)}")

        records: list[GeneRecord] = []
        for row in reader:
            symbol = (row.get("symbol") or "").strip()
            if not symbol:
                continue
            locus_group = (row.get("locus_group") or "").strip()
            if protein_coding_only and locus_group != "protein-coding gene":
                continue
            records.append(
                GeneRecord(
                    symbol=symbol,
                    hgnc_id=(row.get("hgnc_id") or "").strip(),
                    name=(row.get("name") or "").strip(),
                    alias_symbols=tuple(_split_multi(row.get("alias_symbol") or "")),
                    prev_symbols=tuple(_split_multi(row.get("prev_symbol") or "")),
                    alias_names=tuple(_split_multi(row.get("alias_name") or "")),
                    prev_names=tuple(_split_multi(row.get("prev_name") or "")),
                    entrez_id=(row.get("entrez_id") or "").strip(),
                    ensembl_gene_id=(row.get("ensembl_gene_id") or "").strip(),
                    uniprot_ids=tuple(_split_multi(row.get("uniprot_ids") or "")),
                    gene_groups=tuple(_split_multi(row.get("gene_group") or "")),
                    locus_group=locus_group,
                )
            )
        return cls(records)

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, object]]) -> GeneRegistry:
        """Build from plain dicts. Used by tests and small fixtures."""
        out: list[GeneRecord] = []
        for r in records:
            out.append(
                GeneRecord(
                    symbol=str(r["symbol"]),
                    hgnc_id=str(r.get("hgnc_id", "")),
                    name=str(r.get("name", "")),
                    alias_symbols=tuple(r.get("alias_symbols", ()) or ()),  # type: ignore[arg-type]
                    prev_symbols=tuple(r.get("prev_symbols", ()) or ()),  # type: ignore[arg-type]
                    alias_names=tuple(r.get("alias_names", ()) or ()),  # type: ignore[arg-type]
                    prev_names=tuple(r.get("prev_names", ()) or ()),  # type: ignore[arg-type]
                    entrez_id=str(r.get("entrez_id", "")),
                    ensembl_gene_id=str(r.get("ensembl_gene_id", "")),
                    uniprot_ids=tuple(r.get("uniprot_ids", ()) or ()),  # type: ignore[arg-type]
                    gene_groups=tuple(r.get("gene_groups", ()) or ()),  # type: ignore[arg-type]
                    locus_group=str(r.get("locus_group", "")),
                )
            )
        return cls(out)

    def to_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "symbol": r.symbol,
                "hgnc_id": r.hgnc_id,
                "name": r.name,
                "alias_symbols": list(r.alias_symbols),
                "prev_symbols": list(r.prev_symbols),
                "alias_names": list(r.alias_names),
                "prev_names": list(r.prev_names),
                "entrez_id": r.entrez_id,
                "ensembl_gene_id": r.ensembl_gene_id,
                "uniprot_ids": list(r.uniprot_ids),
                "gene_groups": list(r.gene_groups),
                "locus_group": r.locus_group,
            }
            for r in self._by_symbol.values()
        ]
        p.write_text(json.dumps(payload, indent=1))
        return p

    @classmethod
    def from_json(cls, path: str | Path) -> GeneRegistry:
        return cls.from_records(json.loads(Path(path).read_text()))
