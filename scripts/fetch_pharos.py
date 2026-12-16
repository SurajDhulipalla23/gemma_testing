#!/usr/bin/env python
"""Turn the Pharos/TCRD UniProt->TDL mapping into the symbol-keyed TSV the builder reads.

Target Development Level is the headline stratum: ``Tdark`` is this project's
operational definition of literature-thin and shades the x-axis of the headline figure
(PROJECT_SPEC.md §4.1 axis 3).

The source (``pharos_tdl_uniprot`` in the registry) is a 398 kB TSV keyed by UniProt
accession. The strata builder keys everything by HGNC symbol, so this script does the
join -- HGNC's ``uniprot_ids`` column, which carries a pipe-separated list per gene --
and writes ``data/strata/pharos_targets.tsv`` with ``symbol`` and ``tdl`` columns.

Why a pinned file and not the live API
--------------------------------------
``pharos-api.ncats.io/graphql`` serves current TDL, but:

* it has no release identifier and nothing to checksum, so it cannot be pinned, which
  is what the "Pin every release" rule in docs/DATA.md exists to prevent;
* it serves records a page at a time, so a full export is ~100 requests; and
* its record layer is frequently unavailable, and it fails by returning HTTP 200 with
  ``"targets": null`` and no ``errors`` key. Pharos's own UI crashes on this. A pager
  that reads null as "no more results" writes a truncated table that looks complete --
  and because results come back ordered, the truncation is not even random: an export
  cut at 400 records is 98% Tdark.

The pinned file is TCRD v6.13.4 (2022-09-08) and holds all 20,412 targets, the same
count the live API reports. Per-level counts differ from today's Pharos because genes
have left Tdark since 2022; see the registry note. That drift is the reason to pin.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ACCESSION_COLUMN = "UniProt_accession"
TDL_COLUMN = "TDL"
VALID_TDL = ("Tclin", "Tchem", "Tbio", "Tdark")

#: TCRD v6.13.4 per-level totals, counted from the pinned file on 2026-12-16. A
#: regression anchor: if the upstream file is replaced these change, and that is a
#: release change the preregistration has to record, not a silent update.
PINNED_COUNTS = {"Tclin": 704, "Tchem": 1971, "Tbio": 12058, "Tdark": 5679}


def load_accession_to_symbol(hgnc_path: Path, *, protein_coding_only: bool = True) -> dict:
    """UniProt accession -> HGNC symbol, first approved gene wins."""
    mapping: dict[str, str] = {}
    with hgnc_path.open(newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if (row.get("status") or "").strip() != "Approved":
                continue
            if protein_coding_only and (row.get("locus_group") or "") != "protein-coding gene":
                continue
            symbol = (row.get("symbol") or "").strip().upper()
            if not symbol:
                continue
            for accession in (row.get("uniprot_ids") or "").replace('"', "").split("|"):
                accession = accession.strip()
                if accession:
                    mapping.setdefault(accession, symbol)
    return mapping


def join_tdl(mapping_path: Path, accession_to_symbol: dict) -> tuple[dict, dict]:
    """symbol -> TDL, plus a small report on what did not join."""
    assignments: dict[str, str] = {}
    stats = Counter()
    with mapping_path.open(newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        missing = {ACCESSION_COLUMN, TDL_COLUMN} - set(reader.fieldnames or ())
        if missing:
            raise SystemExit(
                f"{mapping_path} is missing column(s) {sorted(missing)}; "
                f"found {list(reader.fieldnames or ())}. Has the upstream format changed?"
            )
        for row in reader:
            stats["rows"] += 1
            accession = (row.get(ACCESSION_COLUMN) or "").strip()
            tdl = (row.get(TDL_COLUMN) or "").strip()
            if tdl not in VALID_TDL:
                stats["bad_tdl"] += 1
                continue
            symbol = accession_to_symbol.get(accession)
            if symbol is None:
                stats["unmapped_accession"] += 1
                continue
            if symbol in assignments and assignments[symbol] != tdl:
                stats["symbol_conflict"] += 1
                continue
            assignments[symbol] = tdl
    return assignments, dict(stats)


def write_tsv(assignments: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as fh:
        fh.write("symbol\ttdl\n")
        for symbol, tdl in sorted(assignments.items()):
            fh.write(f"{symbol}\t{tdl}\n")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data/strata")
    parser.add_argument("--out", default=None, help="default: <root>/pharos_targets.tsv")
    parser.add_argument(
        "--all-loci",
        action="store_true",
        help="map every approved HGNC gene, not just protein-coding ones",
    )
    args = parser.parse_args(argv)

    root = Path(args.root)
    mapping_path = root / "PharosTCRD_UniProt_Mapping.tsv"
    hgnc_path = root / "hgnc_complete_set.txt"
    out = Path(args.out) if args.out else root / "pharos_targets.tsv"

    for path, key in ((mapping_path, "pharos_tdl_uniprot"), (hgnc_path, "hgnc")):
        if not path.exists():
            print(
                f"{path} not found.\nRun: litdepth fetch-sources --sources {key} --download",
                file=sys.stderr,
            )
            return 1

    accession_to_symbol = load_accession_to_symbol(hgnc_path, protein_coding_only=not args.all_loci)
    assignments, stats = join_tdl(mapping_path, accession_to_symbol)
    if not assignments:
        print("joined 0 genes to a TDL; refusing to write", file=sys.stderr)
        return 1

    write_tsv(assignments, out)
    counts = Counter(assignments.values())
    print(f"Wrote {len(assignments)} symbol -> TDL assignments to {out}")
    for level in VALID_TDL:
        print(f"  {level:6s} {counts[level]:6d}")
    print(
        f"  source rows {stats.get('rows', 0)}, "
        f"accessions with no protein-coding HGNC gene {stats.get('unmapped_accession', 0)}"
    )
    if stats.get("symbol_conflict"):
        print(f"  WARNING: {stats['symbol_conflict']} symbol(s) had conflicting TDLs")

    drift = {
        level: (counts[level], PINNED_COUNTS[level])
        for level in VALID_TDL
        if counts[level] > PINNED_COUNTS[level]
    }
    if drift:
        print(
            "  NOTE: per-level counts exceed the pinned TCRD v6.13.4 totals "
            f"{drift}; the upstream file may have been replaced. That is a release "
            "change and belongs in prereg/deviations.md."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
