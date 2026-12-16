"""Pharos / IDG Target Development Level (axis 3).

PROJECT_SPEC.md §4.1 axis 3: ``Tclin``, ``Tchem``, ``Tbio``, ``Tdark``. This is the
drug-discovery-native stratification and belongs in the headline figure, because
target-ID teams already reason in these terms. ``Tdark`` is the operational definition
of "literature-thin".

Pharos exports vary in column naming between the web batch download, the TCRD dump and
the GraphQL API, so the loader detects columns rather than assuming a fixed schema, and
fails loudly when it cannot find what it needs.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections.abc import Iterable, Mapping
from pathlib import Path

__all__ = ["TDL_LEVELS", "TDL_ORDER", "load_tdl", "tdl_is_thin", "GRAPHQL_QUERY"]

#: Ordered from best characterised to least. Order matters for the shaded x-axis in the
#: headline figure.
TDL_LEVELS: tuple[str, ...] = ("Tclin", "Tchem", "Tbio", "Tdark")
TDL_ORDER: dict[str, int] = {level: i for i, level in enumerate(TDL_LEVELS)}

_SYMBOL_KEYS = ("symbol", "gene symbol", "gene_symbol", "hgnc symbol", "genesymbol", "name", "sym")
_TDL_KEYS = ("tdl", "target development level", "target_development_level", "idg_tdl")

#: Convenience query for https://pharos-api.ncats.io/graphql
GRAPHQL_QUERY = """
query AllTargets($top: Int!, $skip: Int!) {
  targets(top: $top, skip: $skip) {
    targets { sym tdl fam novelty }
  }
}
"""


def _open(path: str | Path):
    p = Path(path)
    return (
        gzip.open(p, "rt", encoding="utf-8", newline="")
        if p.suffix == ".gz"
        else open(p, encoding="utf-8", newline="")
    )


def _find_key(fieldnames: Iterable[str], candidates: Iterable[str]) -> str | None:
    lowered = {str(f).strip().lower(): str(f) for f in fieldnames if f}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    # Fall back to a substring match ("TDL (IDG)" etc.)
    for cand in candidates:
        for low, original in lowered.items():
            if cand in low:
                return original
    return None


def _normalise_tdl(value: str) -> str | None:
    v = (value or "").strip().lower()
    for level in TDL_LEVELS:
        if v == level.lower():
            return level
    return None


def load_tdl(path: str | Path) -> dict[str, str]:
    """symbol -> TDL level, from a Pharos TSV/CSV export or a GraphQL JSON dump."""
    p = Path(path)
    if p.suffix == ".json" or p.name.endswith(".json.gz"):
        return _load_tdl_json(p)
    return _load_tdl_table(p)


def _load_tdl_table(path: Path) -> dict[str, str]:
    with _open(path) as fh:
        sample = fh.read(8192)
        fh.seek(0)
        delimiter = "\t" if sample.count("\t") >= sample.count(",") else ","
        reader = csv.DictReader(fh, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError(f"no header row in Pharos export: {path}")
        sym_key = _find_key(reader.fieldnames, _SYMBOL_KEYS)
        tdl_key = _find_key(reader.fieldnames, _TDL_KEYS)
        if sym_key is None or tdl_key is None:
            raise ValueError(
                f"could not find symbol and TDL columns in {path}.\n"
                f"  columns present: {list(reader.fieldnames)}\n"
                f"  wanted a symbol column among {_SYMBOL_KEYS}\n"
                f"  and a TDL column among {_TDL_KEYS}"
            )
        out: dict[str, str] = {}
        for row in reader:
            symbol = (row.get(sym_key) or "").strip().upper()
            tdl = _normalise_tdl(row.get(tdl_key) or "")
            if symbol and tdl:
                out[symbol] = tdl
    if not out:
        raise ValueError(f"parsed 0 TDL assignments from {path}; check the export")
    return out


def _load_tdl_json(path: Path) -> dict[str, str]:
    with _open(path) as fh:
        payload = json.load(fh)

    records: list[Mapping[str, object]] = []

    def _walk(node: object) -> None:
        if isinstance(node, list):
            for item in node:
                _walk(item)
        elif isinstance(node, dict):
            if any(k in node for k in ("sym", "symbol")) and "tdl" in node:
                records.append(node)
            else:
                for value in node.values():
                    _walk(value)

    _walk(payload)
    out: dict[str, str] = {}
    for rec in records:
        symbol = str(rec.get("sym") or rec.get("symbol") or "").strip().upper()
        tdl = _normalise_tdl(str(rec.get("tdl") or ""))
        if symbol and tdl:
            out[symbol] = tdl
    if not out:
        raise ValueError(f"parsed 0 TDL assignments from {path}")
    return out


def tdl_is_thin(tdl: str | None) -> bool | None:
    """True for ``Tdark``, the operational definition of literature-thin.

    Returns ``None`` for an unknown/missing TDL so that missingness is never silently
    folded into "not thin".
    """
    if tdl is None:
        return None
    level = _normalise_tdl(tdl)
    if level is None:
        return None
    return level == "Tdark"
