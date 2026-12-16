"""STRING: network hub degree (confounder) and the graph used for pairing constraints.

PROJECT_SPEC.md §4.3 lists STRING degree at a fixed confidence threshold as a
confounder; §3.1 additionally requires STRING distance >= 3 between the genes paired in
arms 5a/5b.

The human links file is ~12M rows, so it is streamed. The ``combined_score`` threshold
is a free parameter and is recorded in the output: degree is meaningless without it.
"""

from __future__ import annotations

import gzip
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

__all__ = [
    "DEFAULT_SCORE_THRESHOLD",
    "load_string_aliases",
    "iter_links",
    "build_graph",
    "degree_table",
]

#: STRING's own "high confidence" cutoff. 400 is "medium". Fixed per run and recorded.
DEFAULT_SCORE_THRESHOLD = 700


def _open(path: str | Path):
    p = Path(path)
    return gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else open(p, encoding="utf-8")


def load_string_aliases(info_path: str | Path) -> dict[str, str]:
    """STRING protein id (``9606.ENSP...``) -> preferred gene name, uppercased."""
    mapping: dict[str, str] = {}
    with _open(info_path) as fh:
        for i, line in enumerate(fh):
            if i == 0 and line.lower().startswith(
                ("#", "string_protein_id", "protein_external_id")
            ):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            protein_id, name = parts[0].strip(), parts[1].strip()
            if protein_id and name:
                mapping[protein_id] = name.upper()
    if not mapping:
        raise ValueError(f"parsed 0 STRING aliases from {info_path}")
    return mapping


def iter_links(
    links_path: str | Path,
    *,
    threshold: int = DEFAULT_SCORE_THRESHOLD,
    aliases: dict[str, str] | None = None,
) -> Iterator[tuple[str, str, int]]:
    """Yield ``(a, b, score)`` for links at or above ``threshold``.

    Node names are gene symbols when ``aliases`` is given, STRING protein ids otherwise.
    """
    with _open(links_path) as fh:
        first = fh.readline()
        if first and not first.lower().startswith("protein1"):
            fh.seek(0)
        for line in fh:
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                score = int(parts[-1])
            except ValueError:
                continue
            if score < threshold:
                continue
            a, b = parts[0], parts[1]
            if aliases is not None:
                a_name, b_name = aliases.get(a), aliases.get(b)
                if a_name is None or b_name is None:
                    continue
                a, b = a_name, b_name
            if a == b:
                continue
            yield a, b, score


def build_graph(
    links_path: str | Path,
    *,
    aliases: dict[str, str] | None = None,
    threshold: int = DEFAULT_SCORE_THRESHOLD,
    restrict_to: Iterable[str] | None = None,
) -> dict[str, set[str]]:
    """Undirected adjacency built from thresholded links.

    ``restrict_to`` keeps only edges where *both* endpoints are in the set. Note the
    consequence for pairing: a restricted graph understates distance, so build the graph
    over the full proteome when it is used for the STRING-distance >= 3 constraint.
    """
    keep = {g.upper() for g in restrict_to} if restrict_to is not None else None
    graph: dict[str, set[str]] = defaultdict(set)
    for a, b, _score in iter_links(links_path, threshold=threshold, aliases=aliases):
        if keep is not None and (a not in keep or b not in keep):
            continue
        graph[a].add(b)
        graph[b].add(a)
    return dict(graph)


def degree_table(
    graph: dict[str, set[str]],
    *,
    threshold: int = DEFAULT_SCORE_THRESHOLD,
) -> object:
    """Per-gene degree as a DataFrame, with the threshold recorded in a column."""
    import numpy as np
    import pandas as pd

    symbols = sorted(graph)
    degrees = [len(graph[s]) for s in symbols]
    return pd.DataFrame(
        {
            "symbol": symbols,
            "string_degree": degrees,
            "log1p_string_degree": np.log1p(degrees),
            "string_score_threshold": threshold,
        }
    )
