"""Seeded gene pairings for the mismatch and near-neighbour arms.

PROJECT_SPEC.md §3.1: pair genes by a fixed seeded permutation, stratified so that the
"random other gene" of arms 5a/5b is genuinely **distant** (different GO slim category
*and* STRING distance >= 3) and the partner in arm 9 is genuinely **close** (same Pfam
family or a shared GO molecular-function leaf). The same pairing is held across all
datasets, so it is computed once over the union gene set, persisted, and loaded.

A pairing is a permutation with forbidden positions. Greedy assignment can paint itself
into a corner, so :func:`build_pairing` uses a seeded randomised greedy pass (rarest
candidate first) followed by a swap-repair pass, and reports anything left unmatched
rather than silently pairing a gene with itself.
"""

from __future__ import annotations

import json
import random
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["Pairing", "build_pairing", "neighbourhood_within", "PairingError"]


class PairingError(RuntimeError):
    """Raised when a pairing cannot satisfy its constraints."""


@dataclass
class Pairing:
    """A gene -> partner map plus the provenance needed to reproduce it."""

    kind: str  # "distant" | "near"
    seed: int
    partners: dict[str, str] = field(default_factory=dict)
    unmatched: list[str] = field(default_factory=list)
    constraints: dict[str, object] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.partners)

    def __contains__(self, gene: object) -> bool:
        return gene in self.partners

    def get(self, gene: str) -> str | None:
        return self.partners.get(gene)

    def require(self, gene: str) -> str:
        if gene not in self.partners:
            raise PairingError(
                f"no {self.kind} partner for {gene!r}. Perturbations without a valid "
                "partner must be dropped from the affected arms, not paired arbitrarily."
            )
        return self.partners[gene]

    @property
    def coverage(self) -> float:
        total = len(self.partners) + len(self.unmatched)
        return len(self.partners) / total if total else 0.0

    def is_symmetric(self) -> bool:
        return all(self.partners.get(v) == k for k, v in self.partners.items())

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "seed": self.seed,
            "constraints": self.constraints,
            "n_matched": len(self.partners),
            "n_unmatched": len(self.unmatched),
            "coverage": round(self.coverage, 4),
            "partners": self.partners,
            "unmatched": self.unmatched,
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True))
        return p

    @classmethod
    def load(cls, path: str | Path) -> Pairing:
        data = json.loads(Path(path).read_text())
        return cls(
            kind=data["kind"],
            seed=int(data["seed"]),
            partners=dict(data["partners"]),
            unmatched=list(data.get("unmatched", [])),
            constraints=dict(data.get("constraints", {})),
        )


def neighbourhood_within(
    graph: Mapping[str, Iterable[str]],
    source: str,
    radius: int,
) -> set[str]:
    """All nodes within ``radius`` hops of ``source`` (inclusive), by BFS.

    ``radius=2`` gives everything at STRING distance <= 2, so the complement is the
    "distance >= 3" set the spec asks for.
    """
    seen = {source}
    frontier = deque([(source, 0)])
    while frontier:
        node, depth = frontier.popleft()
        if depth >= radius:
            continue
        for nb in graph.get(node, ()):  # type: ignore[arg-type]
            if nb not in seen:
                seen.add(nb)
                frontier.append((nb, depth + 1))
    return seen


def _distant_candidates(
    genes: Sequence[str],
    go_slim: Mapping[str, str] | None,
    string_graph: Mapping[str, Iterable[str]] | None,
    min_string_distance: int,
) -> dict[str, set[str]]:
    gene_set = set(genes)
    excluded: dict[str, set[str]] = {}
    for g in genes:
        bad = {g}
        if string_graph is not None and min_string_distance > 1:
            bad |= neighbourhood_within(string_graph, g, min_string_distance - 1) & gene_set
        excluded[g] = bad

    candidates: dict[str, set[str]] = {}
    for g in genes:
        slim_g = go_slim.get(g) if go_slim else None
        allowed = set()
        for h in genes:
            if h in excluded[g] or g in excluded.get(h, set()):
                continue
            if go_slim is not None:
                slim_h = go_slim.get(h)
                # Unknown category cannot be shown to differ -> treat as ineligible.
                if slim_g is None or slim_h is None or slim_g == slim_h:
                    continue
            allowed.add(h)
        candidates[g] = allowed
    return candidates


def _near_candidates(
    genes: Sequence[str],
    families: Mapping[str, Iterable[str]],
) -> dict[str, set[str]]:
    """Candidates sharing at least one family/GO-MF-leaf label."""
    by_label: dict[str, set[str]] = {}
    for g in genes:
        for label in families.get(g, ()) or ():
            by_label.setdefault(str(label), set()).add(g)

    candidates: dict[str, set[str]] = {}
    for g in genes:
        allowed: set[str] = set()
        for label in families.get(g, ()) or ():
            allowed |= by_label.get(str(label), set())
        allowed.discard(g)
        candidates[g] = allowed
    return candidates


def _match(
    genes: Sequence[str],
    candidates: Mapping[str, set[str]],
    rng: random.Random,
    *,
    symmetric: bool,
    max_repair_passes: int = 200,
) -> tuple[dict[str, str], list[str]]:
    """Randomised greedy assignment, rarest-first, then swap repair."""
    order = sorted(genes, key=lambda g: (len(candidates.get(g, ())), g))
    partners: dict[str, str] = {}
    used: set[str] = set()

    for g in order:
        if g in partners:
            continue
        # Only `used` constrains: in a general permutation a gene that is already
        # someone's partner (has an incoming edge) still needs an outgoing edge of its
        # own. Excluding `partners` keys here would leave such genes unmatched.
        pool = [h for h in candidates.get(g, ()) if h not in used]
        if not pool:
            continue
        pick = rng.choice(sorted(pool))
        partners[g] = pick
        if symmetric:
            partners[pick] = g
            used.update({g, pick})
        else:
            used.add(pick)

    unmatched = [g for g in genes if g not in partners]

    # Repair: for each unmatched gene, try to free a partner by re-pointing a matched
    # gene at some other candidate.
    for _ in range(max_repair_passes):
        if not unmatched:
            break
        progressed = False
        for g in list(unmatched):
            for h in sorted(candidates.get(g, ())):
                holder = next((k for k, v in partners.items() if v == h), None)
                if holder is None:
                    continue
                alternatives = [
                    x
                    for x in candidates.get(holder, ())
                    if x != h and x not in partners.values() and x != holder
                ]
                if not alternatives:
                    continue
                partners[holder] = rng.choice(sorted(alternatives))
                partners[g] = h
                if symmetric:
                    partners[h] = g
                unmatched.remove(g)
                progressed = True
                break
        if not progressed:
            break

    # Never allow a self-pair to slip through.
    for g, h in list(partners.items()):
        if g == h:
            del partners[g]
            unmatched.append(g)

    return partners, sorted(set(unmatched))


def build_pairing(
    genes: Iterable[str],
    *,
    kind: str = "distant",
    seed: int = 20260101,
    go_slim: Mapping[str, str] | None = None,
    string_graph: Mapping[str, Iterable[str]] | None = None,
    families: Mapping[str, Iterable[str]] | None = None,
    min_string_distance: int = 3,
    symmetric: bool = False,
) -> Pairing:
    """Build a seeded, constraint-respecting pairing over ``genes``.

    Parameters
    ----------
    kind
        ``"distant"`` for arms 5a/5b (different GO slim category and STRING distance
        >= ``min_string_distance``), or ``"near"`` for arm 9 (shared family label).
    symmetric
        When true, pairs are mutual (``a->b`` implies ``b->a``). Mutual pairs halve the
        number of distinct sentences in play, which is usually *not* what you want for
        arm 5a; default is a general permutation.
    """
    gene_list = sorted({str(g).upper() for g in genes})
    if len(gene_list) < 2:
        raise PairingError(f"need at least 2 genes to pair, got {len(gene_list)}")

    rng = random.Random(seed)

    if kind == "distant":
        candidates = _distant_candidates(gene_list, go_slim, string_graph, min_string_distance)
        constraints: dict[str, object] = {
            "different_go_slim": go_slim is not None,
            "min_string_distance": min_string_distance if string_graph is not None else None,
            "n_genes": len(gene_list),
            "symmetric": symmetric,
        }
    elif kind == "near":
        if not families:
            raise PairingError(
                "near-neighbour pairing requires family labels (Pfam family or GO "
                "molecular-function leaf) per gene"
            )
        candidates = _near_candidates(gene_list, families)
        constraints = {
            "shared_family_label": True,
            "n_genes": len(gene_list),
            "symmetric": symmetric,
        }
    else:
        raise PairingError(f"unknown pairing kind {kind!r}; expected 'distant' or 'near'")

    partners, unmatched = _match(gene_list, candidates, rng, symmetric=symmetric)

    pairing = Pairing(
        kind=kind,
        seed=seed,
        partners=partners,
        unmatched=unmatched,
        constraints=constraints,
    )
    _validate(pairing, candidates)
    return pairing


def _validate(pairing: Pairing, candidates: Mapping[str, set[str]]) -> None:
    """Post-hoc check that every assigned pair satisfies its constraint."""
    violations = [
        (g, h) for g, h in pairing.partners.items() if g == h or h not in candidates.get(g, ())
    ]
    if violations:
        raise PairingError(
            f"{len(violations)} pairs violate the {pairing.kind} constraint, "
            f"e.g. {violations[:5]}. This is a bug in the matcher."
        )
