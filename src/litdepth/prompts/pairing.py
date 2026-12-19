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
from collections.abc import Callable, Iterable, Mapping, Sequence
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
    #: gene -> the constraints its pair could not be checked against. A gene with no GO
    #: slim category cannot be shown to differ from its partner; the pair is kept on the
    #: STRING-distance constraint alone and recorded here, so the analysis can be redone
    #: on verified pairs only. Empty is the good case, not the default case.
    unverified: dict[str, list[str]] = field(default_factory=dict)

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
            "n_unverified": len(self.unverified),
            "partners": self.partners,
            "unmatched": self.unmatched,
            "unverified": self.unverified,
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
            unverified={k: list(v) for k, v in (data.get("unverified") or {}).items()},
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


def _as_label_set(value: object) -> frozenset[str]:
    """Normalise a category value to a set. A bare string is a one-element set."""
    if value is None:
        return frozenset()
    if isinstance(value, str):
        return frozenset({value})
    return frozenset(str(v) for v in value)  # type: ignore[union-attr]


def _distant_eligibility(
    genes: Sequence[str],
    go_slim: Mapping[str, object] | None,
    string_graph: Mapping[str, Iterable[str]] | None,
    min_string_distance: int,
    *,
    allow_unverified_category: bool = True,
) -> tuple[Callable[[str, str], bool], dict[str, frozenset[str]]]:
    """Eligible partners per gene, plus the normalised category sets.

    The category test is **disjointness**, not inequality. A gene carries 4.44 GO slim
    categories on average (``litdepth.strata.function``), so "different category" has to
    mean "shares none of them"; for a gene with a single category the two tests coincide.

    ``allow_unverified_category`` governs the genes with no category at all. Treating
    them as ineligible is the superficially safe choice and the wrong one: 13% of
    protein-coding genes have no GO function or process annotation, and they are
    overwhelmingly the literature-thin ones (median log publication count 2.77 against
    4.20, 68% Tdark against 17%). Excluding them would delete most of the thin stratum
    from arms 5a/5b -- the stratum the whole slope is estimated over -- and it would do
    so invisibly. They stay in, constrained by STRING distance alone, and every pair
    resting on that weaker guarantee is listed in ``Pairing.unverified`` so the analysis
    can repeat itself on the verified subset.
    """
    gene_set = set(genes)
    cats: dict[str, frozenset[str]] = (
        {g: _as_label_set(go_slim.get(g)) for g in genes} if go_slim is not None else {}
    )

    # Neighbourhoods are computed on demand and kept: at the full gene set most pairs
    # are never tested, so expanding all of them up front is wasted work, and the ones
    # that are tested are tested many times.
    radius = min_string_distance - 1
    near_cache: dict[str, frozenset[str]] = {}

    def too_close(gene: str) -> frozenset[str]:
        if string_graph is None or radius < 1:
            return frozenset()
        hit = near_cache.get(gene)
        if hit is None:
            hit = frozenset(neighbourhood_within(string_graph, gene, radius) & gene_set)
            near_cache[gene] = hit
        return hit

    def eligible(g: str, h: str) -> bool:
        if g == h:
            return False
        # Both directions. STRING is undirected, so for a well-formed graph the second
        # test is redundant -- but a caller can hand in a half-built adjacency, and a
        # silently one-sided distance constraint is exactly the kind of thing that looks
        # fine in the report and is wrong in the data.
        if h in too_close(g) or g in too_close(h):
            return False
        if go_slim is not None and not _category_ok(
            cats.get(g, frozenset()),
            cats.get(h, frozenset()),
            allow_unverified=allow_unverified_category,
        ):
            return False
        return True

    return eligible, cats


def _expand_candidates(
    genes: Sequence[str],
    eligible: Callable[[str, str], bool],
) -> dict[str, set[str]]:
    """Materialise the full candidate sets. Quadratic in both time and memory.

    Only for gene sets small enough that the exhaustive matcher is worth its better
    feasibility behaviour; :func:`build_pairing` chooses.
    """
    return {g: {h for h in genes if eligible(g, h)} for g in genes}


def _match_sampled(
    genes: Sequence[str],
    eligible: Callable[[str, str], bool],
    rng: random.Random,
    *,
    symmetric: bool,
    max_draws: int = 64,
    scan_limit: int = 4000,
) -> tuple[dict[str, str], list[str]]:
    """Assign partners by seeded rejection sampling, for large gene sets.

    The exhaustive matcher needs every candidate set in memory; at 19,088 genes with a
    loose constraint that is hundreds of millions of entries, so it is not an option. The
    constraint being loose is also what makes sampling work: a uniformly drawn partner is
    eligible most of the time, so a bounded number of draws finds one. Genes that fail
    every draw get a bounded linear scan, and genes that fail that too are returned
    unmatched -- the same contract as the exhaustive path, which also leaves genuinely
    infeasible genes unmatched rather than pairing them wrongly.

    Determinism comes from ``rng``: same seed, same gene list, same pairing.
    """
    order = list(genes)
    rng.shuffle(order)
    pool = list(genes)
    rng.shuffle(pool)
    pool_index = {g: i for i, g in enumerate(pool)}

    def take(gene: str) -> None:
        """Remove ``gene`` from the pool in O(1) by swapping it with the last entry."""
        i = pool_index.pop(gene)
        last = pool[-1]
        pool[i] = last
        pool_index[last] = i
        pool.pop()

    partners: dict[str, str] = {}
    for g in order:
        if g in partners:
            continue
        pick: str | None = None
        for _ in range(max_draws):
            if not pool:
                break
            h = pool[rng.randrange(len(pool))]
            if h != g and eligible(g, h):
                pick = h
                break
        if pick is None:
            # Bounded scan over a random window of the pool.
            window = pool if len(pool) <= scan_limit else rng.sample(pool, scan_limit)
            for h in window:
                if h != g and eligible(g, h):
                    pick = h
                    break
        if pick is None:
            continue
        partners[g] = pick
        take(pick)
        if symmetric:
            partners[pick] = g
            if g in pool_index:
                take(g)

    unmatched = sorted(g for g in genes if g not in partners)
    return partners, unmatched


def _category_ok(
    cats_g: frozenset[str],
    cats_h: frozenset[str],
    *,
    allow_unverified: bool,
) -> bool:
    if not cats_g or not cats_h:
        return allow_unverified
    return cats_g.isdisjoint(cats_h)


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
    #: target -> the gene pointing at it. The repair pass needs this lookup for every
    #: (unmatched gene, candidate) it considers; scanning ``partners`` for it instead
    #: makes the pass quadratic in the number of assignments, which at 19,088 genes does
    #: not finish. Kept in step with ``partners`` by both phases.
    holder_of: dict[str, str] = {}

    def assign(source: str, target: str) -> None:
        previous = partners.get(source)
        if previous is not None and holder_of.get(previous) == source:
            del holder_of[previous]
            used.discard(previous)
        partners[source] = target
        holder_of[target] = source
        used.add(target)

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
        assign(g, pick)
        if symmetric:
            assign(pick, g)

    unmatched = [g for g in genes if g not in partners]

    # Repair: for each unmatched gene, try to free a partner by re-pointing a matched
    # gene at some other candidate.
    for _ in range(max_repair_passes):
        if not unmatched:
            break
        progressed = False
        for g in list(unmatched):
            for h in sorted(candidates.get(g, ())):
                holder = holder_of.get(h)
                if holder is None:
                    continue
                alternatives = [
                    x
                    for x in candidates.get(holder, ())
                    if x != h and x not in used and x != holder
                ]
                if not alternatives:
                    continue
                assign(holder, rng.choice(sorted(alternatives)))
                assign(g, h)
                if symmetric:
                    assign(h, g)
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
    go_slim: Mapping[str, object] | None = None,
    string_graph: Mapping[str, Iterable[str]] | None = None,
    families: Mapping[str, Iterable[str]] | None = None,
    min_string_distance: int = 3,
    symmetric: bool = False,
    allow_unverified_category: bool = True,
    exhaustive_max: int = 2000,
    max_draws: int = 64,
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
    allow_unverified_category
        Whether a gene with no GO slim category may still be paired, on the STRING
        constraint alone. Default true, and the reasoning is in
        ``_distant_eligibility``: the uncategorised genes are the thin ones.
    exhaustive_max
        Gene sets at or below this size use the exhaustive matcher, which materialises
        every candidate set and repairs its own dead ends. Above it those sets do not fit
        in memory -- 19,088 genes under a loose constraint is of order 3e8 entries -- and
        a seeded rejection sampler is used instead. Both are deterministic for a seed;
        the sampler leaves more genes unmatched when the constraint is tight, which is
        why the threshold exists rather than always sampling.
    """
    gene_list = sorted({str(g).upper() for g in genes})
    if len(gene_list) < 2:
        raise PairingError(f"need at least 2 genes to pair, got {len(gene_list)}")

    rng = random.Random(seed)

    cats: dict[str, frozenset[str]] = {}
    strategy = "exhaustive" if len(gene_list) <= exhaustive_max else "sampled"
    if kind == "distant":
        eligible, cats = _distant_eligibility(
            gene_list,
            go_slim,
            string_graph,
            min_string_distance,
            allow_unverified_category=allow_unverified_category,
        )
        constraints: dict[str, object] = {
            "disjoint_go_slim_categories": go_slim is not None,
            "min_string_distance": min_string_distance if string_graph is not None else None,
            "allow_unverified_category": allow_unverified_category,
            "strategy": strategy,
            "n_genes": len(gene_list),
            "n_genes_without_category": (
                sum(1 for g in gene_list if not cats.get(g)) if go_slim is not None else None
            ),
            "symmetric": symmetric,
        }
    elif kind == "near":
        if not families:
            raise PairingError(
                "near-neighbour pairing requires family labels (Pfam family or GO "
                "molecular-function leaf) per gene"
            )
        near = _near_candidates(gene_list, families)

        def eligible(g: str, h: str) -> bool:  # noqa: F811
            return g != h and h in near.get(g, ())

        # Family buckets are small by construction (a label shared by more than a few
        # hundred genes is not a family and is filtered upstream), so the candidate sets
        # fit and the better matcher is always affordable here.
        strategy = "exhaustive"
        constraints = {
            "shared_family_label": True,
            "strategy": strategy,
            "n_genes": len(gene_list),
            "symmetric": symmetric,
        }
    else:
        raise PairingError(f"unknown pairing kind {kind!r}; expected 'distant' or 'near'")

    if kind == "near":
        partners, unmatched = _match(gene_list, near, rng, symmetric=symmetric)
    elif strategy == "exhaustive":
        partners, unmatched = _match(
            gene_list, _expand_candidates(gene_list, eligible), rng, symmetric=symmetric
        )
    else:
        partners, unmatched = _match_sampled(
            gene_list, eligible, rng, symmetric=symmetric, max_draws=max_draws
        )

    # Which assigned pairs rest on a constraint that could not actually be checked.
    unverified: dict[str, list[str]] = {}
    if kind == "distant" and go_slim is not None:
        for g, h in partners.items():
            if not cats.get(g) or not cats.get(h):
                unverified[g] = ["different_go_slim_category"]

    pairing = Pairing(
        kind=kind,
        seed=seed,
        partners=partners,
        unmatched=unmatched,
        constraints=constraints,
        unverified=unverified,
    )
    _validate(pairing, eligible)
    return pairing


def _validate(pairing: Pairing, eligible: Callable[[str, str], bool]) -> None:
    """Re-test every assigned pair against the constraint itself.

    Checking against the predicate rather than against the candidate sets means the
    check does not depend on the bookkeeping it is auditing: a matcher that corrupted
    its own candidate cache would still be caught.
    """
    violations = [(g, h) for g, h in pairing.partners.items() if g == h or not eligible(g, h)]
    if violations:
        raise PairingError(
            f"{len(violations)} pairs violate the {pairing.kind} constraint, "
            f"e.g. {violations[:5]}. This is a bug in the matcher."
        )
