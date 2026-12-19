"""A minimal OBO 1.2 reader: just enough of the GO term graph to map terms to a slim.

Why this exists
---------------
PROJECT_SPEC.md §3.1 constrains the arm-5a/5b pairing to partners in a *different GO
slim category*. Satisfying that needs two things this repository did not have: the
official slim vocabulary (``goslim_generic.obo``) and the term graph needed to decide
which slim term a specific annotation rolls up to (``go-basic.obo``).

Before these files, the only available surrogate was "the gene's most frequently
annotated molecular-function term", which is not a slim at all. Measured on the
published strata table it put **10,589 of 17,693 genes (60%) into GO:0005515, protein
binding**, and left 1,114 categories holding exactly one gene. That is worse than
useless for the constraint: a "different category" test against a 60% bucket is
satisfied only by the complement, which is enriched for genes with few function
annotations -- that is, for literature-thin genes. The pairing would then have handed
deep genes thin partners systematically, which is a depth-correlated confound inside the
control arm itself.

Scope
-----
Only what the slim mapping needs: term ids, names, namespaces, obsolescence, ``alt_id``
aliases, and the ``is_a`` / ``part_of`` parent edges. Nothing here interprets biology;
it walks a DAG. A full ontology library would do more, and is a dependency this project
does not otherwise need.

The ``go-basic`` release is deliberate: it is pre-filtered to ``is_a`` and ``part_of``
and is guaranteed acyclic, so ancestor walks terminate and a term's category does not
depend on which ``regulates`` edge happened to be followed first.
"""

from __future__ import annotations

import gzip
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "Term",
    "Ontology",
    "parse_obo",
    "load_slim_ids",
    "map_to_slim",
    "slim_lookup",
    "ASPECT_NAMESPACE",
    "ASPECT_ROOTS",
    "OboError",
]


class OboError(RuntimeError):
    """Raised when an OBO file cannot be read as a usable term graph."""


#: GAF aspect letter -> OBO namespace.
ASPECT_NAMESPACE: dict[str, str] = {
    "F": "molecular_function",
    "P": "biological_process",
    "C": "cellular_component",
}

#: The three aspect roots. They are *in* the generic slim, and they carry no
#: information: every gene with any annotation in an aspect rolls up to its root, so a
#: category of "molecular_function" would make the distant constraint vacuous for most
#: of the universe. Excluded from category selection by default, not from the graph.
ASPECT_ROOTS: frozenset[str] = frozenset({"GO:0003674", "GO:0008150", "GO:0005575"})


@dataclass(frozen=True)
class Term:
    id: str
    name: str = ""
    namespace: str = ""
    parents: frozenset[str] = frozenset()
    obsolete: bool = False
    subsets: frozenset[str] = frozenset()


@dataclass
class Ontology:
    """Terms plus the alias map, with ancestor queries memoised."""

    terms: dict[str, Term] = field(default_factory=dict)
    #: ``alt_id`` -> primary id. GAF files do cite alt ids.
    aliases: dict[str, str] = field(default_factory=dict)
    _ancestor_cache: dict[str, frozenset[str]] = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return len(self.terms)

    def __contains__(self, term_id: object) -> bool:
        return isinstance(term_id, str) and self.resolve(term_id) is not None

    def resolve(self, term_id: str) -> str | None:
        """Primary id for ``term_id``, following ``alt_id``; None if unknown."""
        if term_id in self.terms:
            return term_id
        return self.aliases.get(term_id)

    def name_of(self, term_id: str) -> str:
        primary = self.resolve(term_id)
        return self.terms[primary].name if primary else ""

    def ancestors(self, term_id: str, *, include_self: bool = True) -> frozenset[str]:
        """All ids reachable upward from ``term_id`` over ``is_a`` / ``part_of``.

        Unknown ids give an empty set rather than raising: a GAF can cite a term the
        ontology release has since retired, and losing one annotation is the right
        outcome, not losing the run.
        """
        primary = self.resolve(term_id)
        if primary is None:
            return frozenset()
        cached = self._ancestor_cache.get(primary)
        if cached is None:
            seen = {primary}
            queue = deque([primary])
            while queue:
                node = queue.popleft()
                for parent in self.terms[node].parents:
                    if parent in self.terms and parent not in seen:
                        seen.add(parent)
                        queue.append(parent)
            cached = frozenset(seen)
            self._ancestor_cache[primary] = cached
        return cached if include_self else cached - {primary}

    def depth(self, term_id: str) -> int:
        """Longest upward path length to a root. Used as a specificity score.

        Longest, not shortest: a term reachable from a root by both a short and a long
        path is as specific as its longest derivation makes it, and the shortest path
        would flatten exactly the deep branches this is meant to rank.
        """
        primary = self.resolve(term_id)
        if primary is None:
            return -1
        memo: dict[str, int] = {}

        def _walk(node: str, stack: frozenset[str]) -> int:
            if node in memo:
                return memo[node]
            parents = [p for p in self.terms[node].parents if p in self.terms and p not in stack]
            value = 0 if not parents else 1 + max(_walk(p, stack | {node}) for p in parents)
            memo[node] = value
            return value

        return _walk(primary, frozenset())

    def in_namespace(self, namespace: str) -> set[str]:
        return {t.id for t in self.terms.values() if t.namespace == namespace}


def _open(path: str | Path):
    p = Path(path)
    return gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else open(p, encoding="utf-8")


def _stanzas(path: str | Path) -> Iterator[tuple[str, dict[str, list[str]]]]:
    """Yield ``(stanza_type, fields)`` pairs. Header lines are yielded as type ''."""
    kind = ""
    fields: dict[str, list[str]] = {}
    with _open(path) as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line.startswith("[") and line.endswith("]"):
                if fields or kind:
                    yield kind, fields
                kind, fields = line[1:-1], {}
                continue
            if not line or line.startswith("!"):
                continue
            key, sep, value = line.partition(":")
            if not sep:
                continue
            # Trailing comments: "is_a: GO:0005515 ! protein binding".
            value = value.split("!", 1)[0].strip()
            fields.setdefault(key.strip(), []).append(value)
    if fields or kind:
        yield kind, fields


def parse_obo(path: str | Path, *, keep_obsolete: bool = False) -> Ontology:
    """Read an OBO file into an :class:`Ontology`.

    Obsolete terms are dropped by default. They have no parents in ``go-basic`` (the
    release detaches them), so keeping them would create isolated nodes that silently
    map to no category.
    """
    onto = Ontology()
    for kind, fields in _stanzas(path):
        if kind != "Term":
            continue
        ids = fields.get("id", [])
        if not ids:
            continue
        term_id = ids[0]
        obsolete = any(v.lower() == "true" for v in fields.get("is_obsolete", []))
        if obsolete and not keep_obsolete:
            continue
        parents = set(fields.get("is_a", []))
        for rel in fields.get("relationship", []):
            kind_, _, target = rel.partition(" ")
            if kind_ == "part_of" and target:
                parents.add(target.strip())
        onto.terms[term_id] = Term(
            id=term_id,
            name=(fields.get("name") or [""])[0],
            namespace=(fields.get("namespace") or [""])[0],
            parents=frozenset(parents),
            obsolete=obsolete,
            subsets=frozenset(fields.get("subset", [])),
        )
        for alt in fields.get("alt_id", []):
            onto.aliases[alt] = term_id

    if not onto.terms:
        raise OboError(
            f"{path} yielded no [Term] stanzas. An OBO file begins with a header and "
            "then repeats '[Term]' blocks; this file is probably HTML (a redirect or an "
            "error page saved as .obo) or truncated."
        )
    # Aliases must not shadow primaries.
    onto.aliases = {a: p for a, p in onto.aliases.items() if a not in onto.terms}
    return onto


def load_slim_ids(path: str | Path, *, namespace: str | None = None) -> set[str]:
    """The set of term ids a slim file defines, optionally one namespace only."""
    slim = parse_obo(path, keep_obsolete=True)
    ids = {
        t.id
        for t in slim.terms.values()
        if namespace is None or t.namespace in ("", namespace)
    }
    if not ids:
        raise OboError(f"{path} defines no terms in namespace {namespace!r}")
    return ids


def map_to_slim(
    term_ids: Iterable[str],
    ontology: Ontology,
    slim_ids: Iterable[str],
    *,
    exclude: Iterable[str] = ASPECT_ROOTS,
) -> set[str]:
    """Slim terms that ``term_ids`` roll up to (the classic map2slim reduction)."""
    slim = set(slim_ids) - set(exclude)
    hit: set[str] = set()
    for term_id in term_ids:
        hit |= ontology.ancestors(term_id) & slim
    return hit


def slim_lookup(ontology: Ontology, slim_ids: Iterable[str]) -> Mapping[str, str]:
    """slim id -> human-readable name, for tables and for arm 6's class phrases."""
    return {s: ontology.name_of(s) for s in slim_ids if ontology.resolve(s)}
