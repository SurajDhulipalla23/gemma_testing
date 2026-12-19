"""Gene function annotations for the arm inputs: slim categories and family labels.

PROJECT_SPEC.md §3.1 constrains two of the arms by function rather than by literature
depth:

* arms 5a/5b need partners in a **different GO slim category** at **STRING distance >= 3**
* arm 9 needs a partner in the **same Pfam family or sharing a GO molecular-function leaf**

and arm 6 needs a **coarse class** phrase to put in the prompt. All three are computed
here, in one pass over the GAF, because that file is ~10M lines and reading it three
times is the slowest thing this pipeline would do.

Two decisions in here are load-bearing, and both were made from measurements rather than
from taste. They are recorded in ``prereg/deviations.md`` §29.

**All evidence codes, not experimental ones.** Everywhere else in this project the GAF
is filtered to experimental evidence, because the question is what the *literature*
knows. Here the question is what the *protein does*, and the filter inverts into a trap:
restricted to experimental codes, only 55.5% of protein-coding genes get any slim
category at all, against 86.9% with all codes, and the genes that drop out are
overwhelmingly the literature-thin ones. Pairing is a constraint on eligibility, so an
eligibility rule that correlates with depth would quietly remove the thin stratum from
the control arms -- the exact stratum the LDS is estimated on. An IEA annotation is poor
evidence about biology and perfectly good evidence about which bucket a gene belongs in.

**Category sets, not one category per gene.** 4.44 slim categories per annotated gene is
the measured mean. Collapsing that to "the" category throws away most of what makes two
genes functionally distinct, so :func:`gene_slim_categories` returns sets and the
distant-pairing constraint is *disjointness*. For a gene with exactly one category this
is identical to the old equality test; for everything else it is strictly stronger.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from litdepth.strata.goa import iter_gaf
from litdepth.strata.obo import ASPECT_ROOTS, Ontology

__all__ = [
    "FunctionAnnotations",
    "read_function_annotations",
    "specific_mf_labels",
    "family_labels",
    "most_specific",
    "DEFAULT_MAX_LABEL_GENES",
    "DEFAULT_MIN_LABEL_GENES",
]

#: A GO molecular-function term shared by more than this many genes is not a "family".
#: ``protein binding`` (GO:0005515) is annotated to over ten thousand human genes; using
#: it as a family label would make arm 9's "same-family partner" an arbitrary gene, which
#: is arm 5a. 200 is the knee of the coverage curve: 50 -> 50.4% of genes get a label,
#: 100 -> 56.5%, 200 -> 62.9%, 500 -> 75.6%, and past 200 the terms being admitted are
#: the broad ones the cap exists to exclude.
DEFAULT_MAX_LABEL_GENES: int = 200

#: A label held by one gene cannot pair it with anybody, and as an arm-6 class it would
#: name the gene outright.
DEFAULT_MIN_LABEL_GENES: int = 2


@dataclass
class FunctionAnnotations:
    """One pass over the GAF, reduced to what the arms need."""

    #: symbol -> slim category ids (F and P aspects pooled; see module docstring).
    slim: dict[str, frozenset[str]] = field(default_factory=dict)
    #: symbol -> slim category ids, per aspect, for arm 6's class choice.
    slim_by_aspect: dict[str, dict[str, frozenset[str]]] = field(default_factory=dict)
    #: symbol -> annotated molecular-function term ids, unreduced.
    mf_terms: dict[str, frozenset[str]] = field(default_factory=dict)
    #: How many genes each molecular-function term is annotated to.
    mf_term_genes: dict[str, int] = field(default_factory=dict)
    n_annotations: int = 0
    n_negated_skipped: int = 0
    n_unknown_terms: int = 0

    def coverage(self, universe: Iterable[str]) -> float:
        universe = set(universe)
        if not universe:
            return 0.0
        return sum(1 for g in universe if self.slim.get(g)) / len(universe)


def read_function_annotations(
    gaf_path: str | Path,
    ontology: Ontology,
    slim_ids: Iterable[str],
    *,
    universe: Iterable[str] | None = None,
    aspects: Sequence[str] = ("F", "P"),
    exclude: Iterable[str] = ASPECT_ROOTS,
    evidence_codes: Iterable[str] | None = None,
    taxon: str = "taxon:9606",
) -> FunctionAnnotations:
    """Read the GAF once and reduce it to slim categories and MF terms.

    ``evidence_codes=None`` means *all* codes, which is the default here and the
    opposite of the depth axes' default. See the module docstring.
    """
    slim = set(slim_ids) - set(exclude)
    keep = {g.upper() for g in universe} if universe is not None else None
    aspect_set = set(aspects)

    pooled: defaultdict[str, set[str]] = defaultdict(set)
    by_aspect: defaultdict[str, defaultdict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    mf: defaultdict[str, set[str]] = defaultdict(set)
    out = FunctionAnnotations()

    for ann in iter_gaf(gaf_path, taxon=taxon, evidence_codes=evidence_codes):
        if ann.is_negated:
            # A "NOT" annotation says the gene does *not* do this. Counting it as
            # function would put a gene in the one category it is documented to be
            # outside of.
            out.n_negated_skipped += 1
            continue
        if ann.aspect not in aspect_set:
            continue
        symbol = ann.symbol.upper()
        if keep is not None and symbol not in keep:
            continue
        out.n_annotations += 1
        if ontology.resolve(ann.go_id) is None:
            out.n_unknown_terms += 1
            continue
        hits = ontology.ancestors(ann.go_id) & slim
        if hits:
            pooled[symbol] |= hits
            by_aspect[ann.aspect][symbol] |= hits
        if ann.aspect == "F":
            mf[symbol].add(ann.go_id)

    out.slim = {g: frozenset(v) for g, v in pooled.items() if v}
    out.slim_by_aspect = {
        asp: {g: frozenset(v) for g, v in genes.items() if v} for asp, genes in by_aspect.items()
    }
    out.mf_terms = {g: frozenset(v) for g, v in mf.items() if v}
    counts: Counter[str] = Counter()
    for terms in out.mf_terms.values():
        counts.update(terms)
    out.mf_term_genes = dict(counts)
    return out


def specific_mf_labels(
    annotations: FunctionAnnotations,
    *,
    min_genes: int = DEFAULT_MIN_LABEL_GENES,
    max_genes: int = DEFAULT_MAX_LABEL_GENES,
) -> dict[str, frozenset[str]]:
    """symbol -> molecular-function terms specific enough to act as family labels.

    "Leaf" in the spec means specific; in a GAF, annotations are not made to ontology
    leaves, so specificity is measured by how many genes carry the term rather than by
    position in the graph. A term annotated to two genes is a family of two; a term
    annotated to ten thousand is a vocabulary word.
    """
    usable = {
        term for term, n in annotations.mf_term_genes.items() if min_genes <= n <= max_genes
    }
    out: dict[str, frozenset[str]] = {}
    for symbol, terms in annotations.mf_terms.items():
        kept = terms & usable
        if kept:
            out[symbol] = frozenset(kept)
    return out


def family_labels(
    annotations: FunctionAnnotations,
    gene_groups: Mapping[str, Sequence[str]] | None = None,
    *,
    min_genes: int = DEFAULT_MIN_LABEL_GENES,
    max_genes: int = DEFAULT_MAX_LABEL_GENES,
) -> dict[str, frozenset[str]]:
    """symbol -> family labels for arm 9: HGNC gene groups plus specific MF terms.

    The spec asks for "same Pfam family or shared GO molecular function leaf". The GO
    half is :func:`specific_mf_labels`. The Pfam half is **not** Pfam: no Pfam-to-symbol
    mapping is among this project's sources, and the ones that exist (InterPro's
    ``protein2ipr``, UniProt's ``idmapping``) are tens of gigabytes for one column. HGNC
    gene groups are curated protein families keyed by the symbols this project already
    uses -- closer in spirit to Pfam than anything else on disk, and they cover 82.5% of
    protein-coding genes against the GO half's 62.9%. Recorded as a substitution in
    ``prereg/deviations.md`` §29, not as Pfam.

    Labels are namespaced (``HGNC:`` / bare GO id) so the two vocabularies cannot
    collide, and a label held by fewer than ``min_genes`` genes is dropped: a
    one-gene family pairs with nobody.
    """
    out: defaultdict[str, set[str]] = defaultdict(set)
    for symbol, terms in specific_mf_labels(
        annotations, min_genes=min_genes, max_genes=max_genes
    ).items():
        out[symbol] |= set(terms)

    if gene_groups:
        counts: Counter[str] = Counter()
        normalised: dict[str, set[str]] = {}
        for symbol, groups in gene_groups.items():
            labels = {f"HGNC:{str(g).strip()}" for g in (groups or ()) if str(g).strip()}
            if labels:
                normalised[symbol.upper()] = labels
                counts.update(labels)
        for symbol, labels in normalised.items():
            kept = {lab for lab in labels if counts[lab] >= min_genes}
            if kept:
                out[symbol] |= kept

    return {g: frozenset(v) for g, v in out.items() if v}


def most_specific(
    categories: Iterable[str],
    ontology: Ontology,
    *,
    weights: Mapping[str, int] | None = None,
) -> str | None:
    """The most specific of ``categories``, deterministically.

    Specificity is :meth:`Ontology.depth`, which is the longest upward path to a root.
    Ties break on ``weights`` (annotation support, when the caller has it) and then on
    the id, so the choice never depends on dict ordering.
    """
    cats = [c for c in categories if ontology.resolve(c) is not None]
    if not cats:
        return None
    w = weights or {}
    return max(sorted(cats), key=lambda c: (ontology.depth(c), w.get(c, 0), c))
