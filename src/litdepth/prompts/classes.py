"""Coarse class phrases for arm 6, from the generic GO slim.

Arm 6 renders ``Gene knockdown: <placeholder> is <coarse class>.`` and asks whether
coarse-grained knowledge suffices where the full description does not. The class has to
satisfy three things at once:

1. **Coarse.** It must describe a category, not the gene. A class held by one gene names
   that gene in different words and turns arm 6 into arm 1.
2. **Uniform.** Every gene's class should sit at a comparable level of abstraction, or
   the arm measures the granularity of whoever wrote the annotation.
3. **Fluent.** It is going into a prompt. ``GENE_A7 is catalytic activity, acting on a
   protein.`` is not a sentence, and a model's response to a malformed sentence is a
   finding about malformed sentences.

The generic GO slim gives (1) and (2) for free -- it is a fixed vocabulary of a few dozen
terms per aspect, applied by the same roll-up rule to every gene. (3) is this module:
GO term names are noun phrases built for indexes, not for prose, so they are rewritten
into predicates by rule, with explicit overrides where the rule reads badly. The rule and
the overrides are both here rather than in a data file so a reviewer can see every phrase
any gene can receive, and :func:`class_vocabulary` prints the whole set.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from litdepth.strata.obo import Ontology

__all__ = [
    "class_phrase",
    "class_vocabulary",
    "coarse_classes",
    "PHRASE_OVERRIDES",
    "MIN_CLASS_GENES",
]

#: A class must describe at least this many genes in the universe. Below it the phrase
#: is identifying rather than coarse, which is the one thing arm 6 must not be.
MIN_CLASS_GENES: int = 20

#: Where the rule below produces something ungrammatical or misleading. Keys are GO term
#: names exactly as ``go-basic.obo`` gives them.
PHRASE_OVERRIDES: dict[str, str] = {
    "catalytic activity, acting on a protein": "an enzyme that acts on proteins",
    "catalytic activity, acting on DNA": "an enzyme that acts on DNA",
    "catalytic activity, acting on RNA": "an enzyme that acts on RNA",
    "catalytic activity, acting on a nucleic acid": "an enzyme that acts on nucleic acids",
    "catalytic activity, acting on a tRNA": "an enzyme that acts on tRNA",
    "cytoskeletal protein binding": "a protein that binds cytoskeletal proteins",
    # The " binding" rule leaves these singular: "binds histone", "binds lipid".
    "histone binding": "a protein that binds histones",
    "lipid binding": "a protein that binds lipids",
    "protein folding chaperone": "a protein-folding chaperone",
    "general transcription initiation factor activity": "a general transcription initiation factor",
    "molecular function regulator activity": "a regulator of other proteins' activity",
    "molecular adaptor activity": "a molecular adaptor",
    "molecular carrier activity": "a molecular carrier",
    "molecular sequestering activity": "a protein that sequesters other molecules",
    "molecular sensor activity": "a molecular sensor",
    "molecular transducer activity": "a signal transducer",
    "cargo receptor activity": "a cargo receptor",
    "virus receptor activity": "a virus receptor",
    "virus coreceptor activity": "a virus coreceptor",
    "cell adhesion mediator activity": "a mediator of cell adhesion",
    "receptor ligand activity": "a receptor ligand",
    "cytoskeletal motor activity": "a cytoskeletal motor protein",
    "structural molecule activity": "a structural protein",
    "nutrient reservoir activity": "a nutrient reservoir protein",
    "transcription regulator activity": "a transcription regulator",
    "translation regulator activity": "a translation regulator",
    "protein tag activity": "a protein tag",
    "toxin activity": "a toxin",
    "antioxidant activity": "an antioxidant protein",
    "ATP-dependent activity": "an ATP-dependent protein",
    "transporter activity": "a transporter",
}


def class_phrase(name: str) -> str:
    """Rewrite a GO term name as a predicate that can follow "<placeholder> is".

    The rule, in order: an explicit override; then ``X binding`` -> ``a protein that
    binds X``; then ``X activity`` -> ``a protein with X activity``; then a
    molecular-function noun phrase is taken as-is with an article; a process name becomes
    ``a protein involved in X``. Callers pass process names through
    :func:`coarse_classes`, which knows the aspect.
    """
    name = (name or "").strip()
    if not name:
        return ""
    if name in PHRASE_OVERRIDES:
        return PHRASE_OVERRIDES[name]
    if name.endswith(" binding"):
        return f"a protein that binds {name[: -len(' binding')]}"
    if name.endswith(" activity"):
        return f"a protein with {name}"
    return f"{_article(name)} {name}"


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _process_phrase(name: str) -> str:
    name = (name or "").strip()
    if name in PHRASE_OVERRIDES:
        return PHRASE_OVERRIDES[name]
    return f"a protein involved in {name}" if name else ""


def class_vocabulary(
    ontology: Ontology,
    slim_ids: Iterable[str],
    *,
    aspect: str = "F",
) -> dict[str, str]:
    """Every phrase the slim can produce, as ``{go_id: phrase}``, for review."""
    render = class_phrase if aspect == "F" else _process_phrase
    out: dict[str, str] = {}
    for term in sorted(slim_ids):
        primary = ontology.resolve(term)
        if primary is None:
            continue
        out[primary] = render(ontology.name_of(primary))
    return out


def coarse_classes(
    slim_by_aspect: Mapping[str, Mapping[str, frozenset[str]]],
    ontology: Ontology,
    *,
    min_class_genes: int = MIN_CLASS_GENES,
    aspect_order: tuple[str, ...] = ("F", "P"),
) -> tuple[dict[str, str], dict[str, object]]:
    """symbol -> class phrase, plus a report.

    Molecular function is preferred over biological process: "is a transporter" is a
    claim about the protein, while "is a protein involved in transmembrane transport" is
    a claim about a pathway it participates in, and the first is the coarse version of
    what the real description says. Process is the fallback, which raises coverage from
    73.5% to about 87% of protein-coding genes; genes with neither get no arm 6 at all,
    rather than a vacuous class.
    """
    from litdepth.strata.function import most_specific

    # How many genes carry each category *at all*, per aspect. Sizing a class by how
    # often it was chosen instead would be circular and, worse, wrong in a specific way:
    # a category is only ever chosen by genes that have nothing more specific, so broad
    # categories like "catalytic activity" are chosen rarely and would be rejected as
    # "too small" -- taking arm 6 away from exactly the genes whose annotation is coarse.
    sizes: dict[str, dict[str, int]] = {}
    for aspect in aspect_order:
        counts: dict[str, int] = {}
        for cats in (slim_by_aspect.get(aspect) or {}).values():
            for term in cats:
                counts[term] = counts.get(term, 0) + 1
        sizes[aspect] = counts

    phrases: dict[str, str] = {}
    chosen_terms: dict[str, tuple[str, str]] = {}
    no_class: set[str] = set()
    backed_off = 0

    genes = {g for aspect in aspect_order for g in (slim_by_aspect.get(aspect) or {})}
    for symbol in sorted(genes):
        picked: tuple[str, str] | None = None
        for aspect in aspect_order:
            cats = (slim_by_aspect.get(aspect) or {}).get(symbol) or frozenset()
            if not cats:
                continue
            big = {c for c in cats if sizes[aspect].get(c, 0) >= min_class_genes}
            term = most_specific(big, ontology)
            if term is None:
                continue
            if term != most_specific(cats, ontology):
                # The most specific category this gene has was too small to use as a
                # class, so a broader one of its own was used instead. Counted, because
                # it means the gene's class is coarser than its annotation.
                backed_off += 1
            picked = (aspect, term)
            break
        if picked is None:
            no_class.add(symbol)
            continue
        aspect, term = picked
        phrase = (class_phrase if aspect == "F" else _process_phrase)(ontology.name_of(term))
        if phrase:
            phrases[symbol] = phrase
            chosen_terms[symbol] = picked
        else:
            no_class.add(symbol)

    report = {
        "n_genes_with_class": len(phrases),
        "n_genes_with_no_usable_class": len(no_class),
        "n_backed_off_to_a_broader_class": backed_off,
        "min_class_genes": min_class_genes,
        "aspect_counts": {
            aspect: sum(1 for a, _ in chosen_terms.values() if a == aspect)
            for aspect in aspect_order
        },
        "n_distinct_classes": len(set(phrases.values())),
        "class_sizes": {
            ontology.name_of(term): n
            for aspect in aspect_order
            for term, n in sorted(sizes[aspect].items(), key=lambda kv: -kv[1])
            if n >= min_class_genes
        },
    }
    return phrases, report
