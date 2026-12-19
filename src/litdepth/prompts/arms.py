"""The nine experimental arms (PROJECT_SPEC.md §3).

All arms share an identical prompt except the perturbation description. ``Source:`` and
``Mean Global prediction:`` are held fixed per cell, so any measured difference is
attributable to the perturbation description alone.

Design note / deviation from the spec as written
------------------------------------------------
PROJECT_SPEC.md §3 tabulates each arm as a *pair* of independent fields ("symbol token"
and "knowledge sentence"). The reference implementation has no such pair: the genetic
perturbation description is the single string ``"Gene knockdown: <kg sentence>"``, and
the gene symbol appears *inside* that sentence rather than in a field of its own.

The arms are therefore realised as nine constructions of that one field, preserving the
spec's intent exactly:

====  ======================  ==========================================================
Arm   Name                    Construction of the perturbation description
====  ======================  ==========================================================
1     Full (stock)            ``Gene knockdown: <kg sentence>`` verbatim
2     Symbol-only             ``Gene knockdown: <SYMBOL>``
3     Sentence-only           ``Gene knockdown: <kg sentence, identity scrubbed>``
4     Anonymized              ``Gene knockdown: <neutral placeholder symbol>``
5a    Mismatched sentence     partner's sentence, partner identity replaced by OUR symbol
5b    Mismatched symbol       our sentence, our identity replaced by the PARTNER's symbol
6     Family-truncated        ``Gene knockdown: <placeholder> is <coarse class>.``
7     Paraphrase control      ``Gene knockdown: <paraphrase>`` (symbol preserved exactly)
8     Scramble control        ``Gene knockdown: <word order shuffled>``
9     Near-neighbour swap     same as 5a, with a same-family partner
====  ======================  ==========================================================

This deviation is recorded in ``prereg/deviations.md``. It removes a degree of freedom
rather than adding one: there was never a separable symbol field to manipulate.

Every arm is built through :class:`ArmBuilder`, which checks each arm's invariant (does
the symbol appear where it should, and is it absent where it should be) and records the
result on the rendered arm, so a broken construction surfaces as data rather than as a
silent confound.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from litdepth.genes import GeneRegistry
from litdepth.prompts.pairing import Pairing
from litdepth.prompts.scrub import DEFAULT_PLACEHOLDERS, Scrubber
from litdepth.prompts.template import GENETIC_PREFIX

__all__ = [
    "ARM_IDS",
    "ARM_SPECS",
    "ArmSpec",
    "PerturbationSpec",
    "RenderedArm",
    "ArmBuilder",
    "ArmError",
    "ANON_SYMBOL_POOL",
]


class ArmError(RuntimeError):
    """Raised when an arm cannot be built for a perturbation."""


#: Canonical arm order, used for figures, tables and the Holm family.
ARM_IDS: tuple[str, ...] = ("1", "2", "3", "4", "5a", "5b", "6", "7", "8", "9")


@dataclass(frozen=True)
class ArmSpec:
    """Static description of an arm, for configs, figures and the preregistration."""

    arm_id: str
    name: str
    symbol_channel: str
    sentence_channel: str
    tests: str
    is_control: bool = False
    #: Inputs beyond (gene, sentence) that this arm needs.
    requires: tuple[str, ...] = ()


ARM_SPECS: dict[str, ArmSpec] = {
    "1": ArmSpec(
        "1",
        "full",
        "correct",
        "correct",
        # PROJECT_SPEC.md §2 says "must reproduce model-card numbers"; it cannot, because
        # the splits behind them are unpublished (deviations §26-27). Gate 1 now asks for
        # pipeline invariants instead, and this arm is still the reference condition.
        "Reference condition: the stock prompt, unmodified",
    ),
    "2": ArmSpec(
        "2", "symbol_only", "correct", "removed", "Is the sentence doing work beyond the symbol?"
    ),
    "3": ArmSpec(
        "3",
        "sentence_only",
        "masked placeholder",
        "correct, gene-name-scrubbed",
        "Is the symbol doing work beyond the sentence?",
    ),
    "4": ArmSpec(
        "4",
        "anonymized",
        "arbitrary token",
        "removed",
        "Literature-thin simulation: no identity, no description",
    ),
    "5a": ArmSpec(
        "5a",
        "mismatched_sentence",
        "correct",
        "random distant gene's sentence",
        "Which channel wins under conflict?",
        requires=("distant_pairing",),
    ),
    "5b": ArmSpec(
        "5b",
        "mismatched_symbol",
        "random distant gene's symbol",
        "correct",
        "Which channel wins under conflict?",
        requires=("distant_pairing",),
    ),
    "6": ArmSpec(
        "6",
        "family_truncated",
        "anonymized",
        "coarse class only",
        "Does coarse-grained knowledge suffice?",
        requires=("coarse_class",),
    ),
    "7": ArmSpec(
        "7",
        "paraphrase",
        "correct",
        "semantics-preserving paraphrase",
        "CONTROL: isolates format brittleness from information loss",
        is_control=True,
        requires=("paraphrase",),
    ),
    "8": ArmSpec(
        "8",
        "scramble",
        "correct",
        "word order shuffled",
        "CONTROL: destroys semantics, preserves token distribution",
        is_control=True,
    ),
    "9": ArmSpec(
        "9",
        "near_neighbour",
        "correct",
        "same-family gene's sentence",
        "Is knowledge used in a graded way, or by exact match?",
        requires=("near_pairing",),
    ),
}

#: Neutral placeholder symbols for arms 4 and 6. These must exist in the base
#: vocabulary and carry no gene semantics; PROJECT_SPEC.md §3.1 requires testing at
#: least three and reporting sensitivity. Verify tokenization at Phase 0 with
#: :meth:`ArmBuilder.check_placeholder_tokenization`.
ANON_SYMBOL_POOL: tuple[str, ...] = (
    "GENE_A7",
    "GENE_Q2",
    "GENE_K9",
    "TARGET_01",
    "ENTITY_X",
)

_WORD_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class PerturbationSpec:
    """One perturbation to render: the gene, its sentence, and optional extras."""

    gene: str
    kg_sentence: str
    coarse_class: str | None = None
    paraphrase: str | None = None
    #: For combinatorial perturbations (Norman doubles): the other perturbed genes.
    partners_in_combo: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.gene:
            raise ValueError("gene must be non-empty")


@dataclass
class RenderedArm:
    """A built perturbation description plus its audit trail."""

    arm_id: str
    gene: str
    perturbation_text: str
    placeholder: str | None = None
    partner_gene: str | None = None
    invariants: dict[str, bool] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(self.invariants.values())

    def to_dict(self) -> dict[str, object]:
        return {
            "arm_id": self.arm_id,
            "gene": self.gene,
            "perturbation_text": self.perturbation_text,
            "placeholder": self.placeholder,
            "partner_gene": self.partner_gene,
            "invariants": self.invariants,
            "invariants_ok": self.ok,
            "notes": self.notes,
        }


class ArmBuilder:
    """Builds every arm's perturbation description for a given perturbation.

    Parameters
    ----------
    registry
        Gene identity, for scrubbing and symbol substitution.
    sentences
        gene -> knowledge-graph sentence (from the model's ``kg_sentences.json``).
    distant_pairing, near_pairing
        Seeded pairings from :mod:`litdepth.prompts.pairing`.
    paraphrases
        gene -> paraphrase, generated out-of-band by a model outside the CellGemma
        lineage and validated (PROJECT_SPEC.md §3.1).
    coarse_classes
        gene -> coarse class phrase, e.g. ``"a protein kinase"``.
    placeholder
        Placeholder used inside scrubbed sentences (arm 3).
    anon_symbol
        Placeholder *symbol* for arms 4 and 6. Assigned deterministically per gene from
        :data:`ANON_SYMBOL_POOL` unless given explicitly.
    combo_sep
        Separator between multiple ``Gene knockdown:`` entries for combinatorial
        perturbations. UNVERIFIED: the model card states combos are "two Gene knockdown:
        entries in a row" without specifying the separator. Confirm at Phase 0 before
        trusting any Norman doubles result.
    """

    def __init__(
        self,
        registry: GeneRegistry,
        sentences: Mapping[str, str],
        *,
        distant_pairing: Pairing | None = None,
        near_pairing: Pairing | None = None,
        paraphrases: Mapping[str, str] | None = None,
        coarse_classes: Mapping[str, str] | None = None,
        placeholder: str = DEFAULT_PLACEHOLDERS[0],
        anon_symbol: str | None = None,
        scrubber: Scrubber | None = None,
        seed: int = 20260101,
        combo_sep: str = "\n",
        prefix: str = GENETIC_PREFIX,
    ):
        self.registry = registry
        self.sentences = {k.upper(): v for k, v in sentences.items()}
        self.distant_pairing = distant_pairing
        self.near_pairing = near_pairing
        self.paraphrases = {k.upper(): v for k, v in (paraphrases or {}).items()}
        self.coarse_classes = {k.upper(): v for k, v in (coarse_classes or {}).items()}
        self.placeholder = placeholder
        self.anon_symbol = anon_symbol
        self.scrubber = scrubber or Scrubber(registry, placeholder=placeholder)
        self.seed = seed
        self.combo_sep = combo_sep
        self.prefix = prefix

    # -- helpers -----------------------------------------------------------
    def _sentence(self, gene: str) -> str:
        key = gene.upper()
        if key not in self.sentences:
            raise ArmError(
                f"no knowledge-graph sentence for {gene!r}. Arms 1, 3, 5b, 7, 8 cannot be "
                "built; drop this perturbation rather than substituting a placeholder "
                "sentence."
            )
        return self.sentences[key]

    def anon_for(self, gene: str) -> str:
        """The neutral placeholder symbol for arms 4 and 6.

        Deliberately the *same* token for every gene. Assigning a per-gene token from
        the pool would make the token itself carry a few bits about which gene is being
        perturbed, which is precisely what arm 4 is built to remove. Placeholder
        sensitivity (§3.1) is tested by running the whole arm again with a different
        ``anon_symbol``, not by varying it within a run.
        """
        del gene
        return self.anon_symbol if self.anon_symbol is not None else ANON_SYMBOL_POOL[0]

    def _rng(self, gene: str, arm_id: str) -> random.Random:
        """Per (gene, arm) RNG so arm 8's shuffle is reproducible and independent."""
        key = f"{self.seed}:{gene.upper()}:{arm_id}"
        return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))

    def _substitute_identity(self, sentence: str, source_gene: str, new_symbol: str) -> str:
        """Replace ``source_gene``'s identity in its own sentence with ``new_symbol``."""
        res = self.scrubber.scrub(sentence, source_gene, placeholder=new_symbol)
        return res.text

    def _mentions(self, text: str, gene: str) -> bool:
        """Does ``text`` name ``gene`` by symbol or any alias?"""
        rec = self.registry.resolve(gene)
        terms = rec.identifiers() if rec else [gene]
        for term in terms:
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", text, re.IGNORECASE):
                return True
        return False

    # -- arm construction --------------------------------------------------
    def _dispatch(self) -> dict[str, Callable[[PerturbationSpec], RenderedArm]]:
        return {
            "1": self._arm_1,
            "2": self._arm_2,
            "3": self._arm_3,
            "4": self._arm_4,
            "5a": self._arm_5a,
            "5b": self._arm_5b,
            "6": self._arm_6,
            "7": self._arm_7,
            "8": self._arm_8,
            "9": self._arm_9,
        }

    def build(self, arm_id: str, pert: PerturbationSpec) -> RenderedArm:
        """Build one arm's perturbation description."""
        if arm_id not in ARM_SPECS:
            raise ArmError(f"unknown arm {arm_id!r}; expected one of {ARM_IDS}")
        gene = pert.gene.upper()
        builder: Callable[[PerturbationSpec], RenderedArm] = self._dispatch()[arm_id]
        rendered = builder(pert)

        if pert.partners_in_combo:
            rendered.notes.append(
                "combinatorial perturbation: entry separator is UNVERIFIED "
                f"({self.combo_sep!r}); confirm against reference inference at Phase 0"
            )
        self._check_invariants(arm_id, gene, rendered)
        return rendered

    def build_all(
        self, pert: PerturbationSpec, arms: Sequence[str] = ARM_IDS
    ) -> dict[str, RenderedArm]:
        """Build every requested arm, skipping those whose inputs are unavailable.

        Returns only the arms that could be built; callers must treat a missing arm as
        a dropped observation for that perturbation, not as a zero.
        """
        out: dict[str, RenderedArm] = {}
        for arm_id in arms:
            try:
                out[arm_id] = self.build(arm_id, pert)
            except ArmError:
                continue
        return out

    def _wrap(self, body: str, pert: PerturbationSpec) -> str:
        """Apply the ``Gene knockdown:`` prefix, handling combos."""
        head = f"{self.prefix} {body}"
        if not pert.partners_in_combo:
            return head
        extras = [f"{self.prefix} {self._sentence(g)}" for g in pert.partners_in_combo]
        return self.combo_sep.join([head, *extras])

    # arm 1 -- Full (stock). Must be byte-identical to stock inference.
    def _arm_1(self, pert: PerturbationSpec) -> RenderedArm:
        text = self._wrap(self._sentence(pert.gene), pert)
        return RenderedArm("1", pert.gene.upper(), text)

    # arm 2 -- Symbol-only: sentence removed, symbol retained.
    def _arm_2(self, pert: PerturbationSpec) -> RenderedArm:
        symbol = self.registry.canonical(pert.gene)
        return RenderedArm("2", pert.gene.upper(), self._wrap(symbol, pert))

    # arm 3 -- Sentence-only: identity scrubbed out of the sentence.
    def _arm_3(self, pert: PerturbationSpec) -> RenderedArm:
        res = self.scrubber.scrub(
            self._sentence(pert.gene), pert.gene, placeholder=self.placeholder
        )
        arm = RenderedArm(
            "3", pert.gene.upper(), self._wrap(res.text, pert), placeholder=self.placeholder
        )
        if res.surviving_identifiers:
            arm.notes.append(f"identifier leakage: {res.surviving_identifiers}")
        if res.skipped_common_words:
            arm.notes.append(f"common-word aliases left in place: {res.skipped_common_words}")
        return arm

    # arm 4 -- Anonymized: no identity, no description.
    def _arm_4(self, pert: PerturbationSpec) -> RenderedArm:
        anon = self.anon_for(pert.gene)
        return RenderedArm("4", pert.gene.upper(), self._wrap(anon, pert), placeholder=anon)

    # arm 5a -- Mismatched sentence: our symbol, a distant gene's description.
    def _arm_5a(self, pert: PerturbationSpec) -> RenderedArm:
        partner = self._partner(self.distant_pairing, pert.gene, "distant")
        symbol = self.registry.canonical(pert.gene)
        body = self._substitute_identity(self._sentence(partner), partner, symbol)
        return RenderedArm("5a", pert.gene.upper(), self._wrap(body, pert), partner_gene=partner)

    # arm 5b -- Mismatched symbol: our description, a distant gene's symbol.
    def _arm_5b(self, pert: PerturbationSpec) -> RenderedArm:
        partner = self._partner(self.distant_pairing, pert.gene, "distant")
        partner_symbol = self.registry.canonical(partner)
        body = self._substitute_identity(self._sentence(pert.gene), pert.gene, partner_symbol)
        return RenderedArm("5b", pert.gene.upper(), self._wrap(body, pert), partner_gene=partner)

    # arm 6 -- Family-truncated: anonymized symbol plus a coarse class.
    def _arm_6(self, pert: PerturbationSpec) -> RenderedArm:
        coarse = pert.coarse_class or self.coarse_classes.get(pert.gene.upper())
        if not coarse:
            raise ArmError(f"no coarse class for {pert.gene!r}; arm 6 requires one")
        anon = self.anon_for(pert.gene)
        body = f"{anon} is {coarse}."
        return RenderedArm("6", pert.gene.upper(), self._wrap(body, pert), placeholder=anon)

    # arm 7 -- Paraphrase control.
    def _arm_7(self, pert: PerturbationSpec) -> RenderedArm:
        para = pert.paraphrase or self.paraphrases.get(pert.gene.upper())
        if not para:
            raise ArmError(
                f"no paraphrase for {pert.gene!r}. Arm 7 is the control that decides "
                "whether the whole surgery is interpretable; do not substitute the "
                "original sentence for it."
            )
        return RenderedArm("7", pert.gene.upper(), self._wrap(para, pert))

    # arm 8 -- Scramble control: word order destroyed, token bag preserved.
    def _arm_8(self, pert: PerturbationSpec) -> RenderedArm:
        sentence = self._sentence(pert.gene)
        words = _WORD_RE.findall(sentence)
        rng = self._rng(pert.gene, "8")
        shuffled = words[:]
        for _ in range(10):
            rng.shuffle(shuffled)
            if len(words) < 3 or shuffled != words:
                break
        arm = RenderedArm("8", pert.gene.upper(), self._wrap(" ".join(shuffled), pert))
        if sorted(shuffled) != sorted(words):
            arm.notes.append("BUG: token multiset not preserved by shuffle")
        return arm

    # arm 9 -- Near-neighbour swap: our symbol, a same-family gene's description.
    def _arm_9(self, pert: PerturbationSpec) -> RenderedArm:
        partner = self._partner(self.near_pairing, pert.gene, "near")
        symbol = self.registry.canonical(pert.gene)
        body = self._substitute_identity(self._sentence(partner), partner, symbol)
        return RenderedArm("9", pert.gene.upper(), self._wrap(body, pert), partner_gene=partner)

    def _partner(self, pairing: Pairing | None, gene: str, kind: str) -> str:
        if pairing is None:
            raise ArmError(f"{kind} pairing not supplied; cannot build this arm")
        partner = pairing.get(gene.upper())
        if partner is None:
            raise ArmError(f"no {kind} partner for {gene!r}")
        if partner.upper() not in self.sentences:
            raise ArmError(f"{kind} partner {partner!r} of {gene!r} has no sentence")
        return partner

    # -- invariants ----------------------------------------------------------
    def _check_invariants(self, arm_id: str, gene: str, arm: RenderedArm) -> None:
        """Assert each arm's defining property holds, and record the result."""
        text = arm.perturbation_text
        body = text[len(self.prefix) :].strip() if text.startswith(self.prefix) else text
        mentions_self = self._mentions(body, gene)
        inv = arm.invariants
        inv["has_prefix"] = text.startswith(self.prefix)

        if arm_id in {"1", "2", "7", "8"}:
            inv["mentions_own_symbol"] = mentions_self
        elif arm_id in {"3", "4", "6"}:
            inv["omits_own_symbol"] = not mentions_self
        elif arm_id == "5a":
            inv["mentions_own_symbol"] = mentions_self
            inv["omits_partner_symbol"] = not (
                arm.partner_gene is not None and self._mentions(body, arm.partner_gene)
            )
        elif arm_id == "5b":
            inv["omits_own_symbol"] = not mentions_self
            inv["mentions_partner_symbol"] = bool(
                arm.partner_gene is not None and self._mentions(body, arm.partner_gene)
            )
        elif arm_id == "9":
            inv["mentions_own_symbol"] = mentions_self
            inv["omits_partner_symbol"] = not (
                arm.partner_gene is not None and self._mentions(body, arm.partner_gene)
            )

        if arm_id in {"3", "4", "6"} and arm.placeholder:
            inv["has_placeholder"] = arm.placeholder in body

    # -- Phase 0 checks --------------------------------------------------------
    def check_placeholder_tokenization(
        self, tokenizer: object, *, reference_genes: Sequence[str] = ()
    ) -> dict[str, Any]:
        """Report how each placeholder tokenizes (PROJECT_SPEC.md §3.1), Phase 0 gate 8.

        A placeholder that explodes into many subword pieces is not neutral: real gene
        symbols are almost all a *single* token on this tokenizer, so a 7-piece
        placeholder changes the prompt's token structure as well as its content. The arm
        contrast then mixes "the model lost the gene's identity" with "the prompt got
        structurally unusual", which is not the comparison arms 3/4/6 are for.

        ``reference_genes`` are tokenized alongside, so the report carries the
        comparison rather than leaving the reader to supply it. Pass real symbols from
        the dataset in use.

        Returns the per-placeholder breakdown plus a ``summary`` with the gene baseline
        and a ``length_matched`` list: the placeholders that are a single token, which
        is what makes a length-controlled sensitivity analysis possible.
        """
        encode = getattr(tokenizer, "encode", None)
        if encode is None:
            raise TypeError("tokenizer must expose .encode()")

        def ids_for(text: str) -> list[int]:
            try:
                return list(encode(text, add_special_tokens=False))  # type: ignore[call-arg]
            except TypeError:
                return list(encode(text))  # type: ignore[call-arg]

        to_tokens = getattr(tokenizer, "convert_ids_to_tokens", None)

        placeholders: dict[str, dict[str, Any]] = {}
        for token in (*ANON_SYMBOL_POOL, *DEFAULT_PLACEHOLDERS):
            ids = ids_for(token)
            entry: dict[str, Any] = {
                "n_tokens": len(ids),
                "ids": ids[:16],
                "single_token": len(ids) == 1,
            }
            if to_tokens is not None:
                try:
                    entry["pieces"] = list(to_tokens(ids[:16]))
                except Exception:  # pragma: no cover - tokenizer-specific
                    pass
            placeholders[token] = entry

        gene_counts = {g: len(ids_for(g)) for g in reference_genes}
        single_gene = [g for g, n in gene_counts.items() if n == 1]
        summary: dict[str, Any] = {
            "placeholder_token_counts": {t: e["n_tokens"] for t, e in placeholders.items()},
            "length_matched": sorted(t for t, e in placeholders.items() if e["single_token"]),
            "reference_genes": gene_counts,
            "reference_single_token_rate": (
                len(single_gene) / len(gene_counts) if gene_counts else None
            ),
        }
        if gene_counts:
            median_gene = sorted(gene_counts.values())[len(gene_counts) // 2]
            summary["median_gene_tokens"] = median_gene
            summary["placeholders_longer_than_a_gene"] = sorted(
                t for t, e in placeholders.items() if e["n_tokens"] > median_gene
            )
        if not summary["length_matched"]:
            summary["warning"] = (
                "no placeholder is a single token, so every masked arm also changes the "
                "prompt's token length; the sensitivity analysis cannot separate the two"
            )
        return {"placeholders": placeholders, "summary": summary}
