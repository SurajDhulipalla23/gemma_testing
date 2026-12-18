"""Gene-name scrubbing for arm 3 (sentence-only), and its leakage audit.

PROJECT_SPEC.md §3.1: scrub the official symbol, all HGNC previous symbols and
aliases, and the full protein name — case-insensitively, with word-boundary matching —
and replace with the placeholder. Then *measure* what leaks: a sentence that still
identifies the gene unambiguously is a stated residual confound, not something to hide.

Two subtleties the spec does not spell out but that bite in practice:

**Common-word aliases.** Many HGNC aliases are ordinary English words (SET, MAX, REST,
CAT, IMPACT, CAMP, SHE, MICE, ACHE). Blindly scrubbing them mangles unrelated clauses
and makes arm 3 a nonsense-text arm rather than a no-identity arm. Such aliases are
scrubbed only where they appear in symbol case (all-caps), and every such decision is
recorded in :attr:`ScrubResult.skipped_common_words` so the rate is reportable.

**Residual unique identifiers.** Scrubbing names cannot remove "the gene mutated in
Huntington disease". :func:`audit_leakage` flags both surviving identifiers (a bug) and
corpus-unique tokens (a confound), so the two are never conflated in reporting.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from litdepth.genes import GeneRecord, GeneRegistry

__all__ = [
    "ScrubResult",
    "Scrubber",
    "DEFAULT_PLACEHOLDERS",
    "COMMON_WORD_ALIASES",
    "audit_leakage",
    "LeakageReport",
]

#: Placeholder tokens for arms 3/4/6. PROJECT_SPEC.md §3.1 requires at least three and
#: a reported sensitivity analysis — if results swing on this choice, that is a finding.
#:
#: The pool deliberately spans *token length*, not just wording. On the real tokenizer
#: 98.9% of protein-coding gene symbols are a single token, while these placeholders run
#: to 3-7 pieces, so arms 3/4/6 change the prompt's token structure as well as its
#: content (``prereg/deviations.md`` §22). ``XXXX`` is a single token, which is what lets
#: the sensitivity analysis separate "identity removed" from "length changed".
DEFAULT_PLACEHOLDERS: tuple[str, ...] = (
    "GENE_X",
    "[MASKED_GENE]",
    "the target gene",
    "XXXX",
)

#: Aliases that are also ordinary English words. Scrubbed only in all-caps form.
#: Not exhaustive by design; :class:`Scrubber` extends it from a frequency list when
#: one is supplied.
COMMON_WORD_ALIASES: frozenset[str] = frozenset(
    {
        "ACHE",
        "ACT",
        "AGE",
        "AID",
        "AIM",
        "AIR",
        "ALL",
        "AND",
        "ARC",
        "ARM",
        "ART",
        "BAD",
        "BAG",
        "BAN",
        "BAR",
        "BAT",
        "BED",
        "BEST",
        "BET",
        "BIG",
        "BIN",
        "BIT",
        "BRAIN",
        "BUD",
        "CAD",
        "CAM",
        "CAMP",
        "CAN",
        "CAP",
        "CAR",
        "CARD",
        "CAT",
        "CELL",
        "CHAT",
        "CHIP",
        "CLOCK",
        "COIL",
        "COPE",
        "CORD",
        "CORE",
        "COT",
        "COW",
        "CRY",
        "CUP",
        "CUT",
        "DAD",
        "DAM",
        "DAY",
        "DEC",
        "DOC",
        "DOG",
        "DOT",
        "DUB",
        "EAR",
        "EAT",
        "EGG",
        "END",
        "ERA",
        "EVE",
        "FACE",
        "FAN",
        "FAR",
        "FAT",
        "FIN",
        "FIT",
        "FIX",
        "FLOT",
        "FOR",
        "FOS",
        "FUN",
        "FUR",
        "GAP",
        "GAS",
        "GEM",
        "GET",
        "GUN",
        "GUT",
        "HAND",
        "HAS",
        "HAT",
        "HEN",
        "HIP",
        "HIT",
        "HOP",
        "HOT",
        "ICE",
        "IMPACT",
        "INK",
        "ITS",
        "JAW",
        "JOB",
        "JUN",
        "KEY",
        "KID",
        "KIT",
        "LAG",
        "LAP",
        "LAW",
        "LEG",
        "LET",
        "LIFE",
        "LIGHT",
        "LIM",
        "LIP",
        "LOT",
        "LOW",
        "MAD",
        "MAIL",
        "MAN",
        "MAP",
        "MARCH",
        "MARK",
        "MASK",
        "MAT",
        "MAX",
        "MAY",
        "MELT",
        "MEN",
        "MET",
        "MICE",
        "MICU",
        "MID",
        "MILK",
        "MIR",
        "MIX",
        "MOB",
        "MOM",
        "MOP",
        "MUC",
        "NET",
        "NEW",
        "NICE",
        "NOT",
        "NOVA",
        "NOW",
        "NUT",
        "OAT",
        "ODD",
        "OIL",
        "OLD",
        "ONE",
        "OPA",
        "OUT",
        "OWN",
        "PAD",
        "PAIR",
        "PAN",
        "PAR",
        "PAT",
        "PEN",
        "PET",
        "PIG",
        "PIN",
        "PIT",
        "PLAN",
        "POP",
        "POT",
        "RAG",
        "RAIN",
        "RAN",
        "RAT",
        "RED",
        "REST",
        "RIB",
        "RIG",
        "RIM",
        "RIP",
        "ROD",
        "ROT",
        "RUN",
        "SAD",
        "SAG",
        "SAT",
        "SEA",
        "SEE",
        "SET",
        "SHE",
        "SHIP",
        "SHOT",
        "SIN",
        "SIP",
        "SIR",
        "SIT",
        "SIX",
        "SKI",
        "SKIN",
        "SON",
        "SPA",
        "SPRING",
        "SPY",
        "STAR",
        "STOP",
        "SUN",
        "TAB",
        "TAG",
        "TAN",
        "TAP",
        "TAR",
        "TEN",
        "THE",
        "TIE",
        "TIN",
        "TIP",
        "TOP",
        "TOY",
        "TRAP",
        "TRY",
        "TUB",
        "TWO",
        "USE",
        "VAN",
        "VAT",
        "WAS",
        "WAX",
        "WAY",
        "WEB",
        "WIN",
        "YES",
        "YET",
    }
)

#: Tokens that look like identifiers but carry no gene identity.
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]{1,}")


def _boundary_pattern(terms: Sequence[str]) -> re.Pattern[str] | None:
    """Alternation over ``terms``, longest first, with non-word-char lookarounds.

    ``\\b`` is wrong here: many symbols start or end with non-word characters
    (``NKX2-1``, ``HLA-A``), where ``\\b`` silently fails to anchor. Explicit
    lookarounds on ``[A-Za-z0-9]`` anchor correctly and stop ``TP53`` from matching
    inside ``TP53BP1``.
    """
    cleaned = sorted({t for t in terms if len(t.strip()) >= 2}, key=len, reverse=True)
    if not cleaned:
        return None
    alternation = "|".join(re.escape(t) for t in cleaned)
    return re.compile(rf"(?<![A-Za-z0-9])(?:{alternation})(?![A-Za-z0-9])", re.IGNORECASE)


@dataclass
class ScrubResult:
    """The outcome of scrubbing one sentence."""

    text: str
    original: str
    gene: str
    placeholder: str
    n_replacements: int = 0
    matched_terms: list[str] = field(default_factory=list)
    surviving_identifiers: list[str] = field(default_factory=list)
    skipped_common_words: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        """True when no identifier of the gene survives verbatim."""
        return not self.surviving_identifiers

    def to_dict(self) -> dict[str, object]:
        return {
            "gene": self.gene,
            "placeholder": self.placeholder,
            "original": self.original,
            "scrubbed": self.text,
            "n_replacements": self.n_replacements,
            "matched_terms": self.matched_terms,
            "surviving_identifiers": self.surviving_identifiers,
            "skipped_common_words": self.skipped_common_words,
            "clean": self.clean,
        }


class Scrubber:
    """Removes a gene's identity from its knowledge-graph sentence."""

    def __init__(
        self,
        registry: GeneRegistry,
        *,
        placeholder: str = DEFAULT_PLACEHOLDERS[0],
        include_protein_names: bool = True,
        common_words: Iterable[str] = COMMON_WORD_ALIASES,
        scrub_uniprot: bool = True,
    ):
        self.registry = registry
        self.placeholder = placeholder
        self.include_protein_names = include_protein_names
        self.common_words = {w.upper() for w in common_words}
        self.scrub_uniprot = scrub_uniprot

    # -- term selection ----------------------------------------------------
    def terms_for(self, record: GeneRecord) -> tuple[list[str], list[str]]:
        """Split a gene's identifiers into (case-insensitive, all-caps-only) terms.

        The official symbol is always scrubbed case-insensitively even when it is a
        common word: the symbol is the thing arm 3 exists to remove.
        """
        insensitive: list[str] = [record.symbol]
        caps_only: list[str] = []

        for alias in (*record.alias_symbols, *record.prev_symbols):
            if alias.upper() in self.common_words and alias.upper() != record.symbol.upper():
                caps_only.append(alias)
            else:
                insensitive.append(alias)

        if self.include_protein_names:
            for name in (record.name, *record.alias_names, *record.prev_names):
                if name and len(name) >= 4:
                    insensitive.append(name)

        if self.scrub_uniprot:
            insensitive.extend(u for u in record.uniprot_ids if len(u) >= 4)

        return insensitive, caps_only

    # -- scrubbing ----------------------------------------------------------
    def scrub(
        self,
        sentence: str,
        gene: str | GeneRecord,
        *,
        placeholder: str | None = None,
    ) -> ScrubResult:
        """Replace every identifier of ``gene`` in ``sentence`` with the placeholder."""
        record = gene if isinstance(gene, GeneRecord) else self.registry.resolve(str(gene))
        if record is None:
            raise KeyError(
                f"gene {gene!r} not in the registry; cannot scrub safely. "
                "An unscrubbed sentence in arm 3 would leak identity outright."
            )
        ph = placeholder if placeholder is not None else self.placeholder

        insensitive, caps_only = self.terms_for(record)
        matched: list[str] = []
        skipped: list[str] = []
        count = 0
        text = sentence

        pattern = _boundary_pattern(insensitive)
        if pattern is not None:

            def _sub(m: re.Match[str]) -> str:
                nonlocal count
                count += 1
                matched.append(m.group(0))
                return ph

            text = pattern.sub(_sub, text)

        # All-caps-only terms: match case-sensitively so "SET" the alias goes and
        # "set" the verb stays.
        for term in sorted(set(caps_only), key=len, reverse=True):
            caps_pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(term.upper())}(?![A-Za-z0-9])")
            if caps_pattern.search(text):
                text, n = caps_pattern.subn(ph, text)
                count += n
                matched.extend([term.upper()] * n)
            lowered = re.compile(
                rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE
            )
            if lowered.search(text):
                skipped.append(term)

        # Collapse "GENE_X GENE_X" runs left by overlapping symbol+name matches.
        text = re.sub(rf"(?:{re.escape(ph)})(?:[\s,]+{re.escape(ph)})+", ph, text)

        surviving = self._surviving(text, record, ph)
        return ScrubResult(
            text=text,
            original=sentence,
            gene=record.symbol,
            placeholder=ph,
            n_replacements=count,
            matched_terms=matched,
            surviving_identifiers=surviving,
            skipped_common_words=sorted(set(skipped)),
        )

    def _surviving(self, text: str, record: GeneRecord, placeholder: str) -> list[str]:
        """Identifiers still present after scrubbing. Non-empty means a bug."""
        haystack = text.replace(placeholder, " ")
        out: list[str] = []
        for term in record.identifiers(include_names=self.include_protein_names):
            if term.upper() in self.common_words and term.upper() != record.symbol.upper():
                continue
            pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE)
            if pat.search(haystack):
                out.append(term)
        return out

    def scrub_many(
        self,
        sentences: Mapping[str, str],
        *,
        placeholder: str | None = None,
    ) -> dict[str, ScrubResult]:
        out: dict[str, ScrubResult] = {}
        for gene, sentence in sentences.items():
            try:
                out[gene] = self.scrub(sentence, gene, placeholder=placeholder)
            except KeyError:
                continue
        return out


# -- leakage audit --------------------------------------------------------------
@dataclass
class LeakageReport:
    """Measured leakage across a scrubbed corpus (PROJECT_SPEC.md §3.1, §12)."""

    n_sentences: int
    n_with_surviving_identifier: int
    n_with_unique_token: int
    unique_token_examples: dict[str, list[str]] = field(default_factory=dict)
    surviving_examples: dict[str, list[str]] = field(default_factory=dict)
    placeholder: str = ""

    @property
    def identifier_leakage_rate(self) -> float:
        return self.n_with_surviving_identifier / self.n_sentences if self.n_sentences else 0.0

    @property
    def unique_token_rate(self) -> float:
        """Share of sentences retaining a token unique to that gene in the corpus.

        This is the automated proxy for "still identifies the gene unambiguously".
        It is an upper bound on true identifiability and is reported as a residual
        confound, not as a bug.
        """
        return self.n_with_unique_token / self.n_sentences if self.n_sentences else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "n_sentences": self.n_sentences,
            "n_with_surviving_identifier": self.n_with_surviving_identifier,
            "identifier_leakage_rate": round(self.identifier_leakage_rate, 5),
            "n_with_unique_token": self.n_with_unique_token,
            "unique_token_rate": round(self.unique_token_rate, 5),
            "placeholder": self.placeholder,
            "surviving_examples": self.surviving_examples,
            "unique_token_examples": self.unique_token_examples,
        }


def audit_leakage(
    results: Mapping[str, ScrubResult],
    *,
    max_examples: int = 25,
    min_token_len: int = 4,
) -> LeakageReport:
    """Measure identifier leakage and corpus-unique-token leakage.

    A token is "corpus-unique" when it survives scrubbing and appears in exactly one
    gene's scrubbed sentence across the whole corpus — e.g. a unique disease name.
    """
    doc_freq: Counter[str] = Counter()
    per_gene_tokens: dict[str, set[str]] = {}
    for gene, res in results.items():
        toks = {
            t.upper()
            for t in _TOKEN_RE.findall(res.text.replace(res.placeholder, " "))
            if len(t) >= min_token_len
        }
        per_gene_tokens[gene] = toks
        doc_freq.update(toks)

    unique_examples: dict[str, list[str]] = {}
    surviving_examples: dict[str, list[str]] = {}
    n_unique = 0
    n_surviving = 0

    for gene, res in results.items():
        if res.surviving_identifiers:
            n_surviving += 1
            if len(surviving_examples) < max_examples:
                surviving_examples[gene] = res.surviving_identifiers
        uniques = sorted(t for t in per_gene_tokens[gene] if doc_freq[t] == 1)
        if uniques:
            n_unique += 1
            if len(unique_examples) < max_examples:
                unique_examples[gene] = uniques[:10]

    placeholder = next(iter(results.values())).placeholder if results else ""
    return LeakageReport(
        n_sentences=len(results),
        n_with_surviving_identifier=n_surviving,
        n_with_unique_token=n_unique,
        unique_token_examples=unique_examples,
        surviving_examples=surviving_examples,
        placeholder=placeholder,
    )
