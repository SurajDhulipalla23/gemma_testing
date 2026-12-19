"""Paraphrase generation and validation for arm 7.

Arm 7 is the control that decides whether the whole study is interpretable: if a
semantics-preserving rewrite already collapses accuracy, the model is brittle to
formatting and the surgery is confounded (PROJECT_SPEC.md §3.2, Phase 2 gate).

That puts a heavy burden on paraphrase quality. §3.1 requires:

* generation by an instruction-tuned model **outside the CellGemma lineage** (so not a
  Gemma model) — enforced by :func:`check_generator_lineage`;
* preservation of every named entity and relation;
* the gene symbol preserved **exactly**;
* validation by embedding similarity against the original, plus a manual audit of 50
  samples.

This module owns the validation. Generation is deliberately pluggable: pass any
callable, or load paraphrases written by an external job from JSON.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from litdepth.genes import GeneRegistry

__all__ = [
    "ParaphraseRecord",
    "ParaphraseValidation",
    "ParaphraseValidator",
    "PARAPHRASE_INSTRUCTION",
    "FORBIDDEN_GENERATOR_FAMILIES",
    "check_generator_lineage",
    "load_paraphrases",
    "save_paraphrases",
    "sample_for_manual_audit",
]

#: Model families that share CellGemma's lineage and must not generate the paraphrases.
FORBIDDEN_GENERATOR_FAMILIES: tuple[str, ...] = ("gemma", "cellgemma", "gemini")

PARAPHRASE_INSTRUCTION = """\
Rewrite the sentence below so the wording and sentence structure change substantially \
while the meaning is preserved exactly.

Hard requirements:
1. Keep every named entity verbatim: gene symbols, protein names, complexes, pathways, \
diseases, cell types, species, and chemical names. Do not substitute synonyms for them.
2. Keep every stated relation and its direction (activates / inhibits / binds / is a \
subunit of / is required for). Do not add, drop, or hedge any relation.
3. Do not add facts that are not in the original, and do not remove any.
4. Keep the gene symbol "{symbol}" exactly as written, including case.
5. Return only the rewritten sentence, with no preamble or quotation marks.

Sentence:
{sentence}"""


class Embedder(Protocol):
    """Anything that maps texts to vectors; used for similarity validation."""

    def __call__(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


def check_generator_lineage(model_name: str) -> None:
    """Raise if the paraphrase generator shares CellGemma's lineage."""
    lowered = model_name.lower()
    for family in FORBIDDEN_GENERATOR_FAMILIES:
        if family in lowered:
            raise ValueError(
                f"paraphrase generator {model_name!r} is in the CellGemma lineage "
                f"(matched {family!r}). PROJECT_SPEC.md §3.1 requires a model outside it, "
                "so that arm 7 is not a same-family paraphrase that happens to land in "
                "CellGemma's own distribution."
            )


@dataclass
class ParaphraseRecord:
    """One paraphrase and where it came from."""

    gene: str
    original: str
    paraphrase: str
    generator: str = ""
    prompt_sha256: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "gene": self.gene,
            "original": self.original,
            "paraphrase": self.paraphrase,
            "generator": self.generator,
            "prompt_sha256": self.prompt_sha256,
        }


@dataclass
class ParaphraseValidation:
    """Per-paraphrase validation outcome."""

    gene: str
    symbol_preserved: bool
    missing_entities: list[str] = field(default_factory=list)
    added_numbers: list[str] = field(default_factory=list)
    token_overlap: float = 0.0
    embedding_similarity: float | None = None
    length_ratio: float = 1.0

    @property
    def passed(self) -> bool:
        return self.symbol_preserved and not self.missing_entities

    def to_dict(self) -> dict[str, object]:
        return {
            "gene": self.gene,
            "symbol_preserved": self.symbol_preserved,
            "missing_entities": self.missing_entities,
            "added_numbers": self.added_numbers,
            "token_overlap": round(self.token_overlap, 4),
            "embedding_similarity": (
                None if self.embedding_similarity is None else round(self.embedding_similarity, 4)
            ),
            "length_ratio": round(self.length_ratio, 3),
            "passed": self.passed,
        }


# Entity-shaped tokens: all-caps symbols, mixed alphanumerics, hyphenated identifiers.
_ENTITY_RE = re.compile(r"\b(?:[A-Z][A-Z0-9]{1,}(?:-[A-Z0-9]+)*|[A-Za-z]+\d+[A-Za-z0-9]*)\b")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WORD_RE = re.compile(r"[A-Za-z]{3,}")


class ParaphraseValidator:
    """Validates that a paraphrase preserved semantics and the gene symbol."""

    def __init__(
        self,
        registry: GeneRegistry | None = None,
        *,
        embedder: Embedder | None = None,
        min_similarity: float = 0.85,
        max_token_overlap: float = 0.95,
        stopwords: Iterable[str] = (),
    ):
        self.registry = registry
        self.embedder = embedder
        self.min_similarity = min_similarity
        #: A "paraphrase" that is nearly the original tests nothing; flag it.
        self.max_token_overlap = max_token_overlap
        self.stopwords = {w.lower() for w in stopwords}

    def entities(self, text: str) -> set[str]:
        return {m.group(0) for m in _ENTITY_RE.finditer(text)}

    def validate(self, record: ParaphraseRecord) -> ParaphraseValidation:
        original, para = record.original, record.paraphrase
        symbol = self.registry.canonical(record.gene) if self.registry else record.gene.upper()

        symbol_ok = bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(symbol)}(?![A-Za-z0-9])", para))

        missing = sorted(self.entities(original) - self.entities(para))
        added_numbers = sorted(set(_NUMBER_RE.findall(para)) - set(_NUMBER_RE.findall(original)))

        orig_words = {w.lower() for w in _WORD_RE.findall(original)} - self.stopwords
        para_words = {w.lower() for w in _WORD_RE.findall(para)} - self.stopwords
        union = orig_words | para_words
        overlap = len(orig_words & para_words) / len(union) if union else 0.0

        return ParaphraseValidation(
            gene=record.gene,
            symbol_preserved=symbol_ok,
            missing_entities=missing,
            added_numbers=added_numbers,
            token_overlap=overlap,
            length_ratio=(len(para) / len(original)) if original else 0.0,
        )

    def validate_many(self, records: Sequence[ParaphraseRecord]) -> list[ParaphraseValidation]:
        results = [self.validate(r) for r in records]
        if self.embedder is not None and records:
            sims = self._similarities(records)
            for res, sim in zip(results, sims):
                res.embedding_similarity = sim
        return results

    def _similarities(self, records: Sequence[ParaphraseRecord]) -> list[float]:
        import numpy as np

        assert self.embedder is not None
        originals = np.asarray(self.embedder([r.original for r in records]), dtype=float)
        paras = np.asarray(self.embedder([r.paraphrase for r in records]), dtype=float)
        num = (originals * paras).sum(axis=1)
        den = np.linalg.norm(originals, axis=1) * np.linalg.norm(paras, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            sims = np.where(den > 0, num / den, 0.0)
        return [float(s) for s in sims]

    def summarize(self, results: Sequence[ParaphraseValidation]) -> dict[str, object]:
        """Corpus-level report, for the Phase 2 gate."""
        n = len(results)
        if n == 0:
            return {"n": 0}
        sims = [r.embedding_similarity for r in results if r.embedding_similarity is not None]
        return {
            "n": n,
            "n_passed": sum(r.passed for r in results),
            "pass_rate": round(sum(r.passed for r in results) / n, 4),
            "n_symbol_dropped": sum(not r.symbol_preserved for r in results),
            "n_entity_loss": sum(bool(r.missing_entities) for r in results),
            "n_too_similar": sum(r.token_overlap > self.max_token_overlap for r in results),
            "mean_token_overlap": round(sum(r.token_overlap for r in results) / n, 4),
            "mean_embedding_similarity": (round(sum(sims) / len(sims), 4) if sims else None),
            "n_below_similarity_threshold": (
                sum(s < self.min_similarity for s in sims) if sims else None
            ),
        }


def generate_paraphrases(
    sentences: Mapping[str, str],
    generate: Callable[[str], str],
    *,
    generator_name: str,
    registry: GeneRegistry | None = None,
    workers: int = 1,
    on_done: Callable[[int, int], None] | None = None,
) -> list[ParaphraseRecord]:
    """Generate paraphrases with a caller-supplied text-to-text callable.

    ``workers`` > 1 runs ``generate`` on a thread pool, which is what makes a
    19,088-sentence corpus finish in hours rather than days against a network API.
    ``generate`` must then be safe to call from several threads at once. The returned
    records are in ``sentences`` order either way, so a corpus does not depend on how
    many workers produced it; only the prompt hash and the text do.

    ``on_done(completed, total)`` is called as results arrive, for progress reporting.
    It is handed counts, never text.
    """
    import hashlib

    check_generator_lineage(generator_name)

    items = list(sentences.items())
    prompts: list[tuple[str, str, str]] = []
    for gene, sentence in items:
        symbol = registry.canonical(gene) if registry else gene.upper()
        prompts.append(
            (gene, sentence, PARAPHRASE_INSTRUCTION.format(symbol=symbol, sentence=sentence))
        )

    texts: list[str | None] = [None] * len(prompts)
    if workers > 1 and len(prompts) > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(generate, pr[2]): i for i, pr in enumerate(prompts)}
            for done, future in enumerate(as_completed(futures), start=1):
                texts[futures[future]] = future.result()
                if on_done is not None:
                    on_done(done, len(prompts))
    else:
        for i, (_gene, _sentence, prompt) in enumerate(prompts):
            texts[i] = generate(prompt)
            if on_done is not None:
                on_done(i + 1, len(prompts))

    out: list[ParaphraseRecord] = []
    for (gene, sentence, prompt), text in zip(prompts, texts):
        out.append(
            ParaphraseRecord(
                gene=gene.upper(),
                original=sentence,
                paraphrase=(text or "").strip().strip('"'),
                generator=generator_name,
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()[:16],
            )
        )
    return out


def save_paraphrases(records: Sequence[ParaphraseRecord], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([r.to_dict() for r in records], indent=1))
    return p


def load_paraphrases(path: str | Path) -> list[ParaphraseRecord]:
    data = json.loads(Path(path).read_text())
    return [
        ParaphraseRecord(
            gene=str(d["gene"]).upper(),
            original=d["original"],
            paraphrase=d["paraphrase"],
            generator=d.get("generator", ""),
            prompt_sha256=d.get("prompt_sha256", ""),
        )
        for d in data
    ]


def sample_for_manual_audit(
    records: Sequence[ParaphraseRecord],
    *,
    n: int = 50,
    seed: int = 20260101,
) -> list[ParaphraseRecord]:
    """Deterministic sample for the manual audit required by §3.1."""
    import random

    rng = random.Random(seed)
    pool = sorted(records, key=lambda r: r.gene)
    return rng.sample(pool, min(n, len(pool)))
