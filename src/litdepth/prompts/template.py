"""The CellGemma prompt template, and empirical verification of it.

PROJECT_SPEC.md standing rule #3: *verify the prompt format empirically*. A silent
format mismatch invalidates every downstream number, so this module does three things
and keeps them separate:

1. Encodes the template **structure** (field labels, ordering, separators) as recorded
   from the ``google/cellgemma-e4b`` model card's ``build_prompt``.
2. **Refuses to invent the preamble.** The model card states the preamble must be used
   "word for word", and only its first and last fragments were recoverable from the
   card at design time. :class:`PromptTemplate` therefore requires the preamble to be
   supplied from the model distribution (see :func:`load_preamble`), and checks it
   against the recorded fragments.
3. Provides :func:`verify_template` to assert the structure against the reference
   implementation before any arm is built (the Phase 0 gate).

Recorded assembly (model card, ``build_prompt``)::

    f"{PREAMBLE}\\n\\n{perturbation_text}\\n\\n"
    f"Source: {top_genes(ctrl_expr, genes)}\\n\\n"
    f"Mean Global prediction: {top_genes(baseline, genes)}\\n"
    "Target: "

then wrapped for the chat format as::

    f"<bos><|turn>user\\n{prompt}<turn|>\\n<|turn>model\\n"

tokenized with ``add_special_tokens=False``.

Nothing here is trusted on faith: :func:`verify_template` is called by
``scripts/reproduce_modelcard.py`` and by the arm builder, and run configs record the
resulting fingerprint hash so a later template change is loud rather than silent.
"""

from __future__ import annotations

import ast
import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "PromptTemplate",
    "ParsedOutput",
    "CELLGEMMA_E4B",
    "PREAMBLE_PREFIX",
    "PREAMBLE_SUFFIX",
    "GENETIC_PREFIX",
    "load_preamble",
    "top_genes",
    "parse_output",
    "verify_template",
    "TemplateVerificationError",
]

# -- Recorded fragments of the fixed preamble -----------------------------------
# Only these fragments were recoverable from the model card at design time. The full
# text is ~390 characters and ships with the model; load it, never retype it.
PREAMBLE_PREFIX = "Examine how the single-cell sample, captured in 'Source:', responds"
PREAMBLE_SUFFIX = "to the true final expression."

#: Prefix for a genetic (CRISPRi knockdown) perturbation description. Per the model
#: card this is followed by the gene's knowledge-graph sentence from
#: ``kg_sentences.json`` -- *not* by the bare gene symbol.
GENETIC_PREFIX = "Gene knockdown:"


class TemplateVerificationError(AssertionError):
    """Raised when the live template does not match the recorded structure."""


@dataclass(frozen=True)
class PromptTemplate:
    """A verified CellGemma prompt template.

    The preamble is *not* defaulted. Construct via :meth:`for_model` or pass a preamble
    loaded from the model distribution.
    """

    preamble: str
    source_label: str = "Source:"
    mean_global_label: str = "Mean Global prediction:"
    target_label: str = "Target:"
    #: Separator between the preamble, perturbation text and Source blocks.
    block_sep: str = "\n\n"
    #: Separator before the final ``Target:`` label (a single newline, per the card).
    target_sep: str = "\n"
    #: Delimiter inside a ranked gene list.
    gene_sep: str = " "
    #: Number of ranked genes in each list.
    top_k: int = 1000
    #: Chat wrapper applied before tokenization (``add_special_tokens=False``).
    chat_wrapper: str = "<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    #: Set by :meth:`for_model` when the preamble came from a known revision.
    model_revision: str | None = None
    strict_preamble: bool = True

    def __post_init__(self) -> None:
        if self.strict_preamble:
            self.check_preamble()

    # -- preamble integrity ----------------------------------------------
    def check_preamble(self) -> None:
        text = self.preamble.strip()
        if not text:
            raise TemplateVerificationError(
                "preamble is empty. The model card requires the fixed preamble verbatim; "
                "load it from the model distribution with load_preamble()."
            )
        if not text.startswith(PREAMBLE_PREFIX):
            raise TemplateVerificationError(
                "preamble does not start with the recorded fragment.\n"
                f"  expected prefix: {PREAMBLE_PREFIX!r}\n"
                f"  got:             {text[: len(PREAMBLE_PREFIX) + 20]!r}\n"
                "Either the model revision changed its preamble or the wrong text was "
                "loaded. Do not proceed; diagnose first (PROJECT_SPEC.md §8 Phase 0)."
            )
        if not text.endswith(PREAMBLE_SUFFIX):
            raise TemplateVerificationError(
                "preamble does not end with the recorded fragment.\n"
                f"  expected suffix: {PREAMBLE_SUFFIX!r}\n"
                f"  got:             {text[-(len(PREAMBLE_SUFFIX) + 20) :]!r}"
            )

    @property
    def preamble_sha256(self) -> str:
        return hashlib.sha256(self.preamble.encode("utf-8")).hexdigest()

    # -- construction -----------------------------------------------------
    @classmethod
    def for_model(
        cls,
        model_path: str | Path,
        *,
        revision: str | None = None,
        **overrides: object,
    ) -> PromptTemplate:
        """Build a template using the preamble found in a local model snapshot."""
        preamble = load_preamble(model_path)
        return cls(preamble=preamble, model_revision=revision, **overrides)  # type: ignore[arg-type]

    @classmethod
    def for_testing(cls, preamble: str | None = None, **overrides: object) -> PromptTemplate:
        """A template for unit tests, with preamble checks relaxed.

        Never use this in a run: ``strict_preamble=False`` is exactly the silent
        mismatch standing rule #3 exists to prevent.
        """
        text = preamble if preamble is not None else f"{PREAMBLE_PREFIX} ... {PREAMBLE_SUFFIX}"
        return cls(preamble=text, strict_preamble=False, **overrides)  # type: ignore[arg-type]

    # -- rendering ---------------------------------------------------------
    def render(
        self,
        perturbation_text: str,
        source_genes: Sequence[str],
        mean_global_genes: Sequence[str],
    ) -> str:
        """Render the user-side prompt (before the chat wrapper).

        ``perturbation_text`` is the **only** field the arms manipulate; ``source_genes``
        and ``mean_global_genes`` are held fixed per cell across all arms
        (PROJECT_SPEC.md §2).
        """
        if not perturbation_text:
            raise ValueError("perturbation_text must be non-empty")
        source = self.gene_sep.join(source_genes)
        mean_global = self.gene_sep.join(mean_global_genes)
        return (
            f"{self.preamble}{self.block_sep}"
            f"{perturbation_text}{self.block_sep}"
            f"{self.source_label} {source}{self.block_sep}"
            f"{self.mean_global_label} {mean_global}{self.target_sep}"
            f"{self.target_label} "
        )

    def wrap_chat(self, prompt: str) -> str:
        """Apply the chat wrapper. Tokenize the result with ``add_special_tokens=False``."""
        return self.chat_wrapper.format(prompt=prompt)

    def render_chat(
        self,
        perturbation_text: str,
        source_genes: Sequence[str],
        mean_global_genes: Sequence[str],
    ) -> str:
        return self.wrap_chat(self.render(perturbation_text, source_genes, mean_global_genes))

    # -- introspection ------------------------------------------------------
    def split_fields(self, prompt: str) -> dict[str, str]:
        """Recover the fields from a rendered prompt. Used to assert arm invariants.

        Returns keys ``preamble``, ``perturbation``, ``source``, ``mean_global``.
        """
        if not prompt.endswith(f"{self.target_label} "):
            raise ValueError("prompt does not end with the Target label")
        body = prompt[: -len(f"{self.target_label} ")]
        head, _, mean_global = body.rpartition(f"{self.mean_global_label} ")
        if not _:
            raise ValueError("Mean Global prediction label not found")
        mean_global = (
            mean_global[: -len(self.target_sep)]
            if mean_global.endswith(self.target_sep)
            else mean_global
        )
        head2, _, source = head.rpartition(f"{self.source_label} ")
        if not _:
            raise ValueError("Source label not found")
        source = source[: -len(self.block_sep)] if source.endswith(self.block_sep) else source
        if not head2.endswith(self.block_sep):
            raise ValueError("malformed prompt: missing separator before Source")
        remainder = head2[: -len(self.block_sep)]
        preamble, sep, perturbation = remainder.partition(self.block_sep)
        if not sep:
            raise ValueError("malformed prompt: cannot split preamble from perturbation text")
        return {
            "preamble": preamble,
            "perturbation": perturbation,
            "source": source,
            "mean_global": mean_global,
        }

    def fingerprint(self) -> dict[str, object]:
        """Structural fingerprint recorded into every run output."""
        return {
            "source_label": self.source_label,
            "mean_global_label": self.mean_global_label,
            "target_label": self.target_label,
            "block_sep": self.block_sep,
            "target_sep": self.target_sep,
            "gene_sep": self.gene_sep,
            "top_k": self.top_k,
            "chat_wrapper": self.chat_wrapper,
            "genetic_prefix": GENETIC_PREFIX,
            "preamble_sha256": self.preamble_sha256,
            "preamble_chars": len(self.preamble),
            "model_revision": self.model_revision,
        }

    def fingerprint_hash(self) -> str:
        import json

        payload = json.dumps(self.fingerprint(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


#: The recorded structure for ``google/cellgemma-e4b``. Preamble supplied at load time.
CELLGEMMA_E4B = {
    "source_label": "Source:",
    "mean_global_label": "Mean Global prediction:",
    "target_label": "Target:",
    "block_sep": "\n\n",
    "target_sep": "\n",
    "gene_sep": " ",
    "top_k": 1000,
    "chat_wrapper": "<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
}


# -- preamble loading ------------------------------------------------------------
_PREAMBLE_FILES = ("preamble.txt", "prompt_preamble.txt")


def load_preamble(model_path: str | Path) -> str:
    """Extract the fixed preamble from a local model snapshot.

    Looks for, in order:

    1. ``<model_path>/preamble.txt`` (written by ``scripts/fetch_model.py``),
    2. a quoted ``PREAMBLE = "..."`` assignment inside ``README.md``,
    3. a line in ``README.md`` bounded by the recorded prefix and suffix.

    Raises :class:`TemplateVerificationError` if the preamble cannot be recovered,
    rather than falling back to a guess.
    """
    root = Path(model_path)
    if root.is_file():
        root = root.parent

    for name in _PREAMBLE_FILES:
        candidate = root / name
        if candidate.exists():
            text = candidate.read_text().strip()
            if text:
                return text

    readme = root / "README.md"
    if readme.exists():
        extracted = extract_preamble_from_text(readme.read_text())
        if extracted:
            return extracted

    raise TemplateVerificationError(
        f"could not recover the fixed preamble from {root}.\n"
        "The model card requires it verbatim. Fetch the model snapshot "
        "(scripts/fetch_model.py) or write the preamble to "
        f"{root / 'preamble.txt'} by copying it from the model card, then re-run.\n"
        "Do not hand-write an approximation: the card warns that changing the "
        "template degrades predictions, which would confound every arm."
    )


_CODE_FENCE = re.compile(r"```(?:[A-Za-z0-9_+-]*)\n(?P<body>.*?)```", re.DOTALL)


def _preamble_from_python(source: str) -> str | None:
    """Return the value of a ``PREAMBLE = ...`` assignment in a Python source string.

    Parsed with :mod:`ast` rather than matched with a regex, because the model card
    writes the preamble as a parenthesised implicit concatenation::

        PREAMBLE = (
            "Examine how the single-cell sample, captured in 'Source:', responds"
            " ... "
            " to the true final expression."
        )

    A regex over quoted spans sees only the first piece; a regex over the text between
    the recorded prefix and suffix sees all five pieces *plus* the intervening source
    syntax — the closing quote, the newline, the indentation and the opening quote of
    the next piece. That second string starts with the prefix and ends with the suffix,
    so it passes every check this module makes while being wrong in the middle, which
    is the silent format mismatch standing rule #3 exists to prevent. ``ast`` joins the
    pieces the way Python does and is correct for escapes, triple quotes and explicit
    ``+`` concatenation as well.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if "PREAMBLE" not in names:
            continue
        value = _fold_str(node.value)
        if value is not None:
            return value
    return None


def _fold_str(node: ast.expr) -> str | None:
    """Fold a string-literal expression to its value, or ``None`` if it is not one.

    Handles the plain literal, implicit concatenation (which the parser has already
    merged into one constant), and explicit ``+`` concatenation, which
    :func:`ast.literal_eval` rejects. Anything with a name, call or f-string in it is
    not a fixed string and is refused rather than partially evaluated.
    """
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _fold_str(node.left)
        right = _fold_str(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def extract_preamble_from_text(text: str) -> str | None:
    """Pull the preamble out of model-card text using the recorded fragments.

    Tries, in order: the ``PREAMBLE`` assignment inside each fenced code block, the
    assignment in the text as a whole (when the text is itself Python), and finally a
    plain-prose span bounded by the recorded prefix and suffix.

    Returns ``None`` rather than a best guess when none of those yields a clean string.
    A wrong preamble is worse than a missing one: missing stops the run, wrong silently
    confounds every arm.
    """
    for block in _CODE_FENCE.finditer(text):
        found = _preamble_from_python(block.group("body"))
        if found is not None:
            return found.strip()

    found = _preamble_from_python(text)
    if found is not None:
        return found.strip()

    start = text.find(PREAMBLE_PREFIX)
    if start == -1:
        return None
    end = text.find(PREAMBLE_SUFFIX, start)
    if end == -1:
        return None
    span = text[start : end + len(PREAMBLE_SUFFIX)].strip()
    # The preamble is a single run of prose. A span carrying a double quote, a line
    # break or a brace has picked up source syntax -- the join between concatenated
    # literals, or an f-string placeholder -- so it is a corrupted reconstruction
    # rather than the string itself. Single quotes are fine: the preamble legitimately
    # contains 'Source:' and 'Mean Global prediction:'.
    if any(ch in span for ch in '"\n{}'):
        return None
    return span


# -- gene list construction ---------------------------------------------------
def top_genes(
    values: np.ndarray | Sequence[float],
    genes: Sequence[str],
    k: int = 1000,
    *,
    threshold: float = 0.0,
) -> list[str]:
    """The ranked gene list used for ``Source:`` and ``Mean Global prediction:``.

    Per the model card example: symbols with value > ``threshold``, ranked highest
    first, truncated to ``k``, uppercased.

    **Tie order is load-bearing and is copied from the reference, not chosen.** The
    card's ``top_genes`` ranks with ``np.argsort(v)[::-1]``; preprocessed counts are
    log1p of small integers, so a real control cell has ~6,200 positive genes taking
    only ~130 distinct values. Ties therefore decide both the order *and* the
    membership of the top ``k``. An earlier stable descending sort here diverged from
    the reference at rank 24 and differed in 868 of the top 1,000 positions
    (``prereg/deviations.md`` §20), which would have made every absolute number
    incomparable to the published ones while looking perfectly healthy.

    Do not "improve" this to a stable sort. It must be the reference's call.
    """
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"values must be 1-D, got shape {arr.shape}")
    if len(arr) != len(genes):
        raise ValueError(f"values ({len(arr)}) and genes ({len(genes)}) length mismatch")
    # The reference's exact call: default (non-stable) argsort ascending, reversed.
    # Reproducing it byte-for-byte requires the same call, not an equivalent one.
    order = np.argsort(arr)[::-1]
    out: list[str] = []
    for idx in order:
        if arr[idx] <= threshold:
            break
        out.append(str(genes[idx]).upper())
        if len(out) >= k:
            break
    return out


# -- output parsing ------------------------------------------------------------
@dataclass(frozen=True)
class ParsedOutput:
    """A parsed ranked residual-DEG list.

    ``up`` and ``down`` are ranked highest-magnitude first, as emitted.
    ``dropped`` records tokens discarded because they are not in the gene universe —
    a non-zero rate is worth reporting, since it differs across arms.
    """

    up: list[str] = field(default_factory=list)
    down: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    raw: str = ""

    @property
    def n_total(self) -> int:
        return len(self.up) + len(self.down)

    def ranks(self) -> dict[str, tuple[int, bool]]:
        """gene -> (rank within its own list, is_up)."""
        out: dict[str, tuple[int, bool]] = {}
        for i, g in enumerate(self.up):
            out.setdefault(g, (i, True))
        for i, g in enumerate(self.down):
            out.setdefault(g, (i, False))
        return out


def parse_output(text: str, gene_universe: Iterable[str] | None = None) -> ParsedOutput:
    """Parse the model's ranked DEG list.

    Mirrors the reference parser: whitespace split, ``+GENE`` up, ``-GENE`` down,
    uppercased, tokens outside the dataset gene list discarded.
    """
    universe = {g.upper() for g in gene_universe} if gene_universe is not None else None
    up: list[str] = []
    down: list[str] = []
    dropped: list[str] = []
    for token in text.split():
        if token.startswith("+"):
            gene, bucket = token[1:].upper(), up
        elif token.startswith("-"):
            gene, bucket = token[1:].upper(), down
        else:
            if token:
                dropped.append(token)
            continue
        if not gene:
            dropped.append(token)
            continue
        if universe is not None and gene not in universe:
            dropped.append(token)
            continue
        bucket.append(gene)
    return ParsedOutput(up=up, down=down, dropped=dropped, raw=text)


# -- verification ---------------------------------------------------------------
def verify_template(
    template: PromptTemplate,
    *,
    reference_render: str | None = None,
    sample_genes: Sequence[str] | None = None,
) -> dict[str, object]:
    """Assert the template matches the recorded structure. The Phase 0 gate.

    If ``reference_render`` is supplied (a prompt produced by the reference
    implementation for the same inputs), it must match byte-for-byte: PROJECT_SPEC.md
    §3.1 requires arm 1 to be byte-identical to stock inference.

    Returns the fingerprint on success; raises :class:`TemplateVerificationError`
    otherwise.
    """
    for key, expected in CELLGEMMA_E4B.items():
        actual = getattr(template, key)
        if actual != expected:
            raise TemplateVerificationError(
                f"template field {key!r} is {actual!r}, recorded structure expects {expected!r}"
            )
    template.check_preamble()

    genes = list(sample_genes or ["AAA", "BBB", "CCC"])
    rendered = template.render(f"{GENETIC_PREFIX} test sentence.", genes, genes)
    fields = template.split_fields(rendered)
    if fields["perturbation"] != f"{GENETIC_PREFIX} test sentence.":
        raise TemplateVerificationError(
            "round-trip failed: split_fields did not recover the perturbation text"
        )
    if fields["source"] != " ".join(genes):
        raise TemplateVerificationError("round-trip failed: Source field not recovered")

    if reference_render is not None and rendered != reference_render:
        raise TemplateVerificationError(
            "rendered prompt differs from the reference implementation.\n"
            f"  ours: {rendered[:400]!r}\n"
            f"  ref:  {reference_render[:400]!r}\n"
            "Arm 1 must be byte-identical to stock inference (PROJECT_SPEC.md §3.1). "
            "This is a bug, not a finding."
        )
    return template.fingerprint()
