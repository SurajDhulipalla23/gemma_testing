#!/usr/bin/env python
"""Drive arm 7's paraphrase corpus: an API-backed generator for an existing validator.

``litdepth.prompts.paraphrase`` already owns everything about arm 7 except one thing: it
takes a caller-supplied ``generate`` callable and this project never supplied one, so the
corpus was never produced and arm 7 was never buildable. That callable is what this
script is -- the Anthropic Messages API behind ``generate_paraphrases``, plus the
validation and audit sampling the module already implements.

PROJECT_SPEC.md §3.1 requires an instruction-tuned model **outside the CellGemma
lineage**; ``check_generator_lineage`` enforces it, and this script passes ``--model``
through it before sending anything. Arm 7 asks whether CellGemma needs the information in
a gene description or merely the wording it was trained on, and a Gemma-family paraphrase
would be drawn from the same distribution of phrasings -- the arm would be marking its
own work.

This script does not run the job on its own account. Running it sends gene descriptions
to a third-party provider: that needs ``ANTHROPIC_API_KEY`` in the environment *and*
``--go``. With neither it prints what would be sent -- counts, characters, model -- and
stops. It never prints a sentence or a paraphrase; the corpus goes to a file and the
summary is statistics.

Validation failures are retried as whole passes rather than per item: generate, validate,
re-ask only the genes that failed, up to ``--retries`` times. A gene that still fails is
left out of the corpus and named in the summary, because arm 7 renders from paraphrases
that passed -- a perturbation with no valid paraphrase is dropped from the arm, not given
a bad one.

Outstanding after this runs, both recorded in the summary: embedding similarity needs an
embedder passed to ``ParaphraseValidator``, and the manual audit of 50 samples is the
researcher's. ``--audit-out`` writes the deterministic sample to review.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from litdepth.genes import GeneRegistry  # noqa: E402
from litdepth.prompts.paraphrase import (  # noqa: E402
    ParaphraseValidator,
    check_generator_lineage,
    generate_paraphrases,
    sample_for_manual_audit,
    save_paraphrases,
)

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_HTTP_ATTEMPTS = 4
RETRYABLE = frozenset({408, 429, 500, 502, 503, 529})


def _api_caller(model: str, api_key: str, max_tokens: int):
    """A thread-safe ``generate`` callable: prompt in, text out, retries on 429/5xx."""

    def generate(prompt: str) -> str:
        body = json.dumps(
            {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode()
        last: Exception | None = None
        for attempt in range(MAX_HTTP_ATTEMPTS):
            request = urllib.request.Request(
                API_URL,
                data=body,
                headers={
                    "content-type": "application/json",
                    "x-api-key": api_key,
                    "anthropic-version": API_VERSION,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    payload = json.loads(response.read())
                return "".join(
                    block.get("text", "")
                    for block in payload.get("content", [])
                    if block.get("type") == "text"
                ).strip()
            except urllib.error.HTTPError as exc:
                last = exc
                if exc.code not in RETRYABLE:
                    break
                time.sleep(2**attempt)
            except (urllib.error.URLError, TimeoutError) as exc:
                last = exc
                time.sleep(2**attempt)
        # An empty string fails validation, so a dead request becomes a retried gene
        # rather than an aborted run.
        print(f"  request failed: {type(last).__name__}", flush=True)
        return ""

    return generate


def _select(sentences: dict[str, str], args: argparse.Namespace) -> list[str]:
    if args.genes:
        wanted = [g.strip().upper() for g in Path(args.genes).read_text().split() if g.strip()]
        genes = [g for g in wanted if g in sentences]
        missing = len(wanted) - len(genes)
        if missing:
            print(f"  {missing} requested gene(s) have no knowledge-graph sentence; skipped")
    else:
        genes = sorted(sentences)
    return genes[: args.limit] if args.limit else genes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__ and __doc__.splitlines()[0])
    ap.add_argument("--root", default="data/strata")
    ap.add_argument("--out", default="data/arm_inputs")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--genes", help="file of gene symbols, one per line (default: all)")
    ap.add_argument("--limit", type=int, default=0, help="first N genes only")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--retries", type=int, default=2, help="extra passes over the failures")
    ap.add_argument("--audit-out", default="", help="write the 50-sample audit set here")
    ap.add_argument(
        "--go",
        action="store_true",
        help="actually call the API. Without it, reports what would be sent and stops.",
    )
    args = ap.parse_args(argv)

    # Before anything else, including before reading the corpus.
    check_generator_lineage(args.model)

    root = Path(args.root)
    kg = root / "kg_sentences.json"
    if not kg.exists():
        raise SystemExit(f"{kg} not found; run `make fetch-sources`")
    sentences = {str(k).upper(): str(v) for k, v in json.loads(kg.read_text()).items()}

    genes = _select(sentences, args)
    if not genes:
        raise SystemExit("no genes selected")
    chars = sum(len(sentences[g]) for g in genes)
    print(f"Genes: {len(genes)}   input characters: {chars:,}   model: {args.model}")
    print(f"About {chars // 4:,} input tokens plus the instruction, per pass.")

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not args.go or not api_key:
        print("")
        print("Nothing sent. Running this transmits the selected gene descriptions to the")
        print("Anthropic API. To proceed: set ANTHROPIC_API_KEY and pass --go.")
        print(f"  key present: {bool(api_key)}   --go passed: {args.go}")
        return 0 if not args.go else 2

    hgnc = root / "hgnc_complete_set.txt"
    registry = GeneRegistry.from_hgnc(hgnc) if hgnc.exists() else None
    validator = ParaphraseValidator(registry)
    generate = _api_caller(args.model, api_key, args.max_tokens)

    def progress(done: int, total: int) -> None:
        if done % 100 == 0 or done == total:
            print(f"  {done}/{total}", flush=True)

    accepted: dict[str, object] = {}
    pending = list(genes)
    for pass_no in range(1 + args.retries):
        if not pending:
            break
        print(f"Pass {pass_no + 1}: {len(pending)} gene(s)")
        records = generate_paraphrases(
            {g: sentences[g] for g in pending},
            generate,
            generator_name=args.model,
            registry=registry,
            workers=args.workers,
            on_done=progress,
        )
        results = validator.validate_many(records)
        still: list[str] = []
        for record, result in zip(records, results):
            if result.passed:
                accepted[record.gene] = record
            else:
                still.append(record.gene)
        print(f"  accepted {len(records) - len(still)}, failing {len(still)}")
        pending = still

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = [accepted[g] for g in sorted(accepted)]
    save_paraphrases(final, out_dir / "paraphrases.json")

    results = validator.validate_many(final)
    summary = validator.summarize(results) | {
        "model": args.model,
        "n_requested": len(genes),
        "n_accepted": len(final),
        "coverage": round(len(final) / len(genes), 4) if genes else 0.0,
        "n_failed_after_retries": len(pending),
        "failed_genes": sorted(pending),
        "retries_allowed": args.retries,
        "embedding_similarity": (
            "not computed: pass an embedder to ParaphraseValidator (PROJECT_SPEC.md 3.1)"
        ),
        "manual_audit": "50 samples, by the researcher (PROJECT_SPEC.md 3.1)",
    }
    (out_dir / "paraphrase_validation.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True)
    )

    if args.audit_out:
        save_paraphrases(sample_for_manual_audit(final), Path(args.audit_out))
        print(f"Audit sample: {args.audit_out}")

    print("")
    print(f"Wrote {len(final)} paraphrases to {out_dir}/paraphrases.json")
    print(
        f"  pass rate {summary['pass_rate']:.3f}, mean token overlap {summary['mean_token_overlap']:.3f}"
    )
    print(f"  {len(pending)} gene(s) failed after {args.retries} retry pass(es)")
    print("Outstanding: embedding similarity, and the manual audit of 50 samples.")
    return 0 if final else 1


if __name__ == "__main__":
    raise SystemExit(main())
