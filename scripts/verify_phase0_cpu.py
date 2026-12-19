#!/usr/bin/env python
"""Run the Phase 0 gates that need the snapshot but not a GPU, and record the result.

Phase 0 has ten gates (``prereg/preregistration.md`` §0). Four of them do not need the
language model at all -- they need the tokenizer, the ~10 KB decoders, the model card and
the shipped sentence file, all of which fit on a laptop:

* **gate 2** -- the prompt template matches the reference pipeline byte for byte;
* **gate 3** -- the ``ExpressionDecoder`` reconstruction matches the card's own class;
* **gate 7** -- the scrub leakage rate, measured on the real sentence corpus;
* **gate 8** -- how the placeholders tokenize against real gene symbols.

Gate 1 (reproducing the card's Pearson deltas) and gate 4 (the decoder side-channel audit
against live inputs) need the 15.6 GB of weights and a GPU; gates 5, 9 and 10 need those
or a separate paraphrase-generation job. This script does not pretend otherwise: it
reports only what it actually checked, and writes ``gates_checked`` so a reader can see
the difference between "passed" and "not attempted".

Gene sentence text is never printed. The report carries counts, rates and digests --
PROJECT_SPEC.md keeps description text out of transcripts, and the manual audits (100
scrubbed sentences, 50 paraphrases) are the researcher's to do and to record.

Usage::

    python scripts/verify_phase0_cpu.py --model-root weights/cellgemma-e4b
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from litdepth.genes import GeneRecord, GeneRegistry
from litdepth.models.cellgemma import ExpressionDecoder
from litdepth.prompts.arms import ArmBuilder
from litdepth.prompts.scrub import Scrubber, audit_leakage
from litdepth.prompts.template import PromptTemplate, load_preamble, top_genes
from litdepth.provenance import Provenance

#: Gene symbols used as the tokenization baseline: four famous, four obscure.
BASELINE_GENES = (
    "TP53",
    "MYC",
    "EGFR",
    "KRAS",
    "C1orf43",
    "OR4F5",
    "RPL13A",
    "ZNF595",
)


def _revision_of(model_root: Path) -> str | None:
    """The snapshot revision, from the fixture if it recorded one."""
    fixture = Path("tests/fixtures/decoder_reference_cases.json")
    if fixture.exists():
        try:
            return json.loads(fixture.read_text()).get("revision")
        except json.JSONDecodeError:
            return None
    return None


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_arm_inputs(arm_inputs: Path | None) -> tuple[dict[str, Any], dict[str, bool]]:
    """Load whatever arm inputs are on disk. Absent ones are absent, not faked.

    A missing pairing must not become an empty pairing: ``ArmBuilder`` raises for an arm
    whose input it lacks, and that raise is the honest signal. Substituting a default
    here would let arms 5a/5b/9 render against a pairing of nobody.
    """
    from litdepth.prompts.pairing import Pairing

    found = {
        "distant_pairing": False,
        "near_pairing": False,
        "coarse_classes": False,
        "paraphrases": False,
    }
    extras: dict[str, Any] = {}
    if arm_inputs is None or not arm_inputs.exists():
        return extras, found

    for key, name in (
        ("distant_pairing", "distant_pairing.json"),
        ("near_pairing", "near_pairing.json"),
    ):
        path = arm_inputs / name
        if path.exists():
            extras[key] = Pairing.load(path)
            found[key] = True

    classes = arm_inputs / "coarse_classes.json"
    if classes.exists():
        extras["coarse_classes"] = json.loads(classes.read_text())
        found["coarse_classes"] = True

    paraphrases = arm_inputs / "paraphrases.json"
    if paraphrases.exists():
        from litdepth.prompts.paraphrase import load_paraphrases

        extras["paraphrases"] = {r.gene: r.paraphrase for r in load_paraphrases(paraphrases)}
        found["paraphrases"] = True

    return extras, found


def gate1a_field_invariance(
    model_root: Path,
    hgnc_path: Path | None,
    n_genes: int = 200,
    arm_inputs: Path | None = None,
) -> dict[str, Any]:
    """Gate 1a -- every field but the description is byte-identical across arms.

    The arms are only allowed to vary the perturbation description. Everything else --
    preamble, ``Source:``, ``Mean Global prediction:``, ``Target:`` -- must be identical
    for a given perturbation, or the arms are not comparable and the whole design is
    confounded by prompt structure.

    Rendering makes that true by construction, which is exactly why it needs checking
    against the real corpus rather than trusted: an arm's text is interpolated into the
    prompt, so a sentence containing a block separator or a field label silently
    restructures the prompt around it. Paraphrases (arm 7) arrive from a third-party
    model and scrambles (arm 8) are generated, so neither is guaranteed clean.

    ``arm_inputs`` points at what ``scripts/build_arm_inputs.py`` writes: the two
    pairings and the coarse classes. With them, arms 5a, 5b, 6 and 9 are built and
    checked here like any other; without them they are reported as never built, which is
    what this gate said about them before those inputs existed. Arm 7 needs a paraphrase
    corpus (``scripts/generate_paraphrases.py``) and is reported the same way until one
    is on disk.

    Counts and digests only; sentence text is never printed.
    """
    kg_path = model_root / "kg_sentences.json"
    if not kg_path.exists():
        return {"gate": "1a", "passed": None, "reason": "kg_sentences.json not present"}
    if hgnc_path is None or not hgnc_path.exists():
        return {
            "gate": "1a",
            "passed": None,
            "reason": "HGNC not downloaded; run make fetch-sources",
        }

    from litdepth.prompts.arms import ARM_IDS, PerturbationSpec

    sentences = json.loads(kg_path.read_text())
    registry = GeneRegistry.from_hgnc(hgnc_path, protein_coding_only=True)
    template = PromptTemplate(preamble=load_preamble(model_root))

    covered = sorted(g for g in registry.symbols if g in sentences)
    # Deterministic sample: the gate must give the same answer on every run.
    rng = np.random.default_rng(0)
    sample = (
        [covered[i] for i in rng.choice(len(covered), size=n_genes, replace=False)]
        if len(covered) > n_genes
        else covered
    )

    extras, inputs_found = _load_arm_inputs(arm_inputs)
    builder = ArmBuilder(registry=registry, sentences=sentences, **extras)
    # Field content is irrelevant here; only its invariance across arms is tested.
    source_genes = list(BASELINE_GENES)
    mean_global_genes = list(reversed(BASELINE_GENES))

    violations: list[dict[str, Any]] = []
    arms_built: dict[str, int] = dict.fromkeys(ARM_IDS, 0)
    n_checked = 0
    labels = (template.source_label, template.mean_global_label, template.target_label)

    for gene in sample:
        built = builder.build_all(PerturbationSpec(gene=gene, kg_sentence=sentences[gene]))
        if not built:
            continue
        n_checked += 1
        skeletons: dict[str, str] = {}
        for arm_id, arm in built.items():
            arms_built[arm_id] += 1
            prompt = template.render(arm.perturbation_text, source_genes, mean_global_genes)

            # Parse the prompt structurally, the way a reader must -- WITHOUT using the
            # description to locate itself. Splitting on the known description instead
            # would delete any injected separator along with it and make this vacuous.
            parts = prompt.split(template.block_sep)
            faults: list[str] = []
            if len(parts) != 4:
                faults.append(f"splits into {len(parts)} blocks, expected 4")
            else:
                # The preamble legitimately quotes 'Source:', so the labels are counted
                # from the description onward, never over the whole prompt.
                for label in labels:
                    if label in parts[1]:
                        faults.append(f"{label!r} appears inside the description")
                if parts[2].count(template.source_label) != 1:
                    faults.append(
                        f"{template.source_label!r} appears "
                        f"{parts[2].count(template.source_label)}x in its own block"
                    )
                if not parts[2].startswith(template.source_label):
                    faults.append("third block does not open with the Source label")
                if parts[3].count(template.mean_global_label) != 1:
                    faults.append(
                        f"{template.mean_global_label!r} appears "
                        f"{parts[3].count(template.mean_global_label)}x in its own block"
                    )
                if not parts[3].startswith(template.mean_global_label):
                    faults.append("fourth block does not open with the Mean Global label")
                if parts[3].count(template.target_label) != 1:
                    faults.append(
                        f"{template.target_label!r} appears "
                        f"{parts[3].count(template.target_label)}x in the final block"
                    )
            for fault in faults:
                violations.append({"gene_index": n_checked, "arm": arm_id, "fault": fault})
            if faults:
                continue

            # Everything except the description block must be byte-identical across arms.
            skeleton = template.block_sep.join([parts[0], "", parts[2], parts[3]])
            skeletons[arm_id] = hashlib.sha256(skeleton.encode()).hexdigest()

        distinct = set(skeletons.values())
        if len(distinct) > 1:
            by_hash: dict[str, list[str]] = {}
            for arm_id, h in skeletons.items():
                by_hash.setdefault(h, []).append(arm_id)
            violations.append(
                {
                    "gene_index": n_checked,
                    "fault": "arms disagree on the non-description fields",
                    "groups": sorted(by_hash.values()),
                }
            )

    never_built = [a for a, n in arms_built.items() if n == 0]
    return {
        "gate": "1a",
        "name": "every field but the description is byte-identical across arms",
        "passed": not violations and n_checked > 0,
        "n_genes_sampled": len(sample),
        "n_genes_checked": n_checked,
        "n_protein_coding_with_sentences": len(covered),
        "arms_built": arms_built,
        "arms_never_built": never_built,
        "arm_inputs_found": inputs_found,
        "n_violations": len(violations),
        "violations": violations[:20],
        "note": (
            "an arm whose extra input is absent is reported as never built rather than "
            "as passing; see arm_inputs_found for which were available"
        ),
    }


def gate2_prompt_format(model_root: Path) -> dict[str, Any]:
    """The rendered prompt must match the card's ``build_prompt`` byte for byte."""
    preamble = load_preamble(model_root)
    template = PromptTemplate(preamble=preamble)

    genes = ["AAA", "BBB", "CCC"]
    values = np.array([3.0, 2.0, 1.0])
    ranked = top_genes(values, genes, k=template.top_k)
    perturbation = "Gene knockdown: a test sentence."

    ours = template.render(perturbation, ranked, ranked)
    # The card's build_prompt, inlined so the comparison is against its expression and
    # not against a paraphrase of it.
    reference = (
        f"{preamble}\n\n{perturbation}\n\n"
        f"Source: {' '.join(ranked)}\n\n"
        f"Mean Global prediction: {' '.join(ranked)}\n"
        "Target: "
    )
    wrapped = template.wrap_chat(ours)
    return {
        "gate": 2,
        "name": "prompt template matches the reference",
        "passed": ours == reference,
        "preamble_chars": len(preamble),
        "preamble_sha256": hashlib.sha256(preamble.encode()).hexdigest(),
        "rendered_sha256": hashlib.sha256(ours.encode()).hexdigest(),
        "chat_wrapper_applied": wrapped.startswith("<bos><|turn>user\n"),
        "fingerprint": template.fingerprint(),
    }


def gate2b_top_genes(model_root: Path) -> dict[str, Any]:
    """``top_genes`` must reproduce the reference on the shipped control cells.

    Tie order decides most of the list: a real control cell has thousands of positive
    genes over ~130 distinct values.
    """
    controls_path = model_root / "controls_sample.json"
    if not controls_path.exists():
        return {"gate": "2b", "passed": None, "reason": "controls_sample.json not present"}

    controls = json.loads(controls_path.read_text())
    compared = mismatched = 0
    tie_stats: dict[str, Any] = {}
    for dataset, payload in controls.items():
        genes = [str(g).upper() for g in payload["genes"]]
        for i, cell in enumerate(payload["cells"]):
            values = np.asarray(cell["expression"], dtype=np.float32)
            reference = [genes[j] for j in np.argsort(values)[::-1] if values[j] > 0][:1000]
            compared += 1
            if top_genes(values, genes, k=1000) != reference:
                mismatched += 1
            if i == 0:
                positive = values[values > 0]
                tie_stats[dataset] = {
                    "n_positive": int(positive.size),
                    "n_distinct_values": int(np.unique(positive).size),
                }
    return {
        "gate": "2b",
        "name": "top_genes reproduces the reference ranking",
        "passed": mismatched == 0,
        "cells_compared": compared,
        "mismatched": mismatched,
        "first_cell_tie_structure": tie_stats,
    }


def gate3_decoder(model_root: Path, fixture: Path) -> dict[str, Any]:
    """The numpy decoder must reproduce the card's own class on the shipped weights."""
    if not fixture.exists():
        return {
            "gate": 3,
            "passed": None,
            "reason": f"{fixture} not captured; run scripts/capture_decoder_reference.py",
        }
    cases = json.loads(fixture.read_text())
    per_decoder: dict[str, Any] = {}
    worst = 0.0
    for name, entry in cases["decoders"].items():
        weights_path = model_root / "decoders" / name / "model.safetensors"
        if not weights_path.exists():
            per_decoder[name] = {"checked": False, "reason": "not downloaded"}
            continue
        digest = _digest(weights_path)
        decoder = ExpressionDecoder.from_model_root(
            model_root, name, combine="concat", verified=True
        )
        got = decoder.forward(
            np.asarray(entry["features"], dtype=float),
            np.asarray(entry["control_expression"], dtype=float),
        )
        diff = float(np.max(np.abs(got - np.asarray(entry["expected"]))))
        worst = max(worst, diff)
        per_decoder[name] = {
            "checked": True,
            "max_abs_diff": diff,
            "weights_match_fixture": digest == entry["weights_sha256"],
            "n_rows": len(entry["features"]),
        }
    checked = [v for v in per_decoder.values() if v.get("checked")]
    return {
        "gate": 3,
        "name": "decoder reconstruction matches the model card's class",
        "passed": bool(checked)
        and worst < 1e-4
        and all(v["weights_match_fixture"] for v in checked),
        "worst_abs_diff": worst,
        "reference_revision": cases.get("revision"),
        "decoders": per_decoder,
    }


def gate7_leakage(model_root: Path, hgnc_path: Path | None) -> dict[str, Any]:
    """Scrub-leakage rate over the shipped sentence corpus. Counts only, never text."""
    kg_path = model_root / "kg_sentences.json"
    if not kg_path.exists():
        return {"gate": 7, "passed": None, "reason": "kg_sentences.json not present"}
    if hgnc_path is None or not hgnc_path.exists():
        return {"gate": 7, "passed": None, "reason": "HGNC not downloaded; run make fetch-sources"}

    sentences = json.loads(kg_path.read_text())
    registry = GeneRegistry.from_hgnc(hgnc_path, protein_coding_only=True)
    scrubber = Scrubber(registry=registry)

    covered = [s for s in registry.symbols if s in sentences]
    results = {gene: scrubber.scrub(sentences[gene], gene=gene) for gene in covered}
    report = audit_leakage(results)

    return {
        "gate": 7,
        "name": "scrub leakage measured on the real corpus",
        # The automated half only. The 100-sentence manual audit is the researcher's.
        "passed": report.identifier_leakage_rate == 0.0,
        "n_sentences_in_file": len(sentences),
        "n_protein_coding_scrubbed": len(covered),
        "identifier_leakage_rate": report.identifier_leakage_rate,
        "n_with_surviving_identifier": report.n_with_surviving_identifier,
        "unique_token_rate": report.unique_token_rate,
        "n_with_unique_token": report.n_with_unique_token,
        "manual_audit_outstanding": "100 scrubbed sentences, by the researcher (§3.1)",
    }


def gate8_tokenization(model_root: Path) -> dict[str, Any]:
    """How the placeholders tokenize next to real gene symbols."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return {"gate": 8, "passed": None, "reason": "transformers not installed"}
    if not (model_root / "tokenizer.json").exists():
        return {"gate": 8, "passed": None, "reason": "tokenizer not present"}

    tokenizer = AutoTokenizer.from_pretrained(str(model_root))
    registry = GeneRegistry(GeneRecord(symbol=g) for g in BASELINE_GENES)
    # Sentences are irrelevant here: the check only tokenizes the placeholder pool.
    builder = ArmBuilder(registry=registry, sentences={})
    report = builder.check_placeholder_tokenization(tokenizer, reference_genes=list(BASELINE_GENES))
    summary = report["summary"]

    wrapper_ids = {
        token: tokenizer.convert_tokens_to_ids(token) for token in ("<bos>", "<|turn>", "<turn|>")
    }
    unknown = [t for t, i in wrapper_ids.items() if i is None or i == tokenizer.unk_token_id]

    return {
        "gate": 8,
        "name": "placeholder tokenization on the real tokenizer",
        # The gate is "checked and reported", not "all placeholders are neutral": the
        # spec asks for a sensitivity analysis over placeholders, which needs the range.
        "passed": bool(summary["length_matched"]) and not unknown,
        "vocab_size": len(tokenizer),
        "placeholder_token_counts": summary["placeholder_token_counts"],
        "length_matched_placeholders": summary["length_matched"],
        "reference_gene_tokens": summary["reference_genes"],
        "chat_wrapper_token_ids": wrapper_ids,
        "chat_wrapper_unknown": unknown,
        "finding": (
            "real gene symbols are single tokens; most placeholders are 3-7 pieces, so "
            "arms 3/4/6 change token structure as well as identity"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-root", default="weights/cellgemma-e4b")
    parser.add_argument("--out", default="artifacts/phase0")
    parser.add_argument("--fixture", default="tests/fixtures/decoder_reference_cases.json")
    parser.add_argument(
        "--hgnc", default=None, help="HGNC complete set (default: search data/strata)"
    )
    parser.add_argument(
        "--arm-inputs",
        default="data/arm_inputs",
        help="pairings, coarse classes and paraphrases from build_arm_inputs.py",
    )
    args = parser.parse_args(argv)

    model_root = Path(args.model_root)
    if not model_root.exists():
        raise SystemExit(
            f"{model_root} does not exist. Fetch it with:\n"
            "  python scripts/fetch_model.py --download"
        )

    hgnc = Path(args.hgnc) if args.hgnc else None
    if hgnc is None:
        found = sorted(glob.glob("data/strata/*hgnc*"))
        hgnc = Path(found[0]) if found else None

    gates = [
        gate1a_field_invariance(model_root, hgnc, arm_inputs=Path(args.arm_inputs)),
        gate2_prompt_format(model_root),
        gate2b_top_genes(model_root),
        gate3_decoder(model_root, Path(args.fixture)),
        gate7_leakage(model_root, hgnc),
        gate8_tokenization(model_root),
    ]

    attempted = [g for g in gates if g.get("passed") is not None]
    report = {
        "gates_checked": [g["gate"] for g in attempted],
        "gates_skipped": {g["gate"]: g.get("reason") for g in gates if g.get("passed") is None},
        "all_attempted_passed": all(g["passed"] for g in attempted),
        "still_needs_a_gpu": {
            "gate 1b": "pipeline ordering invariants on the frozen split (gate 1a is CPU)",
            "gate 4": "decoder side-channel audit against live inputs",
            "gate 5": "pin the Pearson delta aggregation to whichever reproduces the card",
            "gate 9": "paraphrase validation -- needs paraphrases from a non-Gemma model",
            "gate 10": "power analysis from pilot variance",
        },
        "gates": gates,
        "_provenance": Provenance.capture(model_revision=_revision_of(model_root)).to_dict(),
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sha = report["_provenance"].get("git_sha", "nosha")[:7]
    out_path = out_dir / f"phase0_cpu_gates.{sha}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    for gate in gates:
        mark = {True: "PASS", False: "FAIL", None: "skip"}[gate.get("passed")]
        detail = gate.get("name") or gate.get("reason", "")
        print(f"  gate {str(gate['gate']):>2s}  {mark}  {detail}")
    print(f"\nwrote {out_path}")
    return 0 if report["all_attempted_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
