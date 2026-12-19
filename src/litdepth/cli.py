"""``litdepth`` command line.

Subcommands map onto the project's phases (PROJECT_SPEC.md §8). ``scripts/*.py`` are thin
wrappers around these, so there is one implementation of each phase rather than two.

    litdepth demo                    # end-to-end on synthetic data; no GPU, no downloads
    litdepth verify-template --model-path weights/cellgemma-e4b
    litdepth fetch-sources --check-only
    litdepth strata --config configs/experiments/phase2_pilot.yaml
    litdepth reproduce --config configs/experiments/phase0_reproduction.yaml
    litdepth pilot     --config configs/experiments/phase2_pilot.yaml
    litdepth main      --config configs/experiments/phase3_main.yaml
    litdepth compare   --config configs/experiments/phase4_comparisons.yaml
    litdepth analyze   --config configs/experiments/phase5_analysis.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from litdepth.config import load_config
from litdepth.eval.gate1 import PIPELINE_INVARIANTS
from litdepth.provenance import Provenance, git_dirty, write_json

__all__ = ["main", "build_parser"]

_PHASE_GATE_MESSAGE = """
Phase 0 has not passed in this repository.

PROJECT_SPEC.md §0 standing rule: do not skip Phase 0. Every downstream number is
meaningless if we cannot first match a published number on the stock prompt, and the
ExpressionDecoder reconstruction in this harness is explicitly unverified until then.

Run:  litdepth reproduce --config configs/experiments/phase0_reproduction.yaml

Override with --allow-unverified only to exercise plumbing on synthetic data. Results
produced that way carry allow_unverified=true in their provenance and must never be
reported.
""".strip()


def _gate_path(config: Any) -> Path:
    return Path(config.get_path("output.runs_dir", "runs")) / "phase0_gate.json"


def _phase0_passed(config: Any) -> bool:
    path = _gate_path(config)
    if not path.exists():
        return False
    try:
        return bool(json.loads(path.read_text()).get("passed"))
    except (json.JSONDecodeError, OSError):
        return False


def _require_phase0(config: Any, args: argparse.Namespace) -> None:
    if _phase0_passed(config) or getattr(args, "allow_unverified", False):
        return
    raise SystemExit(_PHASE_GATE_MESSAGE)


def _check_clean_tree(args: argparse.Namespace) -> None:
    if git_dirty() and not getattr(args, "allow_dirty", False):
        raise SystemExit(
            "working tree has uncommitted changes, so the git SHA does not identify the "
            "code that would produce these outputs. Commit first, or pass --allow-dirty "
            "for a throwaway run."
        )


# -- subcommands ---------------------------------------------------------------
def cmd_verify_template(args: argparse.Namespace) -> int:
    from litdepth.prompts.template import (
        CELLGEMMA_E4B,
        PromptTemplate,
        TemplateVerificationError,
        verify_template,
    )

    try:
        template = PromptTemplate.for_model(
            args.model_path, revision=args.revision, **CELLGEMMA_E4B
        )
        fingerprint = verify_template(template)
    except TemplateVerificationError as exc:
        print(f"TEMPLATE VERIFICATION FAILED\n\n{exc}", file=sys.stderr)
        return 1

    print("Template verified against the recorded structure.")
    for key, value in fingerprint.items():
        print(f"  {key}: {value!r}")
    print(f"  fingerprint_hash: {template.fingerprint_hash()}")
    return 0


def cmd_fetch_sources(args: argparse.Namespace) -> int:
    from litdepth.strata.fetch import (
        disk_space_needed,
        fetch_sources,
        format_results,
        write_manifest,
    )
    from litdepth.strata.sources import SOURCES

    root = Path(args.root)
    keys = args.sources or None

    # Downloading is opt-in. `fetch-sources` with no flags is a status command, and the
    # automatable set is ~418 MB; nobody should start that by asking what is present.
    download = bool(args.download) and not args.check_only
    if args.download and args.check_only:
        print("--check-only overrides --download; reporting only.", file=sys.stderr)

    if download:
        need = disk_space_needed(keys)
        print(f"Downloading to {root} (about {need / 1e6:.0f} MB for the automatable set).\n")

    results = fetch_sources(keys, root, download=download, force=args.force)
    print("Automatable sources:" if not download else "Fetch results:")
    print(format_results(results))

    manual = [r for r in results if r.status == "skipped"]
    if manual:
        print("\nManual sources (download form or release picker; not fetchable unattended):")
        for result in manual:
            source = SOURCES[result.key]
            print(f"\n  {result.key} -> {root / source.filename}")
            print(f"    purpose: {source.purpose}")
            if source.notes:
                print(f"    notes:   {source.notes}")

    written = [r for r in results if r.ok and r.sha256]
    if written:
        path = write_manifest(written, root)
        print(f"\nRecorded {len(written)} file(s) with their SHA-256 in {path}.")

    failed = [r for r in results if r.status == "failed"]
    if failed:
        print(f"\n{len(failed)} source(s) FAILED:", file=sys.stderr)
        for result in failed:
            print(f"  {result.key}: {result.detail}", file=sys.stderr)
        return 1

    if not download:
        absent = [r for r in results if r.status == "would-fetch"]
        if absent:
            print(
                f"\n{len(absent)} automatable source(s) are absent. Re-run with --download "
                "to fetch them. Nothing was transferred by this command."
            )

    stale = [r for r in results if r.size_ok is False]
    if stale:
        print(
            "\nWARNING: size mismatch against the registry for: "
            f"{[r.key for r in stale]}. Treat these as a different release until checked.",
            file=sys.stderr,
        )
    return 0


def cmd_strata(args: argparse.Namespace) -> int:
    from litdepth.strata.build import build_strata_table, sanity_check_strata, write_strata_table

    config = load_config(args.config)
    provenance = Provenance.capture(config, seeds={"global": int(config.get_path("seed", 0))})

    inputs = _load_strata_inputs(config, args)
    df = build_strata_table(
        inputs, primary_axis=config.get_path("strata.primary_axis", "depth_year")
    )
    # Which axes had a source file to read. An axis missing from this set is
    # reported as unavailable rather than as a coverage failure (build.py).
    loaded_axes = {
        "depth_year": bool(inputs.first_annotation_year),
        "log_pub_count": bool(inputs.pub_count),
        "tdl_rank": bool(inputs.tdl),
        "kg_sentence_chars": bool(inputs.kg_sentences),
        "wikicrow_chars": bool(inputs.wikicrow_chars),
        "string_degree": bool(inputs.string_degree),
    }
    report = sanity_check_strata(
        df, loaded_axes={axis for axis, loaded in loaded_axes.items() if loaded}
    )

    out_dir = (
        Path(args.out or config.get_path("output.artifacts_dir", "artifacts")) / "strata_table"
    )
    paths = write_strata_table(df, out_dir, provenance=provenance)
    write_json(
        out_dir / f"litdepth_strata_report.{provenance.filename_suffix()}.json",
        {"sanity": report.to_dict(), "n_genes": int(len(df)), "columns": list(df.columns)},
        provenance,
    )

    print(f"Strata table: {len(df)} genes, {len(df.columns)} columns")
    for name, path in paths.items():
        print(f"  {name}: {path}")
    print(f"  sanity ok: {report.ok}")
    for warning in report.warnings:
        print(f"  WARNING: {warning}")
    for axis in report.unavailable:
        print(f"  unavailable: axis {axis!r} -- source not downloaded, reported as absent")
    if report.unavailable:
        print(
            f"  the table is partial: {len(report.unavailable)} axis/axes unavailable. "
            "`litdepth fetch-sources` lists what is still manual."
        )
    return 0 if report.ok else 2


def _load_strata_inputs(config: Any, args: argparse.Namespace) -> Any:
    """Assemble StrataInputs from whatever source files are present."""
    from litdepth.genes import GeneRegistry
    from litdepth.strata import (
        StrataInputs,
        describe_sentences,
        first_experimental_annotation_year,
        gene_effect_scores,
        go_slim_categories,
        load_common_essentials,
        load_entrez_symbol_map,
        load_kg_sentences,
        load_tdl,
        load_wikicrow_empty,
        load_wikicrow_index,
        publication_counts,
        source_path,
    )
    from litdepth.strata.string_db import build_graph, load_string_aliases

    root = Path(config.get_path("strata.root", "data/strata"))

    def present(key: str) -> Path | None:
        p = source_path(key, root)
        return p if p.exists() else None

    hgnc = present("hgnc")
    if hgnc is None:
        raise SystemExit(
            f"HGNC complete set not found at {source_path('hgnc', root)}.\n"
            "It is required for symbols and aliases (and so for arm-3 scrubbing).\n"
            "Run `litdepth fetch-sources` for instructions."
        )
    # CLI flag is an override that can only narrow the universe; the config carries
    # the preregistered default so it is captured by the config hash.
    protein_coding_only = bool(args.protein_coding_only) or bool(
        config.get_path("strata.protein_coding_only", True)
    )
    registry = GeneRegistry.from_hgnc(hgnc, protein_coding_only=protein_coding_only)
    symbols = registry.symbols

    kwargs: dict[str, Any] = {"symbols": symbols}
    kwargs["entrez_id"] = {s: registry[s].entrez_id for s in symbols}
    kwargs["gene_groups"] = {s: registry[s].gene_groups for s in symbols}

    goa = present("goa_human")
    if goa is not None:
        kwargs["first_annotation_year"] = first_experimental_annotation_year(
            goa,
            include_high_throughput=bool(
                config.get_path("strata.include_high_throughput_evidence", False)
            ),
        )
        kwargs["go_slim"] = go_slim_categories(goa)

    g2p, gene_info = present("gene2pubmed"), present("gene_info_human")
    if g2p is not None and gene_info is not None:
        mapping = load_entrez_symbol_map(gene_info)
        kwargs["pub_count"] = publication_counts(g2p, entrez_to_symbol=mapping)

    tdl = present("pharos_tdl")
    if tdl is not None:
        kwargs["tdl"] = load_tdl(tdl)

    kg = present("kg_sentences")
    if kg is not None:
        sentences = load_kg_sentences(kg)
        kwargs["kg_sentences"] = sentences
        kwargs["kg_sentence_tokens"] = {
            d.symbol: d.n_tokens for d in describe_sentences(sentences) if d.has_description
        }

    essentials = present("depmap_common_essentials")
    if essentials is not None:
        kwargs["common_essential"] = load_common_essentials(essentials)

    # The essentiality *confounder* the adjusted regression needs (PROJECT_SPEC.md
    # §4.3), as distinct from the common-essential flag above. Without this the
    # gene_effect column is emitted empty for every gene and the "adjusted" LDS is
    # not adjusted for essentiality at all.
    effect = present("depmap_gene_effect")
    if effect is not None:
        # No cell_lines: Phase 1 is dataset-independent, so this is the cross-line
        # mean. A per-dataset score belongs to the join downstream, not here.
        cell_lines = config.get_path("strata.depmap_cell_lines", None) or None
        kwargs["gene_effect"] = gene_effect_scores(effect, genes=symbols, cell_lines=cell_lines)

    links, info = present("string_links"), present("string_info")
    if links is not None and info is not None:
        threshold = int(config.get_path("strata.string_score_threshold", 700))
        graph = build_graph(links, aliases=load_string_aliases(info), threshold=threshold)
        kwargs["string_degree"] = {g: len(n) for g, n in graph.items()}
        kwargs["string_threshold"] = threshold

    # Axis 5. Prefer the derived index `make fetch-wikicrow` writes -- one small file
    # rather than 19,249 -- and fall back to reading the corpus directly. `wikicrow/`
    # is NOT a fallback: that release is rejected (sources.py), because its famous-gene
    # articles are boilerplate stubs and using it would feed a near-constant column
    # into the primary regression.
    wikicrow_index = root / "wikicrow2_index.tsv"
    wikicrow_corpus = root / "wikicrow2"
    index = load_wikicrow_index(
        wikicrow_index if wikicrow_index.exists() else wikicrow_corpus
    )
    if index:
        source = wikicrow_index if wikicrow_index.exists() else wikicrow_corpus
        kwargs["wikicrow_chars"] = index
        kwargs["wikicrow_empty"] = load_wikicrow_empty(source)
        kwargs["wikicrow_available"] = True

    return StrataInputs(**kwargs)


def cmd_reproduce(args: argparse.Namespace) -> int:
    """Phase 0 gate 1 -- format and pipeline integrity.

    Gate 1 no longer asks for the model card's Pearson deltas. Those numbers are not
    reachable: the splits behind them are unpublished and the Nadig/Replogle one is
    unreconstructible (docs/SPLITS.md, deviations §26). It asks instead whether the
    pipeline is wired correctly, which is what the reproduction stood in for.

    Gate 1a (format, CPU) is checked by scripts/verify_phase0_cpu.py; this command
    reads its artifact rather than repeating it. Gate 1b (pipeline invariants) needs
    generation, so it needs a GPU.
    """
    import glob as _glob

    config = load_config(args.config)
    provenance = Provenance.capture(config)
    targets = config.get_path("reproduction.targets", []) or []
    out = _gate_path(config)

    print("Phase 0 — gate 1: format and pipeline integrity")
    print(f"  tolerance: {config.get_path('reproduction.tolerance')}")

    # The card's numbers are context, not a target. See docs/SPLITS.md.
    if targets:
        print(f"  reference values ({len(targets)}, reconstruction only — not a gate):")
        for t in targets:
            print(f"    - {t.get('dataset')} / {t.get('split')}: Pearson Δ {t.get('cellgemma')}")

    def _fail(reason: str, **extra: object) -> int:
        write_json(out, {"gate": 1, "passed": False, "reason": reason, **extra}, provenance)
        print(f"\nGATE NOT PASSED: {reason}\n  recorded in {out}", file=sys.stderr)
        return 1

    model_path = Path(args.model_path or config.get_path("model.path", ""))
    if not model_path.exists():
        return _fail(
            f"model snapshot not found at {model_path}",
            remedy="python scripts/fetch_model.py --download",
        )

    # Gate 1a: read the CPU evidence rather than recomputing it. Ordered by mtime, not
    # by name: the filenames carry a git SHA, and SHAs do not sort chronologically, so
    # sorted(...)[-1] silently returns whichever stale artifact happens to sort last.
    found = sorted(
        _glob.glob("artifacts/phase0/phase0_cpu_gates.*.json"),
        key=lambda f: Path(f).stat().st_mtime,
    )
    if not found:
        return _fail(
            "gate 1a evidence missing: no artifacts/phase0/phase0_cpu_gates.*.json",
            remedy="make phase0-cpu",
        )
    cpu = json.loads(Path(found[-1]).read_text())
    gate1a = next((g for g in cpu.get("gates", []) if str(g.get("gate")) == "1a"), None)
    if gate1a is None:
        return _fail(
            "gate 1a absent from the CPU gate artifact; it predates the restatement",
            remedy="make phase0-cpu",
            artifact=found[-1],
        )
    if gate1a.get("passed") is not True:
        return _fail(
            "gate 1a did not pass: an arm's text restructures the prompt",
            n_violations=gate1a.get("n_violations"),
            artifact=found[-1],
        )
    if not cpu.get("all_attempted_passed", False):
        return _fail(
            "a CPU format gate did not pass; gate 1 subsumes them",
            artifact=found[-1],
            skipped=cpu.get("gates_skipped"),
        )
    print(f"\n  gate 1a PASS — field invariance over {gate1a.get('n_genes_checked')} genes")

    # Gate 1b needs generation, and generation needs a GPU.
    print("\n  gate 1b — pipeline invariants:")
    for name, description in PIPELINE_INVARIANTS:
        print(f"    - {name}: {description.splitlines()[0]}")

    return _fail(
        "gate 1b needs generation on a GPU. The decision logic is implemented and "
        "tested (litdepth.eval.evaluate_pipeline_invariants); what is missing is the "
        "scoring run that produces the four per-perturbation series it consumes "
        "(stock, placeholder, baseline, upper_bound) on the frozen split. This harness "
        "will not fabricate them.",
        gate_1a="passed",
        needs=["stock", "placeholder", "baseline", "upper_bound"],
        invariants=[name for name, _ in PIPELINE_INVARIANTS],
    )


def cmd_demo(args: argparse.Namespace) -> int:
    """End-to-end run on synthetic data: no GPU, no weights, no downloads."""
    import numpy as np

    from litdepth.data import make_synthetic_dataset
    from litdepth.eval import (
        ArmSweep,
        CachedBackend,
        GenerationCache,
        evaluate_predictions,
        paired_bootstrap,
    )
    from litdepth.genes import GeneRegistry
    from litdepth.models import (
        CellGemmaConfig,
        CellGemmaPredictor,
        DecoderSpec,
        ExpressionDecoder,
        MeanShiftBaseline,
        StubBackend,
    )
    from litdepth.prompts import ArmBuilder, PromptTemplate, build_pairing
    from litdepth.stats import lds_by_group

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    n_genes, n_perts = 150, args.n_perturbations
    genes = [f"G{i:04d}" for i in range(n_genes)]
    pert_genes = genes[:n_perts]
    dataset = make_synthetic_dataset(
        n_genes=n_genes,
        n_perturbations=n_perts,
        n_control_cells=6,
        gene_names=genes,
        perturbed_genes=pert_genes,
        seed=args.seed,
    )
    dataset.decoder = "synthetic"

    registry = GeneRegistry.from_records(
        [{"symbol": g, "name": f"protein {g.lower()}"} for g in genes]
    )
    sentences = {
        g: f"{g} encodes protein {g.lower()}, a component of pathway {i % 11} required for growth."
        for i, g in enumerate(genes)
    }
    paraphrases = {
        g: f"Protein {g.lower()}, the product of {g}, is needed for growth as part of pathway {i % 11}."
        for i, g in enumerate(genes)
    }

    distant = build_pairing(
        pert_genes,
        kind="distant",
        go_slim={g: f"slim{i % 5}" for i, g in enumerate(pert_genes)},
        seed=args.seed,
    )
    near = build_pairing(
        pert_genes,
        kind="near",
        families={g: [f"fam{i % 4}"] for i, g in enumerate(pert_genes)},
        seed=args.seed,
    )
    arm_builder = ArmBuilder(
        registry,
        sentences,
        distant_pairing=distant,
        near_pairing=near,
        paraphrases=paraphrases,
        coarse_classes={g: "a protein kinase" for g in genes},
        seed=args.seed,
    )

    spec = DecoderSpec(name="synthetic", input_dim=12, hidden_dims=(16,))
    weights = {
        "net.0.weight": rng.normal(0, 0.3, (16, 13)),
        "net.0.bias": np.zeros(16),
        "net.1.weight": rng.normal(0, 0.3, (1, 16)),
        "net.1.bias": np.zeros(1),
    }
    decoder = ExpressionDecoder(spec, combine="concat", verified=True, weights=weights)

    cfg = CellGemmaConfig(
        model_path="stub",
        revision="demo",
        decoder_name="synthetic",
        n_samples=1,
        top_k_source_genes=60,
        seed=args.seed,
    )
    cache = GenerationCache(out_dir / "cache")
    backend = CachedBackend(StubBackend(genes=genes), cache, "demo", cfg.to_dict(), seed=cfg.seed)
    predictor = CellGemmaPredictor(cfg, PromptTemplate.for_testing(), backend, decoder, arm_builder)

    sweep = ArmSweep(
        predictor,
        dataset,
        cells_per_perturbation=3,
        prompt_sample_dir=out_dir / "prompt_samples",
        n_prompt_samples=10,
        checkpoint_path=out_dir / "checkpoint.json",
    )
    result = sweep.run()

    baseline_model = MeanShiftBaseline().fit(dataset)
    baseline = {p.pert_id: baseline_model.predict(p, dataset).lfc for p in dataset.perturbations}

    rows: list[dict[str, Any]] = []
    per_arm: dict[str, dict[str, float]] = {}
    index = dataset.gene_index
    # Synthetic literature depth, correlated with gene order so the fit is exercised.
    from litdepth.strata.build import DEPTH_AXIS_ORIENTATION

    depth = {g: 1980 + (i % 40) for i, g in enumerate(genes)}

    print(f"Demo sweep: {len(dataset)} perturbations x {len(result.arms())} arms")
    for arm in result.arms():
        metrics = evaluate_predictions(
            result.for_arm(arm),
            result.observed,
            arm_id=arm,
            model="stub",
            split="test",
            baseline=baseline,
            k_values=(25,),
        )
        per_arm[arm] = metrics.per_perturbation
        base_value = metrics.baseline_pearson_delta or 0.0
        print(
            f"  arm {arm:>2}: pearson={metrics.pearson_delta:+.4f} "
            f"delta={metrics.pearson_delta_over_baseline:+.4f} n={metrics.n_perturbations}"
        )
        for pert in dataset.perturbations:
            value = metrics.per_perturbation.get(pert.pert_id)
            if value is None:
                continue
            gene = pert.genes[0]
            rows.append(
                {
                    "pert_id": pert.pert_id,
                    "arm_id": arm,
                    "gene": gene,
                    "dataset": dataset.name,
                    "metric_delta": value - base_value,
                    "depth_year": depth[gene],
                    # Deep-upward, as the real strata table emits it, so the demo
                    # rehearses the column the analysis actually consumes.
                    "literature_depth": (depth[gene] * DEPTH_AXIS_ORIENTATION["depth_year"]),
                    "effect_size": pert.effect_size,
                    "baseline_expression": float(dataset.control_mean[index[gene]]),
                    "essentiality": 0.0,
                    "hub_degree": 0.0,
                    "n_cells": pert.n_cells,
                }
            )

    import pandas as pd

    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "demo_results.csv", index=False)

    cis = paired_bootstrap(per_arm, n_boot=300, seed=args.seed)
    slopes = lds_by_group(
        frame,
        group_column="arm_id",
        metric_column="metric_delta",
        depth_column="literature_depth",
        covariates=("effect_size", "baseline_expression"),
        weights_column="n_cells",
    )

    print("\nLDS per arm (synthetic; values are meaningless by construction):")
    for arm in sorted(slopes):
        r = slopes[arm]
        print(
            f"  arm {arm:>2}: slope={r.slope:+.4f} [{r.ci_lower:+.4f}, {r.ci_upper:+.4f}] flat={r.is_flat}"
        )

    provenance = Provenance.capture(
        {"demo": True, "n_perturbations": n_perts, "seed": args.seed},
        seeds={"demo": args.seed},
        allow_unverified=True,
    )
    write_json(
        out_dir / "demo_summary.json",
        {
            "warning": "SYNTHETIC DATA. Metrics are meaningless; this run exercises plumbing only.",
            "n_perturbations": len(dataset),
            "arms": result.arms(),
            "coverage": result.coverage(),
            "n_skipped": len(result.skipped),
            "cache_hit_rate": result.cache_hit_rate,
            "cache": cache.stats(),
            "bootstrap": {k: v.to_dict() for k, v in cis.items()},
            "lds": {k: v.to_dict() for k, v in slopes.items()},
        },
        provenance,
    )
    print(f"\nWrote {out_dir / 'demo_summary.json'} and {out_dir / 'demo_results.csv'}")
    print("Cache hit rate this run:", round(result.cache_hit_rate, 3))
    return 0


def _not_implemented(phase: str, needs: str):
    def _cmd(args: argparse.Namespace) -> int:
        config = load_config(args.config)
        _require_phase0(config, args)
        raise SystemExit(
            f"{phase} is wired but cannot run here: {needs}\n"
            "The harness, configs and analysis path are complete and tested on synthetic "
            "data (`litdepth demo`). See docs/STATUS.md for exactly what each phase needs."
        )

    return _cmd


cmd_pilot = _not_implemented(
    "Phase 2 (pilot)",
    "it needs the CellGemma snapshot, a GPU, the Replogle dataset and the strata table.",
)
cmd_main = _not_implemented(
    "Phase 3 (main sweep)",
    "it needs a passed Phase 0 gate, the Phase 2 power analysis result, and the datasets.",
)
cmd_compare = _not_implemented(
    "Phase 4 (comparison models)",
    "it needs the datasets plus STRING, DepMap and the strata table.",
)


def cmd_analyze(args: argparse.Namespace) -> int:
    """Fit the statistical model over an existing results CSV."""
    import pandas as pd

    from litdepth.stats import fit_mixed_effects, lds_by_group, matched_bin_comparison
    from litdepth.stats.matched_bins import compare_with_regression

    config = load_config(args.config)
    if not args.results:
        raise SystemExit(
            "--results is required: point it at a results CSV with one row per "
            "(perturbation, arm). `litdepth demo` produces one in the expected shape."
        )
    frame = pd.read_csv(args.results)
    provenance = Provenance.capture(config)

    out_dir = Path(args.out or "runs/analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {"n_rows": int(len(frame)), "columns": list(frame.columns)}

    depth_column = args.depth_column
    slopes = lds_by_group(
        frame,
        group_column="arm_id",
        metric_column=args.metric_column,
        depth_column=depth_column,
        covariates=tuple(
            c
            for c in ("effect_size", "baseline_expression", "essentiality", "hub_degree")
            if c in frame.columns
        ),
        weights_column="n_cells" if "n_cells" in frame.columns else None,
    )
    payload["lds_by_arm"] = {k: v.to_dict() for k, v in slopes.items()}
    print("LDS per arm:")
    for arm in sorted(slopes):
        r = slopes[arm]
        print(
            f"  arm {arm:>2}: {r.slope:+.4f} [{r.ci_lower:+.4f}, {r.ci_upper:+.4f}] flat={r.is_flat} n={r.n}"
        )

    try:
        mixed = fit_mixed_effects(
            frame,
            metric_column=args.metric_column,
            depth_column=depth_column,
            dataset_effect=config.get_path("stats.dataset_effect", "fixed"),
            reference_arm=str(config.get_path("stats.reference_arm", "1")),
        )
        payload["mixed_effects"] = mixed.to_dict()
        print(f"\nMixed model: {mixed.formula}")
        print(f"  n_obs={mixed.n_obs} n_genes={mixed.n_groups} converged={mixed.converged}")
        for arm, coefs in sorted(mixed.interactions.items()):
            adj = mixed.holm_adjusted.get(arm)
            holm = f" holm={adj:.4g}" if adj is not None else ""
            print(
                f"  arm {arm:>2} x depth: {coefs['estimate']:+.4f} "
                f"[{coefs['ci_lower']:+.4f}, {coefs['ci_upper']:+.4f}] "
                f"p={coefs['p_value']:.4g}{holm}"
            )
        for note in mixed.notes:
            print(f"  note: {note}")
    except (RuntimeError, ValueError) as exc:
        payload["mixed_effects_error"] = repr(exc)
        print(f"\nMixed model not fitted: {exc}")

    if config.get_path("analysis.matched_bins", True) and "effect_size" in frame.columns:
        try:
            arm1 = frame[frame["arm_id"].astype(str) == "1"]
            matched = matched_bin_comparison(
                arm1,
                metric_column=args.metric_column,
                depth_column=depth_column,
                n_bins=int(config.get_path("analysis.n_effect_size_bins", 10)),
                min_per_side=2,
                n_boot=500,
            )
            payload["matched_bins"] = matched.to_dict()
            if "1" in slopes:
                check = compare_with_regression(
                    matched, slopes["1"].slope, (slopes["1"].ci_lower, slopes["1"].ci_upper)
                )
                payload["agreement_check"] = check
                print(f"\nMatched bins vs regression: {check['verdict']}")
        except ValueError as exc:
            payload["matched_bins_error"] = repr(exc)
            print(f"\nMatched-bin analysis not run: {exc}")

    path = write_json(
        out_dir / f"analysis.{provenance.filename_suffix()}.json", payload, provenance
    )
    print(f"\nWrote {path}")
    return 0


# -- parser ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="litdepth", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def with_config(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("--config", required=True, help="experiment config YAML")
        p.add_argument("--allow-dirty", action="store_true", help="permit an uncommitted tree")
        p.add_argument(
            "--allow-unverified",
            action="store_true",
            help="bypass the Phase 0 gate (plumbing only; never for reported results)",
        )
        return p

    p = sub.add_parser("verify-template", help="verify the prompt template and preamble")
    p.add_argument("--model-path", required=True)
    p.add_argument("--revision", default=None)
    p.set_defaults(func=cmd_verify_template)

    p = sub.add_parser("fetch-sources", help="report/fetch the strata source files")
    p.add_argument("--root", default="data/strata")
    p.add_argument(
        "--download",
        action="store_true",
        help="actually transfer the files (~418 MB). Without this, reports only.",
    )
    p.add_argument("--check-only", action="store_true", help="report only; overrides --download")
    p.add_argument("--force", action="store_true", help="re-download files already present")
    p.add_argument(
        "--sources",
        nargs="+",
        metavar="KEY",
        help="limit to these source keys (default: all)",
    )
    p.add_argument("--all", action="store_true", help="accepted for Makefile compatibility")
    p.set_defaults(func=cmd_fetch_sources)

    p = with_config(sub.add_parser("strata", help="Phase 1: build the strata table"))
    p.add_argument("--out", default=None)
    p.add_argument("--protein-coding-only", action="store_true")
    p.set_defaults(func=cmd_strata)

    p = with_config(sub.add_parser("reproduce", help="Phase 0: the reproduction gate"))
    p.add_argument("--model-path", default=None)
    p.set_defaults(func=cmd_reproduce)

    p = with_config(sub.add_parser("pilot", help="Phase 2: the 100-perturbation pilot"))
    p.set_defaults(func=cmd_pilot)

    p = with_config(sub.add_parser("main", help="Phase 3: the main sweep"))
    p.set_defaults(func=cmd_main)

    p = with_config(sub.add_parser("compare", help="Phase 4: comparison models"))
    p.set_defaults(func=cmd_compare)

    p = with_config(sub.add_parser("analyze", help="Phase 5: fit the model, build figures"))
    p.add_argument("--results", default=None, help="results CSV: one row per (perturbation, arm)")
    p.add_argument("--metric-column", default="metric_delta")
    # literature_depth, not depth_year: the strata table emits literature_depth
    # deep-upward whatever the primary axis is (strata/build.py, "Axis orientation").
    # depth_year is thin-upward, so using it here inverts the LDS sign and swaps the
    # rich/thin quartiles in matched_bins.
    p.add_argument("--depth-column", default="literature_depth")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("demo", help="end-to-end on synthetic data (no GPU, no downloads)")
    p.add_argument("--out", default="runs/demo")
    p.add_argument("--n-perturbations", type=int, default=24)
    p.add_argument("--seed", type=int, default=20260101)
    p.set_defaults(func=cmd_demo)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "config", None) and args.command in {"strata", "main", "compare"}:
        _check_clean_tree(args)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
