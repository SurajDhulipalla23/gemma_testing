#!/usr/bin/env python
"""Build the inputs that arms 5a, 5b, 6 and 9 need, over the real gene set.

Five of the ten arms (PROJECT_SPEC.md §3) need more than a gene and its sentence:

======  ====================  ==================================================
Arm     Needs                 Built here from
======  ====================  ==================================================
5a, 5b  ``distant_pairing``   GO slim categories + the STRING graph
9       ``near_pairing``      HGNC gene groups + specific GO molecular-function terms
6       ``coarse_class``      the gene's most specific GO slim category, as a phrase
7       ``paraphrase``        NOT here -- ``scripts/generate_paraphrases.py``
======  ====================  ==================================================

Until this script was written those inputs existed only inside ``litdepth demo``, over
synthetic genes, with every coarse class hardcoded to ``"a protein kinase"``. The arms
were implemented and tested; nothing produced their inputs for a real run, so gate 1a
recorded five of the ten arms as never built.

The gene set
------------
Protein-coding HGNC symbols that have a knowledge-graph sentence in the model's own
``kg_sentences.json`` -- 19,088 genes. That is the set any arm can be rendered for, so
pairing over it once satisfies §3.1's "hold the same pairing across all datasets"
whatever a later phase selects. The STRING graph, by contrast, is built over the whole
proteome: restricting it first would understate distance and admit close pairs.

What is written
---------------
``data/arm_inputs/`` (gitignored working copies) and ``artifacts/arm_inputs/`` (the
provenance-stamped record):

* ``distant_pairing.json`` / ``near_pairing.json`` -- gene -> partner, with the seed,
  the constraints and the per-pair list of constraints that could not be verified.
* ``coarse_classes.json`` -- gene -> class phrase for arm 6.
* ``slim_categories.tsv`` -- gene -> its GO slim categories, so the pairing can be
  audited without re-reading a 32 MB ontology.
* ``arm_inputs_report.json`` -- coverage, the full class vocabulary, and provenance.

No knowledge-graph sentence is read, printed, or written by this script: it needs the
*keys* of ``kg_sentences.json``, not the values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from litdepth.genes import GeneRegistry  # noqa: E402
from litdepth.prompts.classes import class_vocabulary, coarse_classes  # noqa: E402
from litdepth.prompts.pairing import build_pairing  # noqa: E402
from litdepth.provenance import Provenance  # noqa: E402
from litdepth.strata.function import family_labels, read_function_annotations  # noqa: E402
from litdepth.strata.obo import ASPECT_ROOTS, load_slim_ids, parse_obo  # noqa: E402
from litdepth.strata.string_db import build_graph, load_string_aliases  # noqa: E402

#: One seed for both pairings, so "the pairing" is one preregistered object.
PAIRING_SEED = 20260101


def _say(msg: str) -> None:
    print(msg, flush=True)


def build(root: Path, *, seed: int = PAIRING_SEED, string_threshold: int = 700) -> dict:
    gaf = root / "goa_human.gaf.gz"
    obo = root / "go-basic.obo"
    slim_obo = root / "goslim_generic.obo"
    hgnc = root / "hgnc_complete_set.txt"
    kg = root / "kg_sentences.json"
    links = root / "9606.protein.links.v12.0.txt.gz"
    info = root / "9606.protein.info.v12.0.txt.gz"

    missing = [p.name for p in (gaf, obo, slim_obo, hgnc, kg, links, info) if not p.exists()]
    if missing:
        raise SystemExit(
            f"missing inputs in {root}: {', '.join(missing)}.\n"
            "Run `make fetch-sources` (go_basic and goslim_generic are part of it)."
        )

    _say("Reading the gene registry and the sentence keys ...")
    registry = GeneRegistry.from_hgnc(hgnc, protein_coding_only=True)
    # Keys only. The sentences themselves are the pipeline's business, not this script's.
    with kg.open() as fh:
        sentence_keys = {str(k).upper() for k in json.load(fh)}
    universe = sorted({s.upper() for s in registry} & sentence_keys)
    if len(universe) < 2:
        raise SystemExit(f"universe has {len(universe)} genes; nothing to pair")
    _say(f"  universe: {len(universe)} protein-coding genes with a sentence")

    _say("Reading the ontology ...")
    ontology = parse_obo(obo)
    slim_ids = load_slim_ids(slim_obo) - set(ASPECT_ROOTS)
    slim_f = {
        s
        for s in slim_ids
        if ontology.resolve(s)
        and ontology.terms[ontology.resolve(s)].namespace == "molecular_function"
    }
    slim_p = {
        s
        for s in slim_ids
        if ontology.resolve(s)
        and ontology.terms[ontology.resolve(s)].namespace == "biological_process"
    }
    _say(f"  {len(ontology)} terms; slim: {len(slim_f)} function, {len(slim_p)} process")

    _say("Reading GO annotations (all evidence codes -- see function.py) ...")
    ann = read_function_annotations(gaf, ontology, slim_ids, universe=universe)
    _say(
        f"  {ann.n_annotations} annotations; {len(ann.slim)} genes categorised "
        f"({ann.coverage(universe):.1%}); {ann.n_negated_skipped} NOT-annotations skipped"
    )

    _say(f"Building the STRING graph over the whole proteome (score >= {string_threshold}) ...")
    aliases = load_string_aliases(info)
    graph = build_graph(links, aliases=aliases, threshold=string_threshold)
    _say(f"  {len(graph)} nodes, {sum(len(v) for v in graph.values()) // 2} edges")

    _say("Pairing: distant (arms 5a/5b) ...")
    distant = build_pairing(
        universe,
        kind="distant",
        seed=seed,
        go_slim=ann.slim,
        string_graph=graph,
        min_string_distance=3,
    )
    _say(
        f"  matched {len(distant.partners)} ({distant.coverage:.1%}), "
        f"{len(distant.unverified)} on the STRING constraint alone"
    )

    _say("Pairing: near (arm 9) ...")
    groups = {s: registry[s].gene_groups for s in universe}
    families = family_labels(ann, groups)
    near = build_pairing(universe, kind="near", seed=seed, families=families)
    _say(f"  matched {len(near.partners)} ({near.coverage:.1%})")

    _say("Coarse classes (arm 6) ...")
    classes, class_report = coarse_classes(ann.slim_by_aspect, ontology)
    classes = {g: p for g, p in classes.items() if g in set(universe)}
    _say(
        f"  {len(classes)} genes ({len(classes) / len(universe):.1%}), "
        f"{len(set(classes.values()))} distinct classes"
    )

    return {
        "universe": universe,
        "annotations": ann,
        "ontology": ontology,
        "slim_f": slim_f,
        "slim_p": slim_p,
        "families": families,
        "distant": distant,
        "near": near,
        "classes": classes,
        "class_report": class_report,
        "string_threshold": string_threshold,
        "seed": seed,
    }


#: Which source files this script's outputs actually depend on. Hashing all of
#: data/strata would make the stamp change when an unrelated axis is refreshed.
INPUT_KEYS: tuple[str, ...] = (
    "goa_human",
    "go_basic",
    "goslim_generic",
    "hgnc",
    "kg_sentences",
    "string_links",
    "string_info",
)


def _input_digests(root: Path) -> dict[str, str]:
    """SHA-256 of each input, from the fetcher's manifest. Empty if it is absent."""
    manifest = root / "MANIFEST.json"
    if not manifest.exists():
        return {}
    sources = json.loads(manifest.read_text()).get("sources", {})
    return {
        key: str(sources[key].get("sha256", ""))
        for key in INPUT_KEYS
        if key in sources and sources[key].get("sha256")
    }


def _config_digest(digests: dict[str, str], *, seed: int, string_threshold: int) -> str:
    """A short hash over the knobs and the input bytes, for the artifact filename.

    ``Provenance.capture`` derives its ``config_hash`` from a config object, and this
    script has none: its configuration is two numbers and seven files. Hashing those
    gives the same guarantee -- a different stamp whenever a different thing was built --
    without inventing a config class to hold two integers.
    """
    payload = json.dumps(
        {"seed": seed, "string_score_threshold": string_threshold, "inputs": digests},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def write(built: dict, out_dir: Path, artifact_dir: Path | None, *, root: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    input_digests = _input_digests(root)
    config_digest = _config_digest(
        input_digests, seed=built["seed"], string_threshold=built["string_threshold"]
    )
    universe = built["universe"]
    ann = built["annotations"]
    distant, near = built["distant"], built["near"]

    distant.save(out_dir / "distant_pairing.json")
    near.save(out_dir / "near_pairing.json")
    (out_dir / "coarse_classes.json").write_text(
        json.dumps(built["classes"], indent=1, sort_keys=True)
    )

    lines = ["symbol\tn_categories\tcategories"]
    for gene in universe:
        cats = sorted(ann.slim.get(gene, ()))
        lines.append(f"{gene}\t{len(cats)}\t{','.join(cats)}")
    (out_dir / "slim_categories.tsv").write_text("\n".join(lines) + "\n")

    fam_sizes = Counter()
    for labels in built["families"].values():
        for lab in labels:
            fam_sizes[lab] += 1

    report = {
        "universe": {
            "n_genes": len(universe),
            "definition": "protein-coding HGNC symbols with a kg_sentences.json entry",
        },
        "slim_categories": {
            "n_genes_categorised": len(ann.slim),
            "coverage": round(ann.coverage(universe), 4),
            "mean_categories_per_gene": round(
                sum(len(v) for v in ann.slim.values()) / max(1, len(ann.slim)), 3
            ),
            "n_annotations_read": ann.n_annotations,
            "n_not_annotations_skipped": ann.n_negated_skipped,
            "n_terms_not_in_ontology": ann.n_unknown_terms,
            "evidence_codes": "all (see litdepth.strata.function)",
        },
        "distant_pairing": {
            k: v for k, v in distant.to_dict().items() if k not in ("partners", "unverified")
        },
        "near_pairing": {
            k: v for k, v in near.to_dict().items() if k not in ("partners", "unverified")
        },
        "families": {
            "n_genes_with_a_label": len(built["families"]),
            "coverage": round(len(built["families"]) / len(universe), 4),
            "n_labels": len(fam_sizes),
            "largest_label": max(fam_sizes.values()) if fam_sizes else 0,
        },
        "coarse_classes": built["class_report"]
        | {
            "n_genes_in_universe_with_class": len(built["classes"]),
            "coverage": round(len(built["classes"]) / len(universe), 4),
        },
        "class_vocabulary": {
            "molecular_function": class_vocabulary(built["ontology"], built["slim_f"], aspect="F"),
            "biological_process": class_vocabulary(built["ontology"], built["slim_p"], aspect="P"),
        },
        "arms_unblocked": ["5a", "5b", "6", "9"],
        "arms_still_blocked": {
            "7": "needs paraphrases from a model outside the CellGemma lineage; "
            "see scripts/generate_paraphrases.py"
        },
        "inputs": {
            "root": str(root),
            "string_score_threshold": built["string_threshold"],
            "pairing_seed": built["seed"],
            "config_digest": config_digest,
            "sha256": input_digests,
        },
        "_provenance": Provenance.capture(
            seeds={"pairing": built["seed"]},
            config_digest=config_digest,
            input_digests=input_digests,
        ).to_dict(),
    }
    (out_dir / "arm_inputs_report.json").write_text(json.dumps(report, indent=1, sort_keys=True))

    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        prov = report["_provenance"]
        stamp = f"{config_digest}.{prov['git_sha'][:7]}"
        (artifact_dir / f"arm_inputs_report.{stamp}.json").write_text(
            json.dumps(report, indent=1, sort_keys=True)
        )
        (artifact_dir / f"coarse_classes.{stamp}.json").write_text(
            json.dumps(built["classes"], indent=1, sort_keys=True)
        )
        distant.save(artifact_dir / f"distant_pairing.{stamp}.json")
        near.save(artifact_dir / f"near_pairing.{stamp}.json")

    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__ and __doc__.splitlines()[0])
    ap.add_argument("--root", default="data/strata", help="where the sources live")
    ap.add_argument("--out", default="data/arm_inputs", help="where to write the inputs")
    ap.add_argument(
        "--artifacts",
        default="artifacts/arm_inputs",
        help="where to write the provenance-stamped copies ('' to skip)",
    )
    ap.add_argument("--seed", type=int, default=PAIRING_SEED)
    ap.add_argument("--string-threshold", type=int, default=700)
    args = ap.parse_args(argv)

    root = Path(args.root)
    built = build(root, seed=args.seed, string_threshold=args.string_threshold)
    report = write(
        built,
        Path(args.out),
        Path(args.artifacts) if args.artifacts else None,
        root=root,
    )

    _say("")
    _say(f"Wrote {args.out}/ -- arms 5a, 5b, 6 and 9 now have their inputs.")
    _say(f"  distant pairing  {report['distant_pairing']['coverage']:.1%} of genes")
    _say(f"  near pairing     {report['near_pairing']['coverage']:.1%}")
    _say(f"  coarse classes   {report['coarse_classes']['coverage']:.1%}")
    _say("Arm 7 still needs paraphrases: scripts/generate_paraphrases.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
