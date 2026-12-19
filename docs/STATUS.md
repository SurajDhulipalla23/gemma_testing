# Status: what runs, what does not, and what each phase needs

Last updated: 2026-12-18 (sixth revision: the snapshot is downloaded and five Phase 0
gates are cleared on CPU).

The short version: **the harness is complete and tested; no generation has been run.**
The model snapshot is now on disk, and the Phase 0 gates that do not need the language
model have been cleared against it. What remains is the half that needs a GPU.

This file exists so that "it doesn't run yet" is never ambiguous about *why*.

## Summary

| Phase | What it is | Runs today? | Blocked on |
|-------|-----------|-------------|------------|
| — | `litdepth demo` | **Yes** | nothing |
| — | `litdepth verify-template` | **Yes** | nothing |
| 1 | `litdepth strata` | **Yes — complete** | nothing (all six axes built) |
| 0 | `litdepth reproduce` | Partly — 6 of 12 gates | a GPU (gate 1 restated; see §0.1) |
| 2 | `litdepth pilot` | No | Phase 0 gate + weights + Replogle + strata |
| 3 | `litdepth main` | No | Phase 0 gate + Phase 2 power result |
| 4 | `litdepth compare` | No | Phase 3 predictions + STRING/DepMap |
| 5 | `litdepth analyze` | **Yes on any results frame** | real results to point it at |

## What works right now

### `litdepth demo`

The whole pipeline on a synthetic dataset with a stub backend: all nine arms built and
rendered, prompts cached, predictions scored, LDS fitted, mixed-effects model fitted,
figures written. No GPU, no weights, no network.

This is the harness's own regression test. The stub backend derives its gene lists from a
hash of the prompt, so it carries no gene knowledge whatsoever, and **every LDS it
produces should be flat**. If the demo ever reports a steep slope, the harness is leaking
gene identity somewhere and the finding is a bug.

### `litdepth analyze`

Fits the preregistered statistical model to any results frame with the expected columns.
It is tested, converges, drops zero-variance covariates with a recorded note, applies
Holm correction across the arm comparisons, and refuses the matched-bin analysis when
there are too few perturbations per bin rather than widening the bins. Point it at real
results and it works; there are none to point it at.

### `litdepth verify-template`

Checks the prompt template's structure, field order and round-trip, and renders a sample.
The snapshot is downloaded, so the preamble is read from it: 308 characters, sha256
`193d290b…`.

**The rendered prompt now matches the reference byte for byte**, verified against the
card's own `build_prompt` rather than against this repository's reading of it. Getting
there exposed a tie-break bug that would have changed 868 of the top 1,000 genes in every
`Source:` field while every diagnostic looked healthy — see `prereg/deviations.md` §20.

### `scripts/verify_phase0_cpu.py`

The Phase 0 gates that need the snapshot but not a GPU. All six pass at revision
`6212145e`, with the evidence written to `artifacts/phase0/`:

| Gate | What it checks | Result |
|------|----------------|--------|
| 1a | every prompt field but the description is byte-identical across arms | pass — 200 genes × 5 buildable arms, 0 violations |
| 2 | prompt renders byte-identical to the card's `build_prompt` | pass |
| 2b | `top_genes` reproduces the reference ranking | pass — 400/400 fields on the shipped control cells |
| 3 | decoder reconstruction vs the card's own class | pass — worst \|diff\| 1.8e-06 across 8 decoders |
| 7 | scrub leakage on the real corpus | 0.0% identifier leakage over 19,088 sentences |
| 8 | placeholder tokenization | checked and reported; see below |

Gate 1a is the half of the restated gate 1 that runs without a GPU (preregistration
§0.1). It parses each rendered prompt *structurally* — splitting on the block separator
and checking the labels — rather than locating the description by the text it already
knows. That distinction is the whole gate: the first implementation partitioned on the
known description, which deleted any injected separator along with it and could not fail
for the fault it existed to catch. The tests in `tests/test_phase0_gates.py` now build
both faults (a field label inside a sentence, a block separator inside a sentence) and
assert they are reported. Arms 5a/5b/6/7/9 need a pairing or paraphrases and are
recorded as never built rather than as passing.

Gate 3 is the one worth dwelling on. The decoder is not the language model: each
`decoders/<name>/model.safetensors` is about 10 KB — one BatchNorm and four Linear
layers — and the card defines the class in full, so the reference can be reproduced on a
laptop. Doing so showed the reconstruction had been wrong in five ways at once: it
consumed the 1-D BatchNorm parameters as weight matrices, skipped the normalisation,
applied ReLU after the final layer, clamped the output instead of the exponent, and
omitted the ELU-like negative-delta transform entirely. The three-way guess at how the
control expression entered (`concat` / `scale` / `ignore`) turned out to be right —
`concat`, appended last — which is exactly the kind of partial correctness that makes a
reconstruction feel verified when it is not (`prereg/deviations.md` §21–22).

Gate 8 is reported as met in the sense of "checked", not "clean". On the real tokenizer
**98.9% of protein-coding gene symbols are a single token** while the placeholders run to
3–7 pieces, so arms 3/4/6 change the prompt's token structure as well as its content. A
single-token placeholder (`XXXX`) was added so the spec's placeholder sensitivity
analysis can tell an identity effect from a length effect. The tokenizer is *not* itself
a literature-depth confound — Spearman `n_tokens ~ literature_depth` is −0.047, which was
checked because the opposite was suspected.

### `litdepth strata`

The builder, the parsers and the sanity checks are complete and tested on fixtures: GAF
2.2 evidence-code filtering, `gene2pubmed` counting with optional date censoring, Pharos
TDL, DepMap gene effect, STRING degree, knowledge-sentence length. What is missing is the
input files — see [DATA.md](DATA.md).

**The sources are downloaded and the table is built.** `make sources` reports what is
present without transferring anything; `make fetch-sources` downloads the seven
automatable sources, hashing each into `data/strata/MANIFEST.json` and refusing any file
whose size has drifted more than 25% from the registry's recorded value. All seven are on
disk (438 MB, seven SHA-256 digests; two re-verified independently with `shasum`, all five
archives pass `gzip -t`).

`make strata` produces the published table: **19,301 protein-coding genes, 24 columns**,
in `artifacts/strata_table/`, committed as the citable artifact §4 asks for.

| Axis | Coverage | Source |
|------|----------|--------|
| `depth_year` (primary) | 84.5% | GOA human GAF |
| `log_pub_count` | 99.6% | `gene2pubmed` |
| `tdl_rank` | 98.5% | Pharos/TCRD v6.13.4, joined to HGNC |
| `kg_sentence_chars` | 98.9% | the model's own `kg_sentences.json` |
| `wikicrow_chars` | 95.5% | WikiCrow `wikicrow2` release, 2024-10-23 |
| `string_degree` | 81.0% | STRING v12, score ≥ 700 |

**All six axes are built and the sanity gate reports the table complete.** TDL yields
4,452 `Tdark` genes — the literature-thin stratum the whole experiment turns on — and
median publication count falls monotonically across the levels (Tclin 238, Tchem 162,
Tbio 71, Tdark 14). TDL is pinned at TCRD v6.13.4 (2022-09-08) rather than taken from the
live API, which cannot be pinned and fails unsafely; see `prereg/deviations.md` §18.

The axes agree in direction without being redundant, which is what §8 asks of them. The
newest one behaves best: `wikicrow_chars` correlates +0.75 with `log_pub_count`, −0.59
with `tdl_rank` and −0.43 with `depth_year` — every sign correct for a deep-upward axis,
and all well under the 0.95 collinearity threshold. It correlates only +0.25 with
`kg_sentence_chars`, so the model's own knowledge-graph sentence and its WikiCrow article
are measuring different things and are not interchangeable.

**DepMap essentiality is in too**, pinned to 24Q2 Public: `gene_effect` covers 94.1% of
protein-coding genes and `common_essential` flags 2,004. It is a confounder in the
adjusted regression (§4.3) rather than a depth axis. It validates against known biology —
`RAN` −3.92, `RPL13A` −1.91, `TP53` **+0.36** (knocking out a tumour suppressor helps
growth), common-essential genes averaging −1.04 against −0.04 for the rest.

Worth knowing: that column was emitted for every gene and populated for none until
2026-12-16. The field, the parser and its tests all existed; nothing joined them up, so
the "adjusted" LDS would not have been adjusted for essentiality and nothing downstream
could have told — an all-NaN covariate looks exactly like one with no signal
(`prereg/deviations.md` §19b).

**WikiCrow is now in, and the registry's note about it was wrong.** It recorded only a
240-article preview as confirmable; the full corpus is public, and the strata table has
all six axes as of 2026-12-18. It is also the axis that matters most mechanistically —
the technical report makes WikiCrow 10% of CellGemma's pretraining mixture, so it
measures literature the model was *shown* rather than literature that exists. Two traps
came with it, both recorded in `prereg/deviations.md` §28: the 2023 release carries no
depth signal at all (TP53's article is a 220-byte placeholder) and is rejected with
evidence, and the 672 empty articles skew *deep* rather than thin, MYC among them, so
they are read as missing rather than as zero-length.

Three things turned up on the first real build and are worth knowing before reading the
table — all recorded in `prereg/deviations.md` §14–17:

* **The analysis universe is protein-coding genes.** Over all 45,633 HGNC entries the
  primary axis covers 36.1% and the build fails its own gate; the 26,332 pseudogenes and
  ncRNAs are not perturbation candidates and cannot carry an experimental annotation.
* **`literature_depth` is deep-upward, always.** `depth_year` and `tdl_rank` rise as a
  gene gets *thinner*, so they are negated into that column. Reading a raw axis as depth
  inverts the sign of the headline metric and swaps the rich/thin strata.
* **`depth_year` is a curation date, not a discovery date.** TP53's first experimental
  annotation is dated 2004. The axis is sound *ordinally* — median publications fall
  monotonically across it, and TP53 lands in the deepest 6% — but it is left-censored in
  the literature-rich tail and contaminated by re-dating at the recent end.

## What each blocked phase needs

### Phase 0 — the reproduction gate

**Must not be skipped.** Until it records `passed: true` in `runs/phase0_gate.json`,
every later phase exits.

1. The `google/cellgemma-e4b` snapshot, including `decoders/` and `kg_sentences.json`.
   **Available now** — Apache 2.0, ungated, 15.6 GB (`docs/DATA.md`).
2. A GPU that fits a bf16 ~8B model with a 16K context.
3. ~~Norman and Replogle K562~~ **downloaded 2026-12-18, 1.4 GB**, digests in
   `docs/dataset_digests.sha256`. The gate needs far less than expected: the Norman
   `filtered_` set (1.1 GB) and one 0.37 GB Replogle bulk file, not the 66 GB
   single-cell matrix. Both parse. The **essential-gene** K562 screen was added
   2026-12-18 as well (80 MB) for reproduction attempts, though the genome-wide screen
   stays primary.
5. ~~The published split definitions~~ **searched 2026-12-18: they do not exist.** The
   92-page technical report defines the split taxonomy precisely but ships no split
   file, seed or procedure, and its Code availability statement scopes the public
   release to inference code, weights, tokenizer and decoders — the snapshot already on
   disk. The Nadig/Replogle split is worse than missing: its test partition is defined
   partly by the VCC and Norman test sets, so it is unreconstructible from public
   artifacts. **Gate 1 could not pass as written, and has been restated** as format and
   pipeline integrity (preregistration §0.1, deviations §27): gate 1a checks on CPU that
   every prompt field except the description is byte-identical across arms, and passes;
   gate 1b checks three ordering invariants on the frozen split and needs a GPU. The
   card's values are still reported, labelled a reconstruction, and gate nothing.
   Preregistration §7's existing
   in-distribution fallback is now in force, which leaves the LDS itself unaffected —
   the slope needs depth coverage, not unseen perturbations. Full account in
   [`docs/SPLITS.md`](SPLITS.md); decision recorded as deviations §26.
4. ~~**Reference captures**~~ **resolved 2026-12-18, all three.** The preamble is in the
   card's code block; the stock prompt is reproduced byte-for-byte by gate 2; and the
   decoder's wiring is settled by the card's own class definition and verified to 1.8e-06
   against the shipped weights (gate 3). None of it needed a GPU. The reference cases are
   committed at `tests/fixtures/decoder_reference_cases.json`, with one decoder's weights
   embedded so the gate can be re-checked on a machine with no snapshot.
5. Reproduce the two model-card figures within tolerance. The targets are in
   `configs/experiments/phase0_reproduction.yaml`: Norman "Both Genes Seen" 0.74 ± 0.02
   against a 0.53 ± 0.05 mean-shift baseline, and Nadig/Replogle K562 "Unseen
   Perturbation" 0.45 ± 0.02 against 0.34 ± 0.01.

Phase 0 also pins the one metric decision the model card leaves open: whether the
reported Pearson delta is aggregated per perturbation or pooled. Both are implemented;
whichever reproduces the published numbers becomes the primary, and the choice is logged
to `prereg/deviations.md` §6.

### Phase 2 — the pilot

Needs the Phase 0 gate, the snapshot, a GPU, Replogle, and the strata table from Phase 1.
Runs 100 perturbations across all nine arms to estimate the between-perturbation variance
and the gain from pairing, which sets the Phase 3 sample size via
`required_perturbations()`.

### Phase 3 — the main sweep

Needs the Phase 0 gate and the Phase 2 power result. It will not run on a guessed sample
size.

### Phase 4 — comparison models

Needs Phase 3's predictions, plus STRING and DepMap for the curated-feature model. The
comparison models must be scored on **identical splits** to CellGemma, which is why this
phase reads Phase 3's artifacts rather than re-selecting perturbations. Since no
published split exists (deviations §26), "identical" means identical to the split this
project defines and freezes, which makes reading Phase 3's artifacts the only way to
guarantee it.

### Phase 5 — analysis and figures

Needs Phases 3 and 4. Already runs on synthetic results.

## Known limitations, recorded rather than hidden

- ~~**The preamble is incomplete.**~~ Resolved 2026-12-15: recovered in full from the
  model card, 308 characters. The template still refuses to guess it.
- ~~**The decoder is a reconstruction.**~~ Resolved 2026-12-18: verified numerically
  against the model card's own class on all eight shipped decoders, worst absolute
  difference 1.8e-06. It still raises unless constructed with `verified=True`.
- **Generation is stochastic.** One generation per perturbation × cell × arm is a draw,
  not a prediction, so the spec's compute budget is a lower bound
  (`prereg/deviations.md` §7).
- **Combo-arm separator unverified.** How multiple fields are joined in the perturbation
  description is not documented on the card; every combo arm carries a flag saying so
  (§8).
- **Source verification is reachability, not format.** Ten of the twelve registry
  entries are `verified=True` with a date and a size. That is not a format check: the
  parser is the format check, the first time it reads the file — and this round it
  caught two more (`prereg/deviations.md` §20–21). The two that are not downloaded,
  `pharos_tdl` and `wikicrow2_index`, are *derived* by `make fetch-pharos` and
  `make fetch-wikicrow` from sources that are.
- **`(1|dataset)` with three levels.** Fitted as fixed effects by default; three levels
  is too few to estimate a variance component (§3).

## Test coverage

537 tests. The thin spots are the paths that cannot be exercised
without the real model: `hf_backend.py` (48%) and `cli.py` (71%), whose uncovered lines
are mostly the blocked phases' error paths, plus `cell_eval_bridge.py` (61%), which
delegates to a package that is not installed here.
