# Status: what runs, what does not, and what each phase needs

Last updated: 2026-12-16 (fifth revision: DepMap essentiality landed; only WikiCrow is outstanding).

The short version: **the harness is complete and tested; no real-model number has been
produced.** Everything below Phase 0 is wired, configured and exercised on synthetic
data, and blocked on artifacts that are not in this repository.

This file exists so that "it doesn't run yet" is never ambiguous about *why*.

## Summary

| Phase | What it is | Runs today? | Blocked on |
|-------|-----------|-------------|------------|
| — | `litdepth demo` | **Yes** | nothing |
| — | `litdepth verify-template` | Partly | the preamble file |
| 1 | `litdepth strata` | **Yes — complete** | nothing (all five axes built) |
| 0 | `litdepth reproduce` | No | weights, GPU, datasets, decoder captures |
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
It needs the model snapshot, which supplies the preamble.

**The preamble is no longer a blocker.** It is in the model card's own code block, the
snapshot is ungated, and `load_preamble()` reads it from `README.md` — 308 characters,
confirmed against the real card on 2026-12-15. Finding it also exposed a bug that would
have corrupted every arm silently; see [PHASE0.md](PHASE0.md) and
`prereg/deviations.md` §12.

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
| `string_degree` | 81.0% | STRING v12, score ≥ 700 |

**All five axes are built and the sanity gate reports the table complete.** TDL yields
4,452 `Tdark` genes — the literature-thin stratum the whole experiment turns on — and
median publication count falls monotonically across the levels (Tclin 238, Tchem 162,
Tbio 71, Tdark 14). TDL is pinned at TCRD v6.13.4 (2022-09-08) rather than taken from the
live API, which cannot be pinned and fails unsafely; see `prereg/deviations.md` §18.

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

**WikiCrow is now the only outstanding source**, and it stays unavailable: only the
240-article preview is confirmable, not the full ~20k set. Axis 5 is reported as
unavailable rather than imputed, which is what the spec requires. Nothing blocks the
headline figure.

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
3. Norman and Replogle K562, with the published split definitions. Located, with
   confidence noted per dataset, in `docs/DATA.md`.
4. **Reference captures** — the part this harness refuses to fabricate:
   - ~~the exact preamble string~~ **resolved**: it is in the card's code block;
   - one stock prompt as the reference code assembles it, for a byte-for-byte diff
     against `PromptTemplate.render`;
   - a handful of `ExpressionDecoder` forward passes (inputs and outputs) to feed
     `verify_decoder_numerics`, which decides between three plausible wirings of the
     12-dimensional feature vector.

   [PHASE0.md](PHASE0.md) is the capture procedure. Only the last two still need a GPU
   and the weights; the preamble needs neither.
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
phase reads Phase 3's artifacts rather than re-selecting perturbations.

### Phase 5 — analysis and figures

Needs Phases 3 and 4. Already runs on synthetic results.

## Known limitations, recorded rather than hidden

- ~~**The preamble is incomplete.**~~ Resolved 2026-12-15: recovered in full from the
  model card, 308 characters. The template still refuses to guess it.
- **The decoder is a reconstruction.** It raises until verified numerically.
- **Generation is stochastic.** One generation per perturbation × cell × arm is a draw,
  not a prediction, so the spec's compute budget is a lower bound
  (`prereg/deviations.md` §7).
- **Combo-arm separator unverified.** How multiple fields are joined in the perturbation
  description is not documented on the card; every combo arm carries a flag saying so
  (§8).
- **Source verification is reachability, not format.** Seven of eleven sources are now
  `verified=True` with a date and a size (HEAD, 200, plausible Content-Length, checked
  2026-12-15). That is not a format check: the parser is the format check, the first
  time it reads the file. DepMap, Pharos and WikiCrow remain manual; WikiCrow is
  additionally **unconfirmed at full scale**, so axis 5 should be treated as unavailable
  rather than computed over the 240-article preview.
- **`(1|dataset)` with three levels.** Fitted as fixed effects by default; three levels
  is too few to estimate a variance component (§3).

## Test coverage

391 tests, 87% line coverage. The thin spots are the paths that cannot be exercised
without the real model: `hf_backend.py` (48%) and `cli.py` (71%), whose uncovered lines
are mostly the blocked phases' error paths, plus `cell_eval_bridge.py` (61%), which
delegates to a package that is not installed here.
