# Status: what runs, what does not, and what each phase needs

Last updated: 2026-12-15.

The short version: **the harness is complete and tested; no real-model number has been
produced.** Everything below Phase 0 is wired, configured and exercised on synthetic
data, and blocked on artifacts that are not in this repository.

This file exists so that "it doesn't run yet" is never ambiguous about *why*.

## Summary

| Phase | What it is | Runs today? | Blocked on |
|-------|-----------|-------------|------------|
| — | `litdepth demo` | **Yes** | nothing |
| — | `litdepth verify-template` | Partly | the preamble file |
| 1 | `litdepth strata` | Partly | the source downloads |
| 0 | `litdepth reproduce` | No | weights, GPU, datasets, reference captures |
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
It cannot fully verify the preamble, because only its first and last fragments were
recoverable from the model card. `PromptTemplate` therefore requires the preamble to be
supplied as a file and checks it against those fragments; it will not reconstruct the
middle. See [PHASE0.md](PHASE0.md).

### `litdepth strata`

The builder, the parsers and the sanity checks are complete and tested on fixtures: GAF
2.2 evidence-code filtering, `gene2pubmed` counting with optional date censoring, Pharos
TDL, DepMap gene effect, STRING degree, knowledge-sentence length. What is missing is the
input files — see [DATA.md](DATA.md). `litdepth fetch-sources` reports which are present
and which must be fetched by hand.

## What each blocked phase needs

### Phase 0 — the reproduction gate

**Must not be skipped.** Until it records `passed: true` in `runs/phase0_gate.json`,
every later phase exits.

1. The `google/cellgemma-e4b` snapshot, including `decoders/` and `kg_sentences.json`.
2. A GPU that fits a bf16 ~8B model with a 16K context.
3. Norman and Nadig/Replogle K562, with the published split definitions.
4. **Reference captures** — the part this harness refuses to fabricate:
   - one stock prompt as the reference code assembles it, for a byte-for-byte diff
     against `PromptTemplate.render`;
   - the exact preamble string;
   - a handful of `ExpressionDecoder` forward passes (inputs and outputs) to feed
     `verify_decoder_numerics`, which decides between three plausible wirings of the
     12-dimensional feature vector.

   [PHASE0.md](PHASE0.md) is the capture procedure.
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

- **The preamble is incomplete.** Fragments only. The template refuses to guess it.
- **The decoder is a reconstruction.** It raises until verified numerically.
- **Generation is stochastic.** One generation per perturbation × cell × arm is a draw,
  not a prediction, so the spec's compute budget is a lower bound
  (`prereg/deviations.md` §7).
- **Combo-arm separator unverified.** How multiple fields are joined in the perturbation
  description is not documented on the card; every combo arm carries a flag saying so
  (§8).
- **No source is verified.** Each entry in `strata/sources.py` is `verified=False` until
  a human has downloaded it and checked the format.
- **`(1|dataset)` with three levels.** Fitted as fixed effects by default; three levels
  is too few to estimate a variance component (§3).

## Test coverage

379 tests, 87% line coverage. The thin spots are the paths that cannot be exercised
without the real model: `hf_backend.py` (48%) and `cli.py` (71%), whose uncovered lines
are mostly the blocked phases' error paths, plus `cell_eval_bridge.py` (61%), which
delegates to a package that is not installed here.
