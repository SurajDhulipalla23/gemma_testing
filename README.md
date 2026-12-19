# litdepth-bench

How much of CellGemma's perturbation-prediction accuracy comes from **literature-derived
prior knowledge about the perturbed gene**, and how much from **modelling cell state**?

`google/cellgemma-e4b` is prompted with a natural-language description of the
perturbation. For a well-studied gene that description is a summary of decades of
published work; for an uncharacterised gene it is thin or absent. If accuracy tracks how
much has been written about a gene, then the benchmark numbers partly measure literature
retrieval — and they are highest on exactly the genes where a prediction is least needed.

This repository is the harness that measures that, the gene-level literature-depth table
it measures against, and the preregistration that fixes what counts as an answer.

**The headline quantity is the literature-depth slope (LDS):** the slope of a model's
accuracy *over the mean-shift baseline* regressed on the standardised literature depth of
the perturbed gene, adjusting for true effect size, baseline expression, essentiality and
network degree. A model with high mean accuracy and a steep LDS is a literature
retriever. A model with lower mean accuracy and a flat LDS is more useful for
novel-target work. Current benchmarks cannot tell these apart, and they rank the first
above the second.

A flat slope is a publishable result. So is a steep one. The design is set up so that
either can come out, and `prereg/preregistration.md` says which readings mean what
*before* any of them are in hand.

## Status

**The harness is complete and tested end to end on synthetic data. No real-model result
exists yet.** Phase 0 — the reproduction gate — has not been run, because it needs the
CellGemma weights, the decoders, a GPU and the three evaluation datasets, none of which
are in this repository.

Every phase that cannot run says so and exits rather than producing a number:

```bash
litdepth demo      # works now: full pipeline on synthetic data, no GPU, no downloads
litdepth pilot     # exits, naming what it needs
```

See [docs/STATUS.md](docs/STATUS.md) for what each phase requires, and
[docs/PHASE0.md](docs/PHASE0.md) for the reference-capture procedure that unblocks the
gate.

## Quick start

```bash
make install
```

```bash
make test
```

```bash
.venv/bin/litdepth demo --out artifacts/demo
```

The demo runs all nine arms against a stub backend over a synthetic dataset, fits the
LDS, and writes the figures and summary. Because the stub's output is a deterministic
hash of its prompt and carries no gene knowledge, **every LDS it produces should come out
flat** — that is the demo's purpose as a negative control. A steep slope there would mean
a leak in the harness, not a finding.

## The experiment

Nine arms manipulate **only** the perturbation-description field of the prompt. The
`Source:` and `Mean Global prediction:` fields are held byte-identical across arms for a
given cell, and the harness aborts the sweep if they drift — see §4 of
`prereg/deviations.md` for why that invariant is load-bearing.

| Arm | Perturbation field contains |
|-----|------------------------------|
| 1 | Stock: `Gene knockdown: <the gene's own knowledge sentence>` |
| 2 | Symbol only, no sentence |
| 3 | Sentence with the gene's identity scrubbed |
| 4 | A fixed placeholder symbol, no sentence — **no gene identity at all** |
| 5a | A distant gene's sentence, re-pointed at our symbol |
| 5b | Our sentence, re-pointed at a distant gene's symbol |
| 6 | A placeholder symbol plus a coarse class: `<placeholder> is a transporter.` |
| 7 | **Control:** a paraphrase of the stock sentence |
| 8 | **Control:** a scrambled sentence |
| 9 | A near-neighbour gene's sentence |

**The gap between arm 1 and arm 4, as a function of literature depth, is the result.**

Five of the arms need an input beyond the gene and its sentence. `make arm-inputs` builds
them over the 19,088 genes that have one: a distant pairing for 5a/5b (99.8% coverage,
disjoint GO slim categories and STRING distance ≥ 3), a near pairing for 9 (89.2%, shared
HGNC gene group or specific GO molecular-function term) and a coarse class for 6 (87.4%,
97 phrases from the generic GO slim). Arm 7 needs a paraphrase corpus from a model outside
the CellGemma lineage; `make paraphrases` reports what generating it would send and sends
nothing without an API key and an explicit `--go`. Nine of the ten arms therefore render
today and arm 7 does not — and arm 7 is the one that validates the rest.

Arms 7 and 8 are not optional extras. Arm 7 (paraphrase) separates "the model uses the
gene knowledge" from "the model is sensitive to this exact string"; arm 8 (scramble)
bounds how much of any arm-1 advantage is the mere presence of fluent text. A result
without them is not interpretable, and the preregistration treats them as part of the
experiment rather than as robustness checks.

Literature depth is measured on six axes, with first experimental GO annotation year as
the primary one: distinct PMIDs (`gene2pubmed`), Pharos target development level,
knowledge-sentence availability and length, STRING hub degree, and WikiCrow entry
presence and length. WikiCrow is the one axis that measures literature the model was
*shown* rather than literature that exists — the technical report makes it 10% of
CellGemma's pretraining mixture.

## Layout

```
PROJECT_SPEC.md          The spec this implements, verbatim
prereg/
  preregistration.md     Arms, splits, metrics and model — frozen before running
  deviations.md          Every departure from the spec, with reason and date
configs/
  base.yaml              Composed by `include:`; every run records its config hash
  arms/                  One fragment per arm
  datasets/              replogle, vcc, norman, synthetic
  experiments/           One per phase; the five hash distinctly
src/litdepth/
  prompts/               Template, arms, scrubbing, pairing, paraphrase validation
  strata/                Literature-depth sources and the table builder
  models/                CellGemma wrapper, mean-shift baseline, comparison models
  eval/                  Metrics, bootstrap, generation cache, the arm sweep
  stats/                 LDS, mixed-effects model, matched bins, power
  figures/               The two headline panels
docs/                    STATUS, PHASE0, DATA
```

## What this harness refuses to do

These are deliberate, and each one fails loudly rather than guessing:

- **Invent the prompt preamble.** The card says it must be used word for word.
  `PromptTemplate` loads it from the model snapshot and raises if it does not match the
  recorded prefix and suffix; it will not reconstruct the middle. The full string was
  located in the card on 2026-12-15 (308 characters), which both unblocks Phase 0 and
  exposed a bug worth reading about in `prereg/deviations.md` §12: the earlier extractor
  returned a string 28 characters longer, with source syntax spliced into the middle,
  that passed every check.
- **Run the reconstructed `ExpressionDecoder`.** It raises `DecoderNotVerifiedError`
  until `verify_decoder_numerics` has matched it against reference forward passes
  captured from the real model. Three plausible wirings of the feature vector are
  implemented; which is correct is an empirical question, not a guess.
- **Reimplement cell-eval's PDS and DES.** The bridge computes MAE locally and defers the
  rest to the real package.
- **Mark a data source as verified.** Every entry in `strata/sources.py` carries
  `verified=False` until someone has actually downloaded the file and checked its format.
- **Proceed past a failed Phase 0.** Phases 2–5 check `runs/phase0_gate.json` and stop.
- **Lower a threshold to produce an answer.** The matched-bin analysis refuses to run
  below its minimum bin size rather than widening the bins.

## Reproducibility

Every artifact is written with a provenance record: config hash, git SHA, a dirty-tree
flag, package versions and timestamp. Output filenames carry a
`<confighash>.<gitsha7>` suffix, so two runs from different configs cannot overwrite
each other. Generation is cached by a key over the exact prompt and sampling parameters,
so a resumed sweep returns bit-identical predictions; cell selection is seeded with
SHA-256 rather than Python's salted `hash()`, so it is stable across processes.

Note that CellGemma generates with `do_sample=True, temperature=0.7`. A single
generation is therefore a **draw**, not a prediction. `n_samples` controls averaging and
`sampling_variance_inflation()` reports how much single-draw noise inflates the variance
of a slope estimate — see `prereg/deviations.md` §7.

## License

Code: Apache 2.0, matching the model. Data sources carry their own licenses; see
[docs/DATA.md](docs/DATA.md).
