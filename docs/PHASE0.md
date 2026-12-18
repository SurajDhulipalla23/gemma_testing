# Phase 0: the reproduction gate and reference-capture procedure

Phase 0 establishes that this harness talks to CellGemma the way CellGemma's own code
does, before any arm is constructed. PROJECT_SPEC.md §0 puts it plainly:

> Verify the prompt format empirically. A silent format mismatch invalidates everything.

If the preamble is wrong by a word, or the decoder's feature vector is wired differently
from the reference, then all nine arms are measuring an artifact and the LDS is noise
with a confidence interval around it. Nothing downstream may run until
`runs/phase0_gate.json` records `passed: true`.

Three of the four capture steps below produce values this repository **deliberately does
not contain**. They were not recoverable from the model card, and the harness raises
rather than guessing them.

## What is already known

Recovered from the model card and reference code, and encoded in
`src/litdepth/prompts/template.py`:

```python
f"{PREAMBLE}\n\n{perturbation_text}\n\n"
f"Source: {top_genes(ctrl_expr, genes)}\n\n"
f"Mean Global prediction: {top_genes(baseline, genes)}\n"
"Target: "
```

- Gene lists: uppercased symbols, space-joined, top 1000 with value > 0, ranked
  descending.
- Chat wrapper: `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n`, tokenized with
  `add_special_tokens=False`.
- Genetic perturbations: `Gene knockdown:` followed by the gene's **knowledge-graph
  sentence** from `kg_sentences.json` — not the bare symbol. The symbol sits inside the
  sentence.
- Output: `+GENE` for up, `-GENE` for down, whitespace-separated and rank-ordered;
  unrecognised tokens are discarded.
- Generation: `do_sample=True, temperature=0.7, max_new_tokens=8192`, with both
  `eos_token_id` and `<turn|>` as stop tokens.
- Decoder features per listed gene: `[is_up, rank, len(up), len(down)] + task_oh`, where
  `task_oh = [0.0]*7 + [1.0]`, for 12 dimensions.
  `control_expression = max(0, control_expr + mean_delta_global)`.
  **Gene identity is not a decoder feature.**

## What must be captured

### 1. The preamble, verbatim — **RESOLVED 2026-12-15**

**This step is no longer blocked.** The full preamble is in the model card's "Getting
Started" code block, as a `PREAMBLE = ( ... )` assignment — a parenthesised implicit
concatenation of five string literals. The snapshot is Apache 2.0 and **ungated**, so:

```bash
hf download google/cellgemma-e4b --local-dir weights/cellgemma-e4b
```

```bash
.venv/bin/litdepth verify-template --model-path weights/cellgemma-e4b
```

`load_preamble()` reads it from the snapshot's `README.md`; there is no `preamble.txt` in
the repo. Verified against the real card: the recovered string is **308 characters** and
passes the recorded prefix and suffix checks.

Do not transcribe it by hand. Read it from the file — the card requires it word for word,
and a hand-copy is an opportunity for exactly the mismatch this gate exists to catch.

> **The bug this exposed.** The first implementation matched a single quoted string, so
> against the real parenthesised form it fell through to a span search between the
> recorded prefix and suffix. That span returned **336** characters — the correct 308
> plus **28 characters of source syntax** (closing quote, newline, indentation, opening
> quote) spliced into the middle of the preamble. It started with the right prefix and
> ended with the right suffix, so it passed every check, and would have corrupted all
> nine arms identically and invisibly. `extract_preamble_from_text` now parses the
> assignment with `ast`, and the prose-span fallback refuses any span containing a double
> quote, a newline or a brace. See `prereg/deviations.md` §12.

Historical note — the fragments this project was built around, before the full string was
located:

```
prefix: "Examine how the single-cell sample, captured in 'Source:', responds"
suffix: "to the true final expression."
```

The card says the preamble must be used word for word, and the whole string is roughly
390 characters, so most of it is missing. `PromptTemplate` will not reconstruct it.

**Capture:** from the model snapshot or its reference inference code, obtain the preamble
string and write it to `preamble.txt` (or `prompt_preamble.txt`) inside the snapshot
directory — or inside any directory, if you have the string before you have the weights.
Then point `verify-template` at that directory:

```bash
.venv/bin/litdepth verify-template --model-path weights/cellgemma-e4b
```

`load_preamble()` looks for `preamble.txt`, then `prompt_preamble.txt`, then a quoted
`PREAMBLE = "..."` assignment in the snapshot's `README.md`, then a line in that README
bounded by the recorded prefix and suffix. It raises rather than falling back to a guess.
`PromptTemplate` then checks the recovered text against the prefix and suffix, so a wrong
file is caught rather than silently used. If what you have is a full assembled prompt
rather than the bare preamble, `extract_preamble_from_text()` will pull it out.

### 2. One stock prompt, for a byte-for-byte diff — **RESOLVED 2026-12-18**

No capture from a running model was needed. The card's `build_prompt` is in its own code
block, so the comparison is against the reference's *expression*:

```
{PREAMBLE}\n\n{perturbation_text}\n\nSource: {...}\n\nMean Global prediction: {...}\nTarget: 
```

wrapped as `<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n` and tokenized with
`add_special_tokens=False`. `PromptTemplate.render` reproduces it exactly, and the three
wrapper tokens resolve on the real tokenizer (`<bos>` 2, `<|turn>` 105, `<turn|>` 106).

**The non-obvious part was the ranked gene list, not the layout.** The card builds
`Source:` with `np.argsort(v)[::-1]` — ascending, reversed — so *ties come back in
descending index order*. This repository had used a stable descending sort, which is
equally deterministic and deterministically different. Preprocessed counts are log1p of
small integers, so a k562 control cell has 6,219 positive genes over 136 distinct values:
the two orderings diverge at rank 24 and differ in 868 of the top 1,000 positions, and the
*membership* of the top 1,000 differs too. See `prereg/deviations.md` §20.

Verified on all 200 shipped control cells × both ranked fields: 400 comparisons, zero
mismatches. Run `make phase0-cpu` to re-check.

Record the template's `fingerprint_hash()` alongside the gate — currently `db2e02101efb`.
Every later run records it too, so a template change after the gate passes is detectable
rather than silent.

### 3. Reference decoder forward passes — **RESOLVED 2026-12-18, no GPU needed**

The decoder is not the language model. Each `decoders/<name>/model.safetensors` is about
**10 KB** — one `BatchNorm1d(13)` and four `Linear` layers — and the card defines the
class in full, including the output transform. So the reference can be instantiated and
run on a laptop, and the wiring question is answered by reading it rather than by
inference.

**What the card settles.** The 12 features are
`[is_up, rank, len(up), len(down)] + task_one_hot(8)`, the control expression is
**concatenated last** to make 13 inputs, and the output is

```python
ctrl_safe = ctrl - where(x >= 0, eps, -eps)      # eps = 1e-6
exp_term  = (x / ctrl_safe).clamp(max=max_exp_arg)
neg_delta = ctrl_safe * (exp(exp_term) - 1.0)
delta     = where(x > 0, x, neg_delta) + eps
```

an ELU-like branch that bounds a negative delta below by `-ctrl`, so `baseline + delta`
stays non-negative. Independent confirmation of the layout comes from the shipped
BatchNorm statistics: every binary channel satisfies `var = p(1-p)` exactly, the four live
task slots sum to 1.000, and slots 3–6 have `running_var == 0` because they were never hot
in training — which is also why the normalisation needs its epsilon.

**What that exposed.** The `concat` guess was right, and the rest of the forward pass was
wrong in five ways at once: it consumed the 1-D BatchNorm parameters as weight matrices,
skipped the normalisation, applied ReLU after the final layer, clamped the output instead
of the exponent, and omitted the output transform entirely. Partial correctness is the
trap here — a reconstruction that gets the interface right feels verified.

**Capture:** `make capture-decoder-ref` writes
`tests/fixtures/decoder_reference_cases.json` by running the card's class against the
shipped weights, over control values spanning exact zero, sub-epsilon, small and ordinary
— so the fixture exercises both branches. One decoder's weights are embedded, so the gate
is re-checkable on a machine with neither torch nor the snapshot.

**Result:** all eight shipped decoders match, worst absolute difference **1.8e-06**
(float32 round-off). `ExpressionDecoder` still raises `DecoderNotVerifiedError` unless
constructed with `verified=True`.

Note that `bn0` and `mlp.0` in the state dict are byte-identical: the card passes
`self.bn0` as the first element of `self.mlp`, so one module is serialised under two
names. Applying it twice would renormalise the input and quietly change every number, so
the layer plan skips a duplicate.

### 4. The two published figures

Score the two documented splits and compare against
`configs/experiments/phase0_reproduction.yaml`:

| Dataset | Split | CellGemma | Mean-shift baseline |
|---------|-------|-----------|---------------------|
| Norman | Both Genes Seen | 0.74 ± 0.02 | 0.53 ± 0.05 |
| Nadig/Replogle K562 | Unseen Perturbation | 0.45 ± 0.02 | 0.34 ± 0.01 |

Both the model and the baseline must reproduce. A baseline that is off means the metric
is being computed differently, even if the model number happens to land.

**This step also pins the metric definition.** The card does not say whether its Pearson
delta is averaged per perturbation or computed over pooled values. Both are implemented
(`pearson_delta(aggregate=...)`). Whichever reproduces the published numbers becomes the
primary metric for every later phase, and the decision goes in `prereg/deviations.md` §6
with the date. Running later phases before this is settled means the arms are compared
under a metric that might change.

## Recording the gate

```bash
.venv/bin/litdepth reproduce --config configs/experiments/phase0_reproduction.yaml
```

Without the snapshot this writes `passed: false` with the reason and exits non-zero. With
the snapshot it currently raises, explaining that captures (2) and (3) are not available
and that it will not fabricate them. That is the intended behaviour: Phase 0 is attended
work, not an unattended script.

Once the four captures are in hand and the checks pass, the gate file records the
provenance, the template fingerprint, the verified decoder wiring, the pinned metric
aggregation, and the reproduced figures. `_require_phase0` in `cli.py` reads it, and
Phases 2–5 stop if it is absent or `passed: false`.

`--allow-unverified` exists for harness development against synthetic data. Using it to
produce a number that goes in the paper would defeat the point of the gate.
