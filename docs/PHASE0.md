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

### 2. One stock prompt, for a byte-for-byte diff

**Capture:** run the model card's own example end to end for a single perturbation and
cell, and save the exact string that reaches the tokenizer — before tokenization, after
the chat wrapper.

Then render the same perturbation and cell through `PromptTemplate.render_chat` and diff
the two. They must match byte for byte. Anything else — a different separator, a
different gene count, a trailing space — is the format mismatch the spec warns about.

Record the template's `fingerprint_hash()` alongside the gate. Every later run records
it too, so a template change after the gate passes is detectable rather than silent.

### 3. Reference decoder forward passes

`ExpressionDecoder` in `models/cellgemma.py` is a **reconstruction** from the card's
documented signature (`input_dim`, `hidden_dims`, `max_exp_arg=88.0`) and feature
description. How `control_expression` combines with the hidden features is not
documented, so three possibilities are implemented: `concat`, `scale` and `ignore`. The
class raises `DecoderNotVerifiedError` until one of them is confirmed.

**Capture:** for 5–10 genes across 2–3 perturbations, record from the real model:

- the `features` tensor passed to `forward`,
- the `control_expression` tensor passed alongside it,
- the returned expression vector,
- the decoder name and its `config.json`.

Feed these to:

```python
from litdepth.models.cellgemma import verify_decoder_numerics
result = verify_decoder_numerics(spec, reference_cases)
```

It tries each wiring against the reference and reports which matches, within tolerance.
If none does, the reconstruction is wrong in a way these cases can see — do not relax the
tolerance, fix the wiring.

Use the published decoder weights (`decoders/{name}/model.safetensors`); the point is to
verify the *wiring*, and random weights cannot do that.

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
