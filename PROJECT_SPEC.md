# Literature Recall vs. Cellular Dynamics: Measuring the Literature-Depth Dependence of Perturbation Prediction Models

**Status:** specification / pre-implementation
**Primary model under test:** `google/cellgemma-e4b` (Apache 2.0)
**Deliverable:** `litdepth-bench` — a reusable evaluation harness, a published "literature-thin gene" split, and a paper.

---

## 0. Read this first (instructions for the implementing agent)

This document is the source of truth for the project. Work in phases (§8). Do **not** skip Phase 0 — the reproduction gate exists because every downstream number is meaningless if we cannot first match a published number on the stock prompt.

Three standing rules:

1. **Preregister before you run.** The split definitions, arms, metrics, and statistical model in §3–§6 are frozen before any evaluation is executed. Write them to `prereg/preregistration.md`, commit, and tag. Any later deviation goes in `prereg/deviations.md` with a reason and a date.
2. **Every claim gets a control.** The central failure mode of this project is confusing "the model needs this information" with "the model is brittle to any prompt edit." The paraphrase and scramble controls (§3, arms 7–8) are not optional extras; they are the experiment.
3. **Verify the prompt format empirically.** §2 describes the prompt structure as documented, but you must confirm the exact template — field names, ordering, delimiters, whitespace — from the model card and the reference inference code before constructing any arm. A silent format mismatch invalidates everything.

---

## 1. Motivation and the question

Single-cell foundation models are increasingly evaluated on whether they beat simple baselines on average. That framing is close to exhausted: linear and closed-form baselines have repeatedly matched or beaten foundation models on standard perturbation benchmarks, and curated knowledge-derived gene features (interactome, gene-effect screens, textual gene descriptions) have been shown to match or exceed learned foundation-model embeddings for perturbation response prediction.

This project asks a *mechanism* question instead of a *scoreboard* question:

> **How much of a model's perturbation-prediction accuracy is carried by literature-derived prior knowledge about the perturbed gene, versus by modeling of the cell's transcriptional state?**

This matters because the economically valuable case is the inverse of the benchmark-favorable case. Target identification cares about genes with thin literature — genes nobody has written a review about. If accuracy is carried by the gene description handed to the model in its prompt, the model degrades exactly where it would create value.

### 1.1 The contribution, stated precisely

The novel object this project produces is not "CellGemma relies on literature." It is a **metric**:

> **Literature-depth slope (LDS):** the slope of a model's predictive accuracy regressed on the log literature depth of the perturbed gene, after adjusting for true effect size, baseline expression, and essentiality.

A model with high mean accuracy and a steep LDS is a literature retriever. A model with lower mean accuracy and a flat LDS is more useful for novel-target work. Current benchmarks cannot distinguish these two, and they rank the first above the second.

We measure LDS for CellGemma and for a set of reference model classes, and we publish the strata so others can report LDS alongside their headline numbers.

### 1.2 Why CellGemma is the right vehicle

Its architecture makes the intervention surface unusually clean:

- Gene symbols are **single tokens** (tokenizer extended with ~20K human protein-coding symbols), so symbol substitution is a one-token edit with no retokenization artifacts.
- Pretraining includes **WikiCrow gene summaries** alongside unperturbed single-cell corpora, so there is a documented literature channel.
- Genetic perturbations are described in the prompt as a gene identifier plus **that gene's knowledge-graph sentence** — the prior knowledge is explicitly in the prompt, not only latent in the weights. This is what makes prompt-level causal surgery possible at all.
- The model emits a **ranked list of residual differentially expressed genes** (`+GENE` up, `-GENE` down), and a separate small dataset-specific MLP (`ExpressionDecoder`) maps that list to continuous expression and log-fold-change vectors. The ranked list is the *only* channel from the language model to the decoder, which means prompt surgery fully determines the decoder's input. Confirm this during Phase 0; if the decoder takes any side-channel gene identity, the design must be revised.
- It is Apache 2.0 and ~4.5B effective parameters (~8B with embeddings), so the whole study runs on a single 40GB GPU.

---

## 2. The model and its prompt

Confirm all of this against the model card and reference code before building arms. Documented structure:

```
<preamble>
<perturbation description>
Source: <top 1000 expressed genes of the baseline cell, ranked>
Mean Global prediction: <dataset-wide mean-shift gene ranking>
```

For genetic perturbations the perturbation description is documented as `Gene knockdown:` followed by the gene's knowledge-graph sentence. **The manipulated field is the perturbation description, and only that field.** `Source:` and `Mean Global prediction:` are held fixed across all arms for a given cell, so that any measured difference is attributable to the perturbation description alone.

Note that the model is handed the mean-shift baseline it is scored against. This is a separate issue (it inflates apparent skill) and is **out of scope here** — but it means the right reference point for every arm is the mean-shift baseline computed on the same split, not zero. Record it for every evaluation.

Relevant decoders for this project (genetic): `nadig/replogle`, `vcc`, `norman`. The model also ships chemical decoders (`tahoe`, `l1000`, `emeraldbay`, `sciplex`); see §9 for the optional chemical extension.

Per the model card, decoders do not transfer across assays with different normalization or sequencing technology. Use each dataset's own decoder and never cross them.

---

## 3. Experimental arms (the prompt surgery)

Nine arms. All share an identical prompt except the perturbation description. For each arm, record the exact rendered prompt string for a sample of cases in `artifacts/prompt_samples/` so reviewers can inspect them.

| # | Arm | Symbol token | Knowledge sentence | Tests |
|---|-----|--------------|--------------------|-------|
| 1 | **Full** (stock) | correct | correct | Reference condition; must reproduce model-card numbers |
| 2 | **Symbol-only** | correct | removed | Is the sentence doing work beyond the symbol? |
| 3 | **Sentence-only** | masked placeholder | correct, gene-name-scrubbed | Is the symbol doing work beyond the sentence? |
| 4 | **Anonymized** | arbitrary token (`GENE_A7`) | removed | The literature-thin simulation: no identity, no description |
| 5a | **Mismatched sentence** | correct | random other gene's sentence | Which channel wins under conflict? |
| 5b | **Mismatched symbol** | random other gene's symbol | correct | Which channel wins under conflict? |
| 6 | **Family-truncated** | anonymized | coarse class only ("a protein kinase") | Does coarse-grained knowledge suffice? |
| 7 | **Paraphrase control** | correct | semantics-preserving paraphrase | **Control:** isolates format brittleness from information loss |
| 8 | **Scramble control** | correct | word order shuffled | **Control:** destroys semantics, preserves token distribution |
| 9 | **Near-neighbour swap** | correct | sentence from same-family gene | Is knowledge used in a graded way, or by exact match? |

### 3.1 Critical implementation details

- **Gene-name scrubbing (arm 3).** Knowledge-graph sentences frequently name the gene and its aliases. Scrub the official symbol, all HGNC-listed previous symbols and aliases, and the full protein name, case-insensitively, with word-boundary matching. Replace with the placeholder token. Verify by sampling 100 scrubbed sentences manually and reporting the leakage rate; a sentence that still identifies the gene unambiguously (e.g. via a unique disease association) is a known residual confound and must be acknowledged, not hidden.
- **Placeholder tokens.** Use tokens that exist in the base vocabulary and carry no gene semantics. Test at least three different placeholders and report sensitivity — if results swing on placeholder choice, that is itself a finding.
- **Mismatch pairing (arms 5a/5b/9).** Pair genes by a fixed seeded permutation, stratified so that "random other gene" is genuinely distant (different GO slim category, STRING distance ≥ 3) and the near-neighbour in arm 9 is genuinely close (same Pfam family or shared GO molecular function leaf). Hold the same pairing across all datasets.
- **Paraphrase generation (arm 7).** Generate with an instruction-tuned model that is *not* in the CellGemma lineage, constrained to preserve every named entity and relation, then validate by embedding similarity against the original and by a manual audit of 50 samples. Paraphrases must preserve the gene symbol exactly.
- **Arm 1 must be byte-identical to the reference pipeline.** Any difference between our arm 1 and stock inference is a bug, not a finding.

### 3.2 Expected readings

Write these down before running, in the preregistration:

- If **arm 4 ≈ arm 1**: identity and description contribute nothing; accuracy comes from the cell state and the supplied mean-shift baseline. The literature critique dissolves.
- If **arm 4 ≪ arm 1** but **arm 7 ≈ arm 1** and **arm 8 ≪ arm 1**: the model is using the *semantic content* of the gene description. This is the hypothesis.
- If **arm 7 ≪ arm 1** too: the model is brittle to prompt formatting and the whole surgery is confounded. Pivot to a formatting-robustness study — still publishable, different paper.
- If **arm 5a ≪ arm 2**: a wrong description is worse than no description, i.e. the model trusts the text over the symbol. Strong evidence for the literature channel.

---

## 4. Literature-depth strata

This is the second half of the contribution and should be built as a standalone, citable artifact: a gene-level table others can join against.

### 4.1 Axes (compute all; preregister one as primary)

1. **First experimental GO annotation date.** From the GOA human file, the earliest `Date` field for an annotation carrying an experimental evidence code (`EXP`, `IDA`, `IPI`, `IMP`, `IGI`, `IEP`). Use year. This is the **primary axis** — it is the closest proxy to "when did anyone know what this gene does."
2. **Publication count.** NCBI `gene2pubmed`, count of distinct PMIDs per gene, log1p-transformed. Compute a date-censored variant (publications before a given year) for the temporal analysis.
3. **Target Development Level (TDL).** Pharos / IDG classification: `Tclin`, `Tchem`, `Tbio`, `Tdark`. This is the drug-discovery-native stratification and should appear in the headline figure, because target-ID teams already reason in these terms. `Tdark` is the operational definition of "literature-thin."
4. **Description availability and length.** Whether the gene has a RefSeq/UniProt summary at all, and its token length. Genes with no summary are the sharpest test case.
5. **Reference-corpus presence.** Whether the gene appears in the WikiCrow corpus and the length of its entry, if the corpus is accessible.

### 4.2 The temporal split, and its honest limitation

A true held-out-by-date split requires knowing CellGemma's pretraining cutoff, which is not published precisely. **Do not claim genes are unseen.** Instead:

- Report results **stratified by annotation year** as a continuous covariate, which needs no cutoff claim.
- Additionally define a conservative `recent_annotation` stratum (genes whose first experimental annotation falls in the latest available years) and report it as suggestive, with the caveat stated in the abstract, not buried.
- If the pretraining data snapshot date becomes determinable from the model card, repository, or a published artifact, add a hard split and report it separately.

### 4.3 Confounders — handle these or the paper is dead

Well-studied genes are not a random sample. They are enriched for large effects, high expression, essentiality, and network hub status, all of which independently make perturbation effects easier to predict. Every one of these must be measured and adjusted for:

| Confounder | Source | Handling |
|---|---|---|
| True effect size | magnitude of observed LFC vector in the held-out data | covariate **and** matched-bin analysis |
| Baseline expression | mean expression of the perturbed gene in control cells | covariate |
| Essentiality | DepMap common-essential flag and gene effect score | covariate and stratum |
| Network hub status | STRING degree at a fixed confidence threshold | covariate |
| Knockdown efficiency | per-perturbation measured knockdown, where the dataset reports it | covariate; exclude failed perturbations |
| Number of cells per perturbation | dataset metadata | covariate (precision weighting) |

Run the headline analysis **twice**: once as covariate-adjusted regression, once as an effect-size-matched paired comparison (bin perturbations into deciles of true effect magnitude, compare literature-rich vs literature-thin genes *within* bin). If the two disagree, report both and say so.

---

## 5. Datasets

Use only datasets with a shipped CellGemma decoder, to avoid the confound of training a new decoder.

| Dataset | Decoder | Role |
|---|---|---|
| **Replogle / Nadig** genome-scale CRISPRi (K562, RPE1) | `nadig/replogle` | **Primary.** Only dataset with enough perturbed genes to span literature depth with statistical power. The headline curve comes from here. |
| **Virtual Cell Challenge** (H1 hESC) | `vcc` | Secondary. Enables reporting Arc's `cell-eval` metrics (PDS, DES, MAE) for comparability with the challenge leaderboard. Too few perturbations for the curve on its own. |
| **Norman 2019** (K562, singles and doubles) | `norman` | Secondary. Doubles allow a bonus analysis: does literature dependence worsen for combinations? |

Replogle is where the power is. Budget accordingly: it should get the large majority of the compute.

**Held-out discipline.** CellGemma was fine-tuned on these datasets. Use each dataset's documented held-out splits where they exist. Where they do not, you are measuring in-distribution behaviour and must label it as such; the literature-depth question is still well-posed in-distribution, but the paper must not imply generalization claims it has not tested.

---

## 6. Metrics and statistics

### 6.1 Metrics

- **Pearson Δ** (correlation on the log-fold-change / residual delta), computed exactly as the model card computes it, so arm 1 is directly comparable to published numbers. Primary.
- **Top-k DE gene overlap**, k ∈ {50, 100} — Jaccard and signed recall.
- **Direction accuracy** on the top-k true DE genes.
- **Arc `cell-eval` metrics** (PDS, DES, MAE) for the VCC dataset.
- **Mean-shift baseline** on every split, reported alongside every arm. No arm result is interpretable without it.

Report everything as **delta over the mean-shift baseline**, not raw, since the baseline is in the prompt.

### 6.2 The headline figure

A single panel: x-axis log literature depth (primary axis: year of first experimental annotation, with a second x-axis showing publication count); y-axis accuracy delta over baseline; one line per arm, with bootstrap confidence bands; TDL classes shaded along the x-axis. The gap between arm 1 and arm 4 as a function of x *is* the result.

A second panel plots LDS (the fitted slope) as a bar per model class (§7), which is the comparative claim.

### 6.3 Statistical model

Fit a mixed-effects model:

```
metric ~ arm * log_literature_depth
       + effect_size + baseline_expression + essentiality + hub_degree
       + (1 | gene) + (1 | dataset)
```

- The `arm × log_literature_depth` interaction is the preregistered primary coefficient.
- Bootstrap over perturbations (not cells) for confidence intervals; cells within a perturbation are not independent.
- Report effect sizes with intervals. Report p-values only secondarily, and correct across the arm family (Holm).
- Power analysis before running: estimate the number of perturbations needed to detect an interaction of plausible size, using variance from a 100-perturbation pilot.

---

## 7. Comparison models (the part that makes it a contribution, not an ablation)

Measure LDS for each of these on the identical splits and metrics. The interesting result is not CellGemma's absolute slope but how slopes **differ across model classes**.

1. **Mean-shift baseline** — slope should be near flat by construction. Sanity anchor.
2. **Closed-form linear operator** (Zo-1 style — a small operator fitted in closed form, no pretraining corpus). Fast, and recently competitive on unseen perturbations.
3. **STRING-embedding linear model** (SLIM style) — explicitly knowledge-driven. **Key comparison:** if this collapses on literature-thin genes too, the bottleneck is the knowledge sources, not the architecture, and the paper's framing shifts from "CellGemma is a retriever" to "the entire field's prior-knowledge inputs are concentrated in well-studied genes." That is a bigger and better claim. Test it properly.
4. **Curated-knowledge feature baseline** (PRESAGE-style multi-source gene features + ridge/MLP) — the thing shown to beat FM embeddings.
5. **One additional scFM with a perturbation head** (scGPT or Arc State), to show the finding is not CellGemma-specific.

If several model classes share a steep slope, that is the paper. If CellGemma is uniquely steep, that is also the paper. Either way it is decision-relevant.

---

## 8. Phases

### Phase 0 — Reproduction gate (do not proceed without this)
- Set up environment, obtain weights and decoders, confirm the exact prompt template and the decoder's input interface from code.
- Reproduce at least two reported Pearson Δ values from the model card to within a stated tolerance (e.g. Norman seen/seen and one Replogle split).
- Confirm the `ExpressionDecoder` receives only the ranked gene list and no side-channel gene identity.
- **Gate:** if reproduction fails, stop and diagnose. Do not build arms on an unverified pipeline.

### Phase 1 — Strata construction
- Build the gene-level literature-depth table (§4) with all axes and all confounders.
- Publish it as a standalone artifact early; it is useful to others independent of our results.
- Sanity-check the axes against each other (they should correlate but not collinearly) and against intuition (spot-check that `TP53` is deep and a random `C#orf#` is thin).

### Phase 2 — Pilot (100 perturbations, all 9 arms)
- Stratified sample spanning the literature-depth range.
- Verify prompt rendering, scrubbing quality, placeholder insensitivity.
- Estimate variance; run the power analysis; finalize and commit the preregistration.
- **Gate:** if arm 7 (paraphrase) already collapses, pivot per §3.2.

### Phase 3 — Main run
- Full Replogle sweep across arms; VCC and Norman secondary.
- Checkpoint and cache every generation; make the run resumable.

### Phase 4 — Comparison models
- Fit and evaluate §7 models on identical splits.

### Phase 5 — Analysis and write-up
- Fit the statistical model; produce both headline panels; write the paper.
- Release `litdepth-bench`, the strata table, the prompt-surgery harness, and the preregistration.

---

## 9. Optional extension (only if Phases 0–5 land)

Repeat the core surgery on **chemical** perturbations using the `tahoe`, `l1000`, `emeraldbay` and `sciplex` decoders, where perturbations are described by drug name, SMILES and concentration. The analogous surgery is: swap the drug name while keeping SMILES, and vice versa. The literature-depth axis becomes compound-level (publication count, approval status, ChEMBL activity count). Note that the chemical splits show the model's smallest reported margins over baseline, so power may be limited. Keep this scoped out of v1.

---

## 10. Compute and cost

- **Model:** ~4.5B effective parameters; bf16 fits comfortably on one 40GB A100 or H100, and on a 24GB consumer card with care.
- **Serving:** vLLM or SGLang, batched offline generation. Outputs are short ranked gene lists (order 10² tokens), so throughput is high.
- **Rough budget:** ~500 perturbations × ~32 baseline cells × 9 arms ≈ 1.4×10⁵ generations for the main Replogle sweep. At a few hundred output tokens each, this is single-digit GPU-hours on one A100 — the project is compute-cheap and analysis-expensive. Spend the saved budget on more perturbations rather than more cells per perturbation; perturbations are the unit of statistical power.
- **Storage:** cache every generation and every rendered prompt. Reruns are the main time sink; make them unnecessary.

---

## 11. Repository layout

```
litdepth-bench/
  prereg/
    preregistration.md          # frozen before Phase 3
    deviations.md
  src/litdepth/
    prompts/                    # template parsing, arm construction, scrubbing
    strata/                     # GOA, gene2pubmed, Pharos TDL, DepMap, STRING loaders
    models/                     # cellgemma wrapper, baselines, comparison models
    eval/                       # metrics, cell-eval bridge, bootstrap
    stats/                      # mixed-effects fitting, matched-bin analysis
  configs/                      # one YAML per arm × dataset; hashed into outputs
  scripts/                      # reproduce_modelcard.py, run_pilot.py, run_main.py
  artifacts/
    prompt_samples/
    strata_table/               # the publishable gene-level table
  tests/
  paper/
```

Conventions: every output file carries the config hash, model revision, and git SHA that produced it. Fixed seeds everywhere, recorded in outputs. No notebook is the source of truth for any number in the paper.

---

## 12. Risks and kill criteria

| Risk | Mitigation / kill criterion |
|---|---|
| Paraphrase control collapses → surgery is confounded | Detected at Phase 2. Pivot to formatting-robustness paper. |
| Reproduction gate fails | Stop at Phase 0; diagnose before any arm work. |
| Gene-name leakage in scrubbed sentences | Measure and report leakage rate; treat as a stated residual confound. |
| Literature depth confounded with effect size | Dual analysis (adjusted regression + matched bins); report disagreement openly. |
| Pretraining cutoff unknown → no clean temporal claim | Use continuous year as covariate; never claim genes are unseen. |
| Too few literature-thin genes with measurable effects | Checked in Phase 1 before committing compute; if underpowered, widen to RPE1 and Norman, or report as a bounded negative. |
| Decoder has a gene-identity side channel | Checked at Phase 0; redesign if present. |

**A negative result is a publishable result here.** If arm 4 matches arm 1, the finding is that CellGemma's perturbation skill does not depend on gene-level prior knowledge — which directly contradicts the prevailing critique and is more interesting than confirming it. Write the paper either way. Do not let the hypothesis steer the analysis.

---

## 13. Scope boundaries

Explicitly **not** in this project:

- Attributing accuracy between the language model and the `ExpressionDecoder` (a separate study; note it as related work).
- Any claim about clinical utility. The model card states research use only and that predictions require experimental validation. Respect that in all framing.
- Training or fine-tuning CellGemma. This is an evaluation study; the weights stay frozen.
- Wet-lab validation.

## 14. Framing guidance for the write-up

Lead with the mechanism and the metric, not with a critique. "Here is the specific channel carrying the performance, here is where its competence ends, and here is a metric that makes that visible on any model" reads as diligence. "Foundation models are overhyped" reads as cheap, and that position is already crowded. The target reader is someone deciding whether to put this class of model in front of a target-ID team; write for them.
