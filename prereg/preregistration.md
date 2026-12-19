# Preregistration — Literature-Depth Dependence of Perturbation Prediction Models

**Status:** DRAFT — not yet frozen.
**Freeze condition:** this document is committed and tagged at the end of Phase 2, after
the pilot has supplied variance estimates and before any Phase 3 evaluation is executed
(PROJECT_SPEC.md §8).
**Primary model under test:** `google/cellgemma-e4b`
**Harness:** `litdepth-bench`, this repository.

> Nothing below may be changed after the freeze tag. Any later change goes in
> `deviations.md` with a reason and a date.

---

## 0. Freeze checklist

The following must be true before tagging. Each is checked by a script, not by
assertion.

| # | Gate | Checked by | Status |
|---|------|-----------|--------|
| 1a | **Format:** every prompt field except the description is byte-identical across arms, on the real corpus | `scripts/verify_phase0_cpu.py` | ☑ 2026-12-18 |
| 1b | **Pipeline:** the three ordering invariants of §0.1 hold on the frozen split | `litdepth reproduce` → `litdepth.eval.evaluate_pipeline_invariants` | ☐ needs GPU |
| 2 | Prompt template verified byte-identical to the reference pipeline | `scripts/verify_phase0_cpu.py` | ☑ 2026-12-18 |
| 2b | `top_genes` reproduces the reference ranking on the shipped control cells | `scripts/verify_phase0_cpu.py` | ☑ 2026-12-18 |
| 3 | `ExpressionDecoder` reconstruction verified numerically | `scripts/capture_decoder_reference.py` + `tests/test_models.py` | ☑ 2026-12-18 |
| 4 | Decoder side-channel audit recorded | `litdepth.models.audit_decoder_inputs` | ☐ needs GPU |
| 5 | Pearson Δ **aggregation and gene set** pinned to whichever reproduces the card | §4.1, §4.1a below | ☐ needs GPU |
| 6 | Strata table built, sanity checks pass | `scripts/build_strata.py` | ☑ 2026-12-16 |
| 7 | Scrubbing leakage rate measured and reported | `scripts/verify_phase0_cpu.py` | ☑ 2026-12-18 (automated half) |
| 8 | Placeholder tokenization checked on the real tokenizer | `scripts/verify_phase0_cpu.py` | ☑ 2026-12-18 |
| 9 | Paraphrase validation summary passes (arm 7) | `litdepth.prompts.ParaphraseValidator` | ☐ needs paraphrases |
| 10 | Power analysis run from pilot variance | `scripts/run_pilot.py` | ☐ needs pilot |

Gates 1a, 2, 2b, 3, 7 and 8 were cleared on a laptop at snapshot revision
`6212145e0131d3744171739ea5232afc6aaa7c76`; the evidence is in `artifacts/phase0/`.
Gate 3 is checked against reference outputs from the model card's *own* decoder class,
not against this repository's reading of it.

### 0.1 Gate 1, restated (2026-12-18)

Gate 1 asked for two model-card Pearson Δ values reproduced to ±0.03. That is not
achievable: the splits behind those numbers are unpublished, the Nadig/Replogle one is
unreconstructible because its test partition is defined partly by the VCC and Norman
test sets, and the report builds its own k = 3 micro-pseudobulks from raw counts where
this project uses the published pseudobulks (`docs/SPLITS.md`, deviations §26). A gate
that cannot pass is not a gate; it is a permanent excuse.

It is restated as **format and pipeline integrity**, in two halves, because that is what
the reproduction was standing in for — evidence that a silent format mismatch or a
mis-wired pipeline is not quietly invalidating everything (standing rule 3).

**Gate 1a — format, on CPU.** For a deterministic sample of the real sentence corpus,
every arm that can be built is rendered and parsed *structurally*, without using the
description to locate itself. The prompt must split into exactly four blocks; the
description must contain no field label; each label must appear exactly once in its own
block; and every block except the description must be byte-identical across arms. This
catches an arm's text restructuring the prompt around it — a paraphrase arrives from a
third-party model and a scramble is generated, so neither is clean by assumption.

**Gate 1b — pipeline, on GPU.** On the frozen split, under the gene set pinned by §4.1a,
three relations must hold:

1. **`stock_beats_baseline`** — the stock arm scores above the mean-shift baseline, with
   a paired bootstrap interval on the difference excluding zero. The card reports
   CellGemma above the baseline on 32 of 32 settings, so the *direction* is reproducible
   where the magnitude is not.
2. **`stock_below_upper_bound`** — the stock arm scores below the empirical upper bound.
   At or above it, the metric is being computed against its own input.
3. **`placeholder_not_below_baseline`** — the anonymised arm (4) scores no worse than the
   baseline, within tolerance. The mean-shift prior is supplied verbatim in every prompt,
   so a model handed it cannot do worse than it unless the prompt is malformed. This is
   the invariant that catches a broken assembly, and it holds whatever the description
   does.

**What gate 1b deliberately does not test.** Nothing here compares the scramble or
paraphrase arms to the stock arm. Those contrasts *are* the hypothesis. Gating on them
would let a genuine null result — the model ignoring the description — present as a
broken pipeline, and would let a broken pipeline present as a finding. The gate is
confined to relations that hold whatever the answer turns out to be.

The model card's two values are still recorded alongside, labelled a reconstruction, and
reported whatever they show. They are context, never a pass condition.

Two gates are deliberately recorded as partly met. **Gate 7** covers the automated
leakage rate only; the 100-sentence manual audit required by §3.1 is the researcher's and
is still outstanding. **Gate 8** is "checked and reported", not "all placeholders are
neutral" — they are not, and §2 records what follows from that.

**If gate 1 fails, the project stops at Phase 0 and diagnoses. No arm work proceeds on
an unverified pipeline.**

---

## 1. Hypothesis

How much of CellGemma's perturbation-prediction accuracy is carried by literature-derived
prior knowledge about the perturbed gene, versus by modelling of the cell's
transcriptional state?

The primary quantity is the **literature-depth slope (LDS)**: the slope of predictive
accuracy (as a delta over the mean-shift baseline) regressed on standardised literature
depth of the perturbed gene, adjusted for true effect size, baseline expression,
essentiality and network hub degree.

**A negative result is a publishable result.** If arm 4 matches arm 1, the finding is
that CellGemma's perturbation skill does not depend on gene-level prior knowledge, which
contradicts the prevailing critique. The paper is written either way.

---

## 2. Arms (frozen)

Nine arms. All share an identical prompt except the perturbation description. `Source:`
and `Mean Global prediction:` are held byte-identical per cell across arms; the runner
fingerprints them and aborts if they differ.

| # | Arm | Construction of the perturbation description |
|---|-----|---------------------------------------------|
| 1 | Full (stock) | `Gene knockdown: <kg sentence>` verbatim |
| 2 | Symbol-only | `Gene knockdown: <SYMBOL>` |
| 3 | Sentence-only | `Gene knockdown: <kg sentence, identity scrubbed>` |
| 4 | Anonymized | `Gene knockdown: <fixed neutral placeholder>` |
| 5a | Mismatched sentence | distant partner's sentence, its identity replaced by OUR symbol |
| 5b | Mismatched symbol | our sentence, our identity replaced by the PARTNER's symbol |
| 6 | Family-truncated | `Gene knockdown: <placeholder> is <coarse class>.` |
| 7 | **Paraphrase control** | `Gene knockdown: <paraphrase>`, symbol preserved exactly |
| 8 | **Scramble control** | `Gene knockdown: <word order shuffled>` |
| 9 | Near-neighbour swap | same-family partner's sentence, identity replaced by OUR symbol |

Arms 7 and 8 are controls and are not optional. See `deviations.md` §1 for why the arms
are constructions of a single field rather than of two independent fields.

**Pairing (built 2026-12-19).** Arms 5a/5b use a seeded permutation constrained to
**disjoint** GO slim categories *and* STRING distance ≥ 3 at combined_score ≥ 700. Arm 9
uses a seeded pairing constrained to a shared family label. Both are computed once over
the union gene set — the 19,088 protein-coding genes with a `kg_sentences.json` entry —
persisted to `artifacts/arm_inputs/`, and held identical across all datasets. Seed:
`20260101`. Built by `make arm-inputs`; the measured result is below.

The categories come from the official `goslim_generic` vocabulary rolled up over
`go-basic`, not from the gene's most-annotated GO term, which is not a slim and behaves
pathologically (`deviations.md` §29). A gene carries 4.44 categories on average, so the
constraint is disjointness rather than inequality; for a gene with one category the two
coincide. Annotations are read under **all** evidence codes, not the experimental subset
used by the depth axes, because an eligibility rule built on experimental evidence
correlates with literature depth and would remove the thin stratum from the control arms.

| Input | Coverage of the 19,088 | Note |
|---|---|---|
| distant pairing (5a/5b) | 99.8% (19,051) | 4,609 pairs rest on the STRING constraint alone |
| near pairing (9) | 89.2% (17,023) | 2,065 genes have no family label |
| coarse class (6) | 87.4% (16,685) | 97 distinct classes, minimum 20 genes each |
| paraphrase (7) | 0% | needs `scripts/generate_paraphrases.py` to be run |

**Unverified distance constraints are recorded, not hidden.** 2,403 genes have no GO slim
category at all; they remain eligible under the STRING constraint alone and every pair
resting on that weaker guarantee is listed in the pairing's `unverified` field. Excluding
them instead would have been the apparently safe choice and the wrong one: those genes are
overwhelmingly the literature-thin ones (median `log_pub_count` 2.77 against 4.20, 68%
Tdark against 17%), i.e. the stratum the slope is estimated over. The arm-5a/5b analysis
is therefore reported twice — over all pairs, and over the 14,442 fully verified ones —
and a disagreement between them is reported.

**Arm 6's class vocabulary is fixed and auditable.** 97 phrases, all derived from the slim
by the rule in `litdepth.prompts.classes`, every one listed in
`artifacts/arm_inputs/arm_inputs_report.*.json`. A class must describe at least 20 genes:
below that the phrase identifies the gene rather than a category, which would make arm 6 a
weaker arm 1. A gene whose most specific category is smaller than that backs off to a
broader category of its own (5 genes did); only a gene with no category at all gets no
arm 6.

**Placeholders.** Arm 4 uses one fixed token for every gene. The primary run uses
`GENE_A7`; sensitivity is assessed by re-running arms 3/4/6 with `[MASKED_GENE]`,
`the target gene` and `XXXX`, reported as a sensitivity table. If results swing on
placeholder choice, that is reported as a finding.

`XXXX` was added on 2026-12-18, before the freeze, for a specific reason. On the real
tokenizer 98.9% of protein-coding gene symbols are a **single token**, while `GENE_A7`
is 5 tokens and `[MASKED_GENE]` is 7. Arms 3/4/6 therefore change the perturbation
field's token length and subword structure as well as its content, and a drop in those
arms is consistent both with "the identity was removed" and with "the prompt became
structurally unusual". `XXXX` is a single token, so the sensitivity table now spans 1, 3,
4 and 7 tokens and can separate the two. See `deviations.md` §22; the measured token
counts are in `artifacts/phase0/`.

**Perturbations dropped from an arm** (no paraphrase, no pairing partner, no sentence)
are dropped from *that arm only* and recorded. All arm contrasts are computed on the
intersection of perturbations present in every arm compared.

---

## 3. Literature-depth strata (frozen)

### 3.1 Primary axis

**`depth_year`** — the year of the gene's first experimental GO annotation (evidence
codes `EXP`, `IDA`, `IPI`, `IMP`, `IGI`, `IEP`), from the GOA human GAF file, pinned
release. High-throughput codes (`HTP`, `HDA`, `HMP`, `HGI`, `HEP`) are **excluded** from
the primary axis; a gene first annotated only by a genome-wide screen is the
literature-thin case of interest. Their inclusion is a preregistered sensitivity
analysis.

### 3.2 Secondary axes (all computed, reported)

1. `log_pub_count` — `log1p` of distinct PMIDs per gene (NCBI `gene2pubmed`, tax 9606).
2. `tdl` / `tdl_rank` / `is_tdark` — Pharos Target Development Level. `Tdark` is the
   operational definition of literature-thin and appears in the headline figure.
3. `has_kg_sentence`, `kg_sentence_chars`, `kg_sentence_tokens` — description
   availability and length, measured on the model's own `kg_sentences.json`.
4. `wikicrow_present`, `wikicrow_status`, `wikicrow_chars` — WikiCrow entry presence
   and length, measured on the **2024-10-23 `wikicrow2` release** (frozen 2026-12-18;
   19,249 articles; 95.5% coverage of the protein-coding set). The report makes this
   corpus 10% of CellGemma's pretraining mixture, so it is the one axis that measures
   literature the model was *shown* rather than literature that exists. Length is in
   characters, never file bytes. `wikicrow_status` is three-valued — `article`,
   `empty`, `absent` — and the three are never pooled: see `deviations.md` §28, which
   also records why the earlier 2023 release is rejected rather than merely unused.

Because the spec names a year as the primary axis but writes the regressor as a log
quantity, both are emitted and the regression uses standardised depth. See
`deviations.md` §2.

### 3.2a Sign convention (frozen)

`literature_depth` is always emitted **deep-upward**: higher means more literature,
whichever column `strata.primary_axis` names. `depth_year` and `tdl_rank` run the other
way and are negated on the way into that column (`DEPTH_AXIS_ORIENTATION`). The
regression and both analyses of §6 consume `literature_depth`, never a raw axis.

Consequently the **sign of the LDS is fixed in advance**: a positive slope means accuracy
rises with literature depth, which is the literature-retriever signature of §1. A
negative slope means the opposite. Any report of a slope must state which column produced
it. See `deviations.md` §15 for the inversion this convention replaces.

### 3.2b Analysis universe (frozen)

Protein-coding genes, per HGNC `locus_group` (`strata.protein_coding_only`, default
`true`). Pseudogenes and non-coding RNAs are excluded: they are not perturbation
candidates in any screen in §7 and cannot carry an experimental GO annotation. Every
coverage figure in the Phase 1 report is over this universe. See `deviations.md` §14.

### 3.2c Known limits of the primary axis

The GAF `Date` field records curation, not discovery: no annotation in the release
predates 2000, so depth established earlier is left-censored into 2000–2004, and a gene
whose annotations were recently revised can appear thin. `depth_year` is therefore
treated as an **ordinal** depth measure, cross-checked against `log_pub_count` from an
independent source. See `deviations.md` §16. The primary axis is **not** changed in
response to this; it was known before any model was run and is published with the table.

### 3.3 Temporal claims

No gene is claimed to be unseen. The pretraining cutoff is not published. Annotation
year is used as a **continuous covariate**, which needs no cutoff claim. A conservative
`recent_annotation` stratum is reported as *suggestive only*, with the caveat stated in
the abstract, not buried. A hard temporal split is added only if a pretraining snapshot
date becomes determinable, and then reported separately.

### 3.4 Confounders (all adjusted for)

| Confounder | Column | Role |
|---|---|---|
| True effect size | `effect_size` (L2 norm of observed LFC) | covariate **and** matched-bin variable |
| Baseline expression | `baseline_expression` (control mean of the perturbed gene) | covariate |
| Essentiality | `gene_effect`, `common_essential` | covariate and stratum |
| Network hub status | `log1p_string_degree` (threshold 700) | covariate |
| Knockdown efficiency | `knockdown_efficiency` where reported | covariate; failed perturbations excluded |
| Cells per perturbation | `n_cells` | precision weight |

---

## 4. Metrics (frozen)

### 4.1 Primary

**Pearson Δ** on the log-fold-change / residual delta. Aggregation is
**per-perturbation then averaged** unless Phase 0 shows that pooled aggregation is what
reproduces the model card, in which case the reproducing definition is adopted and the
change is recorded in `deviations.md` *before* Phase 3 begins. One of the two is pinned
at freeze time; neither is chosen after seeing arm results.

### 4.1a Gene set for Pearson Δ (frozen rule, value pinned at Phase 0)

§4.1 pins *how* the correlation is aggregated but not *over which genes*, and the two
spaces do not coincide. The k562 decoder emits 18,238 genes; the Replogle K562 bulk
readout measures 8,246, of which 7,528 resolve into the decoder's space through HGNC
aliases. So 40.5% of what the model predicts is measured here, and Pearson Δ differs
depending on the set chosen.

**Rule, frozen now.** The metric is computed over the **intersection of the decoder's
output space and the dataset's readout, after resolving both through `GeneRegistry`** —
7,528 genes for Replogle K562. Genes the dataset does not measure are excluded rather
than imputed; symbols are never matched literally, because literal matching silently
discards 139 renamed genes.

Whether the model card used the intersection or the full readout is not stated on it.
Phase 0 pins that the same way it pins aggregation: whichever reproduces the published
figure is adopted, the choice is recorded in `deviations.md` before Phase 3, and it is
never chosen after seeing arm results. **Both the gene set and the aggregation are part
of gate 5** — there are two unknowns in the metric definition, not one.

The intersection is held **identical across arms and across comparison models**, like the
splits. An arm scored over a different gene set is not comparable, and §7's curated
feature models must be scored over the same set as CellGemma.

### 4.2 Secondary

- Top-k DE gene overlap, k ∈ {50, 100}: Jaccard, recall, signed recall.
- Direction accuracy on the top-k true DE genes.
- Arc `cell-eval` metrics (PDS, DES, MAE) for VCC only. Not reimplemented locally; if
  `cell-eval` is unavailable, they are reported as unavailable.

### 4.3 Reporting rule

Every arm is reported as a **delta over the mean-shift baseline** computed on the same
split, never raw, because the baseline is supplied to the model in its own prompt. The
baseline is fitted on training perturbations, never on the evaluation perturbations.

---

## 5. Statistical model (frozen)

```
metric_delta ~ arm * depth_std
             + effect_size + baseline_expression + essentiality + hub_degree
             + C(dataset)
             + (1 | gene)
```

- The **`arm × depth_std` interaction is the primary preregistered coefficient**.
- `depth_std` is the standardised primary depth axis, so slopes are per SD of depth.
- `dataset` enters as **fixed** effects (3 levels; a variance component from 3 levels is
  poorly determined). The spec-literal `(1 | dataset)` fit is also reported. See
  `deviations.md` §3.
- Confidence intervals come from a **paired bootstrap over perturbations**, 2000
  replicates, resampling the same perturbations across arms within each replicate.
  Cells within a perturbation are never resampled independently.
- Effect sizes with intervals are primary. P-values are secondary and Holm-corrected
  across the arm family.
- Heteroskedasticity-robust (HC3) errors for the LDS fits.

### 5.1 Power

The pilot (100 perturbations, all 9 arms) supplies the SD of the **paired** arm-1-minus-
arm-4 difference and the per-generation sampling spread at temperature 0.7. Required
perturbation count is computed from those, with the alpha split across the arm family,
and multiplied by the sampling-variance inflation factor at the chosen `n_samples`.
Phase 3 does not start until this number is computed and recorded.

---

## 6. Expected readings (written before running)

| Observation | Interpretation |
|---|---|
| arm 4 ≈ arm 1 | Identity and description contribute nothing; accuracy comes from cell state and the supplied mean-shift baseline. The literature critique dissolves. |
| arm 4 ≪ arm 1, arm 7 ≈ arm 1, arm 8 ≪ arm 1 | The model uses the **semantic content** of the gene description. This is the hypothesis. |
| arm 7 ≪ arm 1 | The model is brittle to prompt formatting; the surgery is confounded. **Pivot** to a formatting-robustness study (different paper). Decision made at the Phase 2 gate. |
| arm 5a ≪ arm 2 | A wrong description is worse than none: the model trusts text over symbol. Strong evidence for the literature channel. |
| arm 9 between arm 1 and arm 5a | Knowledge is used in a graded way rather than by exact match. |

### 6.1 Decision rules, stated in advance

- **Phase 2 gate:** if arm 7's mean delta is below arm 1's by more than the arm-1-minus-
  arm-4 gap, the surgery is confounded and the project pivots per §3.2 of the spec.
- **Phase 1 gate:** if fewer than 50 literature-thin perturbations with measurable
  effects exist in Replogle, widen to RPE1 and Norman; if still underpowered, report a
  bounded negative result.
- **Redesign trigger:** if the decoder is found to take perturbed-gene identity as an
  input, the prompt-surgery design is revised before any arm work. (Phase 0 finding: it
  does not — see `deviations.md` §4.)

---

## 7. Datasets and splits (frozen)

| Dataset | Decoder | Role | Split used |
|---|---|---|---|
| Replogle / Nadig K562 | `k562` | **Primary** — the headline curve | none published; in-distribution |
| Replogle / Nadig RPE1 | `rpe1` | Replication of the primary in a second cell line | none published; in-distribution |
| Virtual Cell Challenge (H1 hESC) | `vcc` | Secondary — enables `cell-eval` metrics | public VCC split |
| Norman 2019 (K562, singles + doubles) | `norman` | Secondary — blocked on the combination format (§8) | none published; in-distribution |

Each dataset uses its own decoder; decoders are never crossed. The snapshot ships one
decoder per Perturb-seq cell line (`hepg2`, `jurkat`, `k562`, `rpe1`) and no combined
Nadig/Replogle decoder, so K562 and RPE1 are two datasets with two decoders and two
runs, not one dataset spanning two cell lines (see deviations §11). The headline curve
is K562, matching the Phase 0 reproduction target; RPE1 is a replication, and a
disagreement between them is reported rather than pooled away.

Where no documented held-out split exists, results are labelled in-distribution and the
paper makes no generalization claim.

**That clause is in force for every dataset except VCC.** The splits behind the model
card's numbers are not published, and the Nadig/Replogle one is not reconstructible
even in principle, because its test partition is defined partly by the VCC and Norman
test sets (deviations §26; the search is recorded in `docs/SPLITS.md`). This costs the
primary analysis nothing: the LDS regresses per-perturbation accuracy on literature
depth, so it needs coverage across the depth axis, not unseen perturbations. It does
mean no generalization claim is made anywhere in the paper on the strength of these
datasets, and that any comparison to a card number is labelled a reconstruction rather
than a reproduction.

For the same reason the **genome-wide** K562 screen is the primary, not the
essential-gene subset used by Arc's PIE benchmark. Essential genes are well-studied
close to by construction, so restricting to them would remove the thin end of the
depth axis, which is the end the slope is measured on. The essential screen is kept
on disk for reproduction attempts only.

---

## 8. Comparison models (frozen)

Measured on identical splits and metrics:

1. Mean-shift baseline (slope ≈ flat by construction; sanity anchor).
2. Closed-form linear operator on control-cell coexpression features (no corpus).
3. STRING-embedding linear model (**key comparison**).
4. Curated-knowledge feature baseline (multi-source features + ridge).
5. One additional scFM with a perturbation head (scGPT or Arc State).

Models 2–4 share one ridge estimator and differ only in features, so slope differences
are attributable to the knowledge source rather than the fitting procedure. Each model's
**feature-missing rate** is reported alongside its slope, because a knowledge source with
no row for thin genes degrades for a reason that is not about modelling.

---

## 9. What would falsify the headline claim

- Arm 7 collapsing (→ formatting confound, not a knowledge channel).
- Adjusted regression and matched-bin analysis disagreeing in direction (→ both reported,
  no single headline).
- The mean-shift baseline itself showing a steep slope (→ the apparent effect is a
  property of the data, not the model).
- Scrubbing leakage high enough that arm 3 still identifies most genes (→ arm 3 is
  uninterpretable and is dropped from the headline).

---

## 10. Seeds and provenance

All seeds are fixed at `20260101` unless a module documents otherwise, and are recorded
in every output file alongside the config hash, git SHA and model revision. No notebook
is the source of truth for any number in the paper.
