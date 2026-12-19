# Evaluation splits: what is published, and what is not

**Short answer: the splits behind the model card's numbers are not published, and
for the Nadig/Replogle rows they are not reconstructible even in principle.**

This document records the search, so it is not repeated, and fixes what the project
does instead. Written 2026-12-18.

---

## 1. The authoritative source

The model card links a 92-page technical report, *Predicting Transcriptional
Responses to Diverse Perturbations with CellGemma*:

- <https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf>
- 18,031,525 bytes, sha256 `2f2e085527f7a0a925aa0cc0222b9aecd1cfa3628cf0afda2b332fe3b2c801ff`

It is not in the Hugging Face snapshot and is not linked from the model card's
README; it is linked from Google Cloud's CellGemma page. It is too large for most
URL-fetching tools (>10 MB), which is why the first two attempts to reach it failed.

**Section M.2.3, "Holdout Splits & Generalization Regimes", is the definition.** It
specifies seven regimes and 32 settings. Two matter here:

> **4. Unseen Perturbations:** individual small molecules, CRISPR knockdowns, or
> cytokines are withheld to test prediction on novel chemical structures or genetic
> targets

> **6. Combinatorial Multi-Target Perturbations:** multi-gene CRISPR activations and
> multi-drug combinations are evaluated across three difficulty tiers: both targets
> seen individually during training, one target seen, or both targets unseen

So the taxonomy is unambiguous, and it confirms the reading this project had already
assumed: "Both Genes Seen" means a held-out **double** perturbation whose two genes
were each seen as singles in training.

**What the report does not contain is any split file, seed, or construction
procedure.** The Code availability statement is explicit about the scope of the
release:

> The inference code, trained CellGemma model weights, extended gene-native
> tokenizer [...] and pretrained expression reconstruction decoders [...] will be
> publicly released under the Apache 2.0 License on Hugging Face

Inference code, weights, tokenizer, decoders. No training code, no evaluation code,
no splits. The snapshot already on disk is the complete public release.

---

## 2. Why the Nadig/Replogle split cannot be reconstructed

This is the substantive finding, and it is stronger than "the file is missing".

Section M.2.3's *Cross-Dataset Holdout Harmonization* explains that a single
multi-task model is co-trained across all ten datasets, so the splits were
deliberately entangled to stop test entities leaking between screens:

> All single-gene or combinatorial test targets from Virtual Cell Challenge or
> Norman Combinatorial CRISPRa, plus the held-out Nadig & Replogle Perturb-seq
> knockdown pool, are quarantined into the test partition across all four Nadig &
> Replogle Perturb-seq cell lines

The Nadig/Replogle test partition is therefore **defined partly by the VCC and Norman
test sets**. Reproducing "Nadig/Replogle K562 | Unseen Perturbation" would require
the VCC split, the Norman split, and the unpublished held-out knockdown pool. The
first is public; the second is described as fixed but never located (§3); the third
is published nowhere. The number 0.45 ± 0.02 is not reachable from public artifacts.

The report also gives one checkable size fingerprint, and it does not fit:

> these three symbols appear in zero conditions of the Norman Combinatorial CRISPRa
> both-genes-unseen or Nadig & Replogle Perturb-seq test splits and in only 4 of 89
> conditions in Norman Combinatorial CRISPRa one-gene-seen

Norman has **131 distinct doubles** (§4). Under any gene-level random split, the
expected number of doubles with exactly one gene held out peaks at 2p(1−p)·131 =
32.8 at p = 0.5; 89 is unreachable. So "conditions" counts something other than
distinct double perturbations — most likely post-QC pseudobulk conditions, since the
report pseudobulks Norman at k = 3 with a Wilcoxon ≥ 4.2 filter (Table M.4). Either
way the figure cannot be mapped onto a perturbation-level split, which is further
evidence the split is not recoverable from the report.

---

## 3. What exists instead

### Norman — GEARS, generated not published

The three-tier taxonomy is GEARS'. The report calls the Norman split "fixed" and
treats it as an external anchor, but GEARS does not ship a split file: it
**generates** one from a seed at runtime and caches it locally.

From `gears/pertdata.py` (`snap-stanford/GEARS`, master):

- `split_file = self.dataset_name + '_' + split + '_' + str(seed) + '_' + str(train_gene_set_size) + '.pkl'`
- defaults: `split='simulation'`, `seed=1`, `train_gene_set_size=0.75`, `combo_seen2_train_frac=0.75`
- `DataSplitter.split_data` begins `np.random.seed(seed=seed)`; the test genes come
  from `np.random.choice(...)`
- the only downloads are the Norman zip and two gene-graph pickles — no split

Two further traps, both recorded because they bite anyone reconstructing:

1. In the standalone `combo_seen2` mode there is **no gene-level filter at all** —
   it is `np.random.choice(combo_perts, ...)`, a plain random sample of doubles. The
   "both genes seen" meaning holds only in `simulation` mode, where combo_seen2 is a
   subgroup. The name is not self-enforcing.
2. The cache key includes `train_gene_set_size` but not
   `combo_single_split_test_set_fraction`, `combo_seen2_train_frac` or `val_size`.
   Changing those silently reuses a stale split.

Because the split comes from the NumPy RNG under a given seed, reproducing it also
depends on the NumPy version. There is no published fixed Norman split to fetch.

### Nadig/Replogle — PIE, canonical but a different benchmark

Arc Institute's **PIE** publishes canonical, versioned, commit-pinned splits for
exactly the four cell lines the card reports, with exactly the setting name
`unseen_pert`:

- `arcinstitute/PIE_splits`, revision `02c9ca5806b09c74e9d18107b35664a0ea407111`
- `replogle_wdataset/unseen_pert/<line>/{train,val,test}.json`
- each file maps `<dataset>.<context>` to a list of perturbations

These are **not** the card's splits, and the structure does not line up:

- A PIE fold is named by the **held-out cell line** and trains on the other three.
  In the `k562` fold, `unseen_pert/test.json` contains hepg2, jurkat and rpe1 — not
  K562. K562 rows with unseen perturbations appear instead inside the other folds
  (387 of them in the `hepg2` fold). The card reports one number per cell line; PIE
  has four folds × three settings.
- PIE is built on the **essential-gene** screens: 1,314 perturbed genes in K562, not
  the 9,823 of the genome-wide screen.
- PIE was published 2026-10, and nothing ties it to Google's evaluation.

PIE has **no Norman dataset at all**, so it cannot supply that side.

### Checked and ruled out

- The model card README: benchmark table only, no split definitions.
- Google Cloud's CellGemma docs: names "32 held-out generalization splits", defines
  none, links no evaluation code.
- The HF snapshot: inference assets only, consistent with the Code availability
  statement.

---

## 4. Norman inventory, measured here

Parsed from `GSE133344_filtered_cell_identities.csv.gz`:

| Quantity | Value |
|---|---|
| Distinct single perturbations | 105 |
| Distinct double perturbations | 131 |
| Distinct genes appearing in doubles | 73 |
| …of those, also assayed as a single | **73 (all of them)** |
| Control cells | 11,855 |

`guide_identity` is `<A>_<B>__<A>_<B>` — the pair repeated, each slot either a gene
symbol or `NegCtrlN`. **630 cells have two halves that differ** and need an explicit
rule before they are counted.

Two consequences:

1. Every gene in a double is also a single, so under any split that trains on all
   105 genes, all 131 doubles are "both genes seen". The tiers exist only because
   genes are withheld.
2. **All three Norman rows on the card are combination tiers.** The card reports no
   single-perturbation Norman number. Reproducing any Norman figure therefore
   requires the combination prompt format, which is still unverified (deviations
   §8) — it is not unlocked by having the data.

---

## 5. What this project does instead

§7 of the preregistration already anticipated this case:

> Where no documented held-out split exists, results are labelled in-distribution
> and the paper makes no generalization claim.

That clause is now **in force for every dataset**, which §7 has been amended to
state. It is less costly than it sounds, because the LDS does not need a held-out
split. The LDS regresses per-perturbation accuracy on literature depth; it needs
*coverage across the depth axis*, not unseen perturbations. Generalization framing
belongs to the card's numbers, not to the slope.

Three consequences follow, and they are not optional:

1. **The genome-wide K562 screen stays the primary**, not PIE's essential subset.
   Essential genes are well-studied almost by construction, so scoring on PIE's
   1,314 would amputate the thin end of the depth axis — the end the whole
   measurement lives on. The essential file is on disk as well
   (`K562_essential_normalized_bulk_01.h5ad`, 79,766,954 bytes, md5
   `30496767641cd2e660ee6ecb5baee132`) for the reproduction attempt only.
2. **Any absolute comparison to a card number is labelled a reconstruction**, never
   a reproduction, wherever it appears.
3. **Norman moves behind the combination-format gate.** It was already secondary
   (§7); it is now blocked on an unverified prompt format rather than on data.

Gate 1 as written — "two model-card Pearson Δ values reproduced to stated
tolerance" — targets numbers whose splits are unpublished and, for Nadig/Replogle,
unreconstructible. It could not pass as specified.

**Decided 2026-12-18: restated as format and pipeline integrity**, in two halves
(preregistration §0.1, deviations §27). Gate 1a checks on CPU that every prompt field
except the description is byte-identical across arms, parsed structurally against the
real corpus — it passes, over 200 genes and every arm that can be built. Gate 1b checks
three ordering invariants on the frozen split and needs a GPU: the stock arm beats the
mean-shift baseline with a bootstrap interval excluding zero, it stays below the
empirical upper bound, and the anonymised arm does not fall below the baseline, since
the baseline is supplied verbatim in every prompt. The card's two values are still
reported alongside, labelled a reconstruction, and gate nothing.

A further mismatch, independent of the splits: the report builds its own k = 3
micro-pseudobulks from raw counts with OT-matched controls (§M.2.2, Table M.4),
whereas this project uses the published `*_normalized_bulk` pseudobulks. Even with
the right split, the aggregation differs.

---

## 6. Two findings worth more than the splits

Both come from the report and both bear directly on the hypothesis.

**WikiCrow is a pretraining corpus.** The report lists it among the pretraining
sources: "an auxiliary knowledge base of literature-derived functional gene summaries
for protein-coding genes [...] providing textual context on gene function, biological
pathways, and disease associations." The model was pretrained on literature-derived
gene summaries. That makes WikiCrow presence and length the most mechanistically
direct literature-depth axis available, not the nice-to-have it was ranked as — and
it was the one axis still missing from the strata table.

*Acted on 2026-12-18:* the corpus turned out to be public after all (the registry's
"240-article preview" note was wrong), and axis 5 is now computed from the 2024
`wikicrow2` release. The report also quantifies the weight — WikiCrow is **10% of the
pretraining mixture**. `prereg/deviations.md` §28 records the release choice, which
very nearly determines the axis, and the two traps in the data.

**Alias resolution was the authors' own rule.** Preregistration §4.1a resolves
symbols through HGNC before intersecting gene sets. The report's preprocessing does
the same thing: features are standardised against "a curated protein-coding gene
vocabulary containing G = 19,881 canonical HGNC gene symbols", with "Ensembl
identifiers and alias gene symbols [...] mapped to uppercase HGNC symbols". The
19,881-symbol vocabulary is also close to this project's 19,301-gene protein-coding
universe, so §4.1a matches the model's own coordinate system rather than merely
being defensible.

---

## 7. Reproducing this search

```bash
curl -L -o cellgemma-report.pdf \
  https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf
# sha256 2f2e085527f7a0a925aa0cc0222b9aecd1cfa3628cf0afda2b332fe3b2c801ff
```

PIE splits, pinned:

```bash
curl -L -o test.json \
  "https://huggingface.co/datasets/arcinstitute/PIE_splits/resolve/02c9ca5806b09c74e9d18107b35664a0ea407111/replogle_wdataset/unseen_pert/k562/test.json"
# sha256 5805fbee43c3c60239f80dfdfc9ebd5dbe0011b672f18575d927060027c3525e
```

| File fetched | sha256 |
|---|---|
| `unseen_pert/k562/train.json` | `6143b4d1bdc30f09a323a5af944fe9049c77c724909fb20fdde0039b7faeddfb` |
| `unseen_pert/k562/val.json` | `bde657c9750f0d4ac1fa4826510147834fbc2161f6cfbd11f59c97479d90621a` |
| `unseen_pert/k562/test.json` | `5805fbee43c3c60239f80dfdfc9ebd5dbe0011b672f18575d927060027c3525e` |
| `unseen_pert/hepg2/test.json` | `683d28c9da80dff9a303f92d8115b45578a3a3b4dc82dac68902ae034f8d3cca` |
| `unseen_ctx/k562/test.json` | `e5aedaeb92860b7d3082c82470218f5b8787f524eebfd2987e301e4da96ed850` |
