# Deviations from PROJECT_SPEC.md

Every departure from the spec as written, with a reason and a date. Entries added before
the preregistration freeze are design clarifications; entries added after the freeze are
protocol deviations and are flagged as such.

All entries below are **pre-freeze**: they arose while building the harness, from
reading the `google/cellgemma-e4b` model card, and before any evaluation was run.

---

## 1. The arms manipulate one prompt field, not two

**Date:** 2026-12-15
**Spec reference:** §3, the arm table's "Symbol token" and "Knowledge sentence" columns.

The spec tabulates each arm as an independent pair of fields. The reference
implementation has no such pair. For a genetic perturbation the description is the
single string `Gene knockdown: <kg sentence>`, and the gene symbol appears *inside* that
sentence rather than in a field of its own.

The nine arms are therefore implemented as nine constructions of that one field
(`litdepth.prompts.arms`), preserving each arm's stated intent. In particular:

- arm 5a ("correct symbol, wrong sentence") = the partner's sentence with the partner's
  identity replaced by **our** symbol;
- arm 5b ("wrong symbol, correct sentence") = our sentence with our identity replaced by
  the **partner's** symbol.

**Why this is conservative:** it removes a degree of freedom rather than adding one.
There was never a separable symbol field to manipulate, so the original two-column
reading was not implementable at all.

---

## 2. "Log literature depth" vs "year of first annotation"

**Date:** 2026-12-15
**Spec reference:** §4.1 (primary axis = annotation year) vs §6.3 (regressor =
`log_literature_depth`).

A year is not a log-scaled quantity, so these two cannot be the same column. Rather than
silently reconciling them, the strata table emits both — `depth_year` and
`log_pub_count` — and the regression standardises whichever the config names as primary,
so slopes are reported per SD of depth and are comparable across axes.

The preregistration names `depth_year` as primary (§3.1) and reports `log_pub_count` as
the secondary axis, matching §4.1's stated intent.

---

## 3. `(1 | dataset)` with three datasets

**Date:** 2026-12-15
**Spec reference:** §6.3.

The spec specifies a random intercept for dataset, but the study has three datasets. A
variance component estimated from three levels is badly determined and frequently
collapses to a boundary estimate of zero, which then understates standard errors on
everything varying between datasets.

`dataset` therefore enters as **fixed** effects by default. The spec-literal random-effect
fit is implemented (`dataset_effect="random"`) and is reported alongside, so the choice
is visible rather than assumed.

---

## 4. The decoder *does* have a side channel — but it carries no gene identity

**Date:** 2026-12-15
**Spec reference:** §1.2 ("if the decoder takes any side-channel gene identity, the design
must be revised"), §8 Phase 0, §12 (redesign trigger).

The spec's Phase 0 check asks whether the `ExpressionDecoder` "receives only the ranked
gene list and no side-channel gene identity". As documented on the model card, the answer
is **not** a simple yes:

- The decoder receives, per listed gene, a feature row
  `[is_up, rank, len(up), len(down)] + task_one_hot` (12 dims) — derived purely from the
  language model's output; **and**
- `control_expression`, the per-gene value of `max(0, control_expr + mean_delta_global)`
  — a genuine side channel from the control cell and the dataset-wide mean shift.

Crucially, **perturbed-gene identity is not an input**. The gene index is used only to
place outputs and read baseline values.

**Design implication: the prompt-surgery design holds without revision**, conditional on
one load-bearing requirement — `control_expression` must be byte-identical across arms
for a given cell. That requirement is now *enforced*, not merely intended:
`litdepth.eval.runner.ArmSweep` fingerprints the context fields per cell and aborts if any
arm perturbs them, and `CellGemmaPredictor` records the baseline fingerprint on every
prediction.

The redesign trigger in §12 is therefore **not** fired. Recorded in machine-readable form
by `litdepth.models.audit_decoder_inputs()`.

---

## 5. Arm 4 uses one fixed placeholder for every gene

**Date:** 2026-12-15
**Spec reference:** §3 arm 4 ("arbitrary token (`GENE_A7`)"), §3.1 (placeholder
sensitivity).

An early implementation assigned each gene a placeholder drawn deterministically from a
pool of five tokens. That is wrong: a per-gene token carries roughly two bits about which
gene is being perturbed, which is exactly the information arm 4 exists to remove.

Arm 4 (and arm 6) now use a **single** fixed token for every gene. Placeholder
sensitivity is assessed by re-running the affected arms end to end with a different token,
not by varying the token within a run.

---

## 6. Pearson Δ aggregation is not defined by the model card

**Date:** 2026-12-15
**Spec reference:** §6.1 ("computed exactly as the model card computes it").

The model card reports "Pearson Δ" without stating whether the correlation is computed
per perturbation and then averaged, or pooled across all (perturbation, gene) pairs. The
two give materially different numbers.

Both are implemented. The default is per-perturbation averaging, which is consistent with
the card's ± spread being computed across perturbations. **Phase 0 pins the choice
empirically**: whichever reproduces the card's values is adopted, and the decision is
recorded here before Phase 3 begins. Neither is selected after seeing arm results.

---

## 7. Generation is stochastic, which the compute budget did not account for

**Date:** 2026-12-15
**Spec reference:** §10 (budget of ~1 generation per perturbation × cell × arm).

The model card's reference settings are `do_sample=True, temperature=0.7`. A single
generation is therefore a **draw**, not a prediction, and arm differences smaller than the
sampling spread are not measurable at one sample per cell.

`CellGemmaConfig.n_samples` exists for this, and the Phase 2 pilot measures the
per-generation spread and converts it to a variance-inflation factor
(`litdepth.stats.power.sampling_variance_inflation`). The spec's budget estimate should be
read as a lower bound; the pilot decides the multiplier.

Per §10's own guidance, spend extra budget on more perturbations rather than more cells —
but `n_samples` is not the same trade-off and must be set from the measured spread.

---

## 8. The combinatorial-perturbation separator is unverified

**Date:** 2026-12-15
**Spec reference:** §5 (Norman doubles bonus analysis).

The model card states that a combinatorial knockdown is given as "two `Gene knockdown:`
entries in a row" but does not specify the separator between them. The builder defaults to
a single newline and **flags every combo-perturbation arm with an explicit note**. No
Norman doubles result should be trusted until the separator is confirmed against reference
inference at Phase 0.

---

## 9. Scrubbing: common-word aliases

**Date:** 2026-12-15
**Spec reference:** §3.1 (scrub symbol, aliases, previous symbols and protein name,
case-insensitively).

Many HGNC aliases are ordinary English words (`SET`, `MAX`, `REST`, `CAT`, `IMPACT`,
`CAMP`). Scrubbing those case-insensitively mangles unrelated clauses and would turn arm 3
into a nonsense-text arm rather than a no-identity arm — which would confound it with arm
8, the scramble control.

Such aliases are therefore scrubbed only where they appear in symbol case (all-caps), and
every skipped occurrence is recorded on the scrub result so the rate is reportable. The
**official symbol itself is always scrubbed case-insensitively**, even when it is a common
word, because it is the thing arm 3 exists to remove.

---

## 10. Spelled-out items the spec left to implementation

**Date:** 2026-12-15

- **Date-censored publication counts** (§4.1 axis 2) require a PMID → year map, which
  `gene2pubmed` does not carry. `publication_counts` raises rather than silently returning
  uncensored counts, which would quietly invalidate the temporal analysis.
- **GO slim** (§3.1 pairing constraint) — no official slim file is assumed; a pragmatic
  per-gene coarse category is derived from GOA and used *only* to require that two paired
  genes differ. An official `goslim_generic` mapping should replace it when available.
- **Dropped arms** — a perturbation lacking a paraphrase, a pairing partner or a sentence
  is dropped from the affected arm only, and all arm contrasts are computed on the
  intersection of perturbations present in every arm compared
  (`paired_bootstrap(require_complete=True)`).

---

## 11. Decoders are per cell line; there is no `nadig/replogle` decoder

**Date:** 2026-12-15

**Reason:** verified against the live `google/cellgemma-e4b` file tree. The snapshot's
`decoders/` directory holds 13 entries — `dong`, `emeraldbay`, `hepg2`, `jurkat`,
`k562`, `l1000`, `norman`, `parse`, `rpe1`, `sciplex`, `tahoe`, `tisch`, `vcc` — and
none named `nadig/replogle`. The Nadig & Replogle Perturb-seq group that the model card
reports as one benchmark row is **four decoders, one per cell line**.

**Change:** `DATASET_DECODERS` keys are now cell-line-qualified (`replogle_k562`,
`replogle_rpe1`, …), `DECODER_NAMES` records the 13 that exist, and
`decoder_for_dataset()` refuses a bare screen name such as `"replogle"` rather than
defaulting to one of its cell lines. The frozen dataset table (preregistration §7) now
lists K562 and RPE1 as two datasets with two decoders and two runs. The headline curve
is K562, matching the Phase 0 reproduction target; RPE1 becomes a replication of the
primary rather than part of it.

**Consequence for the design:** this *adds* a replication the spec did not plan for, and
it removes a pooling step that would have been wrong. Pooling K562 and RPE1 under one
decoder would have scored one cell line's perturbations against the other's mean shift —
a silent domain error producing plausible numbers, which is the failure
`PerturbationDataset.check_decoder()` exists to catch. A K562-vs-RPE1 disagreement in the
LDS is now reportable rather than averaged away.

---

## 12. The preamble is recoverable after all

**Date:** 2026-12-15

**Reason:** the full preamble is present in the model card's "Getting Started" code
block as a `PREAMBLE = ( ... )` assignment — a parenthesised implicit concatenation of
five string literals. At design time only its first and last fragments were in hand, and
this project was built to refuse to guess the middle (standing rule #3).

**Change:** none to the design; this *unblocks* Phase 0 capture step 1. The preamble is
obtained by downloading the snapshot (Apache 2.0, ungated, 15.6 GB) and letting
`load_preamble()` read `README.md`. `docs/PHASE0.md` now says so.

**A bug this exposed, and why it mattered:** `extract_preamble_from_text` matched a
single quoted string, so against the real parenthesised form it fell through to a
fragment-span search and returned the text between the recorded prefix and suffix —
which includes the source syntax joining the five literals (closing quote, newline,
indentation, opening quote). That string **starts with the recorded prefix and ends with
the recorded suffix**, so it passed every check this module makes while being wrong in
the middle: precisely the silent format mismatch standing rule #3 exists to prevent, and
the worst possible failure mode, since a corrupted preamble would have confounded all
nine arms identically and invisibly. The extractor now parses the assignment with `ast`
(handling implicit concatenation, triple quotes and explicit `+`), and the prose-span
fallback refuses any span containing a double quote, a newline or a brace, returning
`None` so the run stops instead of proceeding on a plausible-looking wrong string.

---

## 13. The first commit was missing a source package (`.gitignore` depth matching)

**Date:** 2026-12-15

**Reason:** `.gitignore` carried `data/` to keep downloaded datasets out of the
repository. A gitignore pattern without a leading slash matches a directory of that name
at **any depth**, so it also matched `src/litdepth/data/` and excluded that source
package from commit `2aebb2b`. Nothing failed locally, because the files were on disk and
the whole suite passed against them; the *pushed* tree simply could not
`import litdepth.data`, which `cli.py` and the synthetic-data path both require.

**Two silent consequences, not one.** `ruff` also honours `.gitignore`, so
`src/litdepth/data/datasets.py` was never linted or formatted either — `make lint`
reported clean while skipping the file entirely. Four lint findings surfaced the moment
it became visible.

**Change:** every rule naming a top-level directory is now anchored (`/data/`,
`/weights/`, `/runs/`, `/cache/`, `/build/`, `/dist/`, `/htmlcov/`), and
`tests/test_packaging.py` asserts that no file under `src/` is gitignored and that every
source file on disk is tracked by git.

**Why a test and not just a fix:** no test that imports the package can catch this,
because the working tree is correct when it is broken. The only check that catches it
asks git what it is tracking, so that is what the test does. The same class of bug
would otherwise recur with any future unanchored ignore rule.

---

## 14. The analysis universe is protein-coding genes, and it is config-level

**Date:** 2026-12-16

**Reason:** the first real strata build covered all 45,633 approved HGNC entries, and
the Phase 1 sanity check reported the primary axis covering only 36.1% of genes — below
its 50% floor, so the build failed its own gate. The coverage figure was the artifact,
not the axis: 26,332 of those rows are pseudogenes and non-coding RNAs, which can carry
neither an experimental GO annotation nor a STRING edge, and are not candidates for
perturbation in any of the screens in §7. Restricted to protein-coding genes the same
axis covers **85.0%**, publication count covers 99.6%, and STRING degree 81.0%.

**Change:** `strata.protein_coding_only` (default `true`) in `configs/base.yaml`. The
CLI `--protein-coding-only` flag is retained as an override that can only narrow the
universe further.

**Why config and not the existing flag:** the universe determines every coverage figure
and the denominator of every stratum, so it belongs in the config hash and therefore in
the provenance of the published table. As a bare CLI flag it was invisible to
`Provenance.capture` — two runs with different universes would have been recorded under
the same config hash.

---

## 15. `literature_depth` was emitted thin-upward, inverting the sign of the LDS

**Date:** 2026-12-16

**Reason:** `build_strata_table` assigned `literature_depth = df[primary_axis]`
unchanged. The candidate axes do not share a direction: `depth_year` and `tdl_rank`
increase as a gene gets **thinner** (a later first annotation; `Tclin`=0 … `Tdark`=3),
while `log_pub_count`, `kg_sentence_chars` and `string_degree` increase as it gets
**deeper**. With the preregistered primary axis (`depth_year`), `literature_depth` ran
thin-upward, so the headline metric would have carried the wrong sign: §1.1 defines a
steep **positive** LDS as the signature of a literature retriever, and this would have
reported one as negative.

**It was not confined to the sign.** The two statistics modules default to
`depth_column="log_pub_count"` (deep-upward) while `cli.py cmd_analyze` defaulted to
`--depth-column depth_year` (thin-upward) — the same quantity entering the two analyses
of §4.3 with opposite polarity. `matched_bins` takes the **top** quantile as the
literature-rich stratum, so under `depth_year` it would have compared the thinnest
quartile against the richest with the labels exchanged, and the "rich minus thin"
contrast would have come out backwards while every diagnostic still looked healthy.

**Change:** `DEPTH_AXIS_ORIENTATION` records a sign per axis; `literature_depth` is now
always emitted deep-upward, with the orientation stored in the table, in `df.attrs` and
in the Phase 1 report. An axis with no recorded orientation is refused rather than
assumed. `cmd_analyze` now defaults to `--depth-column literature_depth`, and the demo
emits the oriented column so it rehearses the real shape.

**Why the existing test did not catch it:** `test_literature_depth_mirrors_the_primary_axis`
asserted `literature_depth == 1999` for a gene first annotated in 1999 — a statement
about the column having been *copied*, which an inverted copy satisfies just as well.
It now asserts `== -1999`, and `TestDepthAxisOrientation` states the invariant directly
for each candidate primary axis: a deeper gene scores higher.

**Note on magnitude:** a sign flip is an affine transform, so no fitted slope magnitude,
standard error or p-value from the preregistered model changes — only the sign. No
results existed at the time of this fix.

---

## 16. `depth_year` is a curation date, not a discovery date (axis 1 caveat)

**Date:** 2026-12-16

**Reason:** verifying axis 1 against the downloaded GOA release, `TP53` has a first
experimental annotation year of **2004**, `MYC` 2004, `EGFR` 2005 and `KRAS` 2011 — all
characterised in the early 1980s. The GAF `Date` column records when the annotation was
entered or last revised, not when the underlying experiment was published: the release
contains **no annotation dated before 2000**, because GO itself did not exist, and shows
bulk-curation spikes (55,511 annotations dated 2013).

**This is faithful to the spec, and the axis is still usable.** §4.1 asks for the year of
first experimental GO annotation, which is what is computed. The ordering it produces is
sound: median publication count falls monotonically across the axis (156 → 152 → 85 → 54
→ 43 → 23 for 2000-04 … 2026), and it ranks `TP53` inside the deepest 6%. It is an
**ordinal** measure of literature depth, and the preregistered model standardises it.

**Two limits now on the record, both affecting the published table:**

1. *Left-censoring.* Everything established before 2000 is compressed into 2000-2004
   (5.6% of genes), so the axis cannot resolve depth within the literature-rich tail.
2. *Re-dating contamination at the recent end.* 2,157 genes (11%) carry a first
   annotation dated 2026. The bucket's median is 23 publications, so most are genuinely
   thin — but its tail includes `RETN` (1,157 publications), `MOG` (858) and `HLA-DQA1`
   (838), well-studied genes whose annotation records appear to have been refreshed.
   These enter the regression as maximally literature-thin, at the end of the axis where
   a slope takes its leverage.

**No change to the preregistered primary axis.** Changing it after seeing the data is
exactly what §0 rule 1 forbids, and `log_pub_count` (99.6% coverage, independent source)
is already a covariate and the default `depth_column` of both statistics modules, so the
cross-check of §4.3 covers this. Recorded here so the limitation is published with the
table rather than discovered in review.

**Open question for the researcher:** whether to add a sensitivity analysis excluding
genes whose two depth axes disagree sharply (recent `depth_year`, high `pub_count`).
This would need to be preregistered before any model is run, not added afterwards.

---

## 17. Two 0% coverage figures that meant different things, and one 100% that was false

**Date:** 2026-12-16

Both found while reading the first real Phase 1 report rather than from a failing test.

**17a. A missing source and a parse failure both read as 0% coverage.** `make strata`
exited non-zero on `tdl_rank` at 0% — correct in form but wrong in substance: Pharos is a
known manual download (§6 of `DATA.md`), not a defect in the table. Treating the two
alike makes the Phase 1 gate fail on a documented gap, which trains the reader to ignore
it, and it is the gate that is supposed to catch a genuinely broken axis. The spec
already draws this distinction for WikiCrow ("reported as unavailable, never imputed").

*Change:* `sanity_check_strata` takes `loaded_axes`; an axis whose source was never read
is recorded in `report.unavailable` and does not warn, while an axis that **was** read and
is still empty warns explicitly as a parse failure. `SanityReport.ok` keeps its meaning
(nothing is broken) and a new `complete` property says whether anything is missing. The
default remains conservative: with no `loaded_axes`, every axis counts as loaded.

**17b. `kg_sentence_chars` reported 100% coverage; the true figure is 98.9%.** The column
was built as `len(kg_sentences.get(symbol, ""))`, so a gene with no description got `0` —
a number, so `notna()` was true and coverage read as complete. 213 protein-coding genes
have no entry in the model's own `kg_sentences.json` (19,088 of 19,301 covered).

Those 213 genes are the sharpest test case in the project: axis 4 *is* description
availability, and arm 2 (description removed) is only distinguishable from the status quo
for genes that have one. The metric was concealing exactly the subgroup the experiment
turns on.

It also reached the model. `CuratedFeatureModel` mean-imputes missing features and raises
an accompanying indicator column so that "no data" stays a distinguishable state — a `0`
defeats that, entering as a genuine zero-length description with no flag.

*Change:* `kg_sentence_chars` is `NaN` where the gene has no entry, and `0` only for an
entry that is present and empty — a distinction the tests now state from both sides.
`has_kg_sentence` continues to carry availability.

---

## 18. TDL comes from a pinned TCRD file, not the live Pharos API

**Date:** 2026-12-16

**Reason:** TDL is the headline stratum (§4.1 axis 3) and was the last axis missing. Four
routes were tried; the one chosen is the only one that is both complete and pinnable.

| Route | Outcome |
|-------|---------|
| `pharos.nih.gov/targets` batch download | 403 to automated clients. In a real browser the page loads, but its only download link points at the TCRD dump below. |
| `unmtid-dbs.net/.../latest.sql.gz` | 7.95 GB of MySQL for one column, and it *is* v6.13.4 — the same release as the file actually used. |
| `pharos-api.ncats.io/graphql` | Serves current TDL, but a page at a time, with no release identifier and nothing to checksum. Its record layer is frequently unavailable. |
| **`PharosTCRD_UniProt_Mapping.tsv`** | **Chosen.** 398 kB, one HTTP GET, all 20,412 targets. |

**Change:** `pharos_tdl_uniprot` is a normal registry source, fetched and SHA-256'd by the
ordinary fetcher. `scripts/fetch_pharos.py` joins it to HGNC symbols via `uniprot_ids`
and writes `pharos_targets.tsv`. `make fetch-pharos` does both.

**How the live API fails is the reason not to use it.** It returns **HTTP 200 with
`"targets": null` and no `errors` key** when its record layer is down — Pharos's own UI
crashes on this ("You provided 'null' where a stream was expected"). A pager that reads
null as end-of-results writes a short table that looks complete. This is not
hypothetical: the first attempt here died after 400 records, and because Pharos returns
rows in TDL order, those 400 were **98% Tdark**. Silently substituting that for the
headline stratum would have produced a literature-depth axis that was almost entirely
one level, in the direction the project is specifically testing. The committed script
retries nulls and refuses to write a partial table.

**The cost of pinning, stated plainly.** The file is TCRD v6.13.4, release date
2022-09-08. Its per-level totals differ from the live Pharos facets read on 2026-12-16:

| Level | Pinned file | Live Pharos | Δ |
|-------|------------|-------------|---|
| Tclin | 704 | 704 | 0 |
| Tchem | 1,971 | 1,904 | +67 |
| Tbio | 12,058 | 12,303 | −245 |
| Tdark | 5,679 | 5,501 | +178 |
| **Total** | **20,412** | **20,412** | **0** |

The totals agree exactly and the drift runs the expected way — genes leave `Tdark` as
they are characterised. A 2022 snapshot is **arguably the better choice** here regardless
of pinning: TDL is being used as a proxy for how well studied a gene was, and a snapshot
nearer the model's training data is a better proxy than one taken afterwards. The
pretraining cutoff is not published (§3.3), so this is not a claim, only a reason the
staleness is not a defect. Anyone wanting current TDL can re-run against the API and
record the deviation.

**Result:** the strata table is **complete for the first time** — five of five axes, no
warnings, nothing unavailable. TDL covers 98.5% of protein-coding genes and yields 4,452
`Tdark` genes. Median publication count falls monotonically across the levels (Tclin 238,
Tchem 162, Tbio 71, Tdark 14), `EGFR` and `KRAS` resolve to `Tclin`, and `TP53` to
`Tchem` — correct, it is a famously undrugged target.

---

## 19. DepMap essentiality: a pinned release, and a confounder that was never loaded

**Date:** 2026-12-16

### 19a. The source

`depmap.org/portal` serves a **bot-verification interstitial** to automated clients, and
its file links are issued per release behind a picker, so it has no URL to record — which
is why both DepMap entries were marked manual. DepMap also publishes every release on
figshare+ with a DOI, and those per-file URLs are stable and hashable.

Both files now come from **DepMap 24Q2 Public**, figshare+ article 25880521,
`doi:10.25452/figshare.plus.25880521.v1`, published 2024-05-23 — the release this
registry already named as the example. They are a matched pair from one article, which
is what "do not mix releases" requires, and the fetcher hashes both into the manifest.

### 19b. The gene-effect confounder was emitted for every gene and populated for none

Found while wiring the above, not by a failing test.

`StrataInputs.gene_effect` existed. `gene_effect_scores()` existed, streamed the matrix
row-wise, and had its own passing tests. The `gene_effect` column was emitted in every
strata table ever built. `CuratedFeatureModel.DEFAULT_COLUMNS` listed it as a feature.
**Nothing ever joined them up:** `_load_strata_inputs` read the common-essentials list and
never read the gene-effect matrix, so the column was null for all 19,301 genes.

This matters because §4.3 adjusts the LDS for **effect size, baseline expression and
essentiality**. With an all-null column the adjustment silently drops to two covariates,
and the headline slope would have been reported as "adjusted for essentiality" when it
was not. Essentiality is exactly the confounder most likely to be doing real work here:
essential genes are both better studied *and* easier to predict, so leaving it out biases
the slope in the direction the project exists to measure.

Nothing downstream could have caught it. A covariate of all-NaN is indistinguishable from
a covariate with no signal: `statsmodels` drops it, the fit converges, the diagnostics
look healthy. The two parsers had good unit tests; what was missing was any test that
the pipeline *consumes what is on disk*.

**Change:** `_load_strata_inputs` loads the gene-effect matrix when present, as the
cross-line mean (Phase 1 is dataset-independent; a per-cell-line score belongs to the
downstream join, and `strata.depmap_cell_lines` can narrow it). `TestStrataInputsConsume`
asserts for gene effect, common essentials and TDL that a file on disk reaches the
inputs — the class of check that was missing, not just the instance.

### 19c. What the data says

`gene_effect` covers **94.1%** of protein-coding genes (18,166). The missing 5.9% are
1,135 genes DepMap's library does not screen — `POLR2A` among them, which is absent from
the 24Q2 matrix although `POLR2B`–`POLR2F` are present. That is a gap in DepMap, not a
join failure, and it is left null rather than imputed.

The column validates against known biology: `RAN` −3.92 and `RPL13A` −1.91 (strongly
essential), an olfactory receptor at +0.06 (not essential), and **`TP53` at +0.36** —
positive, because knocking out a tumour suppressor *helps* growth. Genes on the
common-essential list average −1.04 against −0.04 for the rest.

`common_essential` is 2,004 genes, from the matched 24Q2 list.

---

## 20. `top_genes` broke ties the wrong way, and ties are most of the list

**Date:** 2026-12-18
**Spec reference:** §2 (the prompt), standing rule #3 ("verify the prompt format
empirically — a silent format mismatch invalidates everything").
**Found by:** Phase 0 gate 2, on the first contact with the downloaded snapshot.

The model card ranks the `Source:` and `Mean Global prediction:` gene lists with

```python
ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
```

an **ascending** sort, reversed. Equal values therefore come back in *descending index*
order. This repository used `np.argsort(-arr, kind="stable")` instead, with a comment
explaining that ties were "broken by gene order for determinism". Both are deterministic;
they are deterministically *different*.

That would be pedantry if ties were rare. They are the common case. Preprocessed counts
are log1p of small integers, so a real control cell from `controls_sample.json` has

| dataset | positive genes | distinct values |
|---------|---------------:|----------------:|
| k562    | 6,219          | 136             |
| tahoe   | 7,723          | 70              |

Against the k562 cell the two orderings diverge at **rank 24** and differ in **868 of the
top 1,000 positions**, and the *membership* of the top 1,000 differs too, because the tie
order decides who makes the cut. Every prompt this harness rendered would have carried a
materially different `Source:` field from the reference while looking completely healthy,
and gate 1 — reproducing the card's Pearson deltas — would have failed for a reason that
no amount of staring at the metric code would have found.

**Resolution.** `top_genes` now makes the reference's exact call. Verified against the
reference expression on all 200 shipped control cells × both fields: 400 comparisons,
zero mismatches. The test that asserted stable tie order asserted the wrong thing and has
been replaced by a differential test against the card's expression.

**Residual fragility, recorded deliberately.** `np.argsort` defaults to a non-stable
introsort, so tie order is in principle a NumPy implementation detail. Matching the
reference's call is strictly better than deliberately differing from it, but a NumPy
upgrade could in principle move it. The differential test is what would catch that.

---

## 21. `mean_delta_global.json` is a symbol-keyed mapping, not a positional array

**Date:** 2026-12-18
**Found by:** loading the real file; `DecoderSpec.load` raised `TypeError`.

`DecoderSpec.load` assumed the shipped file was an array over the gene universe and did
`np.asarray(payload, dtype=float)`. The real file is `{SYMBOL: float}` over 18,238 genes,
so the load crashed outright.

Crashing was the good outcome. The dangerous version of this bug is the one where a
positional array *is* accepted and silently aligned to the wrong gene order: the shapes
match, nothing raises, and every baseline is subtly wrong. `DecoderSpec` therefore keeps
the **mapping** and resolves it against a requested gene order through
`mean_delta_vector(genes)`, with `mean_delta_coverage(genes)` reporting what the table
does not cover. A positional array is now refused with an explanation rather than
guessed at.

---

## 22. Gene symbols are single tokens; the placeholders are not

**Date:** 2026-12-18
**Spec reference:** §3.1 (placeholder neutrality and the placeholder sensitivity
analysis).
**Found by:** Phase 0 gate 8, against the real tokenizer.

On `google/cellgemma-e4b`'s tokenizer (vocabulary 282,240), **98.9% of the 19,301
protein-coding genes in the strata table are a single token** — the ~20K gene tokens the
card describes. The placeholders are not:

| placeholder | tokens | | placeholder | tokens |
|---|---:|---|---|---:|
| `XXXX` | 1 | | `GENE_X` | 4 |
| `ENTITY_X` | 3 | | `GENE_A7` | 5 |
| `the target gene` | 3 | | `TARGET_01` | 6 |
| | | | `[MASKED_GENE]` | 7 |

So arms 3, 4 and 6 do not only remove the gene's identity: they lengthen the
perturbation field and give it an unusual subword structure. A drop in accuracy on those
arms is then consistent with two different stories — the model lost the identity, or the
prompt became structurally odd — and the arm contrast cannot separate them.

**Resolution.** `XXXX` is added to `DEFAULT_PLACEHOLDERS`, which is now four entries
spanning 1, 3, 4 and 7 tokens. The spec already requires a sensitivity analysis over
placeholders; spanning token *length* is what lets that analysis distinguish an identity
effect from a length effect. This is a pre-freeze amendment to a preregistered arm
parameter and is flagged in `prereg/preregistration.md` §2.

**A confound that is *not* present, checked because it was suspected.** If token count
tracked literature depth, the tokenizer itself would be a depth confound and the LDS
would be partly an artefact of it. It does not: across the strata table, Spearman
`n_tokens ~ literature_depth` is **−0.047** and `n_tokens ~ log_pub_count` is **−0.091**
— significant on 19,301 genes but negligible, and single-token coverage is 97.6% for
`Tdark` genes against 99.3% for the rest. Recorded because a null result that was
specifically looked for is worth more than one nobody checked.

---

## 23. Four Phase 0 gates do not need a GPU

**Date:** 2026-12-18

`docs/STATUS.md` previously listed the whole of Phase 0 as blocked on weights and a GPU.
Four gates are not: the decoder is a ~10 KB BatchNorm-plus-four-Linear MLP whose class
the model card defines in full, and the tokenizer, the model card, `controls_sample.json`
and `kg_sentences.json` are all small files in the same snapshot.

`scripts/verify_phase0_cpu.py` runs gates 2, 2b, 3, 7 and 8 and writes
`artifacts/phase0/`. All five pass at the pinned revision
`6212145e0131d3744171739ea5232afc6aaa7c76`.

What still needs the 15.6 GB of weights and a GPU is unchanged: gate 1 (reproduce two
model-card Pearson deltas), gate 4 (the side-channel audit against live decoder inputs)
and gate 5 (pin the Pearson delta aggregation). Gate 9 needs paraphrases from a
non-Gemma instruction model, which is a separate job and not a GPU question; gate 10
needs the pilot.

---

## 24. Pearson Δ has two undefined parameters, not one

**Date:** 2026-12-18
**Spec reference:** §6 (metrics); `preregistration.md` §4.1, §4.1a.
**Found by:** parsing the Replogle K562 bulk file on the day it was downloaded.

The preregistration pinned Pearson Δ's *aggregation* (per-perturbation then averaged,
versus pooled) and left the choice to whichever reproduces the model card. It said
nothing about the **gene set** the correlation runs over, because until the data was on
disk there was no reason to think the question existed.

It does. The k562 decoder's output space is 18,238 genes — `controls_sample.json`, whose
gene list is identical to the keys of `decoders/k562/mean_delta_global.json`. The
Replogle K562 genome-wide **bulk** readout measures 8,246 distinct symbols. Exact symbol
matching intersects them at 7,389; resolving the readout through HGNC aliases recovers
139 more (`AARS`→`AARS1`, `ADPRHL2`→`ADPRS`, `C11orf49`→`CSTPP1`, …) for **7,528, or
91.3% of the readout**. The remaining ~718 are mostly clone-style identifiers with no
symbol in the model's space.

Turned around, **only 40.5% of what the model predicts is measured by this file.** A
Pearson Δ over the intersection and one over the full predicted vector are different
numbers, and the card does not say which it reported.

**Resolution.** `preregistration.md` §4.1a freezes the *rule* — the intersection of
decoder output and dataset readout, both resolved through `GeneRegistry`, held identical
across arms and comparison models — and defers the *value* to Phase 0 gate 5, which now
pins two things rather than one.

**Why alias resolution is not optional.** Matching symbols literally drops 139 genes for
no reason other than HGNC having renamed them, and does it silently. Worse, the renamed
set is not a random sample: `C#orf#` identifiers are disproportionately among them, and
those are exactly the literature-thin genes the LDS is measured on. A literal join would
therefore thin out the thin end of the depth axis — a bias pointed straight at the
headline result.

---

## 25. Two file-format traps in the downloaded datasets

**Date:** 2026-12-18

Recorded because both fail quietly rather than loudly.

**Replogle's `var` uses the legacy AnnData categorical encoding.** `var/gene_name` is an
`int16` code array; the strings live in `var/__categories/gene_name`. Read through
`h5py` without following `__categories`, `gene_name` comes back as integers which
stringify into plausible-looking identifiers — producing a gene list that is the right
*length* and entirely wrong. It cost me a round trip: the first gene-space comparison
reported a 0-gene intersection, which is not a dataset property but a decoding bug. Read
it with `anndata`, or follow `__categories` explicitly.

**Norman's `cell_identities` is shorter than its barcode list.** 111,445 labelled cells
against 111,668 barcodes: **223 cells carry no guide assignment.** The join must drop
them explicitly. A left join on the barcode axis would leave 223 cells with a null
perturbation, and a downstream `fillna` or a permissive parser would quietly file them
as controls.

Also noted for the loader: Replogle's `obs` index is
`<n>_<SYMBOL>_<TSS>_<ENSG>`, where `<TSS>` is `P1`, `P2`, `P1P2` **or** one or more
comma-separated `ENST` accessions, and `<ENSG>` is sometimes the literal string `nan`.
A regex assuming the `P*` form drops about 650 of 11,258 rows.

## 26. The card's splits are unpublished, and one of them is unreconstructible

**Date:** 2026-12-18
**Status:** finding; §7's existing fallback activated, gate 1 left to the researcher

Searched for the split definitions behind the two Phase 0 reproduction targets and
established that they are not public. Full account in `docs/SPLITS.md`; the short
version is that the 92-page technical report defines the split *taxonomy* precisely
(§M.2.3, seven regimes) and publishes no split file, seed, or construction
procedure, and its Code availability statement scopes the release to inference code,
weights, tokenizer and decoders — which is exactly the snapshot already on disk.

For Nadig/Replogle this is not a missing file but an entangled definition. The
report quarantines the VCC and Norman test targets into the Nadig/Replogle test
partition across all four cell lines to stop cross-dataset leakage, so that split is
defined partly by two other datasets' test sets plus an unpublished held-out
knockdown pool. It is not reachable from public artifacts.

The nearest published substitutes were found and rejected as equivalents, not as
references: GEARS supplies Norman's three-tier taxonomy but generates its splits
from a seed at runtime rather than shipping one, and Arc's PIE publishes canonical
`unseen_pert` splits for the same four cell lines but on the essential-gene screens,
in a four-fold structure that does not map onto the card's one row per line, with no
Norman at all.

**Why this is recorded and not treated as a blocker.** §7 already provided for it:
"Where no documented held-out split exists, results are labelled in-distribution and
the paper makes no generalization claim." That clause is now in force for every
dataset, and §7 has been amended to say so plainly rather than leaving "documented
held-out where available" to be read optimistically. The LDS does not need a
held-out split — it needs coverage across the depth axis — so the primary analysis
is unaffected.

**What it does change.** Gate 1 asks for two card Pearson Δ values reproduced to
tolerance. Those numbers are not reachable: the splits are unpublished, one is
unreconstructible, and the report additionally builds its own k = 3 micro-pseudobulks
from raw counts with OT-matched controls where this project uses the published
pseudobulks. Gate 1 cannot pass as written. The options are to restate it as a
format-and-pipeline gate (the five CPU gates plus a demonstration that the pipeline
produces sane Pearson Δ on a self-defined split), to keep it and record it as
permanently unmet, or to attempt a labelled reconstruction and report the gap.
Choosing among them is a preregistration decision for the researcher, so it is not
made here.

**Consequences already applied.** The genome-wide K562 screen stays primary rather
than PIE's essential subset, because essential genes are well-studied by
construction and scoring on them would remove the thin end of the depth axis. Norman
moves behind the unverified combination prompt format (§8), since all three of its
card rows are combination tiers and it reports no single-perturbation number.

**Incidental, from the same source:** the report lists WikiCrow among its pretraining
corpora, which promotes WikiCrow presence from a convenience axis to the most
mechanistically direct one, and it standardises features against 19,881 canonical
HGNC symbols with aliases mapped — independently matching the rule §4.1a had already
frozen.

## 27. Gate 1 restated as format and pipeline integrity

**Date:** 2026-12-18
**Status:** applied; gate 1a passing, gate 1b implemented and awaiting a GPU
**Supersedes:** the open question left by §26

§26 established that gate 1 could not pass as written and listed three options without
choosing. The choice is made: **restate it**, rather than keep a gate that can never
pass. A permanently unmet gate stops functioning as a gate and starts functioning as an
excuse — anything downstream can be justified by "Phase 0 was blocked anyway".

The restatement is in preregistration §0.1 and is frozen before any scoring run, per
standing rule 1. It keeps what the reproduction was actually standing in for — evidence
against a silent format mismatch or a mis-wired pipeline (standing rule 3) — and drops
only the part that depended on a comparable split.

**Gate 1a (format, CPU, passing).** Renders every buildable arm over a deterministic
200-gene sample of the real corpus and parses each prompt *structurally*: four blocks,
no field label inside the description, each label exactly once in its own block, and
every block but the description byte-identical across arms. 0 violations over 200 genes
× 5 buildable arms. Arms 5a/5b/6/7/9 need a pairing or paraphrases and are recorded as
never built, not as passing.

**Gate 1b (pipeline, GPU, pending).** Three relations on the frozen split:
`stock_beats_baseline`, `stock_below_upper_bound`, `placeholder_not_below_baseline`.
Relations rather than absolute values, so they survive the loss of a comparable split.
The decision logic is `litdepth.eval.evaluate_pipeline_invariants`, pure and tested
including one test per invariant failing on its own; what is missing is only the scoring
run that produces its four input series. `litdepth reproduce` now checks every
precondition and reports precisely that, rather than refusing wholesale as it did
before.

**The deliberate omission.** Gate 1b does not compare the scramble or paraphrase arms to
the stock arm, though that contrast would be the most natural pipeline check available.
It is excluded because it *is* the hypothesis: gating on it would let a genuine null
result — the model ignoring the description — present as a broken pipeline, and let a
broken pipeline present as a finding. Every invariant that remains holds whatever the
answer turns out to be. This is the same reasoning that keeps arms 7 and 8 as controls
rather than as diagnostics.

**A bug worth recording, because it is the failure mode this project keeps hitting.**
The first gate 1a implementation located the description by partitioning the prompt on
the exact text it had just interpolated. That deletes any injected separator along with
the description, so the check could not fail for the fault it existed to catch — it
passed on the real corpus and on a sentence carrying a `Source:` label alike. It was
caught only because the tests were written to assert the gate *fails* on a planted
fault, not merely that it passes on clean input. The same shape as the `literature_depth`
sign test (§2) and the `top_genes` tie-break test (§20): a test that asserts the current
behaviour rather than the intended one certifies the bug. Gate 1a now parses
structurally, and the preamble's own quoted `'Source:'` is why the label counting is
scoped to the blocks after it rather than to the whole prompt.

**Divergence from PROJECT_SPEC.md, left in place.** §2 of the spec describes arm 1 as
"Reference condition; must reproduce model-card numbers". The spec is the frozen input
document and is not edited; `ARM_SPECS["1"]` now reads "Reference condition: the stock
prompt, unmodified", with a comment pointing here. Arm 1 remains the reference
condition in every other respect.

## 28. WikiCrow (axis 5) is obtainable after all, and which release is nearly the whole axis

**Date:** 2026-12-18. **Reason:** the registry recorded WikiCrow as unobtainable — "only
the 240-article preview from the PaperQA2 paper, not the full ~20k-gene set". That was
wrong. The full corpus is public, as two prefixes under `gs://fh-public/`, each about
19,250 per-gene `.txt` objects covering ~99% of approved protein-coding HGNC symbols.
Axis 5 is now computed rather than reported unavailable, and the strata table has all
six axes.

This matters more than filling in a column. The technical report lists WikiCrow as
**10% of the pretraining mixture** — "an auxiliary knowledge base of literature-derived
functional gene summaries". Every other axis measures how much literature *exists* about
a gene. This one measures how much of it the model was actually shown, which is closer to
the mechanism the LDS is trying to detect than anything else available.

**The 2023 release is rejected, with evidence, not merely unused.** Two releases exist
and they are not versions of one measurement: Spearman between their article lengths is
**0.13**, and below 500 bytes their gene sets overlap with Jaccard **0.011**. So the
choice of release very nearly *is* the axis. `wikicrow/` (2023-12-08) skipped genes that
already had good Wikipedia articles and left a placeholder instead, so the best-studied
genes get the *shortest* files — TP53 220 B, EGFR 249 B, KRAS 221 B, GAPDH 259 B, all
sharing a 217-character boilerplate prefix. Median length is 232 B across a panel of
famous genes against 236 B for `C#orf#` genes: no discrimination, and if anything
inverted. `wikicrow2/` (2024-10-23) is the release reference [51] of the report names in
its data-availability statement, and it separates the same panels 11,927 B against
3,399 B, with a 2–3 character common prefix among its shortest articles (so no
boilerplate band). The 2023 release predates the model, which makes it look like the
safer pick; it is recorded in `sources.py` as `REJECTED` with `required_for=()` and a
test asserts that, because the next person to look will have the same thought.

**Length is characters, not file bytes.** `Path.stat().st_size` is the obvious
implementation and is wrong wherever an article carries a non-ASCII character — A1BG is
8,508 characters in 8,520 bytes. A test plants a non-ASCII article and asserts the
character count, so a revert to `st_size` fails.

**Empty is not absent, and the difference runs the wrong way from the obvious guess.**
672 of the 19,249 objects are zero bytes. These are generation failures, not thin genes,
and the failures are **concentrated on the deepest genes**: median `log_pub_count` 4.41
against 4.03 for genes with an article (Mann-Whitney p = 7.8e-10), Tdark share 14.3%
against 23.4%, and `MYC` is among them. The 206 genes with no object at all run the
opposite way — median first annotation 2022, modal TDL `Tdark` — and are genuinely thin.
Coding the empties as length 0 would therefore have entered some of the best-studied
genes in biology into the regression as maximally literature-thin, and pooling them with
the absent group would have mixed a deep-skewed set with a thin-skewed one. Both get a
null length; `wikicrow_status` (`article` / `empty` / `absent`) is what keeps them
apart, and it is what any missingness indicator downstream must be built from. The
missingness here is **not** at random and must not be described as such.

**Scope.** Nothing about the arms changes: WikiCrow is a stratification axis, not prompt
material. The arms are still built from `kg_sentences.json`. Notably
`kg_sentence_chars ~ wikicrow_chars` is only +0.25, so the model's own knowledge-graph
sentence and its WikiCrow article are weakly related and are not interchangeable
measures.


---

## 29. The arms that were never built, and the four choices that building them forced

*Recorded 2026-12-19.*

Five of the ten arms need an input beyond the gene and its sentence: a distant pairing
(5a, 5b), a near pairing (9), a coarse class (6), a paraphrase (7). The code for all of
them existed and was tested. **Nothing produced the inputs.** The pairings and classes
were constructed only inside `litdepth demo`, over synthetic genes, with every coarse
class hardcoded to `"a protein kinase"`, so for a real run those five arms could not be
rendered at all — which is what gate 1a had been reporting, accurately, as
`arms_never_built`. `scripts/build_arm_inputs.py` and `make arm-inputs` now produce them,
and gate 1a builds nine of the ten over 200 real genes with zero field-invariance
violations. Arm 7 is the exception and is dealt with at the end.

Building them forced four decisions that are not cosmetic.

**(a) The GO slim had to be a real slim.** §3.1 constrains the 5a/5b partner to a
*different GO slim category*. The only thing available was `goa.go_slim_categories`, which
returns the gene's most frequently annotated molecular-function term — not a slim, and
measured on the published strata table it is pathological in both directions at once:
**10,589 of 17,693 categorised genes (60%) land in GO:0005515, protein binding**, and
1,114 categories hold exactly one gene. A "different category" test against a 60% bucket
is satisfied only by the complement, and the complement is enriched for genes with few
function annotations — that is, for literature-thin genes. The constraint would have
systematically handed deep genes thin partners, putting a depth-correlated confound inside
the control arm whose job is to isolate the depth effect. Two new pinned sources fix it:
`go-basic.obo` (32.2 MB) for the term graph and `goslim_generic.obo` (126 KB) for the
vocabulary, both from `current.geneontology.org`, digests in `docs/strata_sources.sha256`.
Rolled up properly the vocabulary is **40 function and 72 process terms**, the largest
single category holds 13.7% of genes, and under the most-specific selection rule exactly
one function category and three process categories hold a single gene.
`go_slim_categories` is kept, with its docstring's warning, because the strata table's
`go_slim` column still reports it; the arms do not use it.

**(b) All evidence codes, against this project's convention everywhere else.** Every depth
axis filters the GAF to experimental evidence, because the question there is what the
literature knows. For eligibility the question is what the protein does, and the same
filter inverts into a trap: restricted to experimental codes only **55.5%** of
protein-coding genes get any category, against **86.9%** with all codes, and the genes that
drop out are the thin ones. An IEA annotation is weak evidence about biology and perfectly
good evidence about which bucket a gene belongs in. `read_function_annotations` therefore
defaults to all codes and says why in its module docstring; `tests/test_function.py`
asserts both the default and what the experimental filter would have removed.

**(c) Genes with no category stay eligible, and every such pair is flagged.** 2,403 of the
19,088 have no GO function or process annotation whatever. Treating an unknown category as
ineligible — what the pairing code did before — looks conservative and deletes most of the
thin stratum from arms 5a/5b: those genes have median `log_pub_count` 2.77 against 4.20 and
are 68% Tdark against 17%. They are now paired under the STRING constraint alone, and
`Pairing.unverified` lists every pair that rests on it (4,609 of 19,051). The strict
reading is still available as `allow_unverified_category=False` for the sensitivity
analysis. This is a case where the cautious-looking choice silently removes the quantity
being measured.

**(d) HGNC gene groups stand in for Pfam, and this is a substitution, not an
implementation.** §3.1 asks arm 9's partner to share a *Pfam family or a GO
molecular-function leaf*. The GO half is implemented directly, with "leaf" read as
"specific": a GAF annotates terms, not ontology leaves, so specificity is measured by how
many genes carry the term, capped at 200 (50 → 50.4% of genes get a label, 100 → 56.5%,
200 → 62.9%, 500 → 75.6%; past 200 the terms being admitted are the broad ones the cap
exists to exclude). The Pfam half is **not Pfam**: no Pfam-to-symbol mapping is among this
project's sources and the ones that exist — InterPro's `protein2ipr`, UniProt's
`idmapping` — are tens of gigabytes for one column. HGNC gene groups are curated protein
families keyed by the symbols already in use and cover 82.5% of protein-coding genes
against the GO half's 62.9%; the union covers 89.7% of the pairing universe. Labels are namespaced (`HGNC:` vs a
bare GO id) so the vocabularies cannot collide. Anything claimed about arm 9 is claimed
about this definition of "family", not about Pfam.

**Two bugs surfaced while building, both in code that had passed its tests.** The pairing
matcher materialises every candidate set, which at 19,088 genes under a loose constraint is
of order 3×10⁸ entries and does not fit in memory; a seeded rejection sampler now handles
gene sets above `exhaustive_max=2000`, and the exhaustive path is kept for tight
constraints where its repair pass earns its cost. Separately, that repair pass looked up
"who is pointing at this gene" by scanning every assignment, inside a loop over every
unmatched gene and every candidate — quadratic in the number of assignments, and the reason
the first full-scale run sat at 100% CPU for seven minutes in the near pairing before being
killed. A reverse index makes it O(1). Both paths are deterministic for a seed and both
re-check every assigned pair against the constraint predicate itself rather than against
the candidate cache they are auditing.

**Arm 6's classes are sized by who *has* the category, not by who was *assigned* it.** The
first implementation counted assignments, and since a broad category is only ever assigned
to genes with nothing more specific, broad categories looked tiny: `catalytic activity`
and `regulation of DNA-templated transcription` were both rejected as "too small", taking
arm 6 away from precisely the genes whose annotation is coarsest. Counting genes holding
the category raises arm 6 from 85.8% to 87.4% coverage with no gene left classless, and 5
genes back off from a too-small specific category to a broader one of their own.

**Arm 7 is still not built, and this is the honest bound on the whole study.** §3.1 requires
paraphrases from an instruction-tuned model outside the CellGemma lineage.
`litdepth.prompts.paraphrase` already owned the lineage check, entity preservation, symbol
preservation, token overlap, embedding similarity and the audit sample; what was missing was
a generator, and `scripts/generate_paraphrases.py` is now it — the Anthropic Messages API
behind the existing `generate_paraphrases`, with whole-pass retries over the genes that fail
validation. It is not run here: running it sends 19,088 gene descriptions to a third-party
provider, which needs the researcher's key and the researcher's decision, so it requires
`ANTHROPIC_API_KEY` and an explicit `--go` and otherwise reports what it would send. Until
it is run, arm 7 renders for nobody. Arm 7 is the control that decides whether the whole
surgery is interpretable (§3.2: if arm 7 ≪ arm 1 the study pivots to formatting
robustness), so "nine of ten arms build" is not nine-tenths of the experiment — the missing
tenth is the one that validates the other nine. Embedding similarity and the manual audit
of 50 samples remain outstanding after generation, and the validation report names both.

**Path change.** §2 said the pairings would be persisted to `artifacts/pairings/`; they are
in `artifacts/arm_inputs/` alongside the classes and the report, since they are produced by
one command and pin one set of inputs. The preregistration has been corrected to match.
