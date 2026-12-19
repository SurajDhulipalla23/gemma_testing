# Data sources

Nothing in `data/` or `weights/` is committed. This file says what goes there, where it
comes from, and what has to be recorded about it.

**All twelve automatable sources are downloaded and checksummed** (2026-12-19), and
`docs/strata_sources.sha256` has a row for each. The registry's three derived entries —
`pharos_tdl`, `wikicrow2_listing` and `wikicrow2_index` — are built by `make fetch-pharos`
and `make fetch-wikicrow` from sources that *are* downloaded, so nothing is left as an
unverified lead.

## What is on disk, and how to check yours matches

`data/` is not committed, so these digests are the only committed record of exactly which
bytes produced the published strata table. The same list lives in
`data/strata/MANIFEST.json`, which is *not* committed, so verify against this table:

```bash
cd data/strata && shasum -a 256 -c ../../docs/strata_sources.sha256
```

| Key | File | Bytes | SHA-256 |
|-----|------|-------|---------|
| `gene2pubmed` | `gene2pubmed.gz` | 295,501,403 | `6239528f25b3e12e5ffdda275b333920d0201054d4133ba4944c2c4d593577a5` |
| `gene_info_human` | `Homo_sapiens.gene_info.gz` | 5,185,685 | `e2f542531da509c11d8470b288cccceb08a99a4b43f9eac0af377ff1d033b4e2` |
| `goa_human` | `goa_human.gaf.gz` | 15,041,996 | `db472faff1785878521693af62646546cea6af4a386609dd01c72c0554a46a30` |
| `go_basic` | `go-basic.obo` | 32,227,785 | `b08d45b268b8c24ccb2513dbbbc7d4df9f6521c099b413f79eb31e06e0fa3bcc` |
| `goslim_generic` | `goslim_generic.obo` | 125,864 | `a28d9dd0364e39a6dc926599bd628c524d3c389017b5398642c8cf2484d9f111` |
| `hgnc` | `hgnc_complete_set.txt` | 17,074,561 | `40c6b8be5076a51627fad2ce94a7d3b454d02eeae29a235548b1d73834bca4ea` |
| `kg_sentences` | `kg_sentences.json` | 30,786,275 | `789851c4a58e60f2affce93b10bcafddb6b30000aeba1f62714a02afd1e697d3` |
| `string_info` | `9606.protein.info.v12.0.txt.gz` | 1,970,090 | `144de4b0d98c6a7dfde6ddc2591cf88657f27b989eadff4f501450c3ed1f0f1c` |
| `string_links` | `9606.protein.links.v12.0.txt.gz` | 83,164,437 | `3e22f32572211aa341d5b4bd08d30c32e693e294603202120936872f87719d4f` |
| `pharos_tdl_uniprot` | `PharosTCRD_UniProt_Mapping.tsv` | 398,370 | `fc10c99fa0ae357b7bb59d0acfee8954763bb4d8031fd9be4efd30e4ccbd0555` |
| `depmap_gene_effect` | `CRISPRGeneEffect.csv` | 419,330,454 | `d155149181308f8e16b6a4677cde3e5af1ddef68ada1947486ae8c0bcb231452` |
| `depmap_common_essentials` | `CRISPRInferredCommonEssentials.csv` | 27,964 | `64e3aa4b355b8cc6165cce53a6471862b60046296b98adf8b91a50150667bcf8` |

Total 858 MB. Regenerate this table with `make digests` after a fetch; a test fails if
it drifts from the registry.

**WikiCrow is pinned differently, because it is a bucket of 19,249 objects rather than a
file.** `shasum -c` has no row to offer for that, so the pin is the bucket's own saved
listing, which carries an md5 and a size per object; `make fetch-wikicrow` verifies every
article against it on each run, including re-runs, so a silently changed article is
caught rather than cached. Both derived files are recorded in `data/strata/MANIFEST.json`
and excluded from the table above (see `Source.prefix`):

| Key | File | Bytes | SHA-256 |
|-----|------|-------|---------|
| `wikicrow2_listing` | `wikicrow2_listing.json` | 2,879,331 | `0da7bf5fe124454a9e1b2762f404dd33862e0f3caf3fa025e8c4830e2cbf346f` |
| `wikicrow2_index` | `wikicrow2_index.tsv` | 976,915 | `a58f9aa3ea852a51a3e9e21b2892671f4bb04b4d2850bee993cae7005d36fb09` |

The corpus itself is a further 152.3 MB across 19,249 `.txt` files, so a full local
`data/strata` is about 1.03 GB.

`pharos_tdl_uniprot` is TCRD **v6.13.4 (2022-09-08)** and is keyed by UniProt accession;
`make fetch-pharos` joins it to HGNC symbols and writes `pharos_targets.tsv`, which is
what the builder reads. It is pinned rather than taken from the live Pharos API, which
offers no release identifier — see `prereg/deviations.md` §18 for the four routes tried
and why this one won. Format-checked on download: all five archives pass `gzip -t`, HGNC parses
as a 45,634-row TSV, and `kg_sentences.json` holds 19,881 entries with none empty.

**`goa_human` and `gene2pubmed` are `current/` URLs and will drift.** A digest mismatch on
those two means you have a later release, not a corrupted file — record the new digest and
note that the depth axis is not comparable to the table published here. See "Pin every
release" below.

To see what is present and what is missing (downloads nothing):

```bash
make sources
```

To actually download the automatable set (~418 MB):

```bash
make fetch-sources
```

Downloading is opt-in: `litdepth fetch-sources` reports unless given `--download`, so a
status check never starts a 418 MB transfer. Each file streams to `<name>.part` and is
renamed only on completion, so an interrupted run leaves nothing that a later run would
mistake for a complete file. Every fetched file is hashed and recorded in
`data/strata/MANIFEST.json`, merged rather than overwritten.

A download whose size differs from the registry's recorded size by more than 25% is
**refused** — kept as `.part` for inspection, not promoted to the destination — on the
grounds that it is a different release or a truncated transfer rather than the file the
URL was verified against. The tolerance is generous because these resources grow between
releases; the actual version pin is the SHA-256 in the manifest.

## Pin every release, and record it

Three of these sources change in ways that move the numbers:

- **GOA** `current/` tracks the latest release, and the earliest-experimental-annotation
  date for a gene *can change between releases* as annotations are revised. Since that
  date is the primary literature-depth axis, an unpinned release makes the depth
  measurement unreproducible.
- **DepMap** gene-effect scores shift between quarterly releases. Do not mix the
  gene-effect matrix and the common-essentials list across releases. Both are pinned to
  **24Q2 Public** via figshare+ article 25880521 (`doi:10.25452/figshare.plus.25880521.v1`),
  which is one article, so the pair cannot drift apart. `depmap.org/portal` itself serves
  a bot-verification interstitial to automated clients and has no stable per-file URL.
- **STRING** scores change between versions; v12.0 is what the registry points at.

Record the resolved URL, the release name and the SHA-256 of every file in
`data/MANIFEST.json`, so the strata table traces to exact input bytes. The strata builder
writes its own provenance, but it cannot know which GOA release you downloaded last
Tuesday.

## Automatable sources

| Key | File | What it is for |
|-----|------|----------------|
| `hgnc` | `hgnc_complete_set.txt` | Symbols, aliases, previous symbols, protein names. **Drives arm-3 scrubbing — alias coverage here bounds scrubbing quality.** |
| `goa_human` | `goa_human.gaf.gz` | First experimental GO annotation date — the **primary** depth axis. GAF 2.2; col 7 evidence code, col 14 date. |
| `go_basic` | `go-basic.obo` | The GO term graph, for rolling annotations up to a slim. The `basic` release is filtered to `is_a`/`part_of` and is acyclic, so ancestor walks terminate. Arms only. |
| `goslim_generic` | `goslim_generic.obo` | The official coarse vocabulary: 40 function and 72 process terms. Feeds the arm-5a/5b distance constraint and arm 6's classes. |
| `gene2pubmed` | `gene2pubmed.gz` | Distinct PMIDs per gene. All taxa; filter to `tax_id` 9606. |
| `gene_info_human` | `Homo_sapiens.gene_info.gz` | Entrez ID ↔ symbol, plus the short description. |
| `string_links` | `9606.protein.links.v12.0.txt.gz` | Hub degree (confounder) and pairing distance. Threshold `combined_score` before computing degree; the default is 700. |
| `string_info` | `9606.protein.info.v12.0.txt.gz` | STRING protein ID → preferred gene name. |

All six were confirmed to resolve on 2026-12-15 (HEAD, following redirects, 200 with a
plausible Content-Length) and are marked `verified=True` in the registry with that date
and the size seen. `make fetch-sources` will download them. Note what verification does
not cover: the format. The parser is the format check, the first time it reads the file.

## Manual sources

These cannot be fetched unattended — they are behind a download form, a release picker,
or a model snapshot.

### `depmap_gene_effect` → `data/CRISPRGeneEffect.csv`

Essentiality confounder. From <https://depmap.org/portal/data_page/>, for a pinned
release (e.g. 24Q2).

### `depmap_common_essentials` → `data/CRISPRInferredCommonEssentials.csv`

Common-essential flag. **Same release as the gene-effect matrix.**

### `pharos_tdl` → `data/pharos_targets.tsv`

Target Development Level: Tclin / Tchem / Tbio / Tdark. Batch download from
<https://pharos.nih.gov/targets>, or query the GraphQL API at
<https://pharos-api.ncats.io/graphql>. `load_tdl()` auto-detects TSV, CSV and GraphQL-JSON
shapes.

**Tdark is the operational definition of "literature-thin"** (PROJECT_SPEC.md §4.1), so
this file defines the published split. `tdl_is_thin()` returns `None` for genes with no
TDL rather than guessing — an unknown TDL is not a dark one.

### `kg_sentences` → `data/kg_sentences.json`

The knowledge-graph sentences the model is **actually given**. Ships inside the
`google/cellgemma-e4b` snapshot (~30.8 MB).

This is the source material for every arm, and the axis closest to what the model sees.
Without it there is no arm 1, so there is no experiment.

### `wikicrow2_corpus` → `data/strata/wikicrow2/`

Reference-corpus presence and entry length (axis 5), and the only axis that measures
literature the model was *shown*: the technical report makes WikiCrow **10% of
CellGemma's pretraining mixture**.

19,249 per-gene `.txt` objects, ~152 MB, dated 2024-10-23, from the public bucket
`gs://fh-public/wikicrow2/`. `make fetch-wikicrow` lists the bucket, pins the listing at
`data/strata/wikicrow2_listing.json` (the per-object md5 lives there; the bucket has no
release identifier of its own), downloads every article verifying it against that md5,
and derives `data/strata/wikicrow2_index.tsv` — `symbol`/`n_chars`/`n_bytes`/`md5`,
which is what the strata builder reads, so the table's input is one small hashable file
rather than 19,249 objects.

Three things to know before using it:

* **Use `wikicrow2/`, not `wikicrow/`.** The 2023 release is rejected: it left a
  217-character boilerplate placeholder for genes that already had good Wikipedia
  articles, so TP53 is 220 B and the axis carries no depth signal at all. Spearman
  between the two releases' lengths is 0.13. Full evidence in
  `prereg/deviations.md` §28.
* **Lengths are characters, not bytes.** A1BG is 8,508 characters in 8,520 bytes.
* **672 articles are empty, and they skew *deep*** (MYC is one), so they are generation
  failures rather than thin genes, while the 206 genes with no object at all are
  genuinely thin. `wikicrow_status` keeps `article` / `empty` / `absent` apart; both
  non-article states give a null length and neither is imputed.

Do not substitute a proxy and call it corpus presence — "appears in some gene-summary
corpus" is a different variable from "appears in the corpus this model was trained on",
and conflating them would turn a confound into a finding.

## Model weights

`google/cellgemma-e4b`, Apache 2.0, **ungated** — no access request or license
acceptance, 15.6 GB total. Into `weights/`.

**Downloaded and verified 2026-12-18** at revision
`6212145e0131d3744171739ea5232afc6aaa7c76`: 51 files, 15.61 GB, all 665 tensors in
`model.safetensors.index.json` addressable across the three shards. Pin that revision
when re-fetching — the Phase 0 gates and
`tests/fixtures/decoder_reference_cases.json` were cleared against it, and the fixture
carries the decoder weight digests so a different revision fails loudly rather than
quietly.

The snapshot is **not** needed to run the test suite; only
`scripts/capture_decoder_reference.py` and `scripts/verify_phase0_cpu.py` read it, and
the first also needs `pip install -e '.[model]'`.

```bash
make fetch-model
```

That wraps `scripts/fetch_model.py`, which downloads the snapshot and then extracts the
preamble from its `README.md` into `weights/cellgemma-e4b/preamble.txt` — the first path
`load_preamble()` looks for. Run the script with no `--download` to see what it would do.

If you only need the preamble and not 15.6 GB of weights:

```bash
make fetch-preamble
```

Both need `huggingface_hub`. The `hf` command replaced `huggingface-cli` in mid-2025; the
old name still works but warns.

The snapshot's root (verified 2026-12-15) holds the three `model-0000N-of-00003.safetensors`
shards, `tokenizer.json` (40.6 MB — it carries the ~20K added gene tokens),
`kg_sentences.json` (30.8 MB), `controls_sample.json` (65.2 MB), `config.json`,
`generation_config.json`, `README.md` and `decoders/` (7.85 MB).

`README.md` matters as much as the weights: it holds the `PREAMBLE` assignment, which is
the one string this harness will not reconstruct. `load_preamble()` reads it from the
snapshot. There is no `preamble.txt` in the repo — see [PHASE0.md](PHASE0.md).

Decoder names that actually ship: `dong`, `emeraldbay`, `hepg2`, `jurkat`, `k562`,
`l1000`, `norman`, `parse`, `rpe1`, `sciplex`, `tahoe`, `tisch`, `vcc`. **There is no
combined `nadig/replogle` decoder** — that group is one decoder per cell line, which is
why the Replogle dataset configs are cell-line-qualified (`prereg/deviations.md` §11).

A dataset must be scored with its own decoder. `PerturbationDataset.check_decoder()`
blocks crossing them, because a decoder trained on one assay's mean shift applied to
another's is a silent domain error that still produces plausible-looking numbers.

## Evaluation datasets

The model card names its ten benchmarks but gives **no URLs, accessions or repo names**
for any of them, so these were traced separately. Confidence is marked per row, because
a mirror is not the same artifact as the release.

**All three are now resolved to actual files, verified 2026-12-18.** Previously two of
them were recorded at Medium confidence because only a landing page had been checked.
Filenames, sizes and hosts below were read from the sources themselves.

### Norman 2019 CRISPRa (K562) — GEO `GSE133344`

Confidence: **high**. Accession is in the paper's data-availability statement; the
supplementary directory lists the files directly.

<https://ftp.ncbi.nlm.nih.gov/geo/series/GSE133nnn/GSE133344/suppl/>

| File | Size | What it is |
|---|---:|---|
| `GSE133344_filtered_matrix.mtx.gz` | 1.1 GB | the 10x count matrix |
| `GSE133344_filtered_genes.tsv.gz` | 259 KB | gene axis |
| `GSE133344_filtered_barcodes.tsv.gz` | 420 KB | cell axis |
| `GSE133344_filtered_cell_identities.csv.gz` | 1.9 MB | **the guide assignments** — which cell got which perturbation |
| `GSE133344_raw_*` | ~1.3 GB | unfiltered equivalents |
| `GSE133344_RAW.tar` | 10 GB | per-sample raw; not needed |

Take the `filtered_` set: four files, about 1.1 GB. `cell_identities` is the one that
makes it a perturbation dataset rather than a plain expression matrix.

**Downloaded and parsed 2026-12-18** into `data/perturbation/norman/`. All four pass
`gzip -t`; digests in `docs/dataset_digests.sha256`. What the files actually contain:

* matrix header `33694 111668 362199631` — 33,694 genes × 111,668 cells, 362 M non-zeros.
  The gene and barcode files have exactly 33,694 and 111,668 lines, so the axes agree.
* `genes.tsv` is `ENSG\tSYMBOL`, tab-separated, no header.
* `cell_identities.csv` has a header and **111,445 data rows — 223 fewer than there are
  barcodes.** Those cells carry no guide assignment and have to be dropped on the join
  rather than silently left unlabelled. Columns:
  `cell_barcode, guide_identity, read_count, UMI_count, coverage, gemgroup, good_coverage,
  number_of_cells`.
* `guide_identity` is the guide pair repeated twice around `__`: `<A>_<B>__<A>_<B>`,
  e.g. `ARID1A_NegCtrl0__ARID1A_NegCtrl0` for a single (the gene paired with a negative
  control) and `SET_KLF1__SET_KLF1` for a double. Each of the two slots is either a gene
  symbol or `NegCtrlN`. This is the dataset's *label* separator and says nothing about
  the prompt separator for combinations, which remains unverified (`deviations.md` §8).
* **630 cells have two halves that differ**, so the repetition cannot be assumed and the
  loader needs an explicit rule for them. Parsed inventory: **105 distinct singles, 131
  distinct doubles, 11,855 control cells**, and all 73 genes appearing in doubles are
  also assayed as singles. Because the card reports Norman only in combination tiers,
  having this data does not unblock Norman — the combination prompt format does
  (`SPLITS.md` §4).

### Replogle 2022 Perturb-seq (K562 genome-wide, K562 essential, RPE1)

Confidence: **high**, now pinned. `gwps.wi.mit.edu` is a Dash viewer with no file links
in its HTML, which is why this was unconfirmed. The data itself is a figshare+ deposit:

**`doi:10.25452/figshare.plus.20029387.v1`**, article `20029387`, published 2022-06-09,
**CC BY 4.0**, 12 files. Every file has a stable `ndownloader.figshare.com` URL and an
md5 in the figshare API — the same pattern that fixed DepMap (`deviations.md` §19a).

| File | Size | `ndownloader` id |
|---|---:|---|
| `K562_gwps_normalized_bulk_01.h5ad` | 0.37 GB | 35773217 |
| `K562_gwps_raw_bulk_01.h5ad` | 0.37 GB | 35774443 |
| `K562_essential_normalized_bulk_01.h5ad` | 0.08 GB | 35780870 |
| `rpe1_normalized_bulk_01.h5ad` | 0.10 GB | 35775512 |
| `K562_gwps_normalized_singlecell_01.h5ad` | **65.83 GB** | 35774440 |
| `K562_essential_*_singlecell_01.h5ad` | 10.66 GB each | — |
| `rpe1_*_singlecell_01.h5ad` | 8.70 GB each | — |

**The bulk files are 180× smaller than the single-cell ones and are probably what this
project needs.** Scoring is per perturbation: the metric compares a predicted
perturbation profile against the true one, and the baseline control cells come from the
snapshot's own `controls_sample.json`, not from these files. Confirm that against the
split definition before committing to it — if a published figure turns out to be scored
per cell, the single-cell file is required and this is a 66 GB download.

Mind the three scopes, which are easy to conflate: `K562_gwps` is genome-wide,
`K562_essential` is the essential-gene subset, and `rpe1` is **RPE1's essential-gene
screen** — not a genome-wide replication of K562.

**Downloaded and parsed 2026-12-18** into `data/perturbation/replogle_k562/`; figshare's
md5 matched. The bulk file is a **pseudobulk matrix of 11,258 perturbations × 8,248
readout genes**, dense float32 — one row per perturbation, which is exactly the
granularity the LDS needs.

* `obs` is indexed by `gene_transcript`, formatted `<n>_<SYMBOL>_<TSS>_<ENSG>` where
  `<TSS>` is `P1`, `P2`, `P1P2` **or** one or more `ENST` accessions, comma-separated,
  and the `ENSG` is occasionally the literal `nan`. A loader that assumes the `P*` form
  silently drops ~650 rows. 9,823 distinct perturbed symbols; 738 appear more than once
  because they were targeted at multiple TSSs.
* `obs` also carries `control_expr`, `fold_expr`, `pct_expr`, `num_cells_filtered` and the
  screen's own QC columns.
* **`var` uses the legacy AnnData categorical encoding**: `var/gene_name` is an `int16`
  code array and the strings live in `var/__categories/gene_name`. Reading `gene_name`
  directly through `h5py` yields integers, which stringify into plausible-looking
  nonsense rather than failing — read it through `anndata`, or follow `__categories`.

**The gene spaces do not match, and this is a scoring decision rather than a bug.** The
readout is 8,246 distinct symbols; the k562 decoder's output space is 18,238
(`controls_sample.json`, identical to the keys of `mean_delta_global.json`). Exact symbol
matching gives **7,389 scorable genes**; resolving readout symbols through HGNC aliases
recovers **139 more** (`AARS`→`AARS1`, `ADPRHL2`→`ADPRS`, `C11orf49`→`CSTPP1` and so on)
for **7,528, or 91.3% of the readout**. The remaining ~718 are mostly clone-style
identifiers (`AC002467.1`) with no symbol in the model's space.

Read the other way round, **only 40.5% of the decoder's 18,238-gene output is measured at
all** by this file. So Pearson Δ depends on which gene set it is computed over, and
nothing in the model card states that set. Pin it in Phase 0 alongside the
per-perturbation-versus-pooled question (gate 5), and resolve symbols through
`GeneRegistry` rather than matching them literally.

### Virtual Cell Challenge 2025 (H1 hESC)

Confidence: **high**, now pinned. Access is a public Google Cloud Storage bucket,
documented at <https://github.com/ArcInstitute/arc-virtual-cell-atlas>; **CC0 1.0**.

`gs://arc-institute-virtual-cell-atlas/virtual-cell-challenge/2025/`

| Object | Size |
|---|---:|
| `train/adata_Training.h5ad` | 15.48 GB |
| `validation/adata_Validation.h5ad` | 6.93 GB |
| `test/adata_Test.h5ad` | 11.95 GB |
| `{train,validation,test}/pert_counts_*.csv`, `gene_names.csv` | < 1 MB each |

34.36 GB of processed data in total. The bucket also holds ~5 TB of raw FASTQ under
`2025/FASTQ/`, which nothing here needs. It lists anonymously over the JSON API, so the
contents can be checked without credentials:

```bash
curl -s "https://storage.googleapis.com/storage/v1/b/arc-institute-virtual-cell-atlas/o?prefix=virtual-cell-challenge/2025/&maxResults=200" \
  | python3 -c "import json,sys; [print(o['name']) for o in json.load(sys.stdin)['items'] if 'FASTQ' not in o['name']]"
```

**The held-out test perturbations are public.** That is Arc's choice and it is stated on
their page, but it means a VCC number from this harness is not a blind evaluation, and
saying so is part of reporting one. It remains the secondary dataset (`prereg` §7).

### What the Phase 0 gate actually needs

About **1.5 GB**: the Norman `filtered_` set (~1.1 GB) and
`K562_gwps_normalized_bulk_01.h5ad` (0.37 GB). The gate reproduces Norman "Both Genes
Seen" and Replogle K562 "Unseen Perturbation"
(`configs/experiments/phase0_reproduction.yaml`); neither needs RPE1, the VCC, or any
single-cell file.

**Published splits, not re-derived ones.** Phase 0 reproduces published figures, which
requires the published split definitions. Several convenient mirrors (HuggingFace
datasets, `pertpy` loaders, `scperteval`'s preprocessed bucket) carry *someone else's*
preprocessing, which is a different artifact: if a reproduced figure misses, a third-party
normalisation is an unfalsifiable explanation for the miss. Use them for development if
you like; do not use them for the gate.

> **Superseded 2026-12-18 — the published splits do not exist.** Searched to the
> primary source: the 92-page technical report defines the split taxonomy but ships no
> split file, seed or construction procedure, and the Nadig/Replogle split is
> unreconstructible because its test partition is defined partly by the VCC and Norman
> test sets. Gate 1 cannot pass as written. The paragraph above still states the right
> principle — do not substitute someone else's preprocessing for a published split —
> but there is no published split to hold out for. See [`SPLITS.md`](SPLITS.md) and
> deviations §26. Two further mismatches recorded there: the report builds its own
> k = 3 micro-pseudobulks from raw counts with OT-matched controls rather than using
> these `*_normalized_bulk` files, and all three Norman card rows are combination
> tiers, so Norman is blocked on the unverified combination prompt format.

**On disk as of 2026-12-18.** Both files the gate was specified against, plus the
essential screen:

| File | Bytes | md5 (figshare) |
|---|---:|---|
| `K562_gwps_normalized_bulk_01.h5ad` | 374,587,922 | `a3dfaa94ea8724217f5ecb1e14a5f0c8` |
| `K562_essential_normalized_bulk_01.h5ad` | 79,766,954 | `30496767641cd2e660ee6ecb5baee132` |

Both md5s matched figshare's published values on download. The **genome-wide** file is
the primary: Arc's PIE benchmark scores the essential screen, but essential genes are
well-studied close to by construction, so restricting to its 1,314 perturbed genes would
remove the thin end of the literature-depth axis — the end the slope is measured on. The
essential file is kept for reproduction attempts only (preregistration §7).

Unresolved: the VCC decoder exists in the snapshot, but which VCC release it was trained
against is not stated on the card. Pin it before claiming a VCC number.

## Licensing

Each source carries its own license and citation requirements: HGNC, GO, NCBI Gene,
STRING, DepMap, Pharos and WikiCrow all differ. Check them before redistributing
anything derived from them. The published literature-thin split is a derived product of
several of these, and its license has to be compatible with all of its inputs.

The code in this repository is Apache 2.0.
