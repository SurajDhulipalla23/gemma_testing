# Data sources

Nothing in `data/` or `weights/` is committed. This file says what goes there, where it
comes from, and what has to be recorded about it.

**No URL in `src/litdepth/strata/sources.py` is marked `verified=True`.** Each is the
address the source was documented at; none has been downloaded and format-checked in this
repository. Treat every one as a lead to confirm, not a fact. Verify, then flip the flag
in the registry — that is what the flag is for.

To see what is present and what is missing:

```bash
.venv/bin/litdepth fetch-sources --root data --check-only
```

## Pin every release, and record it

Three of these sources change in ways that move the numbers:

- **GOA** `current/` tracks the latest release, and the earliest-experimental-annotation
  date for a gene *can change between releases* as annotations are revised. Since that
  date is the primary literature-depth axis, an unpinned release makes the depth
  measurement unreproducible.
- **DepMap** gene-effect scores shift between quarterly releases. Do not mix the
  gene-effect matrix and the common-essentials list across releases.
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
| `gene2pubmed` | `gene2pubmed.gz` | Distinct PMIDs per gene. All taxa; filter to `tax_id` 9606. |
| `gene_info_human` | `Homo_sapiens.gene_info.gz` | Entrez ID ↔ symbol, plus the short description. |
| `string_links` | `9606.protein.links.v12.0.txt.gz` | Hub degree (confounder) and pairing distance. Threshold `combined_score` before computing degree; the default is 700. |
| `string_info` | `9606.protein.info.v12.0.txt.gz` | STRING protein ID → preferred gene name. |

`fetch-sources` prints the URLs but does not download: these are large files from
addresses that have not been verified, and fetching them is a decision to make
deliberately. Download them yourself, into `data/`, under the filenames above.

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

### `wikicrow` → `data/wikicrow/`

Reference-corpus presence and entry length (axis 5). CellGemma's pretraining includes
WikiCrow gene summaries.

If the corpus is not obtainable, **this axis is reported as unavailable**. Do not
substitute a proxy and call it corpus presence — "appears in some gene-summary corpus" is
a different variable from "appears in the corpus this model was trained on", and
conflating them would turn a confound into a finding.

## Model weights

`google/cellgemma-e4b`, Apache 2.0. Into `weights/`. Needed: the model, the `decoders/`
directory (`config.json`, `model.safetensors`, `mean_delta_global.json` per decoder), and
`kg_sentences.json`. Decoder names seen in the card: `nadig/replogle`, `vcc`, `norman`,
`tahoe`, `l1000`, `emeraldbay`, `sciplex`, `parse`, `dong`, `tisch`, plus `k562` in the
examples.

A dataset must be scored with its own decoder. `PerturbationDataset.check_decoder()`
blocks crossing them, because a decoder trained on one assay's mean shift applied to
another's is a silent domain error that still produces plausible-looking numbers.

## Evaluation datasets

Nadig/Replogle K562, Norman, and the Virtual Cell Challenge set, with the **published
split definitions** — the point of Phase 0 is reproducing published figures, which
requires the published splits, not a re-derived approximation of them.

## Licensing

Each source carries its own license and citation requirements: HGNC, GO, NCBI Gene,
STRING, DepMap, Pharos and WikiCrow all differ. Check them before redistributing
anything derived from them. The published literature-thin split is a derived product of
several of these, and its license has to be compatible with all of its inputs.

The code in this repository is Apache 2.0.
