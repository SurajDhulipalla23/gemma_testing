"""Registry of external data sources for the literature-depth strata.

Each entry records where a file comes from, what it is for, and whether its URL has
been **verified in this repository**. URLs rot and release names change; nothing here
is treated as known-good. ``scripts/fetch_strata_sources.py`` issues a HEAD request and
reports status per source rather than assuming success, and every downloaded file is
recorded with its SHA-256 in ``data/strata/MANIFEST.json`` so the strata table can be
traced to exact input bytes.

Sources marked ``manual=True`` sit behind a download form or a release picker and
cannot be fetched unattended; the fetch script prints instructions for those.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

__all__ = ["Source", "SOURCES", "source_path", "get_source"]


@dataclass(frozen=True)
class Source:
    key: str
    filename: str
    url: str | None
    purpose: str
    #: True when the URL has been confirmed to resolve. This means a redirect-following
    #: HEAD request returned 200 with a plausible Content-Length on ``verified_on`` -- it
    #: does NOT mean the file's format or contents were checked, which happens when the
    #: parser first reads it. Everything starts False.
    verified: bool = False
    #: ISO date of that check, so a stale "verified" is visible as stale.
    verified_on: str = ""
    #: Content-Length seen at verification, as a tripwire: a file that has changed size
    #: by orders of magnitude is a different release, whatever the URL says.
    size_bytes: int | None = None
    manual: bool = False
    #: True when ``url`` names a *bucket prefix* holding many objects rather than one
    #: file. The single-file fetcher cannot handle these -- it would hash a directory --
    #: so it skips them and a dedicated script fetches them instead. They are also
    #: excluded from ``docs/strata_sources.sha256``, which exists for ``shasum -c`` and
    #: has no row to offer for 19,249 objects; the pin for a prefix source is the saved
    #: bucket listing, which carries a per-object md5, and its name is in ``notes``.
    prefix: bool = False
    notes: str = ""
    required_for: tuple[str, ...] = ()


SOURCES: dict[str, Source] = {
    "hgnc": Source(
        key="hgnc",
        verified=True,
        verified_on="2026-12-15",
        size_bytes=17074561,
        filename="hgnc_complete_set.txt",
        url="https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt",
        purpose="Gene symbols, aliases, previous symbols, protein names, gene groups.",
        required_for=("scrubbing", "all axes"),
        notes="Drives arm-3 scrubbing. Alias coverage here bounds scrubbing quality.",
    ),
    "goa_human": Source(
        key="goa_human",
        verified=True,
        verified_on="2026-12-15",
        size_bytes=15041996,
        filename="goa_human.gaf.gz",
        url="https://current.geneontology.org/annotations/goa_human.gaf.gz",
        purpose="First experimental GO annotation date (PRIMARY literature-depth axis).",
        required_for=("axis:first_experimental_annotation_year",),
        notes=(
            "GAF 2.2. Column 14 is the annotation date (YYYYMMDD); column 7 the evidence "
            "code. 'current' tracks the latest release -- pin the release in the manifest, "
            "since the earliest-date field can change between releases as annotations are "
            "revised."
        ),
    ),
    "go_basic": Source(
        key="go_basic",
        verified=True,
        verified_on="2026-12-19",
        size_bytes=32227785,
        filename="go-basic.obo",
        url="https://current.geneontology.org/ontology/go-basic.obo",
        purpose="The GO term graph: ancestors, names and aspects, for slim mapping.",
        required_for=("arms:distant_pairing", "arms:near_pairing", "arms:coarse_class"),
        notes=(
            "The 'basic' release is the right one here: it is filtered to is_a and "
            "part_of and is guaranteed acyclic, so walking ancestors terminates and a "
            "term's slim category does not depend on which regulates-edge was followed. "
            "Only the term graph is taken from this file -- the annotations come from "
            "goa_human."
        ),
    ),
    "goslim_generic": Source(
        key="goslim_generic",
        verified=True,
        verified_on="2026-12-19",
        size_bytes=125864,
        filename="goslim_generic.obo",
        url="https://current.geneontology.org/ontology/subsets/goslim_generic.obo",
        purpose="The official generic GO slim: the coarse category vocabulary.",
        required_for=("arms:distant_pairing", "arms:coarse_class"),
        notes=(
            "PROJECT_SPEC.md 3.1 asks for a 'different GO slim category' constraint. "
            "Without this file the only available surrogate was the gene's most-annotated "
            "GO term, which puts 60% of genes in GO:0005515 (protein binding) and leaves "
            "1,114 singleton categories -- see prereg/deviations.md 29. This file is the "
            "real vocabulary: a few dozen terms per aspect, applied uniformly."
        ),
    ),
    "gene2pubmed": Source(
        key="gene2pubmed",
        verified=True,
        verified_on="2026-12-15",
        size_bytes=295373457,
        filename="gene2pubmed.gz",
        url="https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene2pubmed.gz",
        purpose="Publication count per gene (distinct PMIDs).",
        required_for=("axis:publication_count",),
        notes="All taxa; filter to tax_id 9606. Maps Entrez GeneID -> PMID.",
    ),
    "gene_info_human": Source(
        key="gene_info_human",
        verified=True,
        verified_on="2026-12-15",
        size_bytes=5185642,
        filename="Homo_sapiens.gene_info.gz",
        url="https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz",
        purpose="Entrez GeneID <-> symbol mapping, and the short gene description.",
        required_for=("axis:publication_count", "axis:description_availability"),
    ),
    "string_links": Source(
        key="string_links",
        verified=True,
        verified_on="2026-12-15",
        size_bytes=83164437,
        filename="9606.protein.links.v12.0.txt.gz",
        url="https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz",
        purpose="Network hub degree (confounder) and distance constraints for pairing.",
        required_for=("confounder:hub_degree", "pairing"),
        notes="Space-separated. Threshold combined_score before computing degree.",
    ),
    "string_info": Source(
        key="string_info",
        verified=True,
        verified_on="2026-12-15",
        size_bytes=1970090,
        filename="9606.protein.info.v12.0.txt.gz",
        url="https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz",
        purpose="STRING protein ID -> preferred gene name.",
        required_for=("confounder:hub_degree", "pairing"),
    ),
    "depmap_gene_effect": Source(
        key="depmap_gene_effect",
        verified=True,
        verified_on="2026-12-16",
        size_bytes=419330454,
        filename="CRISPRGeneEffect.csv",
        url="https://ndownloader.figshare.com/files/46489063",
        purpose="Gene effect score (essentiality confounder).",
        required_for=("confounder:essentiality",),
        notes=(
            "DepMap 24Q2 Public, via figshare+ article 25880521, "
            "doi:10.25452/figshare.plus.25880521.v1, published 2024-05-23. The URL is "
            "the per-file-version figshare downloader, which is stable; "
            "depmap.org/portal serves a bot-verification interstitial to automated "
            "clients and issues file links per release behind a picker, so it has no "
            "URL to record. 24Q2 is the release this registry already named. Gene "
            "effect scores shift between releases: do not mix this with a "
            "common-essentials list from another one."
        ),
    ),
    "depmap_common_essentials": Source(
        key="depmap_common_essentials",
        verified=True,
        verified_on="2026-12-16",
        size_bytes=27964,
        filename="CRISPRInferredCommonEssentials.csv",
        url="https://ndownloader.figshare.com/files/46489597",
        purpose="Common-essential flag (essentiality stratum).",
        required_for=("confounder:essentiality",),
        notes=(
            "Same DepMap release as the gene effect matrix (24Q2 Public, figshare+ "
            "article 25880521). Do not mix releases. 2,023 genes, one per line, "
            "formatted 'SYMBOL (entrez)' under an 'Essentials' header."
        ),
    ),
    "pharos_tdl_uniprot": Source(
        key="pharos_tdl_uniprot",
        verified=True,
        verified_on="2026-12-16",
        size_bytes=398370,
        filename="PharosTCRD_UniProt_Mapping.tsv",
        url="https://unmtid-dbs.net/download/TCRD/PharosTCRD_UniProt_Mapping.tsv",
        purpose="Target Development Level per UniProt accession (headline stratum, axis 3).",
        required_for=("axis:tdl",),
        notes=(
            "TCRD v6.13.4, release date 2022-09-08. 20,412 rows, one per Pharos "
            "target, which is exactly the target count the live API reports. Keyed "
            "by UniProt accession, so `scripts/fetch_pharos.py` joins it to HGNC "
            "symbols (98.5% of protein-coding genes get a TDL) and writes "
            "pharos_targets.tsv, which is what the strata builder reads. "
            "Per-level counts differ from the live Pharos facets (Tdark 5,679 here "
            "vs 5,501 live; Tbio 12,058 vs 12,303) because this is a pinned 2022 "
            "release and genes have since moved out of Tdark as they were "
            "characterised -- the totals agree exactly. A pinned, hashable release "
            "is what PROJECT_SPEC.md asks for; the live GraphQL API offers no "
            "release identifier and its record layer is frequently unavailable."
        ),
    ),
    "pharos_tdl": Source(
        key="pharos_tdl",
        filename="pharos_targets.tsv",
        url=None,
        purpose="Target Development Level: Tclin/Tchem/Tbio/Tdark (headline stratum).",
        manual=True,
        required_for=("axis:tdl",),
        notes=(
            "Derived, not downloaded: `make fetch-pharos` fetches "
            "`pharos_tdl_uniprot` and joins it to HGNC symbols. Tdark is the "
            "operational definition of 'literature-thin' (PROJECT_SPEC.md §4.1). "
            "Routes rejected on 2026-12-16, recorded so they are not retried: "
            "pharos.nih.gov/targets returns 403 to automated clients; the TCRD dump "
            "its download link points at is 7.95 GB of MySQL for one column; and the "
            "GraphQL API cannot be pinned (no release id, nothing to checksum) and "
            "its record layer is frequently unavailable, failing with HTTP 200, "
            "'targets': null and no errors key -- which a pager reads as end-of-data, "
            "writing a truncated table that looks complete and, because results are "
            "ordered, is 98% Tdark."
        ),
    ),
    "kg_sentences": Source(
        key="kg_sentences",
        filename="kg_sentences.json",
        url="https://huggingface.co/google/cellgemma-e4b/resolve/main/kg_sentences.json",
        verified=True,
        verified_on="2026-12-15",
        size_bytes=30786275,
        purpose=(
            "The knowledge-graph sentences the model is actually given. Source material "
            "for every arm, and the 'description availability/length' axis that is "
            "closest to what the model sees."
        ),
        required_for=("arms", "axis:description_length"),
        notes=(
            "Ships inside the google/cellgemma-e4b snapshot, which is Apache 2.0 and "
            "ungated, so this is a direct download rather than a manual step. Without it "
            "there is no arm 1, and therefore no experiment."
        ),
    ),
    "wikicrow2_listing": Source(
        key="wikicrow2_listing",
        filename="wikicrow2_listing.json",
        url=None,
        purpose="The pin for the WikiCrow corpus: per-object md5 and size.",
        manual=True,
        required_for=("axis:wikicrow_presence",),
        notes=(
            "Derived, not downloaded: `make fetch-wikicrow` saves the bucket's own JSON "
            "listing here. The bucket publishes no release identifier, so this file is "
            "what pins the corpus -- it carries an md5 and a size for each of the 19,249 "
            "objects, and the fetch script verifies every article against it."
        ),
    ),
    "wikicrow2_index": Source(
        key="wikicrow2_index",
        filename="wikicrow2_index.tsv",
        url=None,
        purpose="Reference-corpus presence and entry length (axis 5).",
        manual=True,
        required_for=("axis:wikicrow_presence",),
        notes=(
            "Derived, not downloaded: `make fetch-wikicrow` lists the public bucket "
            "gs://fh-public/wikicrow2/, downloads all 19,249 per-gene articles "
            "(verifying each against the bucket's own md5), and writes this index of "
            "symbol -> character count. The index is what the strata builder reads, so "
            "the table's input is one small hashable file rather than 19,249 objects, "
            "exactly as `pharos_tdl` is derived from `pharos_tdl_uniprot`. The corpus "
            "itself lands in data/strata/wikicrow2/ and is gitignored."
        ),
    ),
    "wikicrow2_corpus": Source(
        key="wikicrow2_corpus",
        prefix=True,
        filename="wikicrow2/",
        url="https://storage.googleapis.com/fh-public/wikicrow2/",
        verified=True,
        verified_on="2026-12-18",
        size_bytes=152_300_000,
        purpose="The WikiCrow gene-summary corpus CellGemma was pretrained on.",
        manual=True,
        required_for=("axis:wikicrow_presence",),
        notes=(
            "A bucket prefix, not a file: 19,249 per-gene .txt objects totalling "
            "~152 MB, dated 2024-10-23, covering 98.9% of approved protein-coding HGNC "
            "symbols. This is the release reference [51] of the CellGemma technical "
            "report (Skarlinski et al., arXiv:2409.13740) names in its data-availability "
            "statement, and the report lists WikiCrow as 10% of the pretraining mixture. "
            "The per-object md5 comes from the bucket's JSON listing, which "
            "`scripts/fetch_wikicrow.py` saves as wikicrow2_listing.json; size_bytes "
            "here is the corpus total and is not checked by the single-file size "
            "tripwire. 672 articles are zero bytes -- generation failures, not thin "
            "genes, since MYC is among them -- and are read as absent (see "
            "descriptions.load_wikicrow_index)."
        ),
    ),
    "wikicrow": Source(
        key="wikicrow",
        prefix=True,
        filename="wikicrow_v1_rejected/",
        url="https://storage.googleapis.com/fh-public/wikicrow/",
        purpose="REJECTED earlier WikiCrow release; kept so it is not re-adopted.",
        manual=True,
        required_for=(),
        notes=(
            "Do not use this release as a depth axis. 19,255 objects dated 2023-12-08. "
            "The 2023 run deliberately skipped genes that already had good Wikipedia "
            "articles and left a placeholder instead, so the best-studied genes get the "
            "*shortest* files: TP53 220 B, EGFR 249 B, KRAS 221 B, GAPDH 259 B, all "
            "sharing a 217-character boilerplate prefix. Median length is 232 B for a "
            "panel of famous genes against 236 B for C#orf# genes -- no discrimination "
            "at all, and if anything inverted. Spearman against wikicrow2 length is "
            "0.13, and below 500 B the two releases' gene sets overlap with Jaccard "
            "0.011, so the choice of release very nearly *is* the axis. Recorded with "
            "evidence (2026-12-18) because this release predates the model and so looks "
            "like the safer pick; it is not. Use wikicrow2_corpus."
        ),
    ),
}


def get_source(key: str) -> Source:
    if key not in SOURCES:
        raise KeyError(f"unknown source {key!r}; known: {sorted(SOURCES)}")
    return SOURCES[key]


def source_path(key: str, root: str | Path = "data/strata") -> Path:
    """Where a source file is expected on disk."""
    return Path(root) / get_source(key).filename
