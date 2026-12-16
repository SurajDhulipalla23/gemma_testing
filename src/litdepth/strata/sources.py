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
    "wikicrow": Source(
        key="wikicrow",
        filename="wikicrow/",
        url=None,
        purpose="Reference-corpus presence and entry length (axis 5).",
        manual=True,
        required_for=("axis:wikicrow_presence",),
        notes=(
            "CellGemma pretraining includes WikiCrow gene summaries. If the corpus is "
            "not obtainable, this axis is reported as unavailable -- do not substitute a "
            "proxy and call it corpus presence. Checked 2026-12-15: wikicrow.ai resolves "
            "(200), but the only release this project could confirm is the 240-article "
            "preview from the PaperQA2 paper, not the full ~20k-gene set. Treat axis 5 as "
            "unavailable until the full corpus is confirmed: a presence flag computed "
            "over 240 genes would read as 'absent' for almost every gene and would "
            "correlate with depth for the wrong reason."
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
