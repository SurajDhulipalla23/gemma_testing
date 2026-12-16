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
    #: True when the URL has been confirmed to resolve from this repo's test suite.
    #: Everything starts False: confirm with `make fetch-sources` and record the result.
    verified: bool = False
    manual: bool = False
    notes: str = ""
    required_for: tuple[str, ...] = ()


SOURCES: dict[str, Source] = {
    "hgnc": Source(
        key="hgnc",
        filename="hgnc_complete_set.txt",
        url="https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt",
        purpose="Gene symbols, aliases, previous symbols, protein names, gene groups.",
        required_for=("scrubbing", "all axes"),
        notes="Drives arm-3 scrubbing. Alias coverage here bounds scrubbing quality.",
    ),
    "goa_human": Source(
        key="goa_human",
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
        filename="gene2pubmed.gz",
        url="https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene2pubmed.gz",
        purpose="Publication count per gene (distinct PMIDs).",
        required_for=("axis:publication_count",),
        notes="All taxa; filter to tax_id 9606. Maps Entrez GeneID -> PMID.",
    ),
    "gene_info_human": Source(
        key="gene_info_human",
        filename="Homo_sapiens.gene_info.gz",
        url="https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz",
        purpose="Entrez GeneID <-> symbol mapping, and the short gene description.",
        required_for=("axis:publication_count", "axis:description_availability"),
    ),
    "string_links": Source(
        key="string_links",
        filename="9606.protein.links.v12.0.txt.gz",
        url="https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz",
        purpose="Network hub degree (confounder) and distance constraints for pairing.",
        required_for=("confounder:hub_degree", "pairing"),
        notes="Space-separated. Threshold combined_score before computing degree.",
    ),
    "string_info": Source(
        key="string_info",
        filename="9606.protein.info.v12.0.txt.gz",
        url="https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz",
        purpose="STRING protein ID -> preferred gene name.",
        required_for=("confounder:hub_degree", "pairing"),
    ),
    "depmap_gene_effect": Source(
        key="depmap_gene_effect",
        filename="CRISPRGeneEffect.csv",
        url=None,
        purpose="Gene effect score (essentiality confounder).",
        manual=True,
        required_for=("confounder:essentiality",),
        notes=(
            "Download from https://depmap.org/portal/data_page/ for a pinned release "
            "(e.g. 24Q2). Record the release name in the manifest: gene effect scores "
            "shift between releases."
        ),
    ),
    "depmap_common_essentials": Source(
        key="depmap_common_essentials",
        filename="CRISPRInferredCommonEssentials.csv",
        url=None,
        purpose="Common-essential flag (essentiality stratum).",
        manual=True,
        required_for=("confounder:essentiality",),
        notes="Same DepMap release as the gene effect matrix. Do not mix releases.",
    ),
    "pharos_tdl": Source(
        key="pharos_tdl",
        filename="pharos_targets.tsv",
        url=None,
        purpose="Target Development Level: Tclin/Tchem/Tbio/Tdark (headline stratum).",
        manual=True,
        required_for=("axis:tdl",),
        notes=(
            "Export from https://pharos.nih.gov/targets (batch download) or query the "
            "Pharos GraphQL API at https://pharos-api.ncats.io/graphql. Tdark is the "
            "operational definition of 'literature-thin' (PROJECT_SPEC.md §4.1)."
        ),
    ),
    "kg_sentences": Source(
        key="kg_sentences",
        filename="kg_sentences.json",
        url=None,
        purpose=(
            "The knowledge-graph sentences the model is actually given. Source material "
            "for every arm, and the 'description availability/length' axis that is "
            "closest to what the model sees."
        ),
        manual=True,
        required_for=("arms", "axis:description_length"),
        notes="Ships inside the google/cellgemma-e4b snapshot (~30.8 MB).",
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
            "proxy and call it corpus presence."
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
