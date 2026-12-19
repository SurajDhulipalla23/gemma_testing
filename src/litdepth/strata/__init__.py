"""Literature-depth strata: GOA, gene2pubmed, Pharos TDL, DepMap and STRING loaders."""

from litdepth.strata.build import (
    SanityReport,
    StrataInputs,
    build_strata_table,
    sanity_check_strata,
    write_strata_table,
)
from litdepth.strata.depmap import gene_effect_scores, load_common_essentials
from litdepth.strata.descriptions import (
    WIKICROW_MIN_CHARS,
    describe_sentences,
    load_gene_info_descriptions,
    load_kg_sentences,
    load_wikicrow_empty,
    load_wikicrow_index,
)
from litdepth.strata.fetch import (
    FetchError,
    FetchResult,
    download_source,
    fetch_sources,
    verify_local_file,
    write_manifest,
)
from litdepth.strata.function import (
    FunctionAnnotations,
    family_labels,
    most_specific,
    read_function_annotations,
    specific_mf_labels,
)
from litdepth.strata.gene2pubmed import load_entrez_symbol_map, publication_counts
from litdepth.strata.goa import (
    EXPERIMENTAL_EVIDENCE_CODES,
    annotation_year_table,
    first_experimental_annotation_year,
    go_slim_categories,
)
from litdepth.strata.obo import Ontology, load_slim_ids, map_to_slim, parse_obo
from litdepth.strata.pharos import TDL_LEVELS, load_tdl, tdl_is_thin
from litdepth.strata.sources import SOURCES, Source, source_path
from litdepth.strata.string_db import build_graph, degree_table, load_string_aliases

__all__ = [
    "FunctionAnnotations",
    "Ontology",
    "family_labels",
    "load_slim_ids",
    "map_to_slim",
    "most_specific",
    "parse_obo",
    "read_function_annotations",
    "specific_mf_labels",
    "FetchError",
    "FetchResult",
    "download_source",
    "fetch_sources",
    "verify_local_file",
    "write_manifest",
    "SanityReport",
    "StrataInputs",
    "build_strata_table",
    "sanity_check_strata",
    "write_strata_table",
    "gene_effect_scores",
    "load_common_essentials",
    "describe_sentences",
    "load_gene_info_descriptions",
    "load_kg_sentences",
    "load_wikicrow_index",
    "WIKICROW_MIN_CHARS",
    "load_wikicrow_empty",
    "load_entrez_symbol_map",
    "publication_counts",
    "EXPERIMENTAL_EVIDENCE_CODES",
    "annotation_year_table",
    "first_experimental_annotation_year",
    "go_slim_categories",
    "TDL_LEVELS",
    "load_tdl",
    "tdl_is_thin",
    "SOURCES",
    "Source",
    "source_path",
    "build_graph",
    "degree_table",
    "load_string_aliases",
]
