"""Shared fixtures. Everything here is synthetic and offline."""

from __future__ import annotations

import numpy as np
import pytest

from litdepth.data import make_synthetic_dataset
from litdepth.genes import GeneRegistry
from litdepth.prompts import ArmBuilder, PromptTemplate, Scrubber, build_pairing

GENE_RECORDS = [
    {
        "symbol": "TP53",
        "name": "tumor protein p53",
        "alias_symbols": ["P53", "LFS1"],
        "prev_symbols": ["TRP53"],
        "uniprot_ids": ["P04637"],
        "gene_groups": ["p53 family"],
    },
    {
        "symbol": "MYC",
        "name": "MYC proto-oncogene, bHLH transcription factor",
        "alias_symbols": ["c-Myc", "bHLHe39"],
        "gene_groups": ["bHLH transcription factors"],
    },
    {
        "symbol": "SET",
        "name": "SET nuclear proto-oncogene",
        "alias_symbols": ["I2PP2A", "TAF-I"],
        "gene_groups": ["PP2A inhibitors"],
    },
    {
        "symbol": "KRAS",
        "name": "KRAS proto-oncogene, GTPase",
        "alias_symbols": ["KRAS2", "c-Ki-ras"],
        "gene_groups": ["RAS GTPases"],
    },
    {
        "symbol": "NKX2-1",
        "name": "NK2 homeobox 1",
        "alias_symbols": ["TTF1", "TITF1"],
        "gene_groups": ["NKX homeoboxes"],
    },
    {
        "symbol": "MAX",
        "name": "MYC associated factor X",
        "alias_symbols": ["bHLHd4"],
        "gene_groups": ["bHLH transcription factors"],
    },
]

SENTENCES = {
    "TP53": (
        "TP53 encodes tumor protein p53, a transcription factor that regulates apoptosis "
        "and the DNA damage response, and is mutated in Li-Fraumeni syndrome."
    ),
    "MYC": (
        "MYC is a bHLH transcription factor that heterodimerises with MAX to drive "
        "proliferation, and is amplified in many cancers."
    ),
    "SET": (
        "SET is a nuclear proto-oncogene whose product is an inhibitor of protein "
        "phosphatase 2A; the protein set is also called I2PP2A."
    ),
    "KRAS": (
        "KRAS is a small GTPase of the RAS family that activates the MAPK cascade in "
        "response to growth factor signalling."
    ),
    "NKX2-1": (
        "NKX2-1 is a homeobox transcription factor required for lung and thyroid development."
    ),
    "MAX": (
        "MAX is a bHLH leucine zipper protein that dimerises with MYC and MXD proteins "
        "to regulate transcription."
    ),
}

PARAPHRASES = {
    "TP53": (
        "Tumour protein p53, the product of TP53, is a transcription factor controlling "
        "apoptosis and the DNA damage response; it is mutated in Li-Fraumeni syndrome."
    ),
    "MYC": (
        "A bHLH transcription factor, MYC pairs with MAX to promote proliferation and is "
        "amplified across many cancers."
    ),
    "SET": (
        "A nuclear proto-oncogene, SET produces an inhibitor of protein phosphatase 2A, "
        "also known as I2PP2A."
    ),
    "KRAS": (
        "A small RAS-family GTPase, KRAS turns on the MAPK cascade downstream of growth "
        "factor signalling."
    ),
    "NKX2-1": (
        "A homeobox transcription factor, NKX2-1 is needed for development of the lung and thyroid."
    ),
    "MAX": (
        "A bHLH leucine zipper protein, MAX forms dimers with MYC and MXD proteins to "
        "control transcription."
    ),
}

# Balanced 2/2/2 across categories. A skewed distribution (say 4 nucleus and 2 others)
# makes a complete distant pairing genuinely infeasible rather than merely hard, which
# is a property of the gene set, not a matcher bug -- see test_pairing.py.
GO_SLIM = {
    "TP53": "nucleus",
    "MYC": "nucleus",
    "MAX": "cytoplasm",
    "SET": "cytoplasm",
    "KRAS": "membrane",
    "NKX2-1": "membrane",
}

# Two levels of granularity, as §3.1 allows: a tight family (Pfam-like) and a broader
# shared molecular-function leaf. SET and KRAS share neither with anyone, so arm 9 is
# legitimately unbuildable for them -- which the harness must handle, not paper over.
FAMILIES = {
    "TP53": ["p53", "dna_binding_tf"],
    "MYC": ["bHLH", "dna_binding_tf"],
    "MAX": ["bHLH", "dna_binding_tf"],
    "NKX2-1": ["homeobox", "dna_binding_tf"],
    "SET": ["pp2a_inhibitor"],
    "KRAS": ["gtpase"],
}

COARSE_CLASSES = {
    "TP53": "a transcription factor",
    "MYC": "a transcription factor",
    "MAX": "a transcription factor",
    "SET": "a phosphatase inhibitor",
    "KRAS": "a small GTPase",
    "NKX2-1": "a transcription factor",
}


@pytest.fixture
def registry() -> GeneRegistry:
    return GeneRegistry.from_records(GENE_RECORDS)


@pytest.fixture
def sentences() -> dict[str, str]:
    return dict(SENTENCES)


@pytest.fixture
def scrubber(registry: GeneRegistry) -> Scrubber:
    return Scrubber(registry)


@pytest.fixture
def template() -> PromptTemplate:
    return PromptTemplate.for_testing()


@pytest.fixture
def arm_builder(registry: GeneRegistry, sentences: dict[str, str]) -> ArmBuilder:
    genes = list(SENTENCES)
    distant = build_pairing(genes, kind="distant", go_slim=GO_SLIM, seed=7)
    near = build_pairing(genes, kind="near", families=FAMILIES, seed=7)
    return ArmBuilder(
        registry,
        sentences,
        distant_pairing=distant,
        near_pairing=near,
        paraphrases=PARAPHRASES,
        coarse_classes=COARSE_CLASSES,
        seed=7,
    )


@pytest.fixture
def dataset():
    genes = [f"G{i:03d}" for i in range(40)]
    return make_synthetic_dataset(
        n_genes=40,
        n_perturbations=8,
        n_control_cells=5,
        gene_names=genes,
        perturbed_genes=genes[:8],
        seed=11,
    )


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)
