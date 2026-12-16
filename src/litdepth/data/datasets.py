"""Perturbation datasets: a common interface over Replogle/Nadig, VCC and Norman.

Only datasets with a shipped CellGemma decoder are used, to avoid the confound of
training a new decoder (PROJECT_SPEC.md §5). Each dataset uses its own decoder; per the
model card decoders do not transfer across assays with different normalization or
sequencing technology, so crossing them is blocked at the type level here
(:meth:`PerturbationDataset.check_decoder`).

Held-out discipline (§5): CellGemma was fine-tuned on these datasets. Where documented
held-out splits exist, use them; where they do not, the measurement is in-distribution
and :attr:`PerturbationDataset.in_distribution` records that so the write-up cannot
quietly imply generalization it has not tested.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "Perturbation",
    "PerturbationDataset",
    "DATASET_DECODERS",
    "make_synthetic_dataset",
    "DatasetError",
]


class DatasetError(RuntimeError):
    """Raised for dataset/decoder mismatches and malformed inputs."""


#: The decoder directories that actually ship in the ``google/cellgemma-e4b`` snapshot,
#: as listed at ``decoders/`` (verified 2026-12-15). Note there is **no**
#: ``nadig/replogle`` decoder: the Nadig & Replogle Perturb-seq group is split into one
#: decoder per cell line, so a Replogle dataset must name its cell line before it can be
#: scored. See prereg/deviations.md §11.
DECODER_NAMES: tuple[str, ...] = (
    "dong",
    "emeraldbay",
    "hepg2",
    "jurkat",
    "k562",
    "l1000",
    "norman",
    "parse",
    "rpe1",
    "sciplex",
    "tahoe",
    "tisch",
    "vcc",
)

#: Dataset -> the decoder that ships for it (PROJECT_SPEC.md §2, §5).
#:
#: Keys are cell-line-qualified for the Perturb-seq screens, because the decoders are.
#: A dataset key and its decoder are not interchangeable names for one thing: scoring
#: Replogle RPE1 with the K562 decoder is a silent domain error that still produces
#: plausible numbers, which is what :meth:`PerturbationDataset.check_decoder` exists to
#: prevent.
DATASET_DECODERS: dict[str, str] = {
    "replogle_k562": "k562",
    "replogle_rpe1": "rpe1",
    "replogle_hepg2": "hepg2",
    "replogle_jurkat": "jurkat",
    "nadig_k562": "k562",
    "nadig_rpe1": "rpe1",
    "vcc": "vcc",
    "norman": "norman",
}

#: Dataset names that name a screen but not a cell line. They are ambiguous rather than
#: unknown, and they get their own error so the fix is obvious.
AMBIGUOUS_DATASETS: dict[str, tuple[str, ...]] = {
    "replogle": ("replogle_k562", "replogle_rpe1", "replogle_hepg2", "replogle_jurkat"),
    "nadig": ("nadig_k562", "nadig_rpe1"),
}


def decoder_for_dataset(dataset: str) -> str:
    """Return the decoder that ships for ``dataset``, or raise explaining why not.

    A bare screen name such as ``"replogle"`` is refused rather than defaulted to one of
    its cell lines: picking K562 silently would score RPE1 perturbations with the wrong
    decoder's mean shift.
    """
    if dataset in DATASET_DECODERS:
        return DATASET_DECODERS[dataset]
    if dataset in AMBIGUOUS_DATASETS:
        raise DatasetError(
            f"dataset {dataset!r} names a screen, not a cell line, and the CellGemma "
            f"decoders are per cell line. Use one of: "
            f"{list(AMBIGUOUS_DATASETS[dataset])}."
        )
    raise DatasetError(
        f"unknown dataset {dataset!r}; known datasets are {sorted(DATASET_DECODERS)}"
    )


@dataclass(frozen=True)
class Perturbation:
    """One perturbation and its observed effect.

    ``true_lfc`` is the observed log-fold-change vector over the dataset gene universe —
    the target every metric is computed against.
    """

    pert_id: str
    genes: tuple[str, ...]
    true_lfc: np.ndarray
    n_cells: int = 0
    knockdown_efficiency: float | None = None
    split: str = ""

    def __post_init__(self) -> None:
        if not self.genes:
            raise DatasetError(f"perturbation {self.pert_id!r} has no perturbed genes")
        if self.true_lfc.ndim != 1:
            raise DatasetError(f"true_lfc for {self.pert_id!r} must be 1-D")

    @property
    def gene(self) -> str:
        """The perturbed gene, for single-gene perturbations."""
        if len(self.genes) != 1:
            raise DatasetError(f"{self.pert_id!r} perturbs {len(self.genes)} genes; use .genes")
        return self.genes[0]

    @property
    def is_combo(self) -> bool:
        return len(self.genes) > 1

    @property
    def effect_size(self) -> float:
        """L2 norm of the observed LFC vector — the true-effect-size confounder (§4.3)."""
        return float(np.linalg.norm(self.true_lfc))


@dataclass
class PerturbationDataset:
    """A dataset of perturbations sharing one gene universe and one decoder."""

    name: str
    genes: tuple[str, ...]
    perturbations: list[Perturbation]
    #: Mean control-cell expression over the gene universe.
    control_mean: np.ndarray
    #: Per-cell control expression, used to build the ``Source:`` field. Rows are cells.
    control_cells: np.ndarray | None = None
    #: Dataset-wide mean shift, which the model is *handed* in its prompt (§2).
    mean_delta_global: np.ndarray | None = None
    decoder: str = ""
    cell_line: str = ""
    #: True when no documented held-out split was used.
    in_distribution: bool = True
    splits: dict[str, list[str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = len(self.genes)
        if self.control_mean.shape != (n,):
            raise DatasetError(
                f"control_mean shape {self.control_mean.shape} != ({n},) for {self.name}"
            )
        for p in self.perturbations:
            if p.true_lfc.shape != (n,):
                raise DatasetError(f"{p.pert_id!r} true_lfc shape {p.true_lfc.shape} != ({n},)")
        if self.mean_delta_global is not None and self.mean_delta_global.shape != (n,):
            raise DatasetError("mean_delta_global shape does not match the gene universe")
        if not self.decoder:
            self.decoder = DATASET_DECODERS.get(self.name.lower(), "")

    # -- access ----------------------------------------------------------
    def __len__(self) -> int:
        return len(self.perturbations)

    @property
    def gene_index(self) -> dict[str, int]:
        return {g: i for i, g in enumerate(self.genes)}

    @property
    def perturbed_genes(self) -> list[str]:
        """Distinct perturbed gene symbols across the dataset."""
        out: set[str] = set()
        for p in self.perturbations:
            out.update(p.genes)
        return sorted(out)

    def by_id(self, pert_id: str) -> Perturbation:
        for p in self.perturbations:
            if p.pert_id == pert_id:
                return p
        raise KeyError(pert_id)

    def split(self, name: str) -> list[Perturbation]:
        """Perturbations in a named split.

        Raises when the split is unknown rather than silently returning everything —
        a run that thinks it is evaluating held-out data but is not would be the single
        most damaging silent failure in this project.
        """
        if name not in self.splits:
            raise DatasetError(
                f"{self.name} has no split {name!r}; known splits: {sorted(self.splits)}. "
                "If this dataset has no documented held-out split, evaluate the full set "
                "and set in_distribution=True rather than inventing a split."
            )
        wanted = set(self.splits[name])
        return [p for p in self.perturbations if p.pert_id in wanted]

    def check_decoder(self, decoder_name: str) -> None:
        """Refuse a decoder that does not belong to this dataset (§2)."""
        expected = self.decoder or DATASET_DECODERS.get(self.name.lower())
        if expected and decoder_name != expected:
            raise DatasetError(
                f"decoder {decoder_name!r} does not match dataset {self.name!r} "
                f"(expected {expected!r}). Per the model card, decoders do not transfer "
                "across assays with different normalization or sequencing technology."
            )

    def subset(
        self, pert_ids: Iterable[str], *, name_suffix: str = "subset"
    ) -> PerturbationDataset:
        wanted = set(pert_ids)
        keep = [p for p in self.perturbations if p.pert_id in wanted]
        if not keep:
            raise DatasetError("subset is empty")
        return PerturbationDataset(
            name=f"{self.name}:{name_suffix}",
            genes=self.genes,
            perturbations=keep,
            control_mean=self.control_mean,
            control_cells=self.control_cells,
            mean_delta_global=self.mean_delta_global,
            decoder=self.decoder,
            cell_line=self.cell_line,
            in_distribution=self.in_distribution,
            splits={k: [i for i in v if i in wanted] for k, v in self.splits.items()},
            notes=list(self.notes),
        )

    def baseline_vector(self) -> np.ndarray:
        """``max(0, control_mean + mean_delta_global)`` — the decoder's baseline.

        This is the ``control_expression`` side channel the ``ExpressionDecoder``
        receives (see :mod:`litdepth.models.cellgemma`). It is identical across arms by
        construction, which is what keeps the prompt surgery interpretable.
        """
        if self.mean_delta_global is None:
            return np.maximum(0.0, self.control_mean)
        return np.maximum(0.0, self.control_mean + self.mean_delta_global)

    def control_cell(self, index: int) -> np.ndarray:
        """Expression of one control cell, for the ``Source:`` field."""
        if self.control_cells is None:
            raise DatasetError(
                f"{self.name} has no per-cell control expression; the Source: field "
                "cannot be built. Load control cells (the model ships controls_sample.json)."
            )
        return np.asarray(self.control_cells[index], dtype=float)

    @property
    def n_control_cells(self) -> int:
        return 0 if self.control_cells is None else int(self.control_cells.shape[0])


def make_synthetic_dataset(
    *,
    n_genes: int = 64,
    n_perturbations: int = 12,
    n_control_cells: int = 8,
    name: str = "synthetic",
    seed: int = 0,
    gene_names: Sequence[str] | None = None,
    perturbed_genes: Sequence[str] | None = None,
) -> PerturbationDataset:
    """A small, deterministic dataset for tests and for exercising the runner.

    Not a simulation of biology — it exists so that metrics, caching, the runner and the
    statistical model can be tested end-to-end without any download or GPU.
    """
    rng = np.random.default_rng(seed)
    genes = tuple(gene_names or [f"G{i:04d}" for i in range(n_genes)])
    n_genes = len(genes)

    control_cells = np.abs(rng.normal(2.0, 1.0, size=(n_control_cells, n_genes)))
    control_mean = control_cells.mean(axis=0)
    mean_delta_global = rng.normal(0.0, 0.1, size=n_genes)

    pool = list(perturbed_genes or genes[: max(n_perturbations, 1)])
    perts: list[Perturbation] = []
    for i in range(n_perturbations):
        g = pool[i % len(pool)]
        lfc = rng.normal(0.0, 0.3, size=n_genes)
        # Give the perturbed gene itself a strong negative shift, as a knockdown would.
        if g in genes:
            lfc[genes.index(g)] -= 2.0
        perts.append(
            Perturbation(
                pert_id=f"{name}_pert_{i:03d}",
                genes=(g,),
                true_lfc=lfc,
                n_cells=int(rng.integers(20, 200)),
                knockdown_efficiency=float(rng.uniform(0.4, 0.95)),
                split="test",
            )
        )

    return PerturbationDataset(
        name=name,
        genes=genes,
        perturbations=perts,
        control_mean=control_mean,
        control_cells=control_cells,
        mean_delta_global=mean_delta_global,
        decoder="synthetic",
        cell_line="synthetic",
        in_distribution=True,
        splits={"test": [p.pert_id for p in perts]},
        notes=["synthetic fixture; not real data"],
    )
