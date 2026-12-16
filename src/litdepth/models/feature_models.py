"""Comparison models 2-4 (PROJECT_SPEC.md §7): same estimator, different knowledge.

* :class:`CoexpressionFeatures` — the closed-form linear operator (Zo-1 style). Features
  come from the control cells of the dataset itself: no pretraining corpus, no
  literature. This is the "architecture without prior knowledge" arm.
* :class:`StringFeatures` — the STRING-embedding linear model (SLIM style). Explicitly
  knowledge-driven, and **the key comparison**: if this collapses on literature-thin
  genes too, the bottleneck is the knowledge sources rather than the architecture, and
  the paper's claim widens from "CellGemma is a retriever" to "the field's
  prior-knowledge inputs are concentrated in well-studied genes."
* :class:`CuratedFeatures` — PRESAGE-style multi-source gene features, the thing shown
  to beat foundation-model embeddings.

Every feature provider reports :attr:`FeatureModel.missing_rate` — the share of
evaluated genes for which it had no features and fell back to the training mean. That
rate is itself a literature-depth effect and must be reported alongside the slope: a
knowledge source that simply has no row for thin genes "degrades" for a reason that is
not about modelling at all.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from litdepth.data.datasets import Perturbation, PerturbationDataset
from litdepth.models.base import Prediction, RidgeOperator

__all__ = [
    "CoexpressionFeatures",
    "StringFeatures",
    "CuratedFeatures",
    "FeatureModel",
    "spectral_embedding",
]


# -- feature providers ---------------------------------------------------------
class CoexpressionFeatures:
    """Gene features from control-cell coexpression. No external knowledge at all.

    The feature for gene *g* is its correlation profile against a fixed set of anchor
    genes, computed from the dataset's own control cells. Truncating to anchors keeps
    the feature dimension independent of the gene-universe size, so the ridge stays
    well-conditioned.
    """

    name = "coexpression"

    def __init__(
        self,
        dataset: PerturbationDataset,
        *,
        n_anchors: int = 128,
        seed: int = 0,
    ):
        if dataset.control_cells is None:
            raise ValueError(
                "coexpression features need per-cell control expression; this dataset "
                "has only the control mean"
            )
        X = np.asarray(dataset.control_cells, dtype=float)
        if X.shape[0] < 3:
            raise ValueError(
                f"need at least 3 control cells to estimate coexpression, got {X.shape[0]}"
            )
        # Anchors: the highest-variance genes, which carry the most information per
        # column. Deterministic given the data.
        variances = X.var(axis=0)
        n_anchors = min(n_anchors, X.shape[1])
        anchors = np.argsort(-variances, kind="stable")[:n_anchors]

        Xc = X - X.mean(axis=0, keepdims=True)
        sd = Xc.std(axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        Z = Xc / sd
        # corr(gene, anchor) over cells
        corr = (Z.T @ Z[:, anchors]) / max(X.shape[0] - 1, 1)
        self._matrix = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        self._index = dataset.gene_index
        self.dim = int(self._matrix.shape[1])
        self.seed = seed

    def features(self, gene: str) -> np.ndarray | None:
        idx = self._index.get(gene.upper())
        if idx is None:
            return None
        return self._matrix[idx]


class StringFeatures:
    """Gene features from a STRING network embedding. Explicitly knowledge-driven."""

    name = "string_embedding"

    def __init__(
        self,
        graph: Mapping[str, Iterable[str]],
        *,
        dim: int = 64,
        seed: int = 0,
    ):
        self._embedding, self._nodes = spectral_embedding(graph, dim=dim, seed=seed)
        self.dim = int(self._embedding.shape[1]) if self._embedding.size else dim
        self._node_index = {n: i for i, n in enumerate(self._nodes)}

    def features(self, gene: str) -> np.ndarray | None:
        idx = self._node_index.get(gene.upper())
        if idx is None:
            # A gene absent from STRING has no features at all. This is common for
            # literature-thin genes and is exactly what missing_rate tracks.
            return None
        return self._embedding[idx]


class CuratedFeatures:
    """PRESAGE-style multi-source curated gene features drawn from the strata table.

    Deliberately uses the *same* columns the analysis adjusts for, plus the literature
    axes themselves. That is the point: this model's inputs are curated knowledge, so
    its literature-depth slope measures how concentrated that knowledge is.
    """

    name = "curated_features"

    #: Columns used as features. Missing values are mean-imputed and flagged by an
    #: accompanying indicator column, so "no data" is a distinguishable state.
    DEFAULT_COLUMNS: tuple[str, ...] = (
        "log_pub_count",
        "depth_year",
        "tdl_rank",
        "kg_sentence_chars",
        "log1p_string_degree",
        "gene_effect",
        "n_experimental_annotations",
    )

    def __init__(
        self,
        strata: object,
        *,
        columns: Sequence[str] | None = None,
        include_missing_indicators: bool = True,
    ):
        import pandas as pd

        if not isinstance(strata, pd.DataFrame):
            raise TypeError("strata must be a pandas DataFrame from build_strata_table")
        cols = [c for c in (columns or self.DEFAULT_COLUMNS) if c in strata.columns]
        if not cols:
            raise ValueError(
                f"none of the requested feature columns are in the strata table; "
                f"available: {list(strata.columns)}"
            )
        frame = strata.set_index(strata["symbol"].str.upper())
        values = frame[cols].apply(pd.to_numeric, errors="coerce")
        missing = values.isna()
        filled = values.fillna(values.mean())

        blocks = [filled.to_numpy(dtype=float)]
        if include_missing_indicators:
            blocks.append(missing.to_numpy(dtype=float))
        self._matrix = np.hstack(blocks)
        self._index = {sym: i for i, sym in enumerate(frame.index)}
        self.dim = int(self._matrix.shape[1])
        self.columns = tuple(cols)

    def features(self, gene: str) -> np.ndarray | None:
        idx = self._index.get(gene.upper())
        if idx is None:
            return None
        return self._matrix[idx]


def spectral_embedding(
    graph: Mapping[str, Iterable[str]],
    *,
    dim: int = 64,
    seed: int = 0,
) -> tuple[np.ndarray, list[str]]:
    """Normalised-Laplacian spectral embedding of an undirected graph.

    Returns ``(embedding, nodes)`` with one row per node. Uses the leading eigenvectors
    of the normalised adjacency, which is adequate for a feature basis and avoids a
    dependency on a graph library.
    """
    nodes = sorted(
        {str(n).upper() for n in graph} | {str(m).upper() for nbrs in graph.values() for m in nbrs}
    )
    if not nodes:
        return np.zeros((0, dim)), []
    index = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)

    A = np.zeros((n, n), dtype=float)
    for node, nbrs in graph.items():
        i = index[str(node).upper()]
        for nb in nbrs:
            j = index[str(nb).upper()]
            A[i, j] = 1.0
            A[j, i] = 1.0

    deg = A.sum(axis=1)
    d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    N = A * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]

    # Symmetric: eigh is exact and deterministic.
    vals, vecs = np.linalg.eigh(N)
    order = np.argsort(-np.abs(vals))[: min(dim, n)]
    emb = vecs[:, order] * np.sqrt(np.abs(vals[order]))[None, :]
    del seed  # eigh is deterministic; seed kept for interface symmetry
    return np.ascontiguousarray(emb), nodes


# -- the model wrapper -----------------------------------------------------------
@dataclass
class FeatureModel:
    """A feature provider plus a closed-form ridge, as a :class:`PerturbationPredictor`."""

    provider: object
    alpha: float = 1.0
    name: str = ""
    operator: RidgeOperator = field(init=False)
    _missing: int = field(default=0, init=False)
    _seen: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.name = self.name or getattr(self.provider, "name", "feature_model")
        self.operator = RidgeOperator(self.alpha, name=self.name)

    def fit(self, perturbations: Sequence[Perturbation]) -> FeatureModel:
        """Fit on single-gene perturbations that have features.

        Combination perturbations are skipped: a single gene's feature row cannot
        represent a double knockdown, and averaging the two would invent a model the
        spec does not describe.
        """
        rows: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        for p in perturbations:
            if p.is_combo:
                continue
            f = self.provider.features(p.gene)  # type: ignore[attr-defined]
            if f is None:
                continue
            rows.append(np.asarray(f, dtype=float))
            targets.append(p.true_lfc)
        if len(rows) < 2:
            raise ValueError(
                f"{self.name}: only {len(rows)} training perturbations have features; "
                "cannot fit. For a knowledge-driven feature source this can itself be "
                "the finding — report the coverage rather than widening the threshold."
            )
        self.operator.fit(np.vstack(rows), np.vstack(targets))
        return self

    def predict(
        self,
        perturbation: Perturbation,
        dataset: PerturbationDataset,
        *,
        arm_id: str = "1",
    ) -> Prediction:
        del dataset
        genes = perturbation.genes
        feats = [self.provider.features(g) for g in genes]  # type: ignore[attr-defined]
        available = [f for f in feats if f is not None]
        self._seen += 1
        if not available:
            self._missing += 1
            lfc = self.operator.predict_one(None)
            missing = True
        else:
            # For a combo, average the per-gene predictions. Flagged in meta so the
            # bonus combination analysis (§5) can exclude them if wanted.
            lfc = np.mean([self.operator.predict_one(f) for f in available], axis=0)
            missing = False
        return Prediction(
            pert_id=perturbation.pert_id,
            arm_id=arm_id,
            lfc=lfc,
            model=self.name,
            meta={
                "features_missing": missing,
                "n_genes_with_features": len(available),
                "is_combo": perturbation.is_combo,
            },
        )

    @property
    def missing_rate(self) -> float:
        """Share of predictions that fell back to the training mean."""
        return self._missing / self._seen if self._seen else 0.0

    def reset_counters(self) -> None:
        self._missing = 0
        self._seen = 0
