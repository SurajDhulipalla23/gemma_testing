"""Model interface and the shared closed-form estimator.

Every model in §7 is evaluated on identical splits and metrics, so they all implement
:class:`PerturbationPredictor`.

Three of the comparison models (closed-form linear operator, STRING-embedding linear
model, curated-knowledge features) differ **only in their gene features**, not in their
estimator. They therefore share :class:`RidgeOperator` rather than each re-deriving a
ridge fit. That is not just economy: holding the estimator fixed is what makes the key
comparison in §7 interpretable — if the STRING-feature model collapses on
literature-thin genes while the coexpression-feature model does not, the difference is
attributable to the knowledge source, not to the fitting procedure.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from litdepth.data.datasets import Perturbation, PerturbationDataset

__all__ = ["Prediction", "PerturbationPredictor", "RidgeOperator", "FeatureProvider"]


@dataclass
class Prediction:
    """A predicted log-fold-change vector plus whatever the model wants to record."""

    pert_id: str
    arm_id: str
    lfc: np.ndarray
    model: str = ""
    #: Free-form per-prediction diagnostics (parsed DEG counts, token counts, seeds).
    meta: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.lfc = np.asarray(self.lfc, dtype=float)
        if self.lfc.ndim != 1:
            raise ValueError(f"prediction lfc must be 1-D, got {self.lfc.shape}")


@runtime_checkable
class PerturbationPredictor(Protocol):
    """Anything that can predict an LFC vector for a perturbation."""

    name: str

    def predict(
        self,
        perturbation: Perturbation,
        dataset: PerturbationDataset,
        *,
        arm_id: str = "1",
    ) -> Prediction: ...


@runtime_checkable
class FeatureProvider(Protocol):
    """Maps a gene symbol to a fixed-length feature vector."""

    name: str
    dim: int

    def features(self, gene: str) -> np.ndarray | None: ...


class RidgeOperator:
    """Closed-form ridge from gene features to LFC vectors.

    Fits ``W`` minimising ``||F W - Y||_F^2 + alpha ||W||_F^2`` where ``F`` is the
    matrix of perturbed-gene features (one row per training perturbation) and ``Y`` the
    matrix of observed LFC vectors. Solved in closed form; no pretraining corpus and no
    iterative optimisation.

    Features are centred and scaled using training statistics only, and the target mean
    is restored at prediction time, so a model with uninformative features degrades to
    the training-mean prediction rather than to zero.
    """

    def __init__(self, alpha: float = 1.0, *, fit_intercept: bool = True, name: str = "ridge"):
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.name = name
        self.W: np.ndarray | None = None
        self.feature_mean_: np.ndarray | None = None
        self.feature_scale_: np.ndarray | None = None
        self.target_mean_: np.ndarray | None = None
        self.n_train_: int = 0

    def fit(self, features: np.ndarray, targets: np.ndarray) -> RidgeOperator:
        F = np.asarray(features, dtype=float)
        Y = np.asarray(targets, dtype=float)
        if F.ndim != 2 or Y.ndim != 2:
            raise ValueError(f"features {F.shape} and targets {Y.shape} must both be 2-D")
        if F.shape[0] != Y.shape[0]:
            raise ValueError(f"row mismatch: features {F.shape[0]} vs targets {Y.shape[0]}")
        if F.shape[0] < 2:
            raise ValueError("need at least 2 training perturbations")

        self.feature_mean_ = F.mean(axis=0) if self.fit_intercept else np.zeros(F.shape[1])
        scale = F.std(axis=0)
        # A constant feature carries no signal; scaling it by ~0 would blow it up.
        self.feature_scale_ = np.where(scale > 1e-12, scale, 1.0)
        self.target_mean_ = Y.mean(axis=0) if self.fit_intercept else np.zeros(Y.shape[1])

        Fc = (F - self.feature_mean_) / self.feature_scale_
        Yc = Y - self.target_mean_

        gram = Fc.T @ Fc + self.alpha * np.eye(Fc.shape[1])
        self.W = np.linalg.solve(gram, Fc.T @ Yc)
        self.n_train_ = F.shape[0]
        return self

    def predict_one(self, feature: np.ndarray | None) -> np.ndarray:
        """Predict for a single gene's features.

        ``None`` features (gene absent from the feature source) fall back to the
        training target mean. That fallback is *the* thing to watch in this study: a
        knowledge-driven feature source will hit it far more often on literature-thin
        genes, and the rate is recorded by the callers in
        :mod:`litdepth.models.feature_models`.
        """
        if self.W is None or self.target_mean_ is None:
            raise RuntimeError("RidgeOperator is not fitted")
        if feature is None:
            return self.target_mean_.copy()
        f = np.asarray(feature, dtype=float).reshape(1, -1)
        assert self.feature_mean_ is not None and self.feature_scale_ is not None
        if f.shape[1] != self.feature_mean_.shape[0]:
            raise ValueError(
                f"feature dim {f.shape[1]} != fitted dim {self.feature_mean_.shape[0]}"
            )
        fc = (f - self.feature_mean_) / self.feature_scale_
        return (fc @ self.W + self.target_mean_).ravel()

    def predict(self, features: Sequence[np.ndarray | None]) -> np.ndarray:
        return np.vstack([self.predict_one(f) for f in features])
