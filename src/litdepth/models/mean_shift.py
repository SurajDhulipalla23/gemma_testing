"""The mean-shift baseline — the reference point for every arm.

PROJECT_SPEC.md §2 and §6.1: the model is *handed* the dataset-wide mean shift in its
prompt. Every arm must therefore be reported as a delta over this baseline, never raw,
and the baseline must be recomputed on the same split as the arm it is compared with.

Its literature-depth slope should be near flat by construction, which makes it the
sanity anchor for the LDS comparison in §7.
"""

from __future__ import annotations

import numpy as np

from litdepth.data.datasets import Perturbation, PerturbationDataset
from litdepth.models.base import Prediction

__all__ = ["MeanShiftBaseline"]


class MeanShiftBaseline:
    """Predicts the same dataset-wide mean shift for every perturbation."""

    def __init__(self, *, name: str = "mean_shift", shift: np.ndarray | None = None):
        self.name = name
        self._shift = None if shift is None else np.asarray(shift, dtype=float)
        self._n_train = 0

    def fit(self, dataset: PerturbationDataset, perturbations=None) -> MeanShiftBaseline:
        """Compute the mean shift from a set of perturbations.

        Prefer fitting on the *training* perturbations of a split. Fitting on the
        evaluation perturbations themselves would leak the answer into the baseline and
        inflate it — and since every arm is reported relative to the baseline, that
        would deflate every arm's apparent skill.
        """
        perts = list(perturbations) if perturbations is not None else list(dataset.perturbations)
        if not perts:
            raise ValueError("cannot fit the mean-shift baseline on zero perturbations")
        self._shift = np.vstack([p.true_lfc for p in perts]).mean(axis=0)
        self._n_train = len(perts)
        return self

    def shift_for(self, dataset: PerturbationDataset) -> np.ndarray:
        """The shift vector, falling back to the dataset's shipped ``mean_delta_global``."""
        if self._shift is not None:
            return self._shift
        if dataset.mean_delta_global is not None:
            return np.asarray(dataset.mean_delta_global, dtype=float)
        raise RuntimeError(
            f"no mean shift available for {dataset.name}: fit the baseline or supply "
            "mean_delta_global"
        )

    def predict(
        self,
        perturbation: Perturbation,
        dataset: PerturbationDataset,
        *,
        arm_id: str = "1",
    ) -> Prediction:
        return Prediction(
            pert_id=perturbation.pert_id,
            arm_id=arm_id,
            lfc=self.shift_for(dataset).copy(),
            model=self.name,
            meta={
                "n_train_perturbations": self._n_train,
                "source": "fitted" if self._shift is not None else "mean_delta_global",
            },
        )

    @property
    def n_train(self) -> int:
        """Number of perturbations the shift was averaged over."""
        return self._n_train
