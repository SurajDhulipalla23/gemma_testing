"""Metrics (PROJECT_SPEC.md §6.1).

* **Pearson Δ** on the log-fold-change / residual delta. Primary.
* **Top-k DE gene overlap**, k in {50, 100} — Jaccard and signed recall.
* **Direction accuracy** on the top-k true DE genes.
* **Mean-shift baseline** on every split, reported alongside every arm.

Everything is reported as a **delta over the mean-shift baseline**, not raw, because the
baseline is handed to the model in its own prompt (§2, §6.1).

On the exact definition of Pearson Δ
-----------------------------------
The model card reports "Pearson Δ" without defining its aggregation. The two plausible
readings — correlate per perturbation then average, or pool all (perturbation, gene)
pairs and correlate once — give materially different numbers. This module implements
both and defaults to per-perturbation averaging, which matches the card's reported ±
spread being computed across perturbations. **Phase 0 pins this empirically**: whichever
reading reproduces the card's values is the one the preregistration freezes. Until then,
treat the choice as unverified, not as settled.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

__all__ = [
    "pearson_delta",
    "pearson_per_perturbation",
    "top_k_overlap",
    "direction_accuracy",
    "MetricResult",
    "evaluate_predictions",
    "DEFAULT_K_VALUES",
    "AggregationMode",
]

AggregationMode = Literal["per_perturbation", "pooled"]
DEFAULT_K_VALUES: tuple[int, ...] = (50, 100)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson r with explicit degenerate handling.

    Returns NaN (never 0.0) when either vector is constant: a constant prediction has
    *undefined* correlation, and silently scoring it 0 would mix "no signal" with
    "wrong signal" in the averages.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.size < 2:
        return float("nan")
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return float("nan")
    a, b = a[mask], b[mask]
    a_c, b_c = a - a.mean(), b - b.mean()
    denom = np.sqrt((a_c**2).sum() * (b_c**2).sum())
    if denom <= 1e-12:
        return float("nan")
    return float((a_c * b_c).sum() / denom)


def pearson_per_perturbation(
    predicted: Sequence[np.ndarray],
    observed: Sequence[np.ndarray],
) -> np.ndarray:
    """Per-perturbation Pearson r between predicted and observed delta vectors."""
    if len(predicted) != len(observed):
        raise ValueError(f"count mismatch: {len(predicted)} predictions, {len(observed)} targets")
    return np.array([_pearson(p, o) for p, o in zip(predicted, observed)], dtype=float)


def pearson_delta(
    predicted: Sequence[np.ndarray],
    observed: Sequence[np.ndarray],
    *,
    aggregate: AggregationMode = "per_perturbation",
) -> float:
    """Pearson Δ, aggregated per the chosen mode.

    ``per_perturbation``: correlate within each perturbation, then average (NaNs
    dropped). ``pooled``: concatenate all (perturbation, gene) pairs and correlate once.
    """
    if aggregate == "per_perturbation":
        rs = pearson_per_perturbation(predicted, observed)
        finite = rs[np.isfinite(rs)]
        return float(finite.mean()) if finite.size else float("nan")
    if aggregate == "pooled":
        if not predicted:
            return float("nan")
        return _pearson(
            np.concatenate([np.ravel(p) for p in predicted]),
            np.concatenate([np.ravel(o) for o in observed]),
        )
    raise ValueError(f"unknown aggregate {aggregate!r}")


def _top_k_indices(vec: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest-|value| entries, ranked by magnitude."""
    v = np.abs(np.asarray(vec, dtype=float))
    k = min(k, v.size)
    if k <= 0:
        return np.zeros(0, dtype=int)
    idx = np.argpartition(-v, k - 1)[:k]
    return idx[np.argsort(-v[idx], kind="stable")]


def top_k_overlap(
    predicted: np.ndarray,
    observed: np.ndarray,
    k: int = 50,
) -> dict[str, float]:
    """Top-k DE gene overlap: Jaccard, recall, and signed recall.

    ``signed_recall`` counts a gene as recovered only when it appears in both top-k sets
    *and* the predicted direction matches — the stricter and more informative quantity,
    since getting the gene right but the sign wrong is not a useful prediction.
    """
    pred = np.asarray(predicted, dtype=float)
    obs = np.asarray(observed, dtype=float)
    if pred.shape != obs.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {obs.shape}")

    pred_idx = _top_k_indices(pred, k)
    obs_idx = _top_k_indices(obs, k)
    pred_set, obs_set = set(pred_idx.tolist()), set(obs_idx.tolist())
    if not obs_set:
        return {
            "jaccard": float("nan"),
            "recall": float("nan"),
            "signed_recall": float("nan"),
            "k": float(k),
        }

    inter = pred_set & obs_set
    union = pred_set | obs_set
    signed = sum(1 for i in inter if np.sign(pred[i]) == np.sign(obs[i]) and obs[i] != 0)
    return {
        "jaccard": len(inter) / len(union) if union else float("nan"),
        "recall": len(inter) / len(obs_set),
        "signed_recall": signed / len(obs_set),
        "k": float(k),
    }


def direction_accuracy(predicted: np.ndarray, observed: np.ndarray, k: int = 50) -> float:
    """Share of the top-k *true* DE genes whose predicted sign is correct."""
    pred = np.asarray(predicted, dtype=float)
    obs = np.asarray(observed, dtype=float)
    idx = _top_k_indices(obs, k)
    if idx.size == 0:
        return float("nan")
    nonzero = idx[obs[idx] != 0]
    if nonzero.size == 0:
        return float("nan")
    return float(np.mean(np.sign(pred[nonzero]) == np.sign(obs[nonzero])))


@dataclass
class MetricResult:
    """Metrics for one (arm, model, split), with the baseline attached.

    No arm result is interpretable without its baseline (§6.1), so the baseline is a
    field here rather than something a caller may forget to join on.
    """

    arm_id: str
    model: str
    split: str
    n_perturbations: int
    pearson_delta: float
    baseline_pearson_delta: float | None = None
    per_perturbation: dict[str, float] = field(default_factory=dict)
    top_k: dict[str, float] = field(default_factory=dict)
    direction: dict[str, float] = field(default_factory=dict)
    aggregate: str = "per_perturbation"
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def pearson_delta_over_baseline(self) -> float:
        """The headline quantity: accuracy delta over the mean-shift baseline."""
        if self.baseline_pearson_delta is None:
            return float("nan")
        return self.pearson_delta - self.baseline_pearson_delta

    def to_dict(self) -> dict[str, object]:
        return {
            "arm_id": self.arm_id,
            "model": self.model,
            "split": self.split,
            "n_perturbations": self.n_perturbations,
            "pearson_delta": self.pearson_delta,
            "baseline_pearson_delta": self.baseline_pearson_delta,
            "pearson_delta_over_baseline": self.pearson_delta_over_baseline,
            "aggregate": self.aggregate,
            **{f"top_k_{k}": v for k, v in self.top_k.items()},
            **{f"direction_{k}": v for k, v in self.direction.items()},
            **self.extra,
        }


def evaluate_predictions(
    predicted: Mapping[str, np.ndarray],
    observed: Mapping[str, np.ndarray],
    *,
    arm_id: str = "1",
    model: str = "",
    split: str = "",
    baseline: Mapping[str, np.ndarray] | None = None,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    aggregate: AggregationMode = "per_perturbation",
) -> MetricResult:
    """Compute every metric for a set of per-perturbation predictions.

    Keys are perturbation ids; only ids present in both mappings are scored, and the
    count actually scored is recorded so a silent drop cannot inflate a mean.
    """
    ids = sorted(set(predicted) & set(observed))
    if not ids:
        raise ValueError("no perturbation ids in common between predictions and observations")

    preds = [np.asarray(predicted[i], dtype=float) for i in ids]
    obs = [np.asarray(observed[i], dtype=float) for i in ids]

    per_pert = pearson_per_perturbation(preds, obs)
    result = MetricResult(
        arm_id=arm_id,
        model=model,
        split=split,
        n_perturbations=len(ids),
        pearson_delta=pearson_delta(preds, obs, aggregate=aggregate),
        per_perturbation={i: float(r) for i, r in zip(ids, per_pert)},
        aggregate=aggregate,
    )

    for k in k_values:
        overlaps = [top_k_overlap(p, o, k=k) for p, o in zip(preds, obs)]
        for metric in ("jaccard", "recall", "signed_recall"):
            values = np.array([o[metric] for o in overlaps], dtype=float)
            finite = values[np.isfinite(values)]
            result.top_k[f"{metric}@{k}"] = float(finite.mean()) if finite.size else float("nan")
        dirs = np.array([direction_accuracy(p, o, k=k) for p, o in zip(preds, obs)], dtype=float)
        finite_dirs = dirs[np.isfinite(dirs)]
        result.direction[f"acc@{k}"] = (
            float(finite_dirs.mean()) if finite_dirs.size else float("nan")
        )

    if baseline is not None:
        base_ids = [i for i in ids if i in baseline]
        if base_ids:
            result.baseline_pearson_delta = pearson_delta(
                [np.asarray(baseline[i], dtype=float) for i in base_ids],
                [np.asarray(observed[i], dtype=float) for i in base_ids],
                aggregate=aggregate,
            )
            result.extra["n_baseline_perturbations"] = len(base_ids)

    return result
