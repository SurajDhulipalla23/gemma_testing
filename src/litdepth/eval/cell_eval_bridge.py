"""Bridge to Arc's ``cell-eval`` metrics (PDS, DES, MAE) for the VCC dataset.

PROJECT_SPEC.md §5 and §6.1: the VCC dataset exists in this study to enable reporting
the challenge's own metrics, for comparability with the leaderboard.

``cell-eval`` is an optional dependency with its own API surface, and that API is not
pinned here. Rather than guess at it, this module adapts what is available and
**reports unavailability explicitly** so a missing dependency can never be mistaken for
a metric value of zero.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["CellEvalResult", "cell_eval_available", "compute_cell_eval_metrics"]


@dataclass
class CellEvalResult:
    """Arc ``cell-eval`` metrics, or a stated reason they are unavailable."""

    available: bool
    metrics: dict[str, float] = field(default_factory=dict)
    reason: str = ""
    backend: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_eval_available": self.available,
            "cell_eval_backend": self.backend,
            "cell_eval_reason": self.reason,
            **{f"cell_eval_{k}": v for k, v in self.metrics.items()},
        }


def cell_eval_available() -> bool:
    try:
        import cell_eval  # noqa: F401
    except ImportError:
        return False
    return True


def compute_cell_eval_metrics(
    predicted: Mapping[str, np.ndarray],
    observed: Mapping[str, np.ndarray],
    *,
    genes: list[str] | None = None,
) -> CellEvalResult:
    """Compute PDS/DES/MAE via ``cell-eval`` when installed.

    Returns ``available=False`` with a reason otherwise. MAE is computed locally in
    that case, since it is unambiguous and needs no external package; PDS and DES are
    not reimplemented, because a reimplementation that differs from the leaderboard's
    would defeat the only purpose of reporting them.
    """
    ids = sorted(set(predicted) & set(observed))
    if not ids:
        raise ValueError("no perturbation ids in common")

    pred = np.vstack([np.asarray(predicted[i], dtype=float) for i in ids])
    obs = np.vstack([np.asarray(observed[i], dtype=float) for i in ids])
    local_mae = float(np.mean(np.abs(pred - obs)))

    if not cell_eval_available():
        return CellEvalResult(
            available=False,
            metrics={"mae": local_mae},
            reason=(
                "cell-eval is not installed (`pip install -e '.[celleval]'`). MAE is "
                "computed locally; PDS and DES are NOT reimplemented, because a local "
                "reimplementation would not be comparable with the VCC leaderboard, "
                "which is the only reason to report them."
            ),
            backend="local-mae-only",
        )

    import cell_eval  # type: ignore[import-not-found]

    # The package's entry point has changed across versions; try the documented ones and
    # report precisely what was tried rather than failing opaquely.
    attempted: list[str] = []
    for attr in ("evaluate", "compute_metrics", "score"):
        fn = getattr(cell_eval, attr, None)
        attempted.append(attr)
        if fn is None:
            continue
        try:
            raw = fn(pred, obs) if genes is None else fn(pred, obs, genes=genes)
        except Exception as exc:  # noqa: BLE001 - surface the failure as data
            return CellEvalResult(
                available=False,
                metrics={"mae": local_mae},
                reason=f"cell_eval.{attr} raised {exc!r}",
                backend=f"cell_eval.{attr}",
            )
        metrics = {
            str(k).lower(): float(v)
            for k, v in (raw.items() if isinstance(raw, Mapping) else {})
            if isinstance(v, (int, float))
        }
        metrics.setdefault("mae", local_mae)
        return CellEvalResult(available=True, metrics=metrics, backend=f"cell_eval.{attr}")

    return CellEvalResult(
        available=False,
        metrics={"mae": local_mae},
        reason=f"cell_eval is installed but exposes none of {attempted}",
        backend="unknown",
    )
