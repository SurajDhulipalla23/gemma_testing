"""The resumable arm sweep (Phases 2-3).

Checkpoints and caches every generation, so a killed run resumes rather than restarts
(PROJECT_SPEC.md §8 Phase 3, §10). Records the exact rendered prompt for a sample of
cases in ``artifacts/prompt_samples/`` so reviewers can inspect them (§3).

The runner is also where the study's central invariant is *enforced* rather than merely
intended: for a given (dataset, cell), the ``Source:`` and ``Mean Global prediction:``
fields must be byte-identical across every arm. :class:`ArmSweep` fingerprints them and
raises if any arm perturbs them, because a difference there would mean an arm contrast
is no longer attributable to the perturbation description alone.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from litdepth.data.datasets import Perturbation, PerturbationDataset
from litdepth.eval.cache import CacheKey, GenerationCache, cache_key
from litdepth.models.cellgemma import CellGemmaPredictor
from litdepth.prompts.arms import ARM_IDS

__all__ = ["CachedBackend", "ArmSweep", "SweepResult", "SweepError"]


class SweepError(RuntimeError):
    """Raised when a sweep's invariants are violated."""


@dataclass
class CachedBackend:
    """Wraps a generation backend with the on-disk generation cache.

    Cache hits are returned without touching the model; misses are batched into a
    single backend call. The hit rate is recorded, which is how a resumed run proves it
    resumed.
    """

    backend: Any
    cache: GenerationCache
    model_revision: str
    generation_settings: Mapping[str, Any]
    seed: int = 20260101
    name: str = "cached"
    hits: int = field(default=0, init=False)
    misses: int = field(default=0, init=False)

    def generate(self, prompts: Sequence[str], *, seed: int | None = None) -> list[str]:
        use_seed = self.seed if seed is None else seed
        keys: list[CacheKey] = []
        counts: dict[str, int] = {}
        for prompt in prompts:
            # Repeated identical prompts in one call are distinct samples, so they get
            # distinct sample indices rather than collapsing onto one cache entry.
            base = hashlib.sha256(prompt.encode()).hexdigest()
            sample = counts.get(base, 0)
            counts[base] = sample + 1
            keys.append(
                cache_key(
                    prompt,
                    model_revision=self.model_revision,
                    generation_settings=self.generation_settings,
                    seed=use_seed,
                    sample=sample,
                )
            )

        outputs: list[str | None] = []
        pending: list[int] = []
        for i, key in enumerate(keys):
            record = self.cache.get(key)
            if record is None:
                outputs.append(None)
                pending.append(i)
                self.misses += 1
            else:
                outputs.append(str(record.get("output", "")))
                self.hits += 1

        if pending:
            fresh = self.backend.generate([prompts[i] for i in pending], seed=use_seed)
            if len(fresh) != len(pending):
                raise SweepError(
                    f"backend returned {len(fresh)} outputs for {len(pending)} prompts"
                )
            for i, text in zip(pending, fresh):
                outputs[i] = text
                self.cache.put(keys[i], text)

        return [o or "" for o in outputs]

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


@dataclass
class SweepResult:
    """Per-(perturbation, arm) predictions plus the run's audit trail."""

    predictions: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)
    observed: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    skipped: list[dict[str, str]] = field(default_factory=list)
    context_fingerprints: dict[str, str] = field(default_factory=dict)
    cache_hit_rate: float = 0.0

    def arms(self) -> list[str]:
        return sorted({arm for _, arm in self.predictions})

    def for_arm(self, arm_id: str) -> dict[str, np.ndarray]:
        return {p: v for (p, arm), v in self.predictions.items() if arm == arm_id}

    def coverage(self) -> dict[str, int]:
        """Perturbations successfully predicted, per arm. Arms are not all equal here:
        a missing paraphrase or pairing partner drops a perturbation from that arm."""
        out: dict[str, int] = {}
        for _, arm in self.predictions:
            out[arm] = out.get(arm, 0) + 1
        return out

    def to_frame(self) -> Any:
        import pandas as pd

        rows = []
        for (pert_id, arm_id), meta in self.meta.items():
            rows.append({"pert_id": pert_id, "arm_id": arm_id, **_flatten_meta(meta)})
        return pd.DataFrame(rows)


def _flatten_meta(meta: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in meta.items():
        if key == "arm" and isinstance(value, Mapping):
            out["arm_invariants_ok"] = value.get("invariants_ok")
            out["arm_partner_gene"] = value.get("partner_gene")
            out["arm_placeholder"] = value.get("placeholder")
        elif key == "parsed" and isinstance(value, list) and value:
            out["mean_n_up"] = float(np.mean([v.get("n_up", 0) for v in value]))
            out["mean_n_down"] = float(np.mean([v.get("n_down", 0) for v in value]))
            out["mean_n_dropped"] = float(np.mean([v.get("n_dropped", 0) for v in value]))
        elif isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
    return out


@dataclass
class ArmSweep:
    """Runs a predictor across arms, perturbations and cells, with caching."""

    predictor: CellGemmaPredictor
    dataset: PerturbationDataset
    arms: Sequence[str] = ARM_IDS
    cells_per_perturbation: int = 8
    prompt_sample_dir: Path | None = None
    n_prompt_samples: int = 20
    checkpoint_path: Path | None = None

    def _cell_indices(self, pert_index: int) -> list[int]:
        """Deterministic control cells per perturbation.

        The same cells are used for every arm of a perturbation — a different cell set
        per arm would put cell-to-cell variation straight into the arm contrast.
        """
        n_available = self.dataset.n_control_cells
        if n_available == 0:
            raise SweepError(
                f"{self.dataset.name} has no control cells; the Source: field cannot be built"
            )
        k = min(self.cells_per_perturbation, n_available)
        # Must NOT use hash(): Python salts string hashing per process, so the cell
        # selection would differ between runs and silently invalidate the cache.
        digest = hashlib.sha256(f"{self.dataset.name}:{pert_index}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        return sorted(rng.choice(n_available, size=k, replace=False).tolist())

    def run(
        self,
        perturbations: Iterable[Perturbation] | None = None,
        *,
        progress: bool = False,
    ) -> SweepResult:
        perts = list(perturbations if perturbations is not None else self.dataset.perturbations)
        result = SweepResult()
        samples_written = 0

        for i, pert in enumerate(perts):
            cells = self._cell_indices(i)

            # Enforce the fixed-context invariant once per cell set.
            for cell_index in cells:
                source, mean_global = self.predictor.context_fields(self.dataset, cell_index)
                fingerprint = hashlib.sha256(
                    ("\x1f".join(source) + "\x1e" + "\x1f".join(mean_global)).encode()
                ).hexdigest()[:16]
                key = f"{self.dataset.name}:{cell_index}"
                if result.context_fingerprints.setdefault(key, fingerprint) != fingerprint:
                    raise SweepError(
                        f"context fields changed for cell {cell_index}: Source: and "
                        "Mean Global prediction: must be identical across arms "
                        "(PROJECT_SPEC.md §2)"
                    )

            for arm_id in self.arms:
                try:
                    prediction = self.predictor.predict(
                        pert, self.dataset, arm_id=arm_id, cell_indices=cells
                    )
                except Exception as exc:  # noqa: BLE001 - a dropped arm is data
                    result.skipped.append(
                        {"pert_id": pert.pert_id, "arm_id": arm_id, "reason": repr(exc)}
                    )
                    continue

                result.predictions[(pert.pert_id, arm_id)] = prediction.lfc
                result.meta[(pert.pert_id, arm_id)] = prediction.meta

                if self.prompt_sample_dir is not None and samples_written < self.n_prompt_samples:
                    self._write_prompt_sample(pert, arm_id, cells[0])
                    samples_written += 1

            result.observed[pert.pert_id] = pert.true_lfc

            if self.checkpoint_path is not None and (i + 1) % 25 == 0:
                self._checkpoint(result, i + 1, len(perts))
            if progress:
                print(f"  [{i + 1}/{len(perts)}] {pert.pert_id}", flush=True)

        backend = self.predictor.backend
        result.cache_hit_rate = getattr(backend, "hit_rate", 0.0)
        return result

    def _write_prompt_sample(self, pert: Perturbation, arm_id: str, cell_index: int) -> None:
        assert self.prompt_sample_dir is not None
        self.prompt_sample_dir.mkdir(parents=True, exist_ok=True)
        prompt, meta = self.predictor.render_prompt(
            pert, self.dataset, arm_id=arm_id, cell_index=cell_index
        )
        path = self.prompt_sample_dir / f"{self.dataset.name}_{pert.pert_id}_arm{arm_id}.json"
        path.write_text(
            json.dumps(
                {
                    "dataset": self.dataset.name,
                    "pert_id": pert.pert_id,
                    "genes": list(pert.genes),
                    "arm_id": arm_id,
                    "cell_index": cell_index,
                    "prompt": prompt,
                    "meta": meta,
                },
                indent=2,
                default=str,
            )
        )

    def _checkpoint(self, result: SweepResult, done: int, total: int) -> None:
        assert self.checkpoint_path is not None
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path.write_text(
            json.dumps(
                {
                    "dataset": self.dataset.name,
                    "perturbations_done": done,
                    "perturbations_total": total,
                    "arms": list(self.arms),
                    "coverage": result.coverage(),
                    "n_skipped": len(result.skipped),
                    "cache_hit_rate": getattr(self.predictor.backend, "hit_rate", 0.0),
                },
                indent=2,
            )
        )
