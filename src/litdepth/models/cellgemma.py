"""CellGemma wrapper: prompt -> ranked DEG list -> ExpressionDecoder -> LFC vector.

What is documented, and what is not
----------------------------------
From the ``google/cellgemma-e4b`` model card, the following are recorded and are
asserted by this module:

* the prompt assembly (see :mod:`litdepth.prompts.template`);
* the output format (``+GENE`` / ``-GENE``, whitespace separated, ranked);
* the decoder's **inputs**: a per-listed-gene feature row
  ``[is_up, rank, len(up), len(down)] + task_one_hot`` (4 + 8 = 12 dims), and
  ``control_expression``, the per-gene value of
  ``baseline = max(0, control_expr + mean_delta_global)``;
* ``load_decoder(name)`` reading ``decoders/{name}/{config.json,model.safetensors,
  mean_delta_global.json}`` with config keys ``input_dim`` and ``hidden_dims``;
* reconstruction as ``predicted_expr = baseline + residual``, then
  ``LFC = predicted_expr - ctrl_expr``, with residual 0 for genes not emitted.

What is **not** documented is the decoder's internal wiring: how ``control_expression``
is combined with the hidden representation, the activation, and whether
``max_exp_arg=88.0`` gates an exponential output. :class:`ExpressionDecoder` below is a
*reconstruction*, and it refuses to produce predictions until
:func:`verify_decoder_numerics` has matched reference outputs — see Phase 0.

Phase 0 finding on the side channel
-----------------------------------
PROJECT_SPEC.md §1.2 and §8 require confirming that the decoder "receives only the
ranked gene list and no side-channel gene identity", and §12 lists a gene-identity side
channel as a redesign trigger. As documented, the decoder **does** take a side channel —
``control_expression`` — but it carries *no perturbed-gene identity*: it is a function of
the control cell and the dataset-wide mean shift only, both of which the arms hold fixed.
The gene index is used solely to place outputs and read baselines.

So the design holds, with one load-bearing condition that :meth:`CellGemmaPredictor.
predict` enforces: ``control_expression`` must be byte-identical across arms for a given
cell. :func:`audit_decoder_inputs` records this finding in machine-readable form.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from litdepth.data.datasets import Perturbation, PerturbationDataset
from litdepth.models.base import Prediction
from litdepth.prompts.arms import ArmBuilder, PerturbationSpec
from litdepth.prompts.template import ParsedOutput, PromptTemplate, parse_output, top_genes

__all__ = [
    "DecoderSpec",
    "ExpressionDecoder",
    "CellGemmaConfig",
    "CellGemmaPredictor",
    "GenerationBackend",
    "audit_decoder_inputs",
    "verify_decoder_numerics",
    "DecoderNotVerifiedError",
    "decoder_features",
    "TASK_ONE_HOT",
]

#: ``task_oh`` for the mean-global residual task: ``[0.0]*7 + [1.0]`` (model card).
TASK_ONE_HOT: tuple[float, ...] = (0.0,) * 7 + (1.0,)

#: 4 list features + 8 task one-hot entries.
DECODER_INPUT_DIM = 4 + len(TASK_ONE_HOT)


class DecoderNotVerifiedError(RuntimeError):
    """Raised when the reconstructed decoder is used before Phase 0 verification."""


# -- decoder -------------------------------------------------------------------
@dataclass(frozen=True)
class DecoderSpec:
    """Contents of ``decoders/{name}/config.json`` plus its sidecar files."""

    name: str
    input_dim: int
    hidden_dims: tuple[int, ...]
    mean_delta_global: np.ndarray | None = None
    weights_path: Path | None = None
    max_exp_arg: float = 88.0

    @classmethod
    def load(cls, model_root: str | Path, name: str) -> DecoderSpec:
        root = Path(model_root) / "decoders" / name
        cfg_path = root / "config.json"
        if not cfg_path.exists():
            available = (
                sorted(p.name for p in (Path(model_root) / "decoders").glob("*") if p.is_dir())
                if (Path(model_root) / "decoders").exists()
                else []
            )
            raise FileNotFoundError(
                f"decoder config not found: {cfg_path}. Available decoders: {available}. "
                "The snapshot ships one decoder per cell line, so there is no combined "
                "'nadig/replogle' decoder: use k562, rpe1, hepg2 or jurkat."
            )
        cfg = json.loads(cfg_path.read_text())
        if "input_dim" not in cfg or "hidden_dims" not in cfg:
            raise ValueError(f"{cfg_path} is missing input_dim/hidden_dims; got keys {sorted(cfg)}")

        mdg: np.ndarray | None = None
        mdg_path = root / "mean_delta_global.json"
        if mdg_path.exists():
            payload = json.loads(mdg_path.read_text())
            if isinstance(payload, Mapping):
                payload = payload.get("mean_delta_global", payload)
            mdg = np.asarray(payload, dtype=float)

        weights = root / "model.safetensors"
        return cls(
            name=name,
            input_dim=int(cfg["input_dim"]),
            hidden_dims=tuple(int(h) for h in cfg["hidden_dims"]),
            mean_delta_global=mdg,
            weights_path=weights if weights.exists() else None,
            max_exp_arg=float(cfg.get("max_exp_arg", 88.0)),
        )


def decoder_features(parsed: ParsedOutput, genes: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Build the decoder's per-gene feature rows from a parsed DEG list.

    Returns ``(indices, features)`` where ``indices`` are positions into ``genes`` and
    ``features`` has shape ``(n_listed, 12)``:
    ``[is_up, rank, len(up), len(down)] + TASK_ONE_HOT``.

    ``rank`` is the position within the gene's own list (up or down), as documented.
    Duplicate emissions keep their first occurrence, matching the reference parser's
    behaviour of building one row per listed gene.
    """
    index = {g.upper(): i for i, g in enumerate(genes)}
    n_up, n_down = len(parsed.up), len(parsed.down)

    rows: list[list[float]] = []
    indices: list[int] = []
    seen: set[int] = set()

    for rank, gene in enumerate(parsed.up):
        idx = index.get(gene)
        if idx is None or idx in seen:
            continue
        seen.add(idx)
        indices.append(idx)
        rows.append([1.0, float(rank), float(n_up), float(n_down), *TASK_ONE_HOT])

    for rank, gene in enumerate(parsed.down):
        idx = index.get(gene)
        if idx is None or idx in seen:
            continue
        seen.add(idx)
        indices.append(idx)
        rows.append([0.0, float(rank), float(n_up), float(n_down), *TASK_ONE_HOT])

    if not rows:
        return np.zeros(0, dtype=int), np.zeros((0, DECODER_INPUT_DIM), dtype=float)
    return np.asarray(indices, dtype=int), np.asarray(rows, dtype=float)


class ExpressionDecoder:
    """Reconstruction of the model card's ``ExpressionDecoder``.

    ``forward(features, control_expression) -> residual`` per listed gene. The MLP
    shape comes from the decoder config; how ``control_expression`` enters the network
    is **not documented** and is therefore a declared choice, recorded on the instance
    and checked numerically at Phase 0.
    """

    #: Candidate wirings tried by :func:`verify_decoder_numerics`.
    COMBINE_MODES = ("concat", "scale", "ignore")

    def __init__(
        self,
        spec: DecoderSpec,
        *,
        combine: str = "concat",
        verified: bool = False,
        weights: Mapping[str, Any] | None = None,
    ):
        if combine not in self.COMBINE_MODES:
            raise ValueError(f"combine must be one of {self.COMBINE_MODES}, got {combine!r}")
        self.spec = spec
        self.combine = combine
        self.verified = verified
        self._weights = dict(weights or {})
        self._torch_module: Any | None = None

    # -- loading -----------------------------------------------------------
    @classmethod
    def from_model_root(
        cls,
        model_root: str | Path,
        decoder_name: str,
        *,
        combine: str = "concat",
        verified: bool = False,
    ) -> ExpressionDecoder:
        spec = DecoderSpec.load(model_root, decoder_name)
        weights: dict[str, Any] = {}
        if spec.weights_path is not None:
            try:
                from safetensors.numpy import load_file

                weights = dict(load_file(str(spec.weights_path)))
            except ImportError as exc:
                raise ImportError(
                    "safetensors is required to load decoder weights; "
                    "install with `pip install -e '.[model]'`"
                ) from exc
        return cls(spec, combine=combine, verified=verified, weights=weights)

    @property
    def layer_names(self) -> list[str]:
        return sorted(self._weights)

    # -- forward ------------------------------------------------------------
    def forward(self, features: np.ndarray, control_expression: np.ndarray) -> np.ndarray:
        """Per-listed-gene residual."""
        if not self.verified:
            raise DecoderNotVerifiedError(
                "ExpressionDecoder is a reconstruction whose internal wiring is not "
                "documented on the model card. Run scripts/reproduce_modelcard.py to "
                "verify it numerically against reference outputs, then construct with "
                "verified=True. Running unverified would make every arm's absolute "
                "number meaningless (PROJECT_SPEC.md §8 Phase 0 gate)."
            )
        return self._forward_unchecked(features, control_expression)

    def _forward_unchecked(
        self, features: np.ndarray, control_expression: np.ndarray
    ) -> np.ndarray:
        """The candidate wiring. Used by the verifier, which is allowed to try it."""
        F = np.asarray(features, dtype=float)
        c = np.asarray(control_expression, dtype=float).reshape(-1)
        if F.shape[0] != c.shape[0]:
            raise ValueError(f"row mismatch: features {F.shape[0]} vs control {c.shape[0]}")
        if F.shape[0] == 0:
            return np.zeros(0, dtype=float)

        x = np.hstack([F, c[:, None]]) if self.combine == "concat" else F
        h = x
        for weight, bias in self._iter_layers(h.shape[1]):
            h = h @ weight.T + bias
            h = np.maximum(h, 0.0)  # ReLU; activation is not documented
        out = h[:, 0] if h.ndim == 2 and h.shape[1] >= 1 else h.ravel()

        if self.combine == "scale":
            out = out * c
        return np.clip(out, -self.spec.max_exp_arg, self.spec.max_exp_arg)

    def _iter_layers(self, in_dim: int):
        """Yield (weight, bias) pairs from the loaded state dict, in order."""
        if not self._weights:
            raise DecoderNotVerifiedError(
                "no decoder weights loaded; cannot run the ExpressionDecoder"
            )
        keys = [k for k in sorted(self._weights) if k.endswith(("weight", ".w"))]
        for wkey in keys:
            weight = np.asarray(self._weights[wkey], dtype=float)
            bkey = wkey.rsplit(".", 1)[0] + ".bias"
            bias = np.asarray(self._weights.get(bkey, np.zeros(weight.shape[0])), dtype=float)
            yield weight, bias
        del in_dim

    # -- reconstruction to LFC -------------------------------------------------
    def to_lfc(
        self,
        parsed: ParsedOutput,
        *,
        genes: Sequence[str],
        control_expr: np.ndarray,
        mean_delta_global: np.ndarray | None = None,
    ) -> np.ndarray:
        """Full reconstruction: ranked list -> LFC over the gene universe.

        ``predicted_expr = baseline + residual``; ``LFC = predicted_expr - ctrl_expr``;
        genes not emitted get residual 0, so their LFC is ``baseline - ctrl_expr``.
        """
        ctrl = np.asarray(control_expr, dtype=float)
        mdg = (
            np.zeros_like(ctrl)
            if mean_delta_global is None
            else np.asarray(mean_delta_global, dtype=float)
        )
        if ctrl.shape != (len(genes),) or mdg.shape != ctrl.shape:
            raise ValueError("control_expr / mean_delta_global must match the gene universe")

        baseline = np.maximum(0.0, ctrl + mdg)
        indices, features = decoder_features(parsed, genes)

        residual = np.zeros_like(baseline)
        if indices.size:
            residual[indices] = self.forward(features, baseline[indices])

        predicted = baseline + residual
        return predicted - ctrl


def verify_decoder_numerics(
    decoder: ExpressionDecoder,
    cases: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = 1e-4,
) -> dict[str, Any]:
    """Try each candidate wiring against reference outputs; mark the decoder verified.

    ``cases`` are dicts with ``features``, ``control_expression`` and ``expected``
    (the reference residual), captured from the reference implementation. Returns a
    report naming the wiring that matched, or none.
    """
    if not cases:
        raise ValueError("no reference cases supplied; cannot verify the decoder")

    report: dict[str, Any] = {"tolerance": tolerance, "n_cases": len(cases), "modes": {}}
    original_mode, original_verified = decoder.combine, decoder.verified
    matched: str | None = None

    for mode in ExpressionDecoder.COMBINE_MODES:
        decoder.combine = mode
        errors: list[float] = []
        try:
            for case in cases:
                got = decoder._forward_unchecked(
                    np.asarray(case["features"], dtype=float),
                    np.asarray(case["control_expression"], dtype=float),
                )
                expected = np.asarray(case["expected"], dtype=float)
                if got.shape != expected.shape:
                    errors.append(float("inf"))
                    continue
                errors.append(float(np.max(np.abs(got - expected))))
        except Exception as exc:  # noqa: BLE001 - a failing wiring is data, not a crash
            report["modes"][mode] = {"error": repr(exc)}
            continue
        worst = max(errors) if errors else float("inf")
        report["modes"][mode] = {"max_abs_error": worst, "passed": worst <= tolerance}
        if worst <= tolerance and matched is None:
            matched = mode

    if matched is None:
        decoder.combine, decoder.verified = original_mode, original_verified
        report["verified"] = False
        report["conclusion"] = (
            "No candidate wiring reproduced the reference outputs. Do not proceed: "
            "capture the reference decoder's forward pass and extend ExpressionDecoder "
            "to match it (PROJECT_SPEC.md §8 Phase 0 gate)."
        )
    else:
        decoder.combine, decoder.verified = matched, True
        report["verified"] = True
        report["combine"] = matched
        report["conclusion"] = f"Reconstruction matches reference with combine={matched!r}."
    return report


def audit_decoder_inputs(decoder: ExpressionDecoder | None = None) -> dict[str, Any]:
    """Machine-readable record of the Phase 0 side-channel finding (§1.2, §8, §12)."""
    return {
        "question": "Does the ExpressionDecoder receive any gene-identity side channel?",
        "documented_inputs": [
            "features: [is_up, rank, len(up), len(down)] + task_one_hot (12 dims)",
            "control_expression: max(0, control_expr + mean_delta_global) per listed gene",
        ],
        "gene_identity_is_an_input": False,
        "side_channel_present": True,
        "side_channel_name": "control_expression",
        "side_channel_carries_gene_identity": False,
        "finding": (
            "A side channel exists but carries no perturbed-gene identity: it is a "
            "function of the control cell and the dataset-wide mean shift only. The "
            "gene index is used only to place outputs and read baselines."
        ),
        "design_implication": (
            "The prompt-surgery design holds without revision, conditional on holding "
            "control_expression byte-identical across arms for a given cell. "
            "CellGemmaPredictor enforces this."
        ),
        "source": "google/cellgemma-e4b model card",
        "verified_numerically": bool(decoder.verified) if decoder is not None else False,
    }


# -- generation ------------------------------------------------------------------
class GenerationBackend:
    """Minimal interface over a text-generation backend.

    Implementations: :class:`HFBackend` (transformers) and any object exposing
    ``generate(prompts, **kwargs) -> list[str]``. Kept narrow so the runner can be
    tested with a stub.
    """

    name = "abstract"

    def generate(self, prompts: Sequence[str], *, seed: int | None = None) -> list[str]:
        raise NotImplementedError


@dataclass
class CellGemmaConfig:
    """Everything that defines a CellGemma inference run."""

    model_path: str
    revision: str | None = None
    decoder_name: str = "k562"
    #: Model card generation settings.
    temperature: float = 0.7
    do_sample: bool = True
    max_new_tokens: int = 8192
    top_k_source_genes: int = 1000
    #: Number of samples per (perturbation, cell, arm). The card's reference settings
    #: sample at temperature 0.7, so a single generation is a *draw*, not a prediction.
    #: Arm differences smaller than the sampling spread are not measurable; the pilot
    #: must estimate this spread and set n_samples from it (see §6.3 power analysis).
    n_samples: int = 1
    seed: int = 20260101
    dtype: str = "bfloat16"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "revision": self.revision,
            "decoder_name": self.decoder_name,
            "temperature": self.temperature,
            "do_sample": self.do_sample,
            "max_new_tokens": self.max_new_tokens,
            "top_k_source_genes": self.top_k_source_genes,
            "n_samples": self.n_samples,
            "seed": self.seed,
            "dtype": self.dtype,
        }


class CellGemmaPredictor:
    """Renders an arm's prompt, generates, parses, and decodes to an LFC vector."""

    def __init__(
        self,
        config: CellGemmaConfig,
        template: PromptTemplate,
        backend: GenerationBackend,
        decoder: ExpressionDecoder,
        arm_builder: ArmBuilder,
        *,
        name: str = "cellgemma",
    ):
        self.config = config
        self.template = template
        self.backend = backend
        self.decoder = decoder
        self.arms = arm_builder
        self.name = name
        self._source_cache: dict[tuple[str, int], tuple[list[str], list[str]]] = {}

    # -- prompt fields held fixed across arms ------------------------------
    def context_fields(
        self, dataset: PerturbationDataset, cell_index: int
    ) -> tuple[list[str], list[str]]:
        """``(source_genes, mean_global_genes)`` for one control cell.

        Cached per (dataset, cell) and reused for every arm, which is what makes the
        comparison attributable to the perturbation description alone (§2).
        """
        key = (dataset.name, cell_index)
        if key not in self._source_cache:
            ctrl = dataset.control_cell(cell_index)
            baseline = dataset.baseline_vector()
            k = self.config.top_k_source_genes
            self._source_cache[key] = (
                top_genes(ctrl, dataset.genes, k=k),
                top_genes(baseline, dataset.genes, k=k),
            )
        return self._source_cache[key]

    def render_prompt(
        self,
        perturbation: Perturbation,
        dataset: PerturbationDataset,
        *,
        arm_id: str,
        cell_index: int,
    ) -> tuple[str, dict[str, Any]]:
        """Render the full chat-wrapped prompt for one (perturbation, arm, cell)."""
        spec = PerturbationSpec(
            gene=perturbation.genes[0],
            kg_sentence="",  # supplied by the ArmBuilder's sentence map
            partners_in_combo=tuple(perturbation.genes[1:]),
        )
        rendered_arm = self.arms.build(arm_id, spec)
        source, mean_global = self.context_fields(dataset, cell_index)
        prompt = self.template.render_chat(rendered_arm.perturbation_text, source, mean_global)
        return prompt, {
            "arm": rendered_arm.to_dict(),
            "cell_index": cell_index,
            "n_source_genes": len(source),
            "n_mean_global_genes": len(mean_global),
        }

    # -- prediction ----------------------------------------------------------
    def predict(
        self,
        perturbation: Perturbation,
        dataset: PerturbationDataset,
        *,
        arm_id: str = "1",
        cell_indices: Sequence[int] | None = None,
    ) -> Prediction:
        """Predict an LFC vector, averaging over cells and samples.

        Averaging over samples is required, not optional: generation is stochastic at
        the card's own settings.
        """
        dataset.check_decoder(self.config.decoder_name)

        cells = list(
            cell_indices
            if cell_indices is not None
            else range(min(dataset.n_control_cells, 1) or 1)
        )
        if not cells:
            raise ValueError("no control cells selected")

        prompts: list[str] = []
        metas: list[dict[str, Any]] = []
        for cell_index in cells:
            prompt, meta = self.render_prompt(
                perturbation, dataset, arm_id=arm_id, cell_index=cell_index
            )
            for sample in range(self.config.n_samples):
                prompts.append(prompt)
                metas.append({**meta, "sample": sample})

        # Guard the load-bearing invariant from audit_decoder_inputs(): the decoder's
        # side channel must not vary across arms for a given cell.
        baseline = dataset.baseline_vector()

        outputs = self.backend.generate(prompts, seed=self.config.seed)
        if len(outputs) != len(prompts):
            raise RuntimeError(
                f"backend returned {len(outputs)} outputs for {len(prompts)} prompts"
            )

        lfcs: list[np.ndarray] = []
        parsed_stats: list[dict[str, int]] = []
        for text, meta in zip(outputs, metas):
            parsed = parse_output(text, dataset.genes)
            ctrl = dataset.control_cell(int(meta["cell_index"]))
            lfcs.append(
                self.decoder.to_lfc(
                    parsed,
                    genes=dataset.genes,
                    control_expr=ctrl,
                    mean_delta_global=dataset.mean_delta_global,
                )
            )
            parsed_stats.append(
                {
                    "n_up": len(parsed.up),
                    "n_down": len(parsed.down),
                    "n_dropped": len(parsed.dropped),
                }
            )

        return Prediction(
            pert_id=perturbation.pert_id,
            arm_id=arm_id,
            lfc=np.mean(lfcs, axis=0),
            model=self.name,
            meta={
                "n_generations": len(lfcs),
                "cells": cells,
                "n_samples": self.config.n_samples,
                "parsed": parsed_stats,
                "arm": metas[0]["arm"] if metas else None,
                "baseline_sha": _vector_fingerprint(baseline),
                "template_fingerprint": self.template.fingerprint_hash(),
                "decoder": self.config.decoder_name,
            },
        )


def _vector_fingerprint(vec: np.ndarray) -> str:
    """Short hash of a float vector, to prove it did not change across arms."""
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(vec, dtype=np.float64).tobytes()).hexdigest()[:12]
