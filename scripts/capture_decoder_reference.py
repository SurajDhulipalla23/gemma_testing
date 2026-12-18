#!/usr/bin/env python
"""Capture ExpressionDecoder reference outputs for the Phase 0 gate.

PROJECT_SPEC.md §8 Phase 0 requires the decoder reconstruction to be *verified
numerically*, not assumed. This script produces the reference it is verified against.

Why this can run without a GPU
------------------------------
The decoder is not the language model. Each ``decoders/<name>/model.safetensors`` is
about 10 KB -- a BatchNorm plus four Linear layers -- and the model card defines the
class in full. So the reference outputs can be produced on a laptop by instantiating the
card's own class against the shipped weights. Only the *generation* half of Phase 0
(gate 1) needs the 15.6 GB of weights and a GPU.

What it writes
--------------
``tests/fixtures/decoder_reference_cases.json``: feature rows, control values and the
reference's outputs for every shipped decoder, plus the weight digests and the model
revision they came from. The committed fixture is what lets the gate be re-checked on a
machine with no torch and no snapshot -- see ``tests/test_models.py``.

The control values deliberately span the branches of the card's output transform: exact
zero, below its 1e-6 epsilon, small, and ordinary. A fixture that only exercised ordinary
values would pass against a reconstruction that got the exponential branch wrong.

Requires ``torch`` and ``safetensors`` (``pip install -e '.[model]'``) and a downloaded
snapshot. Nothing here contacts the network.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

#: The task one-hot for the mean-global residual task, per the model card.
TASK_ONE_HOT = [0.0] * 7 + [1.0]

#: Decoders whose weights are embedded in the fixture, so the gate can be re-checked
#: with no snapshot on disk. One is enough to pin the arithmetic; the rest are verified
#: only when the snapshot is present. k562 is the Replogle cell line the project runs on.
EMBED_WEIGHTS_FOR = ("k562",)

#: Decoders to capture. Every directory under ``decoders/`` that the snapshot ships.
DEFAULT_DECODERS = (
    "k562",
    "rpe1",
    "hepg2",
    "jurkat",
    "norman",
    "tahoe",
    "vcc",
    "l1000",
)


def build_reference_class() -> Any:
    """The card's ``ExpressionDecoder``, copied verbatim.

    Kept byte-for-byte as published rather than tidied: this class *is* the reference,
    and a cosmetic change here would silently redefine what the gate compares against.
    """
    import torch
    from torch import nn

    class ReferenceExpressionDecoder(nn.Module):
        def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers, d = [self.bn0], input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features, control_expression):
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    return ReferenceExpressionDecoder


def build_feature_rows(n_up: int = 24, n_down: int = 16) -> np.ndarray:
    """Feature rows as the card's ``reconstruct`` builds them.

    ``rank`` restarts at 0 for the down-regulated list; both lists carry the same
    ``len(up)`` and ``len(down)``.
    """
    rows = [[1.0, float(r), float(n_up), float(n_down), *TASK_ONE_HOT] for r in range(n_up)]
    rows += [[0.0, float(r), float(n_up), float(n_down), *TASK_ONE_HOT] for r in range(n_down)]
    return np.asarray(rows, dtype=float)


def build_control_values(n: int, rng: np.random.Generator) -> np.ndarray:
    """Control values spanning every branch of the output transform."""
    if n < 12:
        raise ValueError(f"need at least 12 rows to span the branches, got {n}")
    return np.concatenate(
        [
            np.zeros(4),  # exactly zero: ctrl_safe is +/- eps alone
            np.full(2, 1e-7),  # below the card's eps
            rng.uniform(0, 1e-3, 6),  # small: the exponential branch bites hardest
            rng.uniform(0, 10, n - 12),  # ordinary expression
        ]
    )


def capture(model_root: Path, decoders: tuple[str, ...], revision: str | None) -> dict[str, Any]:
    import safetensors.torch
    import torch

    reference_cls = build_reference_class()
    rng = np.random.default_rng(20261218)

    payload: dict[str, Any] = {
        "_README": (
            "Phase 0 gate 3. Reference outputs for ExpressionDecoder, produced by the "
            "class defined in the model card's own README.md at the pinned revision, "
            "loaded with the shipped decoder weights. Regenerate with "
            "scripts/capture_decoder_reference.py. These numbers are the gate: the numpy "
            "reconstruction in litdepth.models.cellgemma must reproduce them, which is "
            "what makes it a reconstruction rather than a guess."
        ),
        "model_id": "google/cellgemma-e4b",
        "revision": revision,
        "torch_version": torch.__version__,
        "feature_layout": ["is_up", "rank", "len(up)", "len(down)"]
        + [f"task_oh[{i}]" for i in range(8)],
        "control_is_concatenated_last": True,
        "decoders": {},
    }

    for name in decoders:
        root = model_root / "decoders" / name
        cfg_path, weights_path = root / "config.json", root / "model.safetensors"
        if not cfg_path.exists() or not weights_path.exists():
            print(f"skipping {name}: not present under {root}")
            continue

        cfg = json.loads(cfg_path.read_text())
        module = reference_cls(cfg["input_dim"], cfg["hidden_dims"])
        module.load_state_dict(safetensors.torch.load_file(str(weights_path)))
        module.eval()

        features = build_feature_rows()
        control = build_control_values(len(features), rng)
        with torch.no_grad():
            expected = (
                module(
                    torch.tensor(features, dtype=torch.float32),
                    torch.tensor(control, dtype=torch.float32),
                )
                .numpy()
                .ravel()
            )

        entry: dict[str, Any] = {
            "config": cfg,
            "weights_sha256": hashlib.sha256(weights_path.read_bytes()).hexdigest(),
            "features": features.tolist(),
            "control_expression": control.tolist(),
            "expected": expected.tolist(),
        }
        if name in EMBED_WEIGHTS_FOR:
            state = safetensors.torch.load_file(str(weights_path))
            entry["weights"] = {key: tensor.numpy().tolist() for key, tensor in state.items()}
        payload["decoders"][name] = entry
        print(f"{name:8s} {len(features)} rows  range [{expected.min():.4f}, {expected.max():.4f}]")

    if not payload["decoders"]:
        raise SystemExit(
            f"no decoders captured from {model_root}. Fetch the snapshot first: "
            "python scripts/fetch_model.py --download"
        )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-root", default="weights/cellgemma-e4b")
    parser.add_argument("--out", default="tests/fixtures/decoder_reference_cases.json")
    parser.add_argument(
        "--revision",
        default=None,
        help="the snapshot revision these weights came from, recorded in the fixture",
    )
    parser.add_argument(
        "--decoders",
        nargs="*",
        default=list(DEFAULT_DECODERS),
        help="decoder names to capture",
    )
    args = parser.parse_args(argv)

    payload = capture(Path(args.model_root), tuple(args.decoders), args.revision)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes, {len(payload['decoders'])} decoders)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
