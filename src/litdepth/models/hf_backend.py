"""Transformers and vLLM generation backends.

Imports are deferred so that strata construction, metrics and statistics all work in an
environment with no torch installed. Install with ``pip install -e '.[model]'`` (or
``'.[serve]'`` for vLLM).

Both backends tokenize with ``add_special_tokens=False``, because the prompt already
carries the chat wrapper and ``<bos>`` (see :mod:`litdepth.prompts.template`). Getting
this wrong doubles the BOS token and silently shifts every position.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["HFBackend", "VLLMBackend", "StubBackend"]

#: The end-of-turn token used by the chat wrapper, per the model card.
EOT_TOKEN = "<turn|>"


@dataclass
class HFBackend:
    """Batched generation via ``transformers``."""

    model_path: str
    revision: str | None = None
    dtype: str = "bfloat16"
    device_map: str = "auto"
    temperature: float = 0.7
    do_sample: bool = True
    max_new_tokens: int = 8192
    batch_size: int = 8
    name: str = "hf"

    def __post_init__(self) -> None:
        self._model: Any | None = None
        self._tokenizer: Any | None = None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "transformers and torch are required for HFBackend; "
                "install with `pip install -e '.[model]'`"
            ) from exc

        dtype = getattr(torch, self.dtype, torch.bfloat16)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, revision=self.revision)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            revision=self.revision,
            device_map=self.device_map,
            dtype=dtype,
        )
        self._model.eval()

    @property
    def tokenizer(self) -> Any:
        self.load()
        return self._tokenizer

    def _eos_ids(self) -> list[int]:
        tok = self.tokenizer
        ids = [tok.eos_token_id]
        eot = tok.convert_tokens_to_ids(EOT_TOKEN)
        if eot is not None and eot != tok.unk_token_id:
            ids.append(eot)
        return [i for i in ids if i is not None]

    def generate(self, prompts: Sequence[str], *, seed: int | None = None) -> list[str]:
        import torch

        self.load()
        assert self._model is not None and self._tokenizer is not None
        if seed is not None:
            torch.manual_seed(seed)

        tok = self._tokenizer
        # Left padding so that generated continuations line up in a batch.
        previous_side = tok.padding_side
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        outputs: list[str] = []
        try:
            for start in range(0, len(prompts), self.batch_size):
                chunk = list(prompts[start : start + self.batch_size])
                batch = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
                batch = {k: v.to(self._model.device) for k, v in batch.items()}
                with torch.no_grad():
                    generated = self._model.generate(
                        **batch,
                        do_sample=self.do_sample,
                        temperature=self.temperature,
                        max_new_tokens=self.max_new_tokens,
                        eos_token_id=self._eos_ids(),
                        pad_token_id=tok.pad_token_id,
                    )
                prompt_len = batch["input_ids"].shape[1]
                for row in generated:
                    text = tok.decode(row[prompt_len:], skip_special_tokens=True)
                    outputs.append(text.strip())
        finally:
            tok.padding_side = previous_side
        return outputs


@dataclass
class VLLMBackend:
    """Offline batched generation via vLLM. Preferred for the main sweep."""

    model_path: str
    revision: str | None = None
    temperature: float = 0.7
    max_new_tokens: int = 8192
    dtype: str = "bfloat16"
    gpu_memory_utilization: float = 0.90
    name: str = "vllm"

    def __post_init__(self) -> None:
        self._llm: Any | None = None

    def load(self) -> None:
        if self._llm is not None:
            return
        try:
            from vllm import LLM
        except ImportError as exc:
            raise ImportError(
                "vllm is required for VLLMBackend; install with `pip install -e '.[serve]'`"
            ) from exc
        self._llm = LLM(
            model=self.model_path,
            revision=self.revision,
            dtype=self.dtype,
            gpu_memory_utilization=self.gpu_memory_utilization,
            skip_tokenizer_init=False,
        )

    def generate(self, prompts: Sequence[str], *, seed: int | None = None) -> list[str]:
        from vllm import SamplingParams

        self.load()
        assert self._llm is not None
        params = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_new_tokens,
            stop=[EOT_TOKEN],
            seed=seed,
        )
        results = self._llm.generate(list(prompts), params)
        return [r.outputs[0].text.strip() for r in results]


@dataclass
class StubBackend:
    """Deterministic fake generator, for tests and for exercising the runner.

    Emits a ranked list derived from a hash of the prompt, so different arms produce
    different outputs and identical prompts produce identical outputs — which is what
    the cache and reproducibility tests need.
    """

    genes: Sequence[str]
    n_up: int = 10
    n_down: int = 10
    name: str = "stub"

    def generate(self, prompts: Sequence[str], *, seed: int | None = None) -> list[str]:
        import hashlib
        import random

        out: list[str] = []
        for prompt in prompts:
            digest = hashlib.sha256(f"{seed}:{prompt}".encode()).digest()
            rng = random.Random(int.from_bytes(digest[:8], "big"))
            picks = rng.sample(list(self.genes), min(self.n_up + self.n_down, len(self.genes)))
            up = picks[: self.n_up]
            down = picks[self.n_up :]
            tokens = [f"+{g}" for g in up] + [f"-{g}" for g in down]
            out.append(" ".join(tokens))
        return out
