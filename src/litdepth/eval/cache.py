"""Generation cache — "cache every generation and every rendered prompt" (§10).

Reruns are the main time sink in this project, so they are made unnecessary: every
generation is keyed by a hash of exactly the things that determine it (the rendered
prompt, the model revision, the generation settings, the seed and the sample index) and
appended to a JSONL shard. A run that dies halfway resumes by skipping keys already
present.

Prompts are stored alongside outputs, not just their hashes, so a reviewer can inspect
what the model was actually asked — which §3 requires for a sample of cases anyway.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["GenerationCache", "CacheKey", "cache_key"]


@dataclass(frozen=True)
class CacheKey:
    """Everything that determines a generation."""

    prompt: str
    model_revision: str
    generation_settings: str
    seed: int
    sample: int

    def digest(self) -> str:
        payload = "\x1f".join(
            [
                self.prompt,
                self.model_revision,
                self.generation_settings,
                str(self.seed),
                str(self.sample),
            ]
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cache_key(
    prompt: str,
    *,
    model_revision: str,
    generation_settings: Mapping[str, Any],
    seed: int,
    sample: int = 0,
) -> CacheKey:
    settings = json.dumps(
        dict(generation_settings), sort_keys=True, separators=(",", ":"), default=str
    )
    return CacheKey(
        prompt=prompt,
        model_revision=model_revision,
        generation_settings=settings,
        seed=seed,
        sample=sample,
    )


@dataclass
class GenerationCache:
    """Append-only JSONL cache of prompts and generations.

    Thread-safe for appends. Shards by the first two hex characters of the digest so no
    single file grows past a comfortable size over a 10^5-generation sweep.
    """

    root: Path
    store_prompts: bool = True
    _index: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _loaded: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)

    # -- index -------------------------------------------------------------
    def _shard(self, digest: str) -> Path:
        return self.root / f"gen_{digest[:2]}.jsonl"

    def load_index(self, *, force: bool = False) -> int:
        """Scan shards and build the digest -> offset index. Idempotent."""
        if self._loaded and not force:
            return len(self._index)
        index: dict[str, int] = {}
        for shard in sorted(self.root.glob("gen_*.jsonl")):
            with shard.open("r", encoding="utf-8") as fh:
                while True:
                    offset = fh.tell()
                    line = fh.readline()
                    if not line:
                        break
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        # A torn final line from a killed process: ignore it; the
                        # generation will simply be redone.
                        continue
                    digest = record.get("key")
                    if digest:
                        index[digest] = offset
        self._index = index
        self._loaded = True
        return len(index)

    def __len__(self) -> int:
        self.load_index()
        return len(self._index)

    def __contains__(self, key: CacheKey | str) -> bool:
        self.load_index()
        return (key if isinstance(key, str) else key.digest()) in self._index

    # -- access ---------------------------------------------------------------
    def get(self, key: CacheKey | str) -> dict[str, Any] | None:
        self.load_index()
        digest = key if isinstance(key, str) else key.digest()
        if digest not in self._index:
            return None
        shard = self._shard(digest)
        with shard.open("r", encoding="utf-8") as fh:
            fh.seek(self._index[digest])
            line = fh.readline()
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return None

    def put(
        self,
        key: CacheKey,
        output: str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Append a generation. Returns its digest."""
        digest = key.digest()
        record: dict[str, Any] = {
            "key": digest,
            "output": output,
            "model_revision": key.model_revision,
            "generation_settings": key.generation_settings,
            "seed": key.seed,
            "sample": key.sample,
        }
        if self.store_prompts:
            record["prompt"] = key.prompt
        if metadata:
            record["meta"] = dict(metadata)

        shard = self._shard(digest)
        with self._lock:
            with shard.open("a", encoding="utf-8") as fh:
                offset = fh.tell()
                fh.write(json.dumps(record, default=str) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            self._index[digest] = offset
        return digest

    def iter_records(self) -> Iterator[dict[str, Any]]:
        for shard in sorted(self.root.glob("gen_*.jsonl")):
            with shard.open("r", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue

    def stats(self) -> dict[str, Any]:
        self.load_index()
        shards = sorted(self.root.glob("gen_*.jsonl"))
        return {
            "n_generations": len(self._index),
            "n_shards": len(shards),
            "bytes": sum(p.stat().st_size for p in shards),
            "root": str(self.root),
        }
