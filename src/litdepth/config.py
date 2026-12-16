"""YAML config loading with ``include:`` composition and deterministic hashing.

Configs are the unit of reproducibility: one YAML per arm x dataset (PROJECT_SPEC.md
§11), composed into experiment configs. The resolved mapping is hashed into every
output path, so an output can always be traced to the exact inputs that made it.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import yaml

from litdepth.provenance import config_hash

__all__ = ["Config", "load_config", "deep_merge", "ConfigError"]


class ConfigError(ValueError):
    """Raised for malformed or internally inconsistent configs."""


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` onto ``base``; lists are replaced, not concatenated."""
    out: dict[str, Any] = dict(copy.deepcopy(dict(base)))
    for key, value in override.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(value, Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


class Config(Mapping[str, Any]):
    """An immutable, dotted-access view over a resolved config mapping."""

    def __init__(self, raw: Mapping[str, Any], source: Path | None = None):
        self._raw = copy.deepcopy(dict(raw))
        self.source = source

    # -- Mapping protocol -------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self._raw[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._raw)

    def __len__(self) -> int:
        return len(self._raw)

    def __repr__(self) -> str:
        return f"Config(hash={self.hash}, source={self.source}, keys={sorted(self._raw)})"

    # -- Access -----------------------------------------------------------
    def get_path(self, dotted: str, default: Any = None) -> Any:
        """``cfg.get_path("model.generation.temperature")``."""
        node: Any = self._raw
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted: str) -> Any:
        sentinel = object()
        value = self.get_path(dotted, sentinel)
        if value is sentinel:
            raise ConfigError(f"required config key missing: {dotted!r} (source={self.source})")
        return value

    def with_overrides(self, overrides: Mapping[str, Any]) -> Config:
        return Config(deep_merge(self._raw, overrides), source=self.source)

    @property
    def raw(self) -> dict[str, Any]:
        return copy.deepcopy(self._raw)

    def to_dict(self) -> dict[str, Any]:
        return self.raw

    @property
    def hash(self) -> str:
        return config_hash(self._raw)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"config not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a mapping, got {type(data).__name__}: {path}")
    return data


def load_config(
    path: str | os.PathLike[str],
    *,
    overrides: Mapping[str, Any] | None = None,
    _seen: frozenset[Path] = frozenset(),
) -> Config:
    """Load a YAML config, resolving ``include:`` relative to the including file.

    ``include`` may be a single path or a list; later includes override earlier ones,
    and the including file overrides all of them.
    """
    p = Path(path).resolve()
    if p in _seen:
        raise ConfigError(f"circular include detected at {p}")

    data = _read_yaml(p)
    includes = data.pop("include", [])
    if isinstance(includes, (str, os.PathLike)):
        includes = [includes]
    if not isinstance(includes, list):
        raise ConfigError(f"'include' must be a string or list of strings: {p}")

    merged: dict[str, Any] = {}
    for inc in includes:
        inc_path = (p.parent / str(inc)).resolve()
        child = load_config(inc_path, _seen=_seen | {p})
        merged = deep_merge(merged, child.raw)

    merged = deep_merge(merged, data)
    if overrides:
        merged = deep_merge(merged, overrides)
    return Config(merged, source=p)
