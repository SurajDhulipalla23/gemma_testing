"""Provenance stamping.

Repository convention (PROJECT_SPEC.md §11): *every* output file carries the config
hash, model revision and git SHA that produced it, plus the seeds used. This module is
the single source of those stamps. Nothing in this package should write an output file
without calling :func:`Provenance.capture` and embedding the result.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = ["Provenance", "config_hash", "git_sha", "git_dirty", "stamp_dict", "write_json"]


def _repo_root(start: Path | None = None) -> Path:
    here = (start or Path(__file__)).resolve()
    for parent in [here, *here.parents]:
        if (parent / ".git").exists():
            return parent
    return here.parent


def git_sha(short: bool = False) -> str:
    """Current commit SHA, or ``"unknown"`` outside a git checkout."""
    args = ["git", "rev-parse", "--short" if short else "HEAD"]
    try:
        out = subprocess.run(
            args,
            cwd=_repo_root(),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 else "unknown"


def git_dirty() -> bool:
    """True when the working tree has uncommitted changes.

    A dirty tree means the git SHA does not fully identify the code that ran, so run
    scripts refuse to write headline outputs unless ``--allow-dirty`` is passed.
    """
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=_repo_root(),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and bool(out.stdout.strip())


def _canonical(obj: Any) -> str:
    """Deterministic JSON for hashing: sorted keys, no whitespace jitter."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(config: Any, length: int = 12) -> str:
    """Stable short hash of a config mapping.

    Used in output filenames so that two runs with different configs can never collide
    and two runs with identical configs are recognisably the same.
    """
    payload = config
    if hasattr(config, "to_dict"):
        payload = config.to_dict()
    elif hasattr(config, "raw"):
        payload = config.raw
    digest = hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()
    return digest[:length]


@dataclass(frozen=True)
class Provenance:
    """Everything needed to trace an output file back to the code and inputs."""

    git_sha: str
    git_dirty: bool
    config_hash: str
    litdepth_version: str
    python_version: str
    platform: str
    created_utc: str
    seeds: dict[str, int] = field(default_factory=dict)
    model_revision: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def capture(
        cls,
        config: Any = None,
        *,
        seeds: dict[str, int] | None = None,
        model_revision: str | None = None,
        **extra: Any,
    ) -> Provenance:
        from litdepth import __version__

        return cls(
            git_sha=git_sha(),
            git_dirty=git_dirty(),
            config_hash=config_hash(config) if config is not None else "none",
            litdepth_version=__version__,
            python_version=sys.version.split()[0],
            platform=platform.platform(),
            created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            seeds=dict(seeds or {}),
            model_revision=model_revision,
            extra=dict(extra),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def filename_suffix(self) -> str:
        """``<confighash>.<gitsha7>`` for embedding in output filenames."""
        sha = self.git_sha[:7] if self.git_sha != "unknown" else "nogit"
        return f"{self.config_hash}.{sha}"


def stamp_dict(payload: dict[str, Any], provenance: Provenance) -> dict[str, Any]:
    """Attach provenance under a reserved ``_provenance`` key."""
    out = dict(payload)
    out["_provenance"] = provenance.to_dict()
    return out


def write_json(
    path: str | os.PathLike[str], payload: dict[str, Any], provenance: Provenance
) -> Path:
    """Write a stamped JSON file, creating parent directories."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(stamp_dict(payload, provenance), indent=2, default=str))
    return p
