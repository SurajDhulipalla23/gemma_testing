"""Downloading the strata source files, with a manifest that makes runs traceable.

PROJECT_SPEC.md §11 requires every output to carry the config hash, model revision and
git SHA that produced it. The strata table's inputs need the same treatment one level
further back: a table built from "GOA" is not reproducible, because `current/` moves and
the earliest-annotation-year field changes between releases as annotations are revised
(see `sources.py`). A table built from a file with a recorded SHA-256 is.

So this module does three things and refuses to skip any of them:

1. **Streams to a temporary file and renames on success.** An interrupted download must
   not leave a truncated file sitting at the destination path, where the next run would
   treat it as present and complete and silently build a table from half a dataset.
2. **Hashes while streaming** and records the digest, the byte count and the resolved URL
   in ``MANIFEST.json``.
3. **Checks the byte count against the size recorded in the registry** when there is one,
   as a release tripwire. A file that has changed size materially is a different release
   wearing the same URL, and the run should stop rather than quietly re-stratify.

Downloading is never the default. ``litdepth fetch-sources`` reports; it fetches only
with an explicit ``--download``, because the automatable set is roughly 418 MB and nobody
should trigger that by running a status command.
"""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from litdepth.strata.sources import SOURCES, Source, get_source

__all__ = [
    "FetchResult",
    "FetchError",
    "download_source",
    "fetch_sources",
    "verify_local_file",
    "write_manifest",
    "load_manifest",
    "sha256_file",
    "MANIFEST_NAME",
    "SIZE_TOLERANCE",
]

MANIFEST_NAME = "MANIFEST.json"

#: Fractional size change tolerated against the registry's recorded size before a file is
#: called a different release. Generous on purpose: these resources grow between releases
#: (gene2pubmed gains PMIDs monthly), so the check is a tripwire for *material* change --
#: a truncated download or a repointed URL -- not a version pin. The pin is the SHA-256.
SIZE_TOLERANCE = 0.25

#: Read size for streaming. Large enough that hashing is not syscall-bound.
_CHUNK = 1 << 20

#: Generic client name. Never send the user's identity to a public data host.
_USER_AGENT = "litdepth-bench/0.1 (+https://github.com/SurajDhulipalla23/gemma_testing)"


class FetchError(RuntimeError):
    """A source could not be fetched, or arrived in a state we refuse to trust."""


@dataclass
class FetchResult:
    """What happened for one source, whether or not anything was downloaded."""

    key: str
    filename: str
    path: str
    status: str  # "downloaded" | "present" | "skipped" | "failed" | "would-fetch"
    url: str | None = None
    sha256: str = ""
    bytes: int = 0
    expected_bytes: int | None = None
    size_ok: bool | None = None
    detail: str = ""
    fetched_at: str = ""

    @property
    def ok(self) -> bool:
        return self.status in {"downloaded", "present"}

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def sha256_file(path: str | Path, chunk: int = _CHUNK) -> str:
    """SHA-256 of a file on disk, streamed."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _default_opener(url: str):  # pragma: no cover - exercised via injection in tests
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    return urllib.request.urlopen(request, timeout=120)  # noqa: S310 - https URLs only


def _size_verdict(got: int, expected: int | None) -> tuple[bool | None, str]:
    """Compare a downloaded byte count against the registry's recorded size."""
    if expected is None:
        return None, "no recorded size to compare against"
    if expected == 0:
        return None, "recorded size is zero; nothing to compare"
    drift = abs(got - expected) / expected
    if drift <= SIZE_TOLERANCE:
        return True, f"within {SIZE_TOLERANCE:.0%} of the recorded {expected} bytes"
    return False, (
        f"got {got} bytes against a recorded {expected} ({drift:.0%} change). This is "
        "likely a different release or a truncated transfer, not the file the registry "
        "was verified against."
    )


def download_source(
    source: Source | str,
    root: str | Path = "data/strata",
    *,
    force: bool = False,
    opener: Callable[[str], object] | None = None,
) -> FetchResult:
    """Download one source to ``root``, hashing it and checking its size.

    Streams to ``<name>.part`` and renames only once the transfer completes, so an
    interrupted run leaves no file that a later run would mistake for complete.
    """
    if isinstance(source, str):
        source = get_source(source)
    root = Path(root)
    target = root / source.filename
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    if source.url is None:
        return FetchResult(
            key=source.key,
            filename=source.filename,
            path=str(target),
            status="skipped",
            detail=(
                f"{source.key} has no URL and is marked manual; fetch it by hand. {source.notes}"
            ),
        )

    if source.prefix:
        # A bucket prefix, not a file. Streaming it to `target` would write a body at a
        # path that is a *directory*, and the `present` branch below would try to
        # sha256 that directory on the next run.
        return FetchResult(
            key=source.key,
            filename=source.filename,
            path=str(target),
            status="skipped",
            url=source.url,
            detail=(
                f"{source.key} is a bucket prefix holding many objects, not a single "
                f"file; this fetcher handles one URL per file. {source.notes}"
            ),
        )

    if target.exists() and not force:
        size = target.stat().st_size
        size_ok, detail = _size_verdict(size, source.size_bytes)
        return FetchResult(
            key=source.key,
            filename=source.filename,
            path=str(target),
            status="present",
            url=source.url,
            sha256=sha256_file(target),
            bytes=size,
            expected_bytes=source.size_bytes,
            size_ok=size_ok,
            detail=f"already present; {detail}. Pass force to re-download.",
        )

    root.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    digest = hashlib.sha256()
    written = 0
    open_url = opener or _default_opener

    try:
        response = open_url(source.url)
    except (urllib.error.URLError, OSError) as exc:
        return FetchResult(
            key=source.key,
            filename=source.filename,
            path=str(target),
            status="failed",
            url=source.url,
            detail=f"could not open {source.url}: {exc}",
        )

    try:
        with response, open(partial, "wb") as handle:
            while True:
                block = response.read(_CHUNK)
                if not block:
                    break
                handle.write(block)
                digest.update(block)
                written += len(block)
    except (urllib.error.URLError, OSError) as exc:
        partial.unlink(missing_ok=True)
        return FetchResult(
            key=source.key,
            filename=source.filename,
            path=str(target),
            status="failed",
            url=source.url,
            detail=f"transfer failed after {written} bytes: {exc}",
        )

    if written == 0:
        partial.unlink(missing_ok=True)
        return FetchResult(
            key=source.key,
            filename=source.filename,
            path=str(target),
            status="failed",
            url=source.url,
            detail="server returned an empty body",
        )

    size_ok, detail = _size_verdict(written, source.size_bytes)
    if size_ok is False:
        # Keep the .part file for inspection rather than deleting the evidence, but do
        # not promote it to the destination: downstream parsers must never see a file
        # this module does not vouch for.
        return FetchResult(
            key=source.key,
            filename=source.filename,
            path=str(partial),
            status="failed",
            url=source.url,
            sha256=digest.hexdigest(),
            bytes=written,
            expected_bytes=source.size_bytes,
            size_ok=False,
            detail=(
                f"{detail} Left at {partial} for inspection; it was NOT moved to "
                f"{target}. Re-verify the URL and update sources.py, or pass force once "
                "you have confirmed the new release is the one you want."
            ),
        )

    partial.replace(target)
    return FetchResult(
        key=source.key,
        filename=source.filename,
        path=str(target),
        status="downloaded",
        url=source.url,
        sha256=digest.hexdigest(),
        bytes=written,
        expected_bytes=source.size_bytes,
        size_ok=size_ok,
        detail=detail,
        fetched_at=now,
    )


def verify_local_file(source: Source | str, root: str | Path = "data/strata") -> FetchResult:
    """Hash and size-check a file already on disk, downloading nothing."""
    if isinstance(source, str):
        source = get_source(source)
    target = Path(root) / source.filename
    if not target.exists():
        return FetchResult(
            key=source.key,
            filename=source.filename,
            path=str(target),
            status="failed",
            url=source.url,
            detail=f"not present at {target}",
        )
    size = target.stat().st_size
    size_ok, detail = _size_verdict(size, source.size_bytes)
    return FetchResult(
        key=source.key,
        filename=source.filename,
        path=str(target),
        status="present",
        url=source.url,
        sha256=sha256_file(target),
        bytes=size,
        expected_bytes=source.size_bytes,
        size_ok=size_ok,
        detail=detail,
    )


def fetch_sources(
    keys: Iterable[str] | None = None,
    root: str | Path = "data/strata",
    *,
    download: bool = False,
    force: bool = False,
    opener: Callable[[str], object] | None = None,
) -> list[FetchResult]:
    """Report on, or fetch, a set of sources.

    With ``download=False`` (the default) nothing is transferred: present files are
    hashed and size-checked, absent ones are reported as ``would-fetch``. Downloading is
    opt-in because the automatable set is large.
    """
    selected: Sequence[str] = list(keys) if keys is not None else sorted(SOURCES)
    unknown = [k for k in selected if k not in SOURCES]
    if unknown:
        raise FetchError(f"unknown source(s) {unknown}; known: {sorted(SOURCES)}")

    results: list[FetchResult] = []
    for key in selected:
        source = SOURCES[key]
        target = Path(root) / source.filename

        if not download:
            if source.prefix:
                results.append(
                    FetchResult(
                        key=key,
                        filename=source.filename,
                        path=str(target),
                        status="skipped",
                        url=source.url,
                        detail=(
                            "bucket prefix, not a single file; fetched by its own "
                            f"script. {source.notes}"
                        ),
                    )
                )
            elif target.exists():
                results.append(verify_local_file(source, root))
            elif source.url is None:
                results.append(
                    FetchResult(
                        key=key,
                        filename=source.filename,
                        path=str(target),
                        status="skipped",
                        detail=f"manual source, not present. {source.notes}",
                    )
                )
            else:
                results.append(
                    FetchResult(
                        key=key,
                        filename=source.filename,
                        path=str(target),
                        status="would-fetch",
                        url=source.url,
                        expected_bytes=source.size_bytes,
                        detail=(
                            "absent; would fetch "
                            + (
                                f"{source.size_bytes / 1e6:.1f} MB"
                                if source.size_bytes
                                else "an unknown number of bytes"
                            )
                        ),
                    )
                )
            continue

        results.append(download_source(source, root, force=force, opener=opener))

    return results


def load_manifest(root: str | Path = "data/strata") -> dict[str, object]:
    """Read the manifest, returning an empty skeleton when there is none."""
    path = Path(root) / MANIFEST_NAME
    if not path.exists():
        return {"sources": {}}
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise FetchError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise FetchError(f"{path} should hold an object, got {type(payload).__name__}")
    payload.setdefault("sources", {})
    return payload


def write_manifest(
    results: Iterable[FetchResult],
    root: str | Path = "data/strata",
    *,
    extra: dict[str, object] | None = None,
) -> Path:
    """Merge results into ``MANIFEST.json``, so the table traces to exact input bytes.

    Merged rather than overwritten: fetching one source must not erase the provenance of
    the other ten, which is what a plain dump would do when someone re-fetches a single
    file.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(root)
    sources = manifest.get("sources")
    if not isinstance(sources, dict):
        sources = {}

    for result in results:
        if not result.ok:
            continue
        sources[result.key] = {
            "filename": result.filename,
            "url": result.url,
            "sha256": result.sha256,
            "bytes": result.bytes,
            "expected_bytes": result.expected_bytes,
            "size_ok": result.size_ok,
            "fetched_at": result.fetched_at
            or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    manifest["sources"] = sources
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if extra:
        manifest.update(extra)

    path = root / MANIFEST_NAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)
    return path


def format_results(results: Sequence[FetchResult]) -> str:
    """A human-readable report; the CLI prints this."""
    lines: list[str] = []
    width = max((len(r.key) for r in results), default=10)
    for result in results:
        size = f"{result.bytes / 1e6:.1f} MB" if result.bytes else "-"
        lines.append(f"  {result.key:{width}s}  {result.status:12s} {size:>10s}")
        if result.sha256:
            lines.append(f"  {'':{width}s}  sha256 {result.sha256}")
        if result.size_ok is False:
            lines.append(f"  {'':{width}s}  SIZE MISMATCH: {result.detail}")
        elif result.detail and result.status in {"failed", "skipped", "would-fetch"}:
            lines.append(f"  {'':{width}s}  {result.detail}")
    return "\n".join(lines)


def disk_space_needed(keys: Iterable[str] | None = None) -> int:
    """Total recorded bytes for the automatable sources, for an up-front warning."""
    selected = list(keys) if keys is not None else sorted(SOURCES)
    return sum(SOURCES[k].size_bytes or 0 for k in selected if k in SOURCES and SOURCES[k].url)
