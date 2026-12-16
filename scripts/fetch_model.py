#!/usr/bin/env python
"""Fetch the CellGemma snapshot and extract the prompt preamble beside it.

``litdepth.prompts.template.load_preamble`` points the user at this script by name when
it cannot recover the preamble, so the script has to exist and has to do that one job.

The snapshot (``google/cellgemma-e4b``) is Apache 2.0 and **ungated** -- no access
request, no license acceptance -- but it is about 15.6 GB, so nothing here downloads
without an explicit ``--download``. Run with no arguments to see what would happen.

What it writes
--------------
``<local-dir>/preamble.txt``, extracted from the snapshot's ``README.md``. That file is
the first thing ``load_preamble`` looks for, so writing it makes the preamble available
without re-parsing the card on every run, and makes it reviewable in a diff.

Why extract rather than transcribe
----------------------------------
The model card requires the preamble word for word. Hand-copying it is an opportunity for
exactly the silent format mismatch that PROJECT_SPEC.md standing rule #3 exists to
prevent -- and this project has already been bitten once by a preamble that looked right
and was 28 characters wrong (prereg/deviations.md §12). Read it from the file.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ID = "google/cellgemma-e4b"
APPROX_BYTES = 15_600_000_000


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--local-dir",
        default="weights/cellgemma-e4b",
        help="where to put the snapshot (default: weights/cellgemma-e4b)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help=f"actually download (~{APPROX_BYTES / 1e9:.1f} GB). Without this, reports only.",
    )
    parser.add_argument(
        "--preamble-only",
        action="store_true",
        help="skip the weights; fetch only README.md and extract the preamble from it",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="pin a specific revision, recorded with the extracted preamble",
    )
    return parser.parse_args(argv)


def extract_preamble_to(local_dir: Path) -> Path | None:
    """Pull the preamble out of a snapshot's README.md and write it to preamble.txt."""
    from litdepth.prompts.template import (
        PREAMBLE_PREFIX,
        PREAMBLE_SUFFIX,
        extract_preamble_from_text,
    )

    readme = local_dir / "README.md"
    if not readme.exists():
        print(f"no {readme}; nothing to extract from", file=sys.stderr)
        return None

    preamble = extract_preamble_from_text(readme.read_text(encoding="utf-8"))
    if preamble is None:
        print(
            f"could not recover the preamble from {readme}.\n"
            "The card's PREAMBLE assignment may have moved or changed shape. Do NOT "
            "hand-write a replacement: it must match the card word for word.",
            file=sys.stderr,
        )
        return None

    if not (preamble.startswith(PREAMBLE_PREFIX) and preamble.endswith(PREAMBLE_SUFFIX)):
        print(
            "recovered a string that does not match the recorded prefix/suffix; refusing "
            "to write it. Check PREAMBLE_PREFIX/PREAMBLE_SUFFIX against the current card.",
            file=sys.stderr,
        )
        return None

    out = local_dir / "preamble.txt"
    out.write_text(preamble + "\n", encoding="utf-8")
    # Deliberately report the shape, not the content: the preamble is model-card text and
    # PROJECT_SPEC.md §0.1 keeps description text out of conversation transcripts.
    print(f"wrote {out} ({len(preamble)} characters)")
    return out


def _hf_available() -> bool:
    return shutil.which("hf") is not None or shutil.which("huggingface-cli") is not None


def _download(local_dir: Path, *, revision: str | None, preamble_only: bool) -> int:
    exe = "hf" if shutil.which("hf") else "huggingface-cli"
    cmd = [exe, "download", REPO_ID, "--local-dir", str(local_dir)]
    if revision:
        cmd += ["--revision", revision]
    if preamble_only:
        cmd += ["--include", "README.md"]
    print("running:", " ".join(cmd), flush=True)
    done = subprocess.run(cmd, check=False)
    return done.returncode


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    local_dir = Path(args.local_dir)

    if not args.download:
        what = "README.md only" if args.preamble_only else f"~{APPROX_BYTES / 1e9:.1f} GB"
        print(
            f"Would download {REPO_ID} ({what}) to {local_dir}.\n"
            f"The repo is Apache 2.0 and ungated. Re-run with --download to fetch.\n"
            "Nothing was transferred by this command."
        )
        if (local_dir / "README.md").exists():
            print(f"\n{local_dir / 'README.md'} is already present; extracting the preamble.")
            return 0 if extract_preamble_to(local_dir) else 1
        return 0

    if not _hf_available():
        print(
            "neither `hf` nor `huggingface-cli` is on PATH. Install with "
            "`pip install huggingface_hub`, or download the snapshot by hand and re-run "
            "with --preamble-only to extract from an existing README.md.",
            file=sys.stderr,
        )
        return 1

    code = _download(local_dir, revision=args.revision, preamble_only=args.preamble_only)
    if code != 0:
        print(f"download failed with exit code {code}", file=sys.stderr)
        return code

    return 0 if extract_preamble_to(local_dir) else 1


if __name__ == "__main__":
    raise SystemExit(main())
