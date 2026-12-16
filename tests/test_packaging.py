"""Packaging invariants: everything the package needs must actually be in the repo.

This file exists because of a real failure. ``.gitignore`` carried an unanchored
``data/`` rule to keep downloaded datasets out of the repository. A gitignore pattern
without a leading slash matches at *every* depth, so it also matched
``src/litdepth/data/`` and silently excluded that source package from the first commit.
Nothing failed locally — the files were on disk and the tests passed — but the pushed
tree could not import ``litdepth.data`` at all.

Tests that import the package cannot catch this, because the working tree is fine. The
only thing that catches it is asking git what it is actually tracking.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"


def _git(*args: str) -> str | None:
    """Run a git command in the repo, or return None if git/the repo is unavailable."""
    try:
        done = subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    return done.stdout


requires_git = pytest.mark.skipif(
    _git("rev-parse", "--git-dir") is None,
    reason="not a git checkout, or git unavailable",
)


@requires_git
def test_every_source_file_is_tracked_by_git():
    """A source file on disk but not in git is a clone that cannot run.

    Checked against the index rather than the filesystem, because the whole point is
    that the filesystem looks correct when this is broken.
    """
    tracked = {
        (REPO_ROOT / line).resolve()
        for line in (_git("ls-files", "src") or "").splitlines()
        if line.strip()
    }
    on_disk = {p.resolve() for p in SRC.rglob("*.py") if "__pycache__" not in p.parts}
    missing = sorted(str(p.relative_to(REPO_ROOT)) for p in on_disk - tracked)
    assert not missing, (
        "source files exist on disk but are not tracked by git, so a fresh clone would "
        f"be missing them: {missing}. Check .gitignore for an unanchored directory rule "
        "(a pattern without a leading slash matches at every depth)."
    )


@requires_git
def test_no_source_path_is_gitignored():
    """Catch the cause directly, with the reason git itself gives."""
    paths = [
        str(p.relative_to(REPO_ROOT)) for p in SRC.rglob("*.py") if "__pycache__" not in p.parts
    ]
    assert paths, "no source files found; the layout moved"
    out = _git("check-ignore", "-v", *paths)
    # check-ignore exits non-zero (-> None here) when NOTHING is ignored, which is the
    # outcome we want. Any output at all names a source file being excluded and the rule
    # doing it.
    assert not out, f"gitignore rules are excluding source files:\n{out}"


def test_every_package_directory_has_an_init():
    """A missing __init__.py makes a directory a namespace package by accident."""
    missing = []
    for path in SRC.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        if not (path.parent / "__init__.py").exists():
            missing.append(str(path.parent.relative_to(REPO_ROOT)))
    assert not missing, f"package directories without __init__.py: {sorted(set(missing))}"


def test_declared_packages_are_importable():
    """Every subpackage imports from a clean interpreter state."""
    import importlib

    for name in sorted(
        p.parent.name for p in SRC.rglob("__init__.py") if p.parent.name != "litdepth"
    ):
        importlib.import_module(f"litdepth.{name}")
