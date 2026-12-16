#!/usr/bin/env python
"""Refresh docs/strata_sources.sha256 from the local manifest.

`data/` is gitignored, manifest included, so this file is the only committed record
of which bytes produced the published strata table. `tests/test_fetch.py` fails if it
drifts from the registry.

Only *downloaded* sources go in: a source with a URL. Derived files such as
`pharos_targets.tsv` are hashed in the manifest but excluded here, because the point
of this file is `shasum -c` after a fetch, and a derived file's digest depends on when
it was rebuilt rather than on what was downloaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = Path(argv[0]) if argv else REPO_ROOT / "data" / "strata"
    out = REPO_ROOT / "docs" / "strata_sources.sha256"

    from litdepth.strata.sources import SOURCES

    downloaded = {s.filename for s in SOURCES.values() if s.url}
    manifest_path = root / "MANIFEST.json"
    if not manifest_path.exists():
        print(f"{manifest_path} not found; run `make fetch-sources` first", file=sys.stderr)
        return 1

    entries = json.loads(manifest_path.read_text()).get("sources", {})
    lines = sorted(
        f"{e['sha256']}  {e['filename']}"
        for e in entries.values()
        if e.get("sha256") and e.get("filename") in downloaded
    )
    out.write_text("\n".join(lines) + "\n")

    missing = downloaded - {line.split("  ", 1)[1] for line in lines}
    print(f"Recorded {len(lines)} digest(s) in {out.relative_to(REPO_ROOT)}")
    for name in sorted(missing):
        print(f"  not yet fetched, so not recorded: {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
