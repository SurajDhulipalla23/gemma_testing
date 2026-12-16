#!/usr/bin/env python
"""Phase 3 — the main Replogle sweep.

Thin wrapper around ``litdepth main`` so each phase has exactly one implementation.
Equivalent to::

    litdepth main [options]
"""

from __future__ import annotations

import sys

from litdepth.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["main", *sys.argv[1:]]))
