#!/usr/bin/env python
"""Phase 1 — build the publishable gene-level literature-depth table.

Thin wrapper around ``litdepth strata`` so each phase has exactly one implementation.
Equivalent to::

    litdepth strata [options]
"""

from __future__ import annotations

import sys

from litdepth.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["strata", *sys.argv[1:]]))
