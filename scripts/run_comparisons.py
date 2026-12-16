#!/usr/bin/env python
"""Phase 4 — comparison models on identical splits (PROJECT_SPEC.md §7).

Thin wrapper around ``litdepth compare`` so each phase has exactly one implementation.
Equivalent to::

    litdepth compare [options]
"""

from __future__ import annotations

import sys

from litdepth.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["compare", *sys.argv[1:]]))
