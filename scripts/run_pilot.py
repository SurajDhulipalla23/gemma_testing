#!/usr/bin/env python
"""Phase 2 — 100-perturbation pilot across all nine arms.

Thin wrapper around ``litdepth pilot`` so each phase has exactly one implementation.
Equivalent to::

    litdepth pilot [options]
"""

from __future__ import annotations

import sys

from litdepth.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["pilot", *sys.argv[1:]]))
