#!/usr/bin/env python
"""Phase 5 — fit the statistical model and build the headline panels.

Thin wrapper around ``litdepth analyze`` so each phase has exactly one implementation.
Equivalent to::

    litdepth analyze [options]
"""

from __future__ import annotations

import sys

from litdepth.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["analyze", *sys.argv[1:]]))
