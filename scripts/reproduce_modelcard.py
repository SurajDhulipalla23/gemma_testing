#!/usr/bin/env python
"""Phase 0 — the reproduction gate. Nothing downstream may run until this passes.

Thin wrapper around ``litdepth reproduce`` so each phase has exactly one implementation.
Equivalent to::

    litdepth reproduce [options]
"""

from __future__ import annotations

import sys

from litdepth.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["reproduce", *sys.argv[1:]]))
