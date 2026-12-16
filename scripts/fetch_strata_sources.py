#!/usr/bin/env python
"""Report or fetch the external strata source files.

Thin wrapper around ``litdepth fetch-sources`` so each phase has exactly one implementation.
Equivalent to::

    litdepth fetch-sources [options]
"""

from __future__ import annotations

import sys

from litdepth.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["fetch-sources", *sys.argv[1:]]))
