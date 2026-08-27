"""Wrapper: ``python scripts/compare_runs.py`` → ``compare-runs`` CLI."""

from __future__ import annotations

import sys

if __name__ == "__main__":
    from qrag.cli.main import main

    sys.argv = ["qrag", "compare-runs", *sys.argv[1:]]
    main()
