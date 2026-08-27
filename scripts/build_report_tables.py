"""Wrapper: ``python scripts/build_report_tables.py`` → ``build-report-tables``."""

from __future__ import annotations

import sys

if __name__ == "__main__":
    from qrag.cli.main import main

    sys.argv = ["qrag", "build-report-tables", *sys.argv[1:]]
    main()
