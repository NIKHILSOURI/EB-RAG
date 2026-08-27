"""Wrapper: ``python scripts/export_latex_tables.py`` → ``export-latex-tables``."""

from __future__ import annotations

import sys

if __name__ == "__main__":
    from qrag.cli.main import main

    sys.argv = ["qrag", "export-latex-tables", *sys.argv[1:]]
    main()
