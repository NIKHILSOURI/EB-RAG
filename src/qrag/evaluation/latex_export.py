"""Minimal LaTeX tabular export for paper tables."""

from __future__ import annotations

import csv
from io import StringIO
from pathlib import Path
from typing import Any


def rows_to_latex_tabular(
    headers: list[str],
    rows: list[list[Any]],
    *,
    caption: str | None = None,
    label: str | None = None,
) -> str:
    """Build a simple ``tabular`` environment (escape minimal LaTeX specials)."""

    def esc(x: Any) -> str:
        s = str(x).replace("\\", "\\textbackslash{}")
        s = s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
        return s

    lines = []
    if caption:
        lines.append(f"% {caption}")
    lines.append("\\begin{tabular}{" + "l" * len(headers) + "}")
    lines.append("\\hline")
    lines.append(" & ".join(esc(h) for h in headers) + " \\\\")
    lines.append("\\hline")
    for row in rows:
        lines.append(" & ".join(esc(c) for c in row) + " \\\\")
    lines.append("\\hline")
    lines.append("\\end{tabular}")
    if label:
        lines.append(f"\\label{{{label}}}")
    return "\n".join(lines)


def csv_to_latex_file(csv_path: Path, out_tex: Path, *, caption: str | None = None) -> None:
    """Read a CSV file and write a matching ``.tex`` tabular."""

    with csv_path.open(encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        rows = list(r)
    if not rows:
        out_tex.write_text("% empty\n", encoding="utf-8")
        return
    headers = rows[0]
    body = rows[1:]
    tex = rows_to_latex_tabular(headers, body, caption=caption)
    out_tex.write_text(tex + "\n", encoding="utf-8")


def write_simple_tex(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
