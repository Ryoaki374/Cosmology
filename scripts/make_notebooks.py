#!/usr/bin/env python3
"""Build ``notebooks/*.ipynb`` from the percent-format sources in ``notebooks/src``.

The sources are plain Python files: ``# %% [markdown]`` starts a text cell
(comment lines), ``# %%`` a code cell. ``scripts/make_figures.py`` executes the
same files, so the notebooks and the book figures cannot drift apart. Edit the
sources, never the ``.ipynb``.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"


def parse(text: str) -> list[tuple[str, str]]:
    """Split percent-format source into ``(kind, content)`` cells."""
    cells, kind, lines = [], None, []

    def flush():
        body = "\n".join(lines).strip("\n")
        if kind and body.strip():
            cells.append((kind, body))

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind, lines = ("markdown" if "[markdown]" in line else "code"), []
        elif kind == "markdown":
            lines.append(line[2:] if line.startswith("# ") else line.lstrip("#"))
        else:
            lines.append(line)
    flush()
    return cells


def build(src: Path) -> Path:
    make = {"markdown": new_markdown_cell, "code": new_code_cell}
    cells = []
    for i, (kind, body) in enumerate(parse(src.read_text(encoding="utf-8"))):
        cell = make[kind](body)
        cell["id"] = f"{src.stem.split('_')[0].lower()}-{i:02d}"  # stable diffs
        cells.append(cell)
    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python"}})
    out = NOTEBOOKS / f"{src.stem}.ipynb"
    nbf.validate(nb)
    nbf.write(nb, out)
    return out


def main() -> None:
    for src in sorted((NOTEBOOKS / "src").glob("NB*.py")):
        print("wrote", build(src).name)


if __name__ == "__main__":
    main()
