#!/usr/bin/env python3
"""Regenerate every figure of the book.

Executes the notebook sources ``notebooks/src/NB*.py`` as plain scripts (each
saves its figures as PDF and PNG) and the schematic drawings, then writes
``figures/manifest.yaml``: which file is which figure of the textbook and which
script draws it.

    python scripts/make_figures.py                # everything
    python scripts/make_figures.py NB5 SCH        # selected sources
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = sorted((ROOT / "notebooks" / "src").glob("NB*.py")) \
    + [ROOT / "scripts" / "make_schematics.py"]


def run(src: Path) -> str | None:
    """Execute one source; return its error output if it failed."""
    env = {**os.environ, "MPLBACKEND": "Agg", "OPENBLAS_NUM_THREADS": "1"}
    done = subprocess.run([sys.executable, str(src)], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    print(f"  {src.name}: {'ok' if done.returncode == 0 else 'FAILED'}", flush=True)
    return None if done.returncode == 0 else done.stderr


def producers() -> dict:
    """``{figure name: source}`` from the ``save("...")`` calls."""
    return {name: src.relative_to(ROOT).as_posix() for src in SOURCES
            for name in re.findall(r'\bsave\("(\w+)"', src.read_text(encoding="utf-8"))}


def textbook_labels() -> dict:
    """``{figure name: chapter file}`` of the figures the textbook includes."""
    used = {}
    for tex in sorted((ROOT / "textbook").glob("[ca]*.tex")):
        for name in re.findall(r"\\cmbfig(?:\[[^\]]*\])?\{(\w+)\}",
                               tex.read_text(encoding="utf-8")):
            used[name] = tex.stem
    return used


def main() -> int:
    wanted = tuple(sys.argv[1:])
    todo = [s for s in SOURCES if not wanted or s.name.startswith(wanted)
            or ("SCH" in wanted and s.name == "make_schematics.py")]
    # Some sources start their own worker pool, so run only a few at a time.
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        errors = [e for e in pool.map(run, todo) if e]
    made, used = producers(), textbook_labels()
    with open(ROOT / "figures" / "manifest.yaml", "w", encoding="utf-8") as fh:
        fh.write("# written by scripts/make_figures.py; do not edit\n")
        for name, src in sorted(made.items()):
            fh.write(f"{name}:\n  source: {src}\n  textbook: {used.get(name, 'null')}\n")
    missing = sorted(set(used) - set(made))
    for name in missing:
        errors.append(f"textbook uses {name}, which no source produces")
    for err in errors:
        print(err, file=sys.stderr)
    print(f"{len(made)} figures, {len(set(used) & set(made))} of them in the textbook")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
