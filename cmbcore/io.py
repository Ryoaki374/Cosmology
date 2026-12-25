"""Result caching and ``values.json`` export (``03_numerics_spec.md`` §6).

``values.json`` is the single source of numbers that the textbook (WP5) splices
in — no bare numeric literals are allowed in the prose (``04`` §5).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
#: Tracked spectrum caches written by ``scripts/make_spectra.py``.
CACHE_CORE = ROOT / "notebooks" / "data" / "cmbcore_cache"
CACHE_CLASS = ROOT / "notebooks" / "data" / "class_cache"


def write_spectrum(path, columns: dict, meta: dict | None = None) -> None:
    """Write named columns to CSV; ``meta`` goes into ``# key = value`` lines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(columns)
    with open(path, "w", newline="") as fh:
        for key, val in (meta or {}).items():
            fh.write(f"# {key} = {val:.8g}\n")
        out = csv.writer(fh, lineterminator="\n")
        out.writerow(names)
        for row in zip(*columns.values()):
            out.writerow([f"{v:.8g}" for v in row])


def read_spectrum(name: str, engine: str = "cmbcore") -> dict:
    """Load a cached run as ``{column: array}`` (metadata under ``"meta"``)."""
    folder = {"cmbcore": CACHE_CORE, "class": CACHE_CLASS}[engine]
    path = folder / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run: python scripts/make_spectra.py {name}")
    lines = path.read_text().splitlines()
    meta = {}
    while lines[0].startswith("#"):
        key, val = lines.pop(0)[1:].split("=")
        meta[key.strip()] = float(val)
    names = lines.pop(0).split(",")
    data = np.array([[float(v) for v in row.split(",")] for row in lines]).T
    return {**dict(zip(names, data)), "meta": meta}


def save_cls(path, ells, cls, dls=None) -> None:
    """Cache a computed spectrum to an ``.npz`` file."""
    data = {"ells": np.asarray(ells), "cls": np.asarray(cls)}
    if dls is not None:
        data["dls"] = np.asarray(dls)
    np.savez(path, **data)


def load_cls(path):
    """Load a cached spectrum; returns a dict of arrays."""
    d = np.load(path)
    return {k: d[k] for k in d.files}


def dump_values(path, values: dict) -> None:
    """Write the ``values.json`` registry (sorted keys, 6 sig figs)."""
    def _round(v):
        if isinstance(v, float):
            return float(f"{v:.6g}")
        return v
    clean = {k: _round(v) for k, v in values.items()}
    Path(path).write_text(json.dumps(clean, indent=2, sort_keys=True,
                                     ensure_ascii=False))


def load_values(path) -> dict:
    return json.loads(Path(path).read_text())
