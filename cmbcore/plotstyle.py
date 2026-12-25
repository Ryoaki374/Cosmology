"""Shared matplotlib styling and figure output (``03_numerics_spec.md`` §6).

Every notebook calls :func:`use_style` once and :func:`save` once per figure.
``save`` writes ``figures/<name>.pdf`` (book) and ``figures/<name>.png``
(screen), so running a notebook regenerates exactly the figures the book uses.
"""

from __future__ import annotations

import os
from pathlib import Path

#: Categorical hues in fixed order; the order (not the set) keeps neighbouring
#: lines apart for colour-vision deficiency, so use them from the front.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
#: Light-to-dark steps of one hue for ordered series (k values, masses, ...).
BLUES = ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e")
INK = "#191919"       # text and reference lines
MUTED = "#666666"     # secondary annotations
FAINT = "#d9d9d9"     # bands and guides

#: Fixed colours of the source-function parts (NB4/NB5 decompositions).
SOURCE_COLORS = {
    "sw": COLORS[0],         # g (Theta_0 + Psi + Pi/4)
    "doppler": COLORS[1],    # -(Hp g v_b)'/ck
    "isw": COLORS[2],        # e^{-tau} (Psi' - Phi')
    "isw_early": COLORS[2],
    "isw_late": COLORS[5],
    "pol": COLORS[6],        # derivative terms of Pi
}


def use_style() -> None:
    """Apply the project's default plotting style."""
    import matplotlib as mpl
    from cycler import cycler

    mpl.rcParams.update({
        "figure.figsize": (7.0, 4.5),
        "figure.dpi": 100,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.titlesize": 12,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "legend.fontsize": 10.5,
        "legend.frameon": False,
        "lines.linewidth": 1.7,
        "axes.prop_cycle": cycler(color=COLORS),
    })


def ramp(n: int):
    """``n`` ordered colours from light to dark (for ordered parameters)."""
    if n == 1:
        return [BLUES[2]]
    idx = [round(i * (len(BLUES) - 1) / (n - 1)) for i in range(n)]
    return [BLUES[i] for i in idx]


def figure_dir() -> Path:
    """Output directory (``CMB_FIGURES`` overrides ``<repo>/figures``)."""
    default = Path(__file__).resolve().parent.parent / "figures"
    path = Path(os.environ.get("CMB_FIGURES", default))
    path.mkdir(parents=True, exist_ok=True)
    return path


def save(name: str, fig=None) -> None:
    """Write the current (or given) figure as ``<name>.pdf`` and ``<name>.png``."""
    import matplotlib.pyplot as plt

    fig = fig or plt.gcf()
    for ext, extra in (("pdf", {"metadata": {"CreationDate": None}}), ("png", {})):
        fig.savefig(figure_dir() / f"{name}.{ext}", **extra)


def label(ax, x, y, text, **kwargs):
    """Small direct label in text ink next to a curve."""
    kwargs.setdefault("fontsize", 10.5)
    kwargs.setdefault("color", INK)
    return ax.annotate(text, (x, y), **kwargs)
