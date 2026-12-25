"""Schematic drawings of the textbook (no data; matplotlib only).

Each function draws one figure and saves it as ``figures/SCH_<chapter>_<name>``.

    python scripts/make_schematics.py            # all
    python scripts/make_schematics.py SCH_07     # names starting with a prefix
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch

from cmbcore import BackgroundCosmology, Params, Recombination, analytic
from cmbcore import constants as const
from cmbcore.io import read_spectrum
from cmbcore.plotstyle import COLORS, FAINT, INK, MUTED, save, use_style

BLUE, ORANGE, GREEN = COLORS[:3]
PALE = "#eef4fc"


def canvas(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def arrow(ax, a, b, color=INK, lw=1.4, style="-|>", **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12,
                                 color=color, lw=lw, shrinkA=0, shrinkB=0, **kw))


def box(ax, x, y, text, w=2.0, h=0.8, fc=PALE, ec=BLUE, fs=11):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, fc=fc, ec=ec, lw=1.2,
                                boxstyle="round,pad=0.02,rounding_size=0.12"))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs)


def gauge_slices():
    """The same spacetime cut by two families of time slices."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
    x = np.linspace(0, 10, 400)
    lump = np.exp(-((x - 5) / 1.5) ** 2)
    X, T = np.meshgrid(x, np.linspace(0, 4, 200))
    rho = 4.6 - T + 0.8 * np.exp(-((X - 5) / 1.5) ** 2)
    for ax, wiggle, title in ((axes[0], 0.0, "slices of constant coordinate time"),
                              (axes[1], 0.8, "slices of constant density")):
        ax.contourf(X, T, rho, levels=24, cmap="Blues", alpha=0.75)
        for t in (0.5, 1.3, 2.1, 2.9):
            ax.plot(x, t + wiggle * lump, color=INK, lw=1.4)
        ax.set_title(title, loc="left")
        ax.set_xlabel("space")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4)
    axes[0].set_ylabel("time")
    note = {"fc": "white", "ec": "none", "alpha": 0.85, "pad": 2}
    axes[0].annotate(r"$\delta\rho\neq0$ on the slice", (5, 1.3), xytext=(6.2, 0.72), bbox=note,
                     arrowprops={"arrowstyle": "-", "color": INK}, fontsize=11)
    axes[1].annotate(r"$\delta\rho=0$, but the slice is bent", (5, 2.1), xytext=(4.2, 0.72), bbox=note,
                     arrowprops={"arrowstyle": "-", "color": INK}, fontsize=11)
    fig.tight_layout()
    save("SCH_04_gauge_slices")


def network():
    """Who scatters or gravitates with whom."""
    fig, ax = canvas(8.2, 4.9, (-5.6, 5.6), (-3.6, 3.1))
    pos = {"photons": (-4.2, 1.9), "electrons": (0, 1.9), "protons": (4.0, 1.9),
           "metric": (0, -0.2), "cdm": (-4.2, -2.3), "nu": (4.2, -2.3)}
    text = {"photons": r"photons  $\Theta_\ell$", "electrons": r"electrons",
            "protons": r"protons", "metric": r"metric  $\Phi,\ \Psi$",
            "cdm": r"CDM  $\delta_c, v_c$", "nu": r"neutrinos  $\mathcal{N}_\ell$"}
    ax.add_patch(FancyBboxPatch((-1.35, 1.25), 6.7, 1.3, fc="none", ec=MUTED, lw=1, ls="--",
                                boxstyle="round,pad=0.02,rounding_size=0.15"))
    ax.text(5.3, 2.68, r"baryons  $\delta_b, v_b$", ha="right", fontsize=11, color=INK)
    for key, (x, y) in pos.items():
        grav = key == "metric"
        box(ax, x, y, text[key], w=2.3, fc="#fdeee5" if grav else PALE,
            ec=ORANGE if grav else BLUE)
    arrow(ax, (-3.05, 1.9), (-1.15, 1.9), BLUE, style="<|-|>")
    ax.text(-2.1, 2.05, "Thomson", ha="center", va="bottom", fontsize=10)
    arrow(ax, (1.15, 1.9), (2.85, 1.9), BLUE, style="<|-|>")
    ax.text(2.0, 2.05, "Coulomb", ha="center", va="bottom", fontsize=10)
    for key in ("photons", "electrons", "protons", "cdm", "nu"):
        x, y = pos[key]
        s = np.sign(y - pos["metric"][1])
        arrow(ax, (x * 0.8, y - s * 0.42), (x * 0.24, pos["metric"][1] + s * 0.42),
              ORANGE, lw=1.1, style="<|-|>")
    ax.text(0, -3.4, "orange: gravity (Einstein equations)     blue: collisions",
            ha="center", fontsize=10.5, color=MUTED)
    save("SCH_06_network")


def thomson():
    """Angles of Thomson scattering in the electron rest frame."""
    fig, ax = canvas(6.4, 3.7, (-4.2, 4.2), (-1.4, 3.1))
    ax.add_patch(Circle((0, 0), 0.16, color=INK))
    ax.text(0.05, -1.15, r"electron, velocity $\mathbf{v}_b$", ha="center", fontsize=11)
    arrow(ax, (-3.6, 0), (-0.2, 0), BLUE, lw=1.8)
    ax.text(-2.4, 0.18, r"incoming  $\hat{\mathbf{p}}'$", ha="center", fontsize=12)
    th = np.deg2rad(50)
    end = 3.4 * np.array([np.cos(th), np.sin(th)])
    arrow(ax, tuple(0.2 * end / 3.4), tuple(end), ORANGE, lw=1.8)
    ax.text(end[0] - 0.1, end[1] + 0.12, r"outgoing  $\hat{\mathbf{p}}$", ha="center", fontsize=12)
    ax.plot([0.2, 3.4], [0, 0], color=MUTED, lw=1, ls=":")
    ax.add_patch(Arc((0, 0), 2, 2, theta1=0, theta2=50, color=MUTED, lw=1.2))
    ax.text(1.18, 0.42, r"$\beta$", fontsize=13)
    phi = np.linspace(0, 2 * np.pi, 300)
    r = 0.62 * (1 + np.cos(phi) ** 2)
    ax.fill(r * np.cos(phi), r * np.sin(phi), color=FAINT, alpha=0.45, lw=0, zorder=0)
    ax.text(-4.1, 2.5, r"$\dfrac{d\sigma}{d\Omega}=\dfrac{3\sigma_T}{16\pi}"
            r"\,(1+\cos^2\!\beta),\quad \cos\beta=\hat{\mathbf{p}}\cdot\hat{\mathbf{p}}'$",
            fontsize=13)
    save("SCH_06_thomson")


def multipoles():
    """Meaning of the l = 0, 1, 2 moments of the photon distribution."""
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.3))
    phi = np.linspace(0, 2 * np.pi, 400)
    mu = np.cos(phi)
    shapes = ((np.ones_like(mu), r"$\ell=0$", r"density  $\delta_\gamma=4\Theta_0$"),
              (mu, r"$\ell=1$", r"bulk velocity  $v_\gamma=-3\Theta_1$"),
              (0.5 * (3 * mu ** 2 - 1), r"$\ell=2$", r"anisotropic stress  $\propto\Theta_2$"))
    for ax, (P, name, meaning) in zip(axes, shapes):
        ax.plot(np.cos(phi), np.sin(phi), color=MUTED, lw=1, ls=":")
        r = 1 + 0.38 * P
        ax.plot(r * np.cos(phi), r * np.sin(phi), color=INK, lw=1.2)
        hot, cold = r >= 1, r <= 1
        for mask, c in ((hot, ORANGE), (cold, BLUE)):
            R_ = np.where(mask, r, 1)
            ax.fill(np.concatenate([R_ * np.cos(phi), np.cos(phi[::-1])]),
                    np.concatenate([R_ * np.sin(phi), np.sin(phi[::-1])]), color=c, alpha=0.45, lw=0)
        arrow(ax, (-0.45, 0), (0.45, 0), MUTED, lw=1.1)
        ax.text(0, 0.09, r"$\mathbf{k}$", ha="center", fontsize=12)
        ax.set_aspect("equal")
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.75, 1.5)
        ax.axis("off")
        ax.set_title(name)
        ax.text(0, -1.72, meaning, ha="center", fontsize=11)
    fig.tight_layout()
    save("SCH_06_multipoles")


def horizon():
    """Comoving wavelengths against the comoving Hubble length."""
    p = Params.fiducial()
    bg = BackgroundCosmology(p)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    x = np.linspace(-15, 0, 500)
    late = np.log10(const.c / bg.Hp(x) / const.Mpc)
    u = x / np.log(10)
    ui = np.linspace(-14, u[0], 50)
    early = late[0] - (ui - u[0])
    # Inflation: c/(aH) falls as 1/a. The break is drawn, not computed.
    ax.plot(u, late, color=INK, lw=2)
    ax.plot(ui - 0.0, late[0] + (u[0] - ui) * 0.72, color=INK, lw=2)
    ax.axvline(u[0], color=MUTED, lw=0.9, ls="--")
    ax.text(u[0] - 0.15, -2.2, "inflation", ha="right", fontsize=11)
    ax.text(u[0] + 0.15, -2.2, "hot Big Bang", fontsize=11)
    for k, c in ((0.002, ORANGE), (0.05, BLUE)):
        y = -np.log10(k)
        ax.axhline(y, color=c, lw=1.6)
        ax.text(-9.2, y + 0.12, rf"$k={k}\ \mathrm{{Mpc}}^{{-1}}$", fontsize=11)
        i = np.argmax(late > y)
        ax.plot(u[i], y, "o", color=c, ms=7)
        j = u[0] - (y - late[0]) / 0.72
        ax.plot(j, y, "o", mfc="white", mec=c, mew=1.6, ms=7)
    ax.text(-8.7, 3.55, r"$\mathcal{R}$ frozen outside", ha="center", fontsize=11, color=MUTED)
    ax.text(-1.5, -0.2, "inside:\noscillate, grow", ha="center", fontsize=11, color=MUTED)
    ax.annotate(r"$c/\mathcal{H}$", (u[40], late[40]), xytext=(10, -8),
                textcoords="offset points", fontsize=13)
    ax.set_xlim(-14, 0)
    ax.set_ylim(-2.6, 4.2)
    ax.set_xlabel(r"$\log_{10}a$   (open: horizon exit, filled: re-entry; inflation side not to scale)")
    ax.set_ylabel(r"$\log_{10}$ (comoving length / Mpc)")
    ax.grid(False)
    save("SCH_07_horizon")


def effective_potential():
    """Shift of the oscillation centre caused by the baryons."""
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    th = np.linspace(-1.2, 3.8, 300)
    # Theta0'' + k^2 c_s^2 Theta0 = -k^2 Psi / 3  with  c_s^2 = 1/[3(1 + R_s)]:
    # the restoring force k^2 c_s^2 [Theta0 + (1 + R_s) Psi] vanishes at the centre.
    ax = axes[0]
    for R, c, text in ((0.0, BLUE, r"$R_s=0$"), (0.6, ORANGE, r"$R_s=0.6$")):
        centre = 1 + R
        ax.plot(th, (th - centre) ** 2 / (1 + R), color=c, label=text)
        ax.plot([centre] * 2, [0, 1.7], color=c, ls=":", lw=1.1)
        ax.plot(centre, 0, "o", color=c, ms=7)
    ax.set_ylim(-0.1, 2.6)
    ax.set_xlabel(r"$\Theta_0/|\Psi|$")
    ax.set_ylabel("effective potential")
    ax.set_xticks([1, 1.6], ["$1$", r"$1+R_s$"])
    ax.set_yticks([])
    ax.legend(loc="upper center")
    ax = axes[1]
    s = np.linspace(0, 3 * np.pi, 500)
    for R, c in ((0.0, BLUE), (0.6, ORANGE)):
        # Matter era, constant Psi: starts at (Theta0 + Psi)/|Psi| = -1/3 at rest.
        ax.plot(s / np.pi, R - (R + 1 / 3) * np.cos(s), color=c)
        ax.axhline(R, color=c, ls=":", lw=1.1)
    for m in (1, 2, 3):
        ax.axvline(m, color=FAINT, lw=1, zorder=0)
    ax.set_xlabel(r"$k r_s/\pi$   (1, 3: compression;  2: rarefaction)")
    ax.set_ylabel(r"$(\Theta_0+\Psi)/|\Psi|$")
    fig.tight_layout()
    save("SCH_08_effective_potential")


def light_cone():
    """Line-of-sight geometry in (distance, conformal time)."""
    fig, ax = canvas(6.6, 4.9, (-5.2, 5.6), (-1.1, 5.4))
    ax.fill_between([-5.2, 5.2], 0, 0.75, color=FAINT, alpha=0.6, lw=0)
    ax.plot([-5.2, 5.2], [0.75, 0.75], color=MUTED, lw=1)
    ax.text(-4.75, 0.28, "opaque plasma", fontsize=10.5, color=INK)
    ax.plot([-4.25, 0, 4.25], [0.75, 5, 0.75], color=BLUE, lw=1.8)
    ax.plot(0, 5, "o", color=INK, ms=7)
    ax.text(0.2, 5.0, r"observer, $\eta_0$", fontsize=12)
    ax.add_patch(FancyBboxPatch((-4.35, 0.62), 8.7, 0.26, fc=ORANGE, ec="none", alpha=0.35,
                                boxstyle="square,pad=0"))
    ax.text(0, 1.02, r"last scattering: $\tilde g(\eta)$ peaks at $\eta_*$", ha="center", fontsize=11)
    ax.plot(2.2, 2.8, "s", color=GREEN, ms=7)
    ax.text(2.55, 3.0, "ISW: changing\npotentials on the way", fontsize=10.5, va="center")
    arrow(ax, (-5.0, -0.1), (-5.0, 5.0), MUTED, lw=1.1)
    ax.text(-4.85, 4.85, r"$\eta$", fontsize=13)
    arrow(ax, (0, 0.35), (4.25, 0.35), INK, lw=1.1, style="<|-|>")
    ax.text(2.1, -0.32, r"$\chi_*=\eta_0-\eta_*$", ha="center", fontsize=12)
    ax.text(0, -0.95, r"$\Theta_\ell(k)=\int\tilde S(k,\eta)\,j_\ell[k(\eta_0-\eta)]\,d\eta$",
            ha="center", fontsize=12)
    save("SCH_10_light_cone")


def acoustic_geometry():
    """Angle subtended by the sound horizon."""
    p = Params.fiducial()
    bg = BackgroundCosmology(p)
    rec = Recombination(bg, p)
    rs = float(rec.r_s(rec.x_star())) / const.Mpc
    chi = float(bg.comoving_distance(rec.x_star())) / const.Mpc
    fig, ax = canvas(7.4, 3.0, (-0.6, 10.9), (-2.0, 2.2))
    ax.plot(0, 0, "o", color=INK, ms=7)
    ax.text(-0.1, -0.45, "observer", ha="center", fontsize=11)
    t = np.linspace(-0.2, 0.2, 100)
    ax.plot(9 * np.cos(t), 9 * np.sin(t), color=MUTED, lw=2)
    ax.text(9.0, 1.95, "last scattering surface", ha="center", fontsize=11)
    h = 0.55
    for s in (-1, 1):
        ax.plot([0, 9 * np.cos(h / 9)], [0, s * h], color=BLUE, lw=1.3)
    ax.add_patch(Circle((9, 0), h, fc=ORANGE, alpha=0.35, ec=ORANGE))
    arrow(ax, (9.75, -h), (9.75, h), INK, lw=1.1, style="<|-|>")
    ax.text(9.9, 0, r"$r_s$", va="center", fontsize=13)
    arrow(ax, (0.1, -1.15), (9, -1.15), INK, lw=1.1, style="<|-|>")
    ax.text(4.5, -1.6, rf"$\chi_*={chi:.0f}$ Mpc", ha="center", fontsize=12)
    ax.text(1.6, 0.3, r"$\theta_*$", fontsize=13)
    ax.text(0.2, 1.35, rf"$\theta_*=r_s/\chi_*={rs:.0f}/{chi:.0f}={np.degrees(rs / chi):.2f}^\circ,"
            rf"\quad \ell_A=\pi/\theta_*={np.pi * chi / rs:.0f}$", ha="left", fontsize=12)
    save("SCH_12_acoustic_geometry")


def annotated_spectrum():
    """One picture that names the physics behind each part of the spectrum."""
    f = read_spectrum("fiducial")
    from scipy.interpolate import CubicSpline
    L = np.arange(2, 1501)
    D = CubicSpline(f["ell"], f["TT"])(L)
    lp, hp = analytic.spectrum_peaks(L, D)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(L, D, color=BLUE, lw=2.2)
    ax.set_xscale("log")
    ax.set_xlim(2, 3500)
    ax.set_ylim(0, 8400)
    notes = ((4.5, 960, 4.5, 2600, "late ISW\n" + r"($\Lambda$, curvature)"),
             (17, 960, 14, 4300, "Sachs–Wolfe plateau\n" + r"$\frac{1}{3}\Psi$, primordial tilt"),
             (100, 3000, 48, 5700, "early ISW,\nDoppler"),
             (lp[0], hp[0], 130, 7150, "1st peak: compression\nposition = sound horizon / distance"),
             (lp[1], hp[1], 560, 4700, "2nd: rarefaction\nbaryon density"),
             (lp[2], hp[2], 1250, 3650, "3rd: driving\nmatter density"),
             (1400, 1050, 2350, 1700, "Silk\ndamping"))
    for x, y, tx, ty, s in notes:
        ax.annotate(s, (x, y), xytext=(tx, ty), ha="center", va="bottom", fontsize=10.5,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.9})
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$\mathcal{D}_\ell\ [\mu\mathrm{K}^2]$")
    save("SCH_12_annotated_spectrum")


def pipeline():
    """Data flow of cmbcore."""
    fig, ax = canvas(8.6, 3.5, (-0.4, 13.4), (-2.6, 2.7))
    steps = (("Params", "parameters", ""), ("background", r"$\mathcal{H}(x),\ \eta(x)$", "ch. 1"),
             ("recombination", r"$X_e,\ \tau,\ \tilde g$", "ch. 3"),
             ("perturbations", r"$\Theta_\ell,\delta,v,\Phi$ per $k$", "ch. 6–9"),
             ("spectrum", r"$\tilde S\to\Theta_\ell(k)\to C_\ell$", "ch. 10–11"))
    xs = np.linspace(1.0, 12.0, 5)
    for x, (name, out, ch) in zip(xs, steps):
        box(ax, x, 0.7, name, w=2.35, h=0.9, fs=11)
        ax.text(x, -0.15, out, ha="center", va="center", fontsize=10.5)
        ax.text(x, 1.45, ch, ha="center", fontsize=10, color=MUTED)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + 1.2, 0.7), (b - 1.2, 0.7), INK, lw=1.3)
    box(ax, xs[3], -1.7, "CLASS / Planck", w=2.6, h=0.75, fc="#fdeee5", ec=ORANGE, fs=11)
    arrow(ax, (xs[4], -0.5), (xs[3] + 1.4, -1.6), ORANGE, lw=1.2, style="<|-|>")
    ax.text(xs[4] + 0.1, -1.3, "check", fontsize=10.5)
    ax.text(xs[3], 2.2, r"parallel in $k$", ha="center", fontsize=10.5)
    ax.text(xs[4], 2.2, r"parallel in $\ell$", ha="center", fontsize=10.5)
    save("SCH_14_pipeline")


FIGURES = {"SCH_04_gauge_slices": gauge_slices, "SCH_06_network": network,
           "SCH_06_thomson": thomson, "SCH_06_multipoles": multipoles,
           "SCH_07_horizon": horizon, "SCH_08_effective_potential": effective_potential,
           "SCH_10_light_cone": light_cone, "SCH_12_acoustic_geometry": acoustic_geometry,
           "SCH_12_annotated_spectrum": annotated_spectrum, "SCH_14_pipeline": pipeline}


def main() -> None:
    use_style()
    prefixes = tuple(sys.argv[1:]) or ("SCH",)
    for name, draw in FIGURES.items():
        if name.startswith(prefixes):
            draw()
            plt.close("all")
            print(name)


if __name__ == "__main__":
    main()
