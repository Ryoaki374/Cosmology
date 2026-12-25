"""Analytic estimators (``03_numerics_spec.md`` §6, NB7).

Closed-form approximations used for cross-checks and pedagogy: the acoustic
scale and peak positions, the Silk damping scale, and the sound horizon.
"""

from __future__ import annotations

import numpy as np

from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.signal import find_peaks

from . import constants as const
from .background import BackgroundCosmology
from .recombination import Recombination


def acoustic_scale(bg: BackgroundCosmology, rec: Recombination) -> float:
    """Acoustic angular scale :math:`\\ell_A=\\pi\\,\\chi(x_*)/r_s(x_*)`."""
    x_star = rec.x_star()
    rs = float(rec.r_s(x_star))
    chi = float(bg.comoving_distance(x_star))
    return np.pi * chi / rs


def peak_shifts(bg: BackgroundCosmology, rec: Recombination) -> np.ndarray:
    """Phase shifts :math:`\\phi_1,\\phi_2,\\phi_3` of the first three peaks.

    Fitting formulae of Doran & Lilley (2002, MNRAS 330, 965;
    astro-ph/0104486, eqs. 4, 16-19, 27-36) without early dark energy.
    """
    p = rec.p
    w, n = p.Omega_b * p.h ** 2, p.n_s
    r = 0.042 / (p.Omega_m * p.h ** 2) * rec.z_star() / 1.0e3
    a1 = 0.286 + 0.626 * w
    a2 = 0.1786 - 6.308 * w + 174.9 * w ** 2 - 1168.0 * w ** 3
    phi_bar = (1.466 - 0.466 * n) * a1 * r ** a2
    c0 = -0.1 + 0.213 * np.exp(-52.0 * w)
    c1 = 0.063 * np.exp(-3500.0 * w ** 2) + 0.015
    c2 = 6.0e-6 + 0.137 * (w - 0.07) ** 2
    c3 = 0.8 + 70.0 * w
    d2_ = c0 - c1 * r - c2 * r ** (-c3) + 0.05 * (n - 1.0)
    d1 = 9.97 + 3.3 * w
    d2 = 0.0016 + 0.196 * w + 2.25e-5 / w
    d3_ = 10.0 - d1 * r ** d2 + 0.08 * (n - 1.0)
    return phi_bar + np.array([0.0, d2_, d3_])


def peak_positions(bg: BackgroundCosmology, rec: Recombination,
                   n: int = 3) -> np.ndarray:
    """Predicted peak multipoles :math:`\\ell_m=\\ell_A(m-\\phi_m)`, m <= 3."""
    m = np.arange(1, 4)
    return (acoustic_scale(bg, rec) * (m - peak_shifts(bg, rec)))[:n]


def damping_wavenumber(bg: BackgroundCosmology, rec: Recombination, x):
    """Silk damping wavenumber :math:`k_D(x)` [1/m] (diffusion integral).

    :math:`k_D^{-2}=\\int \\frac{d\\eta}{6(1+R_s)\\,n_e\\sigma_T a}
    \\left(\\frac{R_s^2}{1+R_s}+\\frac{16}{15}\\right)` from early times to ``x``.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    xs = np.linspace(bg.x_start + 1.0, float(x.max()), 6000)
    Rs = rec._Rs(xs)
    # d(eta) = c dx / Hp (length convention) and 1/(n_e sigma_T a) =
    # c / (|tau'| Hp), hence the c^2/Hp^2 factor.
    f = const.c ** 2 / (bg.Hp(xs) ** 2 * np.abs(rec.dtau(xs))) \
        / (6.0 * (1.0 + Rs)) * (Rs ** 2 / (1.0 + Rs) + 16.0 / 15.0)
    inv2 = CubicSpline(xs, f).antiderivative()(x)
    return 1.0 / np.sqrt(inv2)


def silk_scale(bg: BackgroundCosmology, rec: Recombination) -> float:
    """:math:`k_D(x_*)` [1/m]."""
    return float(damping_wavenumber(bg, rec, rec.x_star())[0])


def theta_star(bg: BackgroundCosmology, rec: Recombination) -> float:
    """Sound-horizon angular scale :math:`100\\,\\theta_*=100\\,r_s/\\chi`."""
    x_star = rec.x_star()
    rs = float(rec.r_s(x_star))
    chi = float(bg.comoving_distance(x_star))
    return 100.0 * rs / chi


def spectrum_peaks(ells, Dl, lmin: int = 120, lmax: int | None = None):
    """Acoustic peaks ``(ell_m, D_m)`` of a sampled spectrum.

    ``D_ell`` is computed on a sparse multipole list (steps of 25 at high ell)
    and is smooth, so it is spline-interpolated to every integer ell first
    (``03`` §4.3). Linear interpolation would return the nearest *sample*
    instead of the peak. ``lmin`` keeps the Sachs-Wolfe/ISW rise out.
    """
    ells = np.asarray(ells, dtype=float)
    fine = np.arange(lmin, int(lmax or ells[-1]))
    D = CubicSpline(ells, Dl)(fine)
    idx, _ = find_peaks(D, prominence=0.05 * D.max(), distance=120)
    return fine[idx], D[idx]


#: Names of the entries returned by :func:`spectrum_features`.
FEATURES = ("l1", "H1", "H2/H1", "H3/H1", "D1400/H1")


def spectrum_features(ells, Dl) -> np.ndarray:
    """The five numbers in :data:`FEATURES` that chapter 13 tracks.

    First-peak position (parabola through the top, so better than one unit in
    ell) and height, relative heights of peaks 2 and 3, and the damping tail at
    ell = 1400 relative to the first peak.
    """
    L = np.arange(2, int(ells[-1]) + 1)
    D = CubicSpline(ells, Dl)(L)
    lp, h = spectrum_peaks(L, D)
    a, b, c = D[lp[0] - 3:lp[0]]                      # l1 - 1, l1, l1 + 1
    l1 = lp[0] + 0.5 * (a - c) / (a - 2.0 * b + c)
    return np.array([l1, h[0], h[1] / h[0], h[2] / h[0], D[1398] / h[0]])


def visibility_width(rec: Recombination) -> float:
    """Gaussian-equivalent width :math:`\\Delta z={\\rm FWHM}/2.355` of g(z).

    The often quoted "width of the last-scattering surface" 80 is this standard
    deviation; the full width at half maximum is about 195.
    """
    x = np.linspace(-7.8, -6.2, 40001)
    g = rec.g_tilde(x)
    above = x[g > 0.5 * g.max()]
    fwhm = np.exp(-above[0]) - np.exp(-above[-1])
    return float(fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0))))


def ideal_fluid_mode(solver, res, x):
    """Undamped photon-baryon oscillation driven by the potentials of ``res``.

    Zeroth-order tight coupling (no quadrupole, no photon-baryon slip) turns the
    hierarchy into

    :math:`\\Theta_0'=-\\frac{ck}{\\mathcal H}\\Theta_1-\\Phi',\\quad
    \\Theta_1'=\\frac{ck}{3\\mathcal H}\\left[\\frac{\\Theta_0}{1+R_s}+\\Psi\\right]
    -\\frac{R_s}{1+R_s}\\Theta_1`,

    the first-order form of the oscillator equation of chapter 8. Dividing the
    full solution by this one isolates the diffusion damping of chapter 9.
    Returns ``(Theta0, Theta1)`` on ``x``.
    """
    bg, k = solver.bg, res.k
    Phi, Psi = res["Phi"], res["Psi"]
    x0 = solver.x_start
    grid = np.linspace(x0, float(np.max(x)), 6000)
    ckH = CubicSpline(grid, const.c * k / bg.Hp(grid))

    def rhs(xx, y):
        Rs = float(solver.rec._Rs(xx))
        q = float(ckH(xx))
        return [-q * y[1] - float(Phi(xx, 1)),
                q / 3.0 * (y[0] / (1.0 + Rs) + float(Psi(xx)))
                - Rs / (1.0 + Rs) * y[1]]

    y0 = [float(res["Theta0"](x0)), float(res["Theta1"](x0))]
    sol = solve_ivp(rhs, (x0, grid[-1]), y0, method="LSODA", rtol=1e-8,
                    atol=1e-10, dense_output=True)
    return sol.sol(np.asarray(x, dtype=float))
