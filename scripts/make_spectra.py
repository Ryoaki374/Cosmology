#!/usr/bin/env python3
"""Compute and cache every spectrum the figures, notebooks and book use.

Each run is one small CSV under ``notebooks/data/``:

* ``cmbcore_cache/<name>.csv`` -- this package (columns ``ell, TT, EE, TE`` in
  micro-K^2, or named TT parts for the decompositions);
* ``class_cache/<name>.csv``   -- CLASS (needs ``classy``).

The files are tracked in git, so notebooks NB4-NB8, ``make figures`` and the CI
comparison run on a clean checkout without recomputing anything. A run is
skipped if its file exists; delete the file (or pass ``--force``) to redo it.

Usage::

    python scripts/make_spectra.py                 # everything that is missing
    python scripts/make_spectra.py --list
    python scripts/make_spectra.py obs_ tau_       # names starting with ...
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cmbcore import Params, PowerSpectrum                       # noqa: E402
from cmbcore import constants as const                          # noqa: E402
from cmbcore.io import CACHE_CORE, CACHE_CLASS, write_spectrum   # noqa: E402
from cmbcore.recombination import z_reio_for_tau                 # noqa: E402
from cmbcore.spectrum import k_grid, default_ells                # noqa: E402

LMAX = 1500
#: tau of the base cosmology of the response matrix (Planck 2018).
TAU_BASE = 0.054
#: Relative step of the five-point stencils.
STEP = 0.02
FID = dict(omega_b=0.0224, omega_c=0.1200, h=0.674)


# --- cmbcore runs -------------------------------------------------------------
def d_ell(ells, C, T=2.7255e6):
    return ells * (ells + 1.0) / (2.0 * np.pi) * C * T ** 2


def run_all(params, nk=150, **solver):
    """TT, EE, TE of one cosmology."""
    ells, D = PowerSpectrum(params, **solver).dls_all(
        ks_si=k_grid(nk=nk) / const.Mpc)
    return {"ell": ells, **D}


def run_tt(params, nk=150, ells=None, **solver):
    ells, D = PowerSpectrum(params, **solver).dls(
        ells=ells, ks_si=k_grid(nk=nk) / const.Mpc)
    return {"ell": ells, "TT": D}


def run_terms(params, nk=200, z_split=30.0):
    """TT power of each source term alone; ISW split at ``z_split``.

    The parts interfere, so they do not add up to the total.
    """
    ps = PowerSpectrum(params)
    ells = default_ells()
    ks, x, S = ps.source_terms(k_grid(nk=nk) / const.Mpc)
    early = x < -np.log(1.0 + z_split)
    parts = {"TT": S.sum(axis=1), "sw": S[:, 0], "doppler": S[:, 1],
             "isw_early": S[:, 2] * early, "isw_late": S[:, 2] * ~early,
             "pol": S[:, 3]}
    out = {"ell": ells}
    for name, Si in parts.items():
        kf, Th = ps.los_integral(ells, ks, x, Si)
        out[name] = d_ell(ells, ps.integrate_cls(ells, kf, Th)[1])
    return out


def run_observer(a_obs, nk=200):
    """Sky of an observer at scale factor ``a_obs`` (slides p.33-34), callin2006.

    ``D_ell`` is quoted in units of today's T_CMB so that the curves compare.
    """
    ps = PowerSpectrum(Params.callin2006())
    ells = default_ells()
    ks, x, S = ps.sources(k_grid(nk=nk) / const.Mpc)
    kf, Th = ps.los_integral(ells, ks, x, S, x_obs=float(np.log(a_obs)))
    return {"ell": ells, "TT": d_ell(ells, ps.integrate_cls(ells, kf, Th)[1])}


def stencil(par, j):
    """Cosmology with ``par`` moved by ``j`` steps of 2 % (base has tau=0.054)."""
    kw, tau = dict(FID), TAU_BASE
    if par == "tau":
        tau *= 1.0 + 2.5 * j * STEP          # weak effect: use 5 % steps
    elif par is not None:
        kw[par] *= 1.0 + j * STEP
    z_re = z_reio_for_tau(tau, **kw)
    return Params.physical(tau_reio=1.0, z_reio=z_re, **kw)


def core_runs():
    phys = Params.physical
    runs = {
        "fiducial": lambda: run_all(phys(), nk=200),
        "terms_fiducial": lambda: run_terms(phys()),
    }
    for a, tag in ((1.0, "1"), (0.1, "0p1"), (0.01, "0p01")):
        runs[f"obs_a{tag}"] = lambda a=a: run_observer(a)
    for w in (0.020, 0.02464, 0.025):                  # 0.02464 = +10 %
        runs[f"omegab_{w:g}"] = lambda w=w: run_tt(phys(omega_b=w))
    for w in (0.108, 0.132):
        runs[f"omegac_{w:g}"] = lambda w=w: run_terms(phys(omega_c=w), nk=150)
    runs["base150"] = lambda: run_all(phys())          # same k-grid as the variations
    for t in (0.02, 0.054, 0.10, 0.15):
        runs[f"tau_{t:g}"] = lambda t=t: run_all(
            phys(tau_reio=1.0, z_reio=z_reio_for_tau(t)))
    for z in (6, 8, 10, 15):
        runs[f"zre_{z}"] = lambda z=z: run_tt(phys(tau_reio=1.0, z_reio=float(z)))
    for s in (-0.05, 0.05):
        runs[f"recomb_{s:+g}"] = lambda s=s: run_tt(phys(recomb_shift=s))
    for m in (0.06, 0.12, 0.3, 0.6):
        runs[f"mnu_{m:g}"] = lambda m=m: run_tt(phys(Sigma_mnu=m))
    # Convergence study (04 section 3-3): one setting at a time around the default.
    for L in (6, 12):
        runs[f"conv_lmax{L}"] = lambda L=L: run_tt(phys(), lmax=L, lmax_nu=L + 2)
    for n in (250, 400):
        runs[f"conv_nk{n}"] = lambda n=n: run_tt(phys(), nk=n)
    runs["conv_rtol1e-6"] = lambda: run_tt(phys(), rtol=1e-6, atol=1e-8)
    # Five-point stencils of the response matrix.
    runs["resp_base"] = lambda: run_tt(stencil(None, 0))
    for par in ("omega_b", "omega_c", "h", "tau"):
        for j in (-2, -1, 1, 2):
            runs[f"resp_{par}_{j:+d}"] = lambda par=par, j=j: run_tt(stencil(par, j))
    for j in (-2, -1, 1, 2):
        runs[f"resp_n_s_{j:+d}"] = lambda j=j: run_tt(Params.physical(
            tau_reio=1.0, z_reio=z_reio_for_tau(TAU_BASE),
            n_s=0.965 * (1.0 + j * STEP)))
    return runs


# --- CLASS runs ---------------------------------------------------------------
def class_settings(p: Params, **extra):
    """Setting A of ``03`` section 5.3 for ``p`` (no lensing, YHe at its minimum)."""
    s = {"output": "tCl,pCl", "lensing": "no", "modes": "s", "h": p.h,
         "omega_b": p.Omega_b * p.h ** 2, "omega_cdm": p.Omega_c * p.h ** 2,
         "T_cmb": p.T_CMB, "n_s": p.n_s, "A_s": p.A_s, "k_pivot": p.k_pivot,
         "N_ur": p.N_eff, "N_ncdm": 0, "YHe": 0.01,
         "reio_parametrization": "reio_none", "l_max_scalars": LMAX + 1000}
    s.update(extra)
    return {k: v for k, v in s.items() if v is not None}


def run_class(settings, lensed=False, pk=False):
    from classy import Class
    M = Class()
    M.set(settings)
    M.compute()
    ell = np.arange(2, LMAX + 1)
    cl = M.lensed_cl(LMAX) if lensed else M.raw_cl(LMAX)
    out = {"ell": ell}
    for key in ("tt", "ee", "te"):
        out[key.upper()] = d_ell(ell, cl[key][2:])
    meta = {"h": M.h(), **M.get_current_derived_parameters(
        ["z_star", "rs_star", "100*theta_star", "tau_reio", "Omega_Lambda"])}
    if pk:
        k = np.geomspace(1e-4, 1.0, 200)
        P = np.array([M.pk_lin(q, 0.0) for q in k])
        meta["Omega_m"] = M.Omega_m()
        M.struct_cleanup()
        return out, meta, {"k_invMpc": k, "P_Mpc3": P}
    M.struct_cleanup()
    return out, meta


def run_ionization(settings, z_max=1600):
    """Free-electron fraction of CLASS on a redshift grid."""
    from classy import Class
    M = Class()
    M.set({k: v for k, v in settings.items() if k not in PERTURBATION_KEYS})
    M.compute(["thermodynamics"])
    th = M.get_thermodynamics()
    order = np.argsort(th["z"])
    z = np.arange(0, z_max + 1, 10.0)
    xe = np.exp(np.interp(z, th["z"][order], np.log(th["x_e"][order])))
    M.struct_cleanup()
    return {"z": z, "Xe": xe}


#: Inputs that CLASS rejects as unused when only the background is computed.
PERTURBATION_KEYS = ("output", "modes", "lensing", "n_s", "A_s", "k_pivot",
                     "l_max_scalars", "P_k_max_1/Mpc")


def theta_star_of(settings):
    """``100*theta_star`` from a background + recombination run."""
    from classy import Class
    M = Class()
    M.set({k: v for k, v in settings.items() if k not in PERTURBATION_KEYS})
    M.compute(["thermodynamics"])
    theta = M.get_current_derived_parameters(["100*theta_star"])["100*theta_star"]
    M.struct_cleanup()
    return theta


def h_at_fixed_theta(settings, theta_ref):
    """Hubble parameter that keeps CLASS's ``100*theta_star`` at ``theta_ref``.

    CLASS can shoot on the angle itself, but its root bracketing fails for the
    curved models, so the root is found here from recombination-only runs.
    """
    from scipy.optimize import brentq
    return brentq(lambda h: theta_star_of({**settings, "h": h}) - theta_ref,
                  0.35, 1.4, xtol=1e-6)


def nu_settings(m, fixed):
    """Three degenerate massive species of total mass ``m`` [eV]."""
    s = class_settings(Params.fiducial(), output="tCl,pCl,lCl,mPk",
                       lensing="yes", **{"P_k_max_1/Mpc": 1.5},
                       reio_parametrization="reio_camb", tau_reio=0.054)
    if m > 0:
        s.update(N_ur=0.00441, N_ncdm=1, deg_ncdm=3, m_ncdm=m / 3.0)
    if fixed == "om":                       # h and Omega_m h^2 fixed
        s["omega_cdm"] -= m / 93.14
    if fixed == "theta":
        massless = {k: v for k, v in s.items()
                    if k not in ("N_ncdm", "deg_ncdm", "m_ncdm")}
        massless["N_ur"] = Params.fiducial().N_eff
        s["h"] = h_at_fixed_theta(s, theta_star_of(massless))
    return s


def class_runs():
    A = class_settings(Params.fiducial())
    runs = {"settingA_fiducial": lambda: run_class(A)}
    runs["ionization_A"] = lambda: run_ionization(A)
    runs["settingB_fiducial"] = lambda: run_class(class_settings(
        Params.fiducial(), output="tCl,pCl,lCl", lensing="yes", YHe=None,
        reio_parametrization="reio_camb", tau_reio=0.054), lensed=True)
    for z in (6, 8, 10, 15):
        runs[f"zre_{z}"] = lambda z=z: run_class(class_settings(
            Params.fiducial(), reio_parametrization="reio_camb", z_reio=z))

    # Like-for-like check of the native massive-neutrino background: one massive
    # species carrying the whole mass, h fixed, everything else as in setting A.
    for m in (0.06, 0.12, 0.3, 0.6):
        runs[f"mnu1_{m:g}"] = lambda m=m: run_class(class_settings(
            Params.fiducial(), N_ur=Params(Sigma_mnu=m).N_ur, N_ncdm=1,
            m_ncdm=m, T_ncdm=(4.0 / 11.0) ** (1.0 / 3.0)))
    for Ok in (-0.05, -0.02, 0.01, 0.02):
        def curved(Ok=Ok):
            h = h_at_fixed_theta({**A, "Omega_k": Ok}, theta_star_of(A))
            return run_class({**A, "Omega_k": Ok, "h": h})
        runs[f"curv_{Ok:+g}"] = curved
    for fixed in ("h", "theta"):
        for m in (0.0, 0.06, 0.12, 0.3, 0.6):
            for lensed in (False, True):
                if fixed == "theta" and m == 0.0:
                    continue
                tag = "lensed" if lensed else "unlensed"

                def nu(m=m, fixed=fixed, lensed=lensed):
                    return run_class(nu_settings(m, fixed),
                                     lensed=lensed, pk=not lensed)
                runs[f"mnu_{m:g}_{fixed}_{tag}"] = nu
    for m in (0.06, 0.12, 0.3, 0.6):
        runs[f"mnu_{m:g}_om_unlensed"] = lambda m=m: run_class(
            nu_settings(m, "om"), pk=True)
    return runs


# --- driver -------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("prefix", nargs="*", help="only runs starting with these")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--engine", choices=("core", "class", "both"), default="both")
    args = ap.parse_args()

    jobs = []
    if args.engine in ("core", "both"):
        jobs += [(CACHE_CORE, n, f) for n, f in core_runs().items()]
    if args.engine in ("class", "both"):
        jobs += [(CACHE_CLASS, n, f) for n, f in class_runs().items()]
    if args.prefix:
        jobs = [j for j in jobs if j[1].startswith(tuple(args.prefix))]
    for folder, name, fn in jobs:
        path = folder / f"{name}.csv"
        if args.list:
            print(f"{folder.name}/{name}{'' if path.exists() else '   (missing)'}")
            continue
        if path.exists() and not args.force:
            continue
        t = time.time()
        try:
            res = fn()
        except ImportError:
            print(f"{folder.name}/{name}: classy is not installed, skipped")
            continue
        if isinstance(res, tuple):                  # CLASS: columns, metadata, P(k)
            write_spectrum(path, res[0], res[1])
            if len(res) == 3:
                write_spectrum(path.with_name(f"{name}_pk.csv"), res[2], res[1])
        else:
            write_spectrum(path, res)
        print(f"{folder.name}/{name}: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
