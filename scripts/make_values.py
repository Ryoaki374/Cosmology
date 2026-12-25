#!/usr/bin/env python3
"""Generate ``figures/values.json`` — the numeric registry of the textbook.

Every computed number in the prose comes from here through the macros of
``textbook/values.tex`` (``04`` §5). Spectra are read from the tracked caches of
``scripts/make_spectra.py``; everything else is computed on the spot. ``--check`` compares with the committed
file instead of writing it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import spherical_jn, zeta

from cmbcore import (BackgroundCosmology, Params, PerturbationSolver,
                     Recombination, analytic)
from cmbcore import constants as const
from cmbcore.io import dump_values, load_values, read_spectrum
from cmbcore.recombination import tau_instantaneous, z_reio_for_tau

OUT = Path(__file__).resolve().parent.parent / "figures" / "values.json"
MPC = const.Mpc


def setup(p):
    bg = BackgroundCosmology(p)
    return bg, Recombination(bg, p)


def background(p, bg) -> dict:
    n_gamma = 2 * zeta(3) / np.pi ** 2 * (const.k_B * p.T_CMB / (const.hbar * const.c)) ** 3
    n_b = p.Omega_b * 3 * p.H0 ** 2 / (8 * np.pi * const.G) / const.m_H
    return {
        "eta_b": n_b / n_gamma,
        "Omega_gamma_h2": p.Omega_gamma * p.h ** 2,
        "h": p.h,
        "Omega_b_h2": p.Omega_b * p.h ** 2,
        "Omega_c_h2": p.Omega_c * p.h ** 2,
        "Omega_b": p.Omega_b,
        "Omega_m": p.Omega_m,
        "Omega_gamma": p.Omega_gamma,
        "Omega_nu": p.Omega_nu,
        "f_nu": p.f_nu,
        "Omega_Lambda": p.Omega_Lambda,
        "T_CMB_K": p.T_CMB,
        "z_eq": bg.z_eq(),
        "z_Lambda": (p.Omega_Lambda / p.Omega_m) ** (1 / 3) - 1,
        "age_Gyr": bg.t0 / const.Gyr,
        "eta0_Mpc": bg.eta0 / MPC,
    }


def last_scattering(bg, rec) -> dict:
    xs = rec.x_star()
    x = np.linspace(-7.9, -6.0, 40001)
    g, Xe = rec.g_tilde(x), rec.Xe(x)
    z = np.exp(-x) - 1
    half = z[g > 0.5 * g.max()]
    k_D = analytic.silk_scale(bg, rec) * MPC
    chi = float(bg.comoving_distance(xs)) / MPC
    Hs = float(bg.Hp(xs))
    Rs = float(rec._Rs(xs))
    r_s = float(rec.r_s(xs))
    p = rec.p
    T = p.T_CMB * np.exp(-xs)
    # Compton heating rate of the baryons over H (chapter 2).
    compton = 8 * const.sigma_T * const.a_rad * T ** 4 / (3 * const.m_e * const.c) \
        * float(rec.Xe(xs)) / (1 + float(rec.Xe(xs))) / (Hs * np.exp(-xs))
    return {
        "T_star_K": T,
        "kT_star_eV": const.k_B * T / const.eV,
        "compton_ratio": compton,
        "z_star": rec.z_star(),
        "t_star_kyr": float(bg.t(xs)) / const.Gyr * 1e6,
        "eta_star_Mpc": float(bg.eta(xs)) / MPC,
        "r_s_star_Mpc": r_s / MPC,
        "R_s_star": Rs,
        "c_s_star_over_c": 1 / np.sqrt(3 * (1 + Rs)),
        "chi_star_Mpc": chi,
        "chi_star_Gpc": chi / 1e3,
        "theta_star_100": analytic.theta_star(bg, rec),
        "theta_star_deg": np.degrees(analytic.theta_star(bg, rec) / 100),
        "l_acoustic": analytic.acoustic_scale(bg, rec),
        "visibility_norm": rec.visibility_norm(),
        "z_visibility_peak": z[g.argmax()],
        "FWHM_z": half[0] - half[-1],
        "delta_z_visibility": analytic.visibility_width(rec),
        "z_Xe_half": z[np.argmax(Xe < 0.5)],
        "z_Xe_tenth": z[np.argmax(Xe < 0.1)],
        "Xe_star": float(rec.Xe(xs)),
        "Xe_residual": float(rec.Xe(0.0)),
        "k_D_star_invMpc": k_D,
        "l_pivot": 0.05 * chi,
        "l_D": k_D * chi,
        "l_D_power": k_D * chi / np.sqrt(2),
        "sigma_eta_Mpc": analytic.visibility_width(rec) * np.exp(xs)
        * const.c / Hs / MPC,
        "l_horizon": np.pi * chi / (const.c / Hs / MPC),
        "dlnl1_dlnz_analytic": (const.c / (Hs * bg.comoving_distance(xs))
                                + const.c / np.sqrt(3 * (1 + Rs)) / (Hs * r_s)),
    }


def spectra() -> dict:
    """Peaks, agreement with CLASS, convergence."""
    f, ref = read_spectrum("fiducial"), read_spectrum("settingA_fiducial", "class")
    ell = f["ell"]
    out = {}
    for tag, run in (("", f), ("class_", ref)):
        lp, h = analytic.spectrum_peaks(run["ell"], run["TT"])
        for m in range(3):
            out[f"{tag}l{m + 1}_peak"] = int(lp[m])
            out[f"{tag}Dl_peak{m + 1}_uK2"] = float(h[m])
        out[f"{tag}l2_over_l1"] = lp[1] / lp[0]
        out[f"{tag}H2_over_H1"] = h[1] / h[0]
        out[f"{tag}H3_over_H1"] = h[2] / h[0]
    for key, name in (("z_star", "class_z_star"), ("rs_star", "class_r_s_Mpc"),
                      ("100*theta_star", "class_theta_star_100")):
        out[name] = ref["meta"][key]
    at = {k: np.interp(ell, ref["ell"], ref[k]) for k in ("TT", "EE", "TE")}
    tt = np.abs(f["TT"] / at["TT"] - 1)
    ee = np.abs(f["EE"] / at["EE"] - 1)
    te = np.abs(f["TE"] - at["TE"]) / np.sqrt(at["TT"] * at["EE"])
    high = ell >= 30
    out.update(class_TT_max=tt.max(), class_TT_median=np.median(tt),
               class_EE_max=ee.max(), class_EE_max_l30=ee[high].max(),
               class_EE_median=np.median(ee), class_TE_max_l30=te[high].max())
    base = read_spectrum("base150")["TT"]
    for name in ("conv_lmax6", "conv_lmax12", "conv_nk250", "conv_nk400",
                 "conv_rtol1e-6"):
        key = name.replace("1e-6", "")
        out[key] = np.abs(read_spectrum(name)["TT"] / base - 1).max()
    out["conv_nk200"] = np.abs(f["TT"] / base - 1).max()
    terms = read_spectrum("terms_fiducial")
    i10 = list(ell).index(10)
    out["D10_total"], out["D10_sw"] = terms["TT"][i10], terms["sw"][i10]
    out["D2_isw_late"] = terms["isw_late"][0]
    for tag in ("1", "0p1", "0p01"):
        o = read_spectrum(f"obs_a{tag}")
        L = np.arange(2, 1501)
        out[f"l1_observer_{tag}"] = int(L[CubicSpline(o["ell"], o["TT"])(L).argmax()])
    return out


def responses() -> dict:
    """Changes of the peak features in the parameter studies of chapter 13."""
    out = {}

    def feats(name):
        r = read_spectrum(name)
        return analytic.spectrum_features(r["ell"], r["TT"])

    base = feats("base150")
    names = ("l1", "H1", "H2H1", "H3H1", "tail")
    for tag, run in (("omega_b_up", "omegab_0.02464"), ("omega_c_up", "omegac_0.132"),
                     ("omega_c_down", "omegac_0.108")):
        for n, v in zip(names, feats(run) / base - 1):
            out[f"{tag}_{n}"] = v
    terms = {s: read_spectrum(n)["isw_early"].max() for s, n in
             (("0", "terms_fiducial"), ("up", "omegac_0.132"), ("down", "omegac_0.108"))}
    for s in ("up", "down"):
        out[f"omega_c_{s}_eisw"] = terms[s] / terms["0"] - 1
    step = {"omega_b": 0.02, "omega_c": 0.02, "h": 0.02, "tau": 0.05, "n_s": 0.02}
    for par, s in step.items():
        r = np.log(feats(f"resp_{par}_+2") / feats(f"resp_{par}_-2")) / (4 * s)
        for n, v in zip(names, r):
            out[f"dln_{n}_dln_{par}"] = v

    # optical depth and reionization
    b = read_spectrum("base150")
    i = list(b["ell"]).index(500)
    for t in ("0.02", "0.054", "0.1", "0.15"):
        ratio = read_spectrum(f"tau_{t}")["TT"][i] / b["TT"][i]
        out[f"tau_{t}_suppression_500"] = ratio
        out[f"tau_{t}_bump"] = read_spectrum(f"tau_{t}")["EE"][b["ell"] < 20].max()
    taus = [0.02, 0.054, 0.1, 0.15]
    out["bump_slope"] = np.polyfit(np.log(taus), np.log(
        [out[f"tau_{t:g}_bump"] for t in taus]), 1)[0]
    for z in (6, 7.7, 8, 10, 15):
        out[f"tau_zre_{z:g}"] = float(tau_instantaneous(Params.fiducial(), z))
    out["z_re_for_tau_0.054"] = z_reio_for_tau(0.054)

    # shifted recombination
    for tag, s in (("late", 0.05), ("early", -0.05)):
        bg, rec = setup(Params.physical(recomb_shift=s))
        lp, _ = analytic.spectrum_peaks(b["ell"], read_spectrum(f"recomb_{s:+g}")["TT"])
        out[f"{tag}_z_star"] = rec.z_star()
        out[f"{tag}_r_s_Mpc"] = float(rec.r_s(rec.x_star())) / MPC
        out[f"{tag}_l1"] = int(lp[0])
        out[f"{tag}_l_A"] = analytic.acoustic_scale(bg, rec)
        out[f"{tag}_k_D"] = analytic.silk_scale(bg, rec) * MPC
        out[f"{tag}_sigma_z"] = analytic.visibility_width(rec)
    out["dlnl1_dlnz_numeric"] = np.log(out["early_l1"] / out["late_l1"]) / np.log(
        out["early_z_star"] / out["late_z_star"])

    # curvature at fixed theta_* (CLASS)
    A = read_spectrum("settingA_fiducial", "class")
    TAG = {-0.05: "m0.05", -0.02: "m0.02", 0.01: "p0.01", 0.02: "p0.02"}
    for Ok in TAG:
        r = read_spectrum(f"curv_{Ok:+g}", "class")
        d = r["TT"] / A["TT"] - 1
        out[f"curv_{TAG[Ok]}_h"] = r["meta"]["h"]
        out[f"curv_{TAG[Ok]}_max_l30"] = np.abs(d[r["ell"] > 30]).max()
        out[f"curv_{TAG[Ok]}_l2"] = d[0]
    return out


def neutrinos() -> dict:
    out = {}
    ref = {s: read_spectrum(f"mnu_0_h_{s}", "class") for s in ("unlensed", "lensed")}
    P0 = read_spectrum("mnu_0_h_unlensed_pk", "class")
    A = read_spectrum("settingA_fiducial", "class")
    base = read_spectrum("base150")
    worst = 0.0
    for m in ("0.06", "0.12", "0.3", "0.6"):
        p = Params(Sigma_mnu=float(m))
        out[f"mnu_{m}_Omega_L"] = p.Omega_Lambda
        out[f"mnu_{m}_f_nu"] = float(m) / 93.14 / (0.0224 + 0.120)
        for fixed in ("h", "theta"):
            r = read_spectrum(f"mnu_{m}_{fixed}_unlensed", "class")
            d = np.abs(r["TT"] / ref["unlensed"]["TT"] - 1)
            l = r["ell"]
            out[f"mnu_{m}_{fixed}_low"] = d[l < 30].max()
            out[f"mnu_{m}_{fixed}_high"] = d[l > 30].max()
        out[f"mnu_{m}_theta_h"] = read_spectrum(
            f"mnu_{m}_theta_unlensed", "class")["meta"]["h"]
        for tag, s in (("om", "om"), ("oc", "h")):
            P = read_spectrum(f"mnu_{m}_{s}_unlensed_pk", "class")
            out[f"mnu_{m}_P_{tag}"] = P["P_Mpc3"][-1] / P0["P_Mpc3"][-1] - 1
        mine = read_spectrum(f"mnu_{m}")
        cl = np.interp(mine["ell"], A["ell"],
                       read_spectrum(f"mnu1_{m}", "class")["TT"] / A["TT"])
        worst = max(worst, np.abs(mine["TT"] / base["TT"] - cl).max())
    out["mnu_vs_class_max"] = worst
    return out


def analytic_checks(p, bg, rec) -> dict:
    """Peak prediction, damping envelope and Sachs-Wolfe numbers (NB7)."""
    solver = PerturbationSolver(bg, rec, p)
    xs = rec.x_star()
    out = {"bump_coherence_z15": bump_coherence(bg, rec, 15.0)}
    # Peebles model against the multi-level atom of CLASS
    th = read_spectrum("ionization_A", "class")
    ratio = rec.Xe(-np.log(1 + th["z"])) / th["Xe"] - 1
    main_part = (th["z"] >= 900) & (th["z"] <= 1200)
    out["xe_class_main"] = np.abs(ratio[main_part]).max()
    for z in (700, 500, 100):
        out[f"xe_class_z{z}"] = ratio[th["z"] == z][0]
    # sound horizon at the first grid point x = -12, relative to x_*
    out["rs_start_Mpc"] = float(rec.r_s(rec.x[0])) / MPC
    out["rs_start_fraction"] = float(rec.r_s(rec.x[0]) / rec.r_s(xs))
    for m, (l, s) in enumerate(zip(analytic.peak_positions(bg, rec),
                                   analytic.peak_shifts(bg, rec)), start=1):
        out[f"l{m}_predicted"], out[f"phi_{m}"] = l, s
    xe = np.array([xs - 0.15, xs])
    kD = analytic.damping_wavenumber(bg, rec, xe) * MPC
    Rs = rec._Rs(xe)
    out["k_D_early_invMpc"] = kD[0]

    def amplitude(T0, T1, res):
        return np.sqrt((T0 + (1 + Rs) * res["Psi"](xe)) ** 2 + 3 * (1 + Rs) * T1 ** 2)

    ks = np.linspace(0.02, 0.2, 19)
    err = []
    for k in ks:
        res = solver.solve(k / MPC)
        ratio = amplitude(res["Theta0"](xe), res["Theta1"](xe), res) \
            / amplitude(*analytic.ideal_fluid_mode(solver, res, xe), res)
        err.append(ratio / np.exp(-(k / kD) ** 2) - 1)
    err = np.abs(err)
    out["damping_error_early"], out["damping_error_star"] = err.max(axis=0)
    out["damping_error_star_k01"] = err[ks < 0.105, 1].max()
    # Extrema of the effective temperature at x_* over k: the phase of the source
    # itself, before the projection onto the sky (chapter 12).
    ks = np.linspace(0.012, 0.07, 30)
    s = CubicSpline(ks, [float(r["Theta0"](xs) + r["Psi"](xs))
                         for r in (solver.solve(k / MPC) for k in ks)])
    r_s = float(rec.r_s(xs)) / MPC
    ext = [k for k in s.derivative().roots(extrapolate=False)][:3]
    for m, k in enumerate(ext, start=1):
        out[f"src_phase_{m}"] = k * r_s / np.pi
    out["R_over_Psi"] = 1.5 + 0.4 * p.f_nu
    out["R_over_Psi_sq"] = out["R_over_Psi"] ** 2
    res = solver.solve(8e-4 / MPC)
    out["sw_boost"] = float((res["Theta0"](xs) + res["Psi"](xs)) / -0.2)
    out["sw_boost_excess"] = out["sw_boost"] - 1
    out["sw_plateau_uK2"] = p.A_s * (p.T_CMB * 1e6) ** 2 / 25
    return out


def bump_coherence(bg, rec, z_re, ells=np.arange(2, 21)) -> float:
    """EE bump of a reionization lasting from ``z_re`` to today, relative to the
    same optical depth concentrated at ``z_re``.

    Uses the free-streaming quadrupole of a scale-invariant spectrum,
    ``j_2[k(eta - eta_*)]`` (exercise 13-3).
    """
    x = np.linspace(-np.log(1 + z_re), -0.01, 400)
    k = np.geomspace(1e-5, 3e-2, 3000) / MPC
    chi = bg.eta0 - bg.eta(x)
    quad = spherical_jn(2, k[:, None] * (bg.eta(x) - bg.eta(rec.x_star())))
    w = np.exp(-2 * x) / bg.Hp(x)               # g ~ n_e sigma_T c / H
    w /= w.sum()
    height = {"spread": [], "thin": []}
    for ell in ells:
        kc = k[:, None] * chi
        proj = np.sqrt((ell + 2) * (ell + 1) * ell * (ell - 1.0)) \
            * spherical_jn(ell, kc) / kc ** 2 * quad
        for name, th in (("spread", proj @ w), ("thin", proj[:, 0])):
            height[name].append(ell * (ell + 1) * np.trapezoid(th ** 2, np.log(k)))
    return max(height["spread"]) / max(height["thin"])


def exercises(p, bg, rec) -> dict:
    """Numbers quoted in the answers of appendix G."""
    out = {}
    xs = rec.x_star()
    # 1-3: flat universe without Lambda
    flat = Params(Omega_c=p.Omega_c + p.Omega_Lambda)
    b = BackgroundCosmology(flat)
    out["ex_noL_age_Gyr"], out["ex_noL_eta0_Mpc"] = b.t0 / const.Gyr, b.eta0 / MPC
    # 6-3: truncation of the photon hierarchy at 4 instead of 8 (k = 0.05/Mpc)
    x = np.linspace(-9, 0, 4000)
    a, c = (PerturbationSolver(bg, rec, p, lmax=L).solve(0.05 / MPC)["Theta0"](x)
            for L in (4, 8))
    d = np.abs(a - c) / np.abs(c).max()
    out["ex_lmax4_before"], out["ex_lmax4_after"] = d[x < xs].max(), d[x > xs].max()
    # 7-2: Phi(matter era) / Phi(radiation era) on super-horizon scales
    out["ex_phi_ratio"] = 0.6 * (1.5 + 0.4 * p.f_nu) / (1 + 0.4 * p.f_nu)
    # 9-1, 9-3: damping without polarization (8/9 instead of 16/15)
    xx = np.linspace(-12, xs, 6000)
    Rs = rec._Rs(xx)
    w = 1 / (bg.Hp(xx) ** 2 * np.abs(rec.dtau(xx)) * (1 + Rs))
    I = [np.trapezoid(w * (Rs ** 2 / (1 + Rs) + q), xx) for q in (16 / 15, 8 / 9)]
    out["ex_kD_unpolarized"] = np.sqrt(I[0] / I[1]) - 1
    out["ex_rate_unpolarized"] = (0.36 / 1.6 + 8 / 9) / (0.36 / 1.6 + 16 / 15) - 1
    # 11-1: rms temperature fluctuation from ell = 2-1500
    f = read_spectrum("fiducial")
    L = np.arange(2, 1501)
    D = CubicSpline(f["ell"], f["TT"])(L)
    out["ex_rms_uK"] = np.sqrt(np.sum(D * (2 * L + 1) / (2 * L * (L + 1))))
    # 12-1: interference of early ISW (and the small remaining terms) at peak 1
    t = read_spectrum("terms_fiducial")
    i = int(np.argmin(np.abs(t["ell"] - 220)))
    autos = sum(t[n][i] for n in ("sw", "doppler", "isw_early", "isw_late"))
    out["ex_interference_peak1"] = 1 - autos / t["TT"][i]
    # 12-2: peak-position formula with 10 % more or less CDM
    out["ex_doran_worst"] = 0.0
    for w in ("0.108", "0.132"):
        o = read_spectrum(f"omegac_{w}")
        lp = analytic.spectrum_peaks(o["ell"], o["TT"])[0][:3]
        pred = analytic.peak_positions(*setup(Params.physical(omega_c=float(w))))
        out["ex_doran_worst"] = max(out["ex_doran_worst"], np.abs(pred - lp).max())
    # 12-4: observer at a = 0.5
    chi = [float(bg.eta(z)) - float(bg.eta(xs)) for z in (np.log(0.5), 0.0)]
    out["ex_l1_a0p5"] = analytic.spectrum_peaks(f["ell"], f["TT"])[0][0] * chi[0] / chi[1]
    # 13-1: Omega_m h^n = const that keeps l_1 (or l_A) fixed
    def slope(fun, par):
        v = {"omega_c": 0.12, "h": 0.674}
        lo, hi = (fun(Params.physical(**{**v, par: v[par] * s})) for s in (0.98, 1.02))
        return np.log(hi / lo) / np.log(1.02 / 0.98)

    def l_A(q):
        return analytic.acoustic_scale(*setup(q))

    share = 0.12 / (0.12 + 0.0224)              # dln(omega_m) / dln(omega_c)
    r = {par: np.log(analytic.spectrum_features(*(read_spectrum(
        f"resp_{par}_+2")[k] for k in ("ell", "TT")))[0]
        / analytic.spectrum_features(*(read_spectrum(
            f"resp_{par}_-2")[k] for k in ("ell", "TT")))[0]) / 0.08
        for par in ("omega_c", "h")}
    out["ex_degeneracy_l1"] = 2 + r["h"] / (r["omega_c"] / share)
    out["ex_degeneracy_lA"] = 2 + slope(l_A, "h") / (slope(l_A, "omega_c") / share)
    # 13-2: +10 % omega_b compensated by A_s and n_s (ell > 30)
    def resp(par, s=0.02):
        return np.log(read_spectrum(f"resp_{par}_+2")["TT"]
                      / read_spectrum(f"resp_{par}_-2")["TT"]) / (4 * s)
    ell = read_spectrum("resp_base")["ell"]
    hi = ell > 30
    y = resp("omega_b")[hi] * np.log(1.1)
    M = np.stack([np.ones(hi.sum()), resp("n_s")[hi]], axis=1)
    c = np.linalg.lstsq(M, -y, rcond=None)[0]
    out["ex_omegab_before"] = np.sqrt(np.mean(y ** 2))
    out["ex_omegab_after"] = np.sqrt(np.mean((y + M @ c) ** 2))
    return out


def check(values) -> int:
    """Compare with the committed registry; differences beyond rounding noise fail."""
    old = load_values(OUT)
    bad = [f"{k}: only in one of the two" for k in sorted(set(old) ^ set(values))]
    bad += [f"{k}: committed {old[k]}, computed {v:.6g}" for k, v in values.items()
            if k in old and abs(v - old[k]) > 1e-4 + 2e-3 * abs(old[k])]
    print("\n".join(bad) or f"{len(values)} values agree with {OUT.name}")
    return 1 if bad else 0


def main() -> None:
    p = Params.fiducial()
    bg, rec = setup(p)
    values = {**background(p, bg), **last_scattering(bg, rec), **spectra(),
              **responses(), **neutrinos(), **analytic_checks(p, bg, rec),
              **exercises(p, bg, rec)}
    values = {k: v if isinstance(v, int) else float(v) for k, v in values.items()}
    if "--check" in sys.argv:
        sys.exit(check(values))
    dump_values(OUT, values)
    print(f"wrote {OUT} ({len(values)} values)")


if __name__ == "__main__":
    main()
