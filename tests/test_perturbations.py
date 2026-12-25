"""Perturbation / Boltzmann-hierarchy checks (``03_numerics_spec.md`` §5.1)."""

import numpy as np
import pytest

from cmbcore import (Params, BackgroundCosmology, Recombination,
                     PerturbationSolver)
from cmbcore import constants as const


@pytest.fixture(scope="module")
def setup():
    p = Params.fiducial()
    bg = BackgroundCosmology(p)
    rec = Recombination(bg, p)
    return PerturbationSolver(bg, rec, p), bg, rec, p


@pytest.fixture(scope="module")
def matter_only():
    """A universe with negligible radiation and no Lambda."""
    p = Params(h=7.0, Omega_b=1e-3)
    p = Params(h=7.0, Omega_b=1e-3, Omega_c=1.0 - 1e-3 - p.Omega_r)
    bg = BackgroundCosmology(p)
    rec = Recombination(bg, p)
    return PerturbationSolver(bg, rec, p), bg, rec, p


def curvature(res, x, k, bg, p):
    """Comoving curvature R = Phi + (Hp/ck) v_tot (sign of v as in the code)."""
    a = np.exp(x)
    w = [p.Omega_c * a ** -3, p.Omega_b * a ** -3,
         4.0 / 3.0 * p.Omega_gamma * a ** -4, 4.0 / 3.0 * p.Omega_nu * a ** -4]
    v = [res["v_c"](x), res["v_b"](x), -3.0 * res["Theta1"](x),
         -3.0 * res["N1"](x)]
    v_tot = sum(wi * vi for wi, vi in zip(w, v)) / sum(w)
    return res["Phi"](x) + bg.Hp(x) / (const.c * k) * v_tot


@pytest.mark.parametrize("N_eff", [1e-6, 1.0, 3.046, 6.0])
def test_initial_curvature_is_unity(N_eff):
    """R_ini evaluated from the initial snapshot equals 1 (normalization, §4.3).

    Closed form: Phi = -(1 + 2 f_nu/5) Psi and v = -(ck/Hp) Psi / 2 give
    R = -(3/2 + 2 f_nu/5) Psi, which is 1 for Psi = -1/(3/2 + 2 f_nu/5).
    """
    p = Params(N_eff=N_eff)
    bg = BackgroundCosmology(p)
    solver = PerturbationSolver(bg, Recombination(bg, p), p)
    k = 0.05 / const.Mpc
    i = solver._idx()
    y = solver._initial_conditions(solver.x_start, k)
    R = y[i["Phi"]] + bg.Hp(solver.x_start) / (const.c * k) * y[i["v_c"]]
    assert R == pytest.approx(1.0, rel=1e-12)
    # All four fluids start with the same velocity and Psi satisfies (G2).
    assert -3.0 * y[i["Theta"] + 1] == pytest.approx(y[i["v_c"]], rel=1e-12)
    assert -3.0 * y[i["N"] + 1] == pytest.approx(y[i["v_c"]], rel=1e-12)
    Psi = solver._Psi(solver.x_start, y[i["Phi"]], y[i["Theta"] + 2],
                      y[i["N"] + 2], k)
    assert Psi == pytest.approx(-1.0 / (1.5 + 0.4 * p.f_nu), rel=1e-3)


def test_no_neutrinos_gives_equal_potentials():
    """f_nu -> 0: no anisotropic stress, so (G2) returns Psi = -Phi (§5.1a)."""
    p = Params(N_eff=1e-6)
    bg = BackgroundCosmology(p)
    solver = PerturbationSolver(bg, Recombination(bg, p), p)
    k = 0.05 / const.Mpc
    i = solver._idx()
    y = solver._initial_conditions(solver.x_start, k)
    Psi = solver._Psi(solver.x_start, y[i["Phi"]], y[i["Theta"] + 2],
                      y[i["N"] + 2], k)
    assert Psi == pytest.approx(-y[i["Phi"]], rel=1e-3)


def test_superhorizon_curvature_conserved(setup):
    """R drifts by less than 0.5 % through radiation, matter and Lambda (§5.1c)."""
    solver, bg, _, p = setup
    k = 1e-5 / const.Mpc
    res = solver.solve(k)
    R = curvature(res, np.linspace(-18.0, -2.0, 60), k, bg, p)
    assert np.max(np.abs(R - 1.0)) < 5e-3


def test_matter_era_solution(matter_only):
    """Phi = const and delta_c = 2 Phi (1 + (ck/Hp)^2/3) -> a, k = 10 H0/c (§5.1b)."""
    solver, bg, _, p = matter_only
    k = 10.0 * p.H0 / const.c
    res = solver.solve(k)
    x = np.linspace(np.log(3e-3), 0.0, 40)
    Phi = res["Phi"](x)
    assert np.max(np.abs(Phi / Phi[0] - 1.0)) < 0.01
    ckH = const.c * k / bg.Hp(x)
    exact = 2.0 * Phi * (1.0 + ckH ** 2 / 3.0)
    assert np.max(np.abs(res["delta_c"](x) / exact - 1.0)) < 0.01


@pytest.mark.parametrize("k_mpc", [0.05, 0.1, 0.2, 0.3])
def test_tc_continuity(setup, k_mpc):
    """One-sided extrapolations to the TC switch agree to better than 1 % (§3.3)."""
    solver, _, _, _ = setup
    k = k_mpc / const.Mpc
    res = solver.solve(k)
    X = res.x
    i = np.searchsorted(X, solver._x_tc_end(k), side="right")
    x0 = X[i - 1]
    for name in ("Theta0", "Theta1", "v_b", "Phi", "Psi"):
        y = res[name](X)
        left = np.polyval(np.polyfit(X[i-4:i] - x0, y[i-4:i], 3), 0.0)
        right = np.polyval(np.polyfit(X[i:i+4] - x0, y[i:i+4], 3), 0.0)
        scale = np.abs(y[i-150:i+150]).max()
        assert abs(left - right) < 0.01 * scale, name


def test_matrix_form_matches_reference(setup):
    """The integrated system y' = A(x) y equals the term-by-term RHS."""
    solver, _, _, _ = setup
    rng = np.random.default_rng(5220)
    for k_mpc in (1e-4, 0.01, 0.35):
        k = k_mpc / const.Mpc
        rhs, jac = solver._full_system(k)
        for x in (-17.99, -9.03, -7.01, -3.3, 0.0):
            y = rng.standard_normal(solver._idx()["n_full"])
            ref = solver._rhs_full(x, y, k)
            tol = 1e-9 * np.max(np.abs(ref))
            assert np.max(np.abs(rhs(x, y) - ref)) < tol
            assert np.max(np.abs(jac(x, y) @ y - ref)) < tol


def test_rhs_is_dimensionless(setup, monkeypatch):
    """Scaling c and H0 together leaves both right-hand sides unchanged (§5.1).

    Only ck/Hp and H0^2/(ck)^2 may appear. tau' is held fixed because it is a
    separate dimensionless input.
    """
    _, _, _, p0 = setup
    k = 0.05 / const.Mpc
    x = -7.4
    rng = np.random.default_rng(5220)

    def evaluate(scale):
        p = Params.fiducial()
        monkeypatch.setattr(const, "c", c0 * scale)
        p.H0 = p0.H0 * scale
        bg = BackgroundCosmology(p)
        rec = Recombination(BackgroundCosmology(p0), p0)
        monkeypatch.setattr(rec, "dtau", lambda _x: -300.0)
        monkeypatch.setattr(rec, "ddtau", lambda _x: 4000.0)
        s = PerturbationSolver(bg, rec, p)
        return (s._rhs_full(x, y_full, k), s._rhs_tc(x, y_tc, k))

    c0 = const.c
    s0 = setup[0]
    y_full = rng.standard_normal(s0._idx()["n_full"])
    y_tc = rng.standard_normal(s0._tc_idx()["n_tc"])
    full1, tc1 = evaluate(1.0)
    full10, tc10 = evaluate(10.0)
    assert np.allclose(full1, full10, rtol=1e-9)
    assert np.allclose(tc1, tc10, rtol=1e-9)


def test_photon_baryon_momentum_conserved(setup, monkeypatch):
    """Thomson scattering exchanges but does not create momentum (§5.1).

    Total momentum ~ rho_b v_b + (4/3) rho_gamma v_gamma with v_gamma = -3 Theta1,
    so the collision parts of v_b' and -3 R Theta1' must cancel.
    """
    solver, _, rec, _ = setup
    i = solver._idx()
    y = np.random.default_rng(5220).standard_normal(i["n_full"])
    k = 0.05 / const.Mpc
    x = -7.4
    R = solver._R_coupling(x)
    with_coll = solver._rhs_full(x, y, k)
    monkeypatch.setattr(rec, "dtau", lambda _x: 0.0)
    without = solver._rhs_full(x, y, k)
    coll = with_coll - without
    exchange = coll[i["v_b"]]
    assert abs(exchange) > 1.0
    assert abs(exchange - 3.0 * R * coll[i["Theta"] + 1]) < 1e-9 * abs(exchange)


def test_sachs_wolfe_limit(matter_only):
    """Matter-dominated recombination: Theta0 + Psi -> Psi/3 within 5 % (NB4)."""
    solver, _, rec, p = matter_only
    res = solver.solve(0.05 * p.H0 / const.c)
    x = rec.x_star()
    assert (res["Theta0"](x) + res["Psi"](x)) == \
        pytest.approx(res["Psi"](x) / 3.0, rel=0.05)


def test_matter_growth(setup):
    solver, _, _, _ = setup
    res = solver.solve(0.05 / const.Mpc)
    assert abs(res["delta_c"](0.0)) > 100 * abs(res["delta_c"](-15))


def test_massive_neutrinos_reduce_to_massless(setup):
    """A 1e-5 eV species, evolved momentum by momentum, acts as a massless one."""
    solver, _, _, _ = setup
    p = Params(Sigma_mnu=1e-5)
    bg = BackgroundCosmology(p)
    light = PerturbationSolver(bg, Recombination(bg, p), p)
    k = 0.05 / const.Mpc
    x = np.linspace(-17, 0, 300)
    a, b = solver.solve(k), light.solve(k)
    for name in ("Theta0", "Phi", "delta_c"):
        ref = a[name](x)
        assert np.abs(b[name](x) - ref).max() < 1e-4 * np.abs(ref).max()


def test_massive_matrix_form_matches_reference():
    """The linear-system RHS and Jacobian agree with the written-out equations."""
    p = Params(Sigma_mnu=0.3)
    bg = BackgroundCosmology(p)
    solver = PerturbationSolver(bg, Recombination(bg, p), p)
    k = 0.05 / const.Mpc
    rhs, jac = solver._full_system(k)
    y = np.random.default_rng(1).standard_normal(solver._idx()["n_full"])
    for x in (-15.0, -7.0, -1.0):
        ref = solver._rhs_full(x, y, k)
        scale = np.abs(ref).max()
        assert np.abs(rhs(x, y) - ref).max() < 1e-9 * scale
        assert np.abs(jac(x, y) @ y - ref).max() < 1e-9 * scale
