"""Background-cosmology checks (``03_numerics_spec.md`` §5.1-5.2)."""

import numpy as np
import pytest

from cmbcore import Params, BackgroundCosmology
from cmbcore import constants as const


@pytest.fixture(scope="module")
def bg():
    return BackgroundCosmology(Params.fiducial())


def test_flat_closure():
    p = Params.fiducial()
    total = (p.Omega_b + p.Omega_c + p.Omega_gamma + p.Omega_nu
             + p.Omega_Lambda + p.Omega_k)
    assert abs(total - 1.0) < 1e-12


def test_z_eq(bg):
    assert abs(bg.z_eq() - 3400) < 100


def test_age_of_universe(bg):
    age_gyr = bg.t0 / const.Gyr
    assert abs(age_gyr - 13.8) < 0.1


def test_eta_monotonic(bg):
    x = np.linspace(-15, 0, 100)
    eta = bg.eta(x)
    assert np.all(np.diff(eta) > 0)


def test_Hp_derivative_matches_numeric(bg):
    """Analytic Hp' agrees with a finite difference (sign/coefficient guard)."""
    x = -5.0
    dx = 1e-5
    num = (bg.Hp(x + dx) - bg.Hp(x - dx)) / (2 * dx)
    assert abs(bg.dHp(x) - num) / abs(num) < 1e-4


def test_massive_neutrino_background():
    """Sigma m_nu: Omega_ncdm0 ~ Sm/93/h^2, massless path unchanged, theta_* up."""
    p0 = Params.fiducial()
    bg0 = BackgroundCosmology(p0)
    # massless run is bit-identical (Omega_ur == Omega_nu when Sigma_mnu=0)
    assert p0.N_ncdm == 0 and abs(p0.Omega_ur - p0.Omega_nu) < 1e-18

    p = Params(Sigma_mnu=0.12)
    bg = BackgroundCosmology(p)
    # today's massive density ~ Sm/(93.14 h^2), within a few percent (FD detail)
    expect = 0.12 / 93.14 / p.h ** 2
    assert abs(p.Omega_ncdm0 - expect) / expect < 0.03
    # flat closure still holds
    tot = (p.Omega_b + p.Omega_c + p.Omega_gamma + p.Omega_ur
           + p.Omega_ncdm0 + p.Omega_Lambda + p.Omega_k)
    assert abs(tot - 1.0) < 1e-10
    # massive nu lowers Omega_Lambda (added non-relativistic density today)
    assert p.Omega_Lambda < p0.Omega_Lambda


def test_matter_era_conformal_time():
    """eta(a) matches the closed form for matter + radiation without Lambda."""
    p = Params(h=7.0, Omega_b=1e-3)          # large h makes Omega_r ~ 1e-6
    p = Params(h=7.0, Omega_b=1e-3, Omega_c=1.0 - 1e-3 - p.Omega_r)
    assert abs(p.Omega_Lambda) < 1e-12
    bg = BackgroundCosmology(p)
    aeq = p.Omega_r / p.Omega_m
    for x in (-4.0, 0.0):
        a = np.exp(x)
        exact = 2.0 * const.c / (p.H0 * np.sqrt(p.Omega_m)) \
            * (np.sqrt(a + aeq) - np.sqrt(aeq))
        assert bg.eta(x) == pytest.approx(exact, rel=1e-6)
