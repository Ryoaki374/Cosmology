"""Recombination checks (``03_numerics_spec.md`` §5.1-5.2, spec tolerances)."""

import numpy as np
import pytest

from cmbcore import Params, BackgroundCosmology, Recombination, analytic
from cmbcore import constants as const


@pytest.fixture(scope="module")
def rec():
    p = Params.fiducial()
    bg = BackgroundCosmology(p)
    return Recombination(bg, p), bg, p


def test_visibility_normalized(rec):
    r, _, _ = rec
    assert abs(r.visibility_norm() - 1.0) < 1e-4


def test_z_star(rec):
    r, _, _ = rec
    assert abs(r.z_star() - 1090) < 10


def test_sound_horizon(rec):
    r, _, _ = rec
    assert abs(r.r_s(r.x_star()) / const.Mpc - 144.5) < 2.0


def test_comoving_distance_to_star(rec):
    r, bg, _ = rec
    assert abs(bg.comoving_distance(r.x_star()) / const.Gpc - 13.9) < 0.2


def test_theta_star(rec):
    r, bg, _ = rec
    assert abs(analytic.theta_star(bg, r) - 1.041) < 0.01


def test_visibility_width(rec):
    """Delta z = 80 is the Gaussian width (FWHM/2.355), not the FWHM."""
    r, _, _ = rec
    assert abs(analytic.visibility_width(r) - 80) < 15


def test_silk_scale(rec):
    r, bg, _ = rec
    assert abs(analytic.silk_scale(bg, r) * const.Mpc - 0.14) < 0.2 * 0.14


def test_features_match_class_same_settings(rec):
    """Recalibrated targets (``04`` §3-1): CLASS with setting A, YHe=0.01.

    r_s is sensitive to the part accumulated before the recombination table
    starts; losing it shifts r_s and theta_* by 1.1 %.
    """
    r, bg, _ = rec
    x = r.x_star()
    assert r.z_star() == pytest.approx(1082.18, rel=5e-4)
    assert r.r_s(x) / const.Mpc == pytest.approx(145.089, rel=1e-3)
    assert bg.comoving_distance(x) / const.Mpc == pytest.approx(13889.8, rel=5e-4)
    assert analytic.theta_star(bg, r) == pytest.approx(1.04457, rel=1e-3)


def test_freeze_out(rec):
    """Residual ionization is of order 2e-4 (NB2 acceptance)."""
    r, _, _ = rec
    assert 1e-4 < r.Xe(0.0) < 4e-4


def test_Xe_monotone_after_recomb(rec):
    r, _, _ = rec
    x = np.linspace(-7.0, -4.0, 50)
    assert np.all(np.diff(r.Xe(x)) <= 1e-6)


def test_saha_peebles_junction_smooth(rec):
    """X_e has no visible step or kink where Peebles takes over (§5.1f)."""
    r, _, _ = rec
    dx = r.x[1] - r.x[0]
    left = r.Xe(r.x_switch - np.array([2, 1]) * dx)
    right = r.Xe(r.x_switch + np.array([0, 1]) * dx)
    predicted = left[1] + (left[1] - left[0])
    assert abs(right[0] - predicted) < 1e-3


def test_dtau_analytic_matches_spline(rec):
    r, _, _ = rec
    x = np.array([-11.0, -9.0, -7.0, -5.0])
    assert np.allclose(r.dtau(x), r.tau_spline(x, 1), rtol=1e-4)


def test_ddtau_analytic(rec):
    """tau'' agrees with the spline inside the table and tends to -tau' before it."""
    r, _, _ = rec
    x = np.array([-11.0, -9.0, -7.0, -5.0])
    assert np.allclose(r.ddtau(x), r.tau_spline(x, 2), rtol=1e-3)
    assert r.ddtau(-18.0) / r.dtau(-18.0) == pytest.approx(-1.0, abs=1e-3)
