"""Spectrum-level checks (``03_numerics_spec.md`` §5.2-5.3)."""

import json
from pathlib import Path

import numpy as np
import pytest

from cmbcore import (Params, PowerSpectrum, BackgroundCosmology,
                     Recombination, analytic)
from cmbcore import constants as const
from cmbcore.spectrum import k_grid

FIGURES = Path(__file__).resolve().parent.parent / "figures"


@pytest.fixture(scope="module")
def fiducial():
    """TT/EE/TE on the multipoles of the cached CLASS spectrum."""
    ells, tt = np.loadtxt(FIGURES / "class_tt.csv", delimiter=",").T
    ells = ells.astype(int)
    _, D = PowerSpectrum(Params.fiducial()).dls_all(
        ells=ells, ks_si=k_grid(nk=200) / const.Mpc)
    return ells, D, tt


def test_matches_cached_class(fiducial):
    """Setting A: 3 % for l <= 1000 and 5 % for l <= 1500 (§5.3).

    The observed level is 1.4 %, so 2 % is asserted to catch regressions.
    """
    ells, D, tt = fiducial
    rel = np.abs(D["TT"] / tt - 1.0)
    assert ells[-1] == 1500
    assert rel.max() < 0.02
    assert np.median(rel) < 0.01


def test_peak_positions(fiducial):
    ells, D, tt = fiducial
    l, H = analytic.spectrum_peaks(ells, D["TT"])
    lc, Hc = analytic.spectrum_peaks(ells, tt)
    assert abs(l[0] - 220) <= 5
    assert abs(l[1] / l[0] - 2.45) < 0.05
    assert np.all(np.abs(l[:3] - lc[:3]) <= 3)
    assert np.allclose(H[1:3] / H[0], Hc[1:3] / Hc[0], rtol=0.02)


def test_polarization_shape(fiducial):
    """EE is positive and out of phase with TT; TE changes sign."""
    ells, D, _ = fiducial
    assert np.all(D["TT"] > 0) and np.all(D["EE"] >= 0)
    lt, _ = analytic.spectrum_peaks(ells, D["TT"])
    trough = lt[0] + np.argmin(np.interp(np.arange(lt[0], lt[1]), ells, D["TT"]))
    window = (ells > lt[0]) & (ells < lt[1])
    assert abs(ells[window][np.argmax(D["EE"][window])] - trough) < 40
    assert D["TE"].min() < 0 < D["TE"].max()


def test_acoustic_scale_and_callin_preset():
    for p, lo, hi in ((Params.fiducial(), 295, 306),
                      (Params.callin2006(), 270, 320)):
        bg = BackgroundCosmology(p)
        lA = analytic.acoustic_scale(bg, Recombination(bg, p))
        assert lo < lA < hi
    p = Params.callin2006()
    assert (p.h, p.Omega_b, p.n_s, p.Sigma_mnu) == (0.7, 0.046, 1.0, 0.0)
    assert p.Omega_m == pytest.approx(0.224)


def test_values_registry_is_current():
    """figures/values.json agrees with the code it claims to come from."""
    v = json.loads((FIGURES / "values.json").read_text())
    p = Params.fiducial()
    bg = BackgroundCosmology(p)
    rec = Recombination(bg, p)
    assert v["z_star"] == pytest.approx(rec.z_star(), rel=1e-4)
    assert v["r_s_star_Mpc"] == pytest.approx(
        float(rec.r_s(rec.x_star())) / const.Mpc, rel=1e-4)
    assert v["theta_star_100"] == pytest.approx(analytic.theta_star(bg, rec),
                                                rel=1e-4)
