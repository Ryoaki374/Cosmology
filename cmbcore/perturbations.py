"""Linear perturbations / Boltzmann hierarchy (``03_numerics_spec.md`` §3).

Scalar perturbations in the conformal-Newtonian gauge, with the photon
temperature and E-mode polarization hierarchies, massless neutrinos and, if
``Sigma_mnu > 0``, one neutrino hierarchy per comoving momentum. For each
wavenumber ``k`` the system is integrated in a tight-coupling phase followed by
the full hierarchy, from ``x_start`` to ``x=0``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from . import constants as const
from .params import Params
from .background import BackgroundCosmology
from .recombination import Recombination


@dataclass
class PerturbationResult:
    """Splined perturbation variables for a single ``k`` (SI ``k`` in 1/m)."""

    k: float
    x: np.ndarray
    splines: dict  # name -> CubicSpline

    def __getitem__(self, name: str):
        return self.splines[name]


class PerturbationSolver:
    """Integrate the Boltzmann hierarchy for individual wavenumbers."""

    def __init__(self, bg: BackgroundCosmology, rec: Recombination,
                 params: Params, lmax: int = 8, lmax_nu: int = 10,
                 x_start: float = -18.0, n_x: int = 2000,
                 rtol: float = 1e-8, atol: float = 1e-10,
                 n_q: int = 8) -> None:
        self.bg = bg
        self.rec = rec
        self.p = params
        self.lmax = lmax
        self.lmax_nu = lmax_nu
        self.x_start = x_start
        self.n_x = n_x
        self.rtol = rtol
        self.atol = atol
        self._coef_table = None  # built on first use by _coefficients()
        # Massive neutrinos: momentum nodes x_q = qc/(k_B T_nu) and weights.
        nu = params._massive
        self.n_q = n_q if nu is not None else 0
        if self.n_q:
            self._xq, self._wq = nu.quadrature(n_q)
            self._yq = nu.m_eV / nu.T_nu             # y(a) = a * _yq

    # --- variable layout -------------------------------------------------------
    # Full system state vector:
    #   [delta_c, v_c, delta_b, v_b, Phi,
    #    Theta_0..Theta_lmax,            (temperature)
    #    ThetaP_0..ThetaP_lmax,          (E-mode polarization)
    #    N_0..N_lmax_nu,                 (massless neutrinos)
    #    N_0(q)..N_lmax_nu(q) for each momentum q (only if Sigma_mnu > 0)]
    def _idx(self):
        i = {}
        i["delta_c"], i["v_c"], i["delta_b"], i["v_b"], i["Phi"] = 0, 1, 2, 3, 4
        base = 5
        i["Theta"] = base
        base += self.lmax + 1
        i["ThetaP"] = base
        base += self.lmax + 1
        i["N"] = base
        base += self.lmax_nu + 1
        i["Nq"] = base          # massive neutrinos, (n_q, lmax_nu + 1) block
        base += self.n_q * (self.lmax_nu + 1)
        i["n_full"] = base
        return i

    # --- algebraic closure for Psi --------------------------------------------
    def _Psi(self, x, Phi, Theta2, N2, k, massive=0.0):
        """(G2): :math:`\\Psi=-\\Phi-\\frac{12H_0^2}{c^2k^2a^2}(\\Omega_\\gamma\\Theta_2+\\Omega_\\nu\\mathcal N_2)`.

        ``massive`` is the massive-neutrino part of the bracket.
        """
        p = self.p
        a = np.exp(x)
        return -Phi - 12.0 * p.H0 ** 2 / (const.c ** 2 * k ** 2 * a ** 2) \
            * (p.Omega_gamma * Theta2 + p.Omega_ur * N2 + massive)

    # --- massive neutrinos (one hierarchy per momentum) ------------------------
    def _massive_velocity(self, x):
        """:math:`x_q/\\epsilon` with :math:`\\epsilon=\\sqrt{x_q^2+y^2}`, y = a m c^2/k_B T_nu."""
        y = np.exp(np.asarray(x, dtype=float))[..., None] * self._yq
        return self._xq / np.sqrt(self._xq ** 2 + y ** 2)

    def _massive_sources(self, x, Nq):
        """Density and stress of the massive neutrinos.

        Returns ``(S0, S2)`` that replace :math:`4\\Omega_\\nu\\mathcal N_0` in (G1)
        and :math:`\\Omega_\\nu\\mathcal N_2` in (G2). ``Nq`` has shape
        ``(n_q, lmax_nu + 1, ...)``.
        """
        if not self.n_q:
            return 0.0, 0.0
        v = self._massive_velocity(x)                  # (..., n_q)
        wx = self._wq * self._xq
        w0 = np.moveaxis(wx / v, -1, 0)                # w_q epsilon
        w2 = np.moveaxis(0.25 * wx * v, -1, 0)         # w_q x_q^2 / (4 epsilon)
        if w0.ndim < Nq.ndim - 1:                      # matrix argument, scalar x
            w0, w2 = w0[:, None], w2[:, None]
        return np.sum(w0 * Nq[:, 0], axis=0), np.sum(w2 * Nq[:, 2], axis=0)

    def _massive_rhs(self, x, Nq, ckH, eta_Hp, Psi, Phip):
        """Hierarchy for :math:`\\delta f=-x f_0'\\,\\mathcal N(x_q)` (eq. for each q).

        :math:`\\mathcal N_0'=-\\frac{ck}{\\mathcal H}v\\,\\mathcal N_1-\\Phi'`,
        :math:`\\mathcal N_1'=\\frac{ck}{3\\mathcal H}[v(\\mathcal N_0-2\\mathcal N_2)
        +\\Psi/v]`, then free streaming with :math:`v=x_q/\\epsilon`; for v = 1 these
        are the massless equations (N1-N4).
        """
        L = self.lmax_nu
        l = np.arange(L + 1.0)
        v = self._massive_velocity(x)
        kv = ckH * v
        if Nq.ndim == 3:                       # matrix argument (Jacobian)
            kv, v, l = kv[:, None], v[:, None], l[:, None]
        d = np.empty_like(Nq)
        d[:, 0] = -kv * Nq[:, 1] - Phip
        d[:, 1] = (kv * (Nq[:, 0] - 2.0 * Nq[:, 2]) + ckH / v * Psi) / 3.0
        kvl = kv[:, None]
        d[:, 2:L] = kvl / (2.0 * l[2:L] + 1.0) * (
            l[2:L] * Nq[:, 1:L-1] - (l[2:L] + 1.0) * Nq[:, 3:L+1])
        d[:, L] = kv * Nq[:, L-1] - const.c * (L + 1.0) / eta_Hp * Nq[:, L]
        return d

    # --- initial conditions (§3.2) --------------------------------------------
    def _initial_conditions(self, x0, k):
        p = self.p
        Hp = float(self.bg.Hp(x0))
        dtau = float(self.rec.dtau(x0))
        ckH = const.c * k / Hp
        f_nu = p.f_nu

        Psi = -1.0 / (1.5 + 0.4 * f_nu)
        Phi = -(1.0 + 0.4 * f_nu) * Psi
        delta_c = delta_b = -1.5 * Psi
        v_c = v_b = -0.5 * ckH * Psi

        Theta = np.zeros(self.lmax + 1)
        Theta[0] = -0.5 * Psi
        Theta[1] = ckH / 6.0 * Psi
        # Polarized tight-coupling quadrupole closure (8/15; the no-polarization
        # value is 20/45). This is what fixes the high-ell Silk damping.
        Theta[2] = -8.0 * ckH / (15.0 * dtau) * Theta[1]
        for l in range(3, self.lmax + 1):
            Theta[l] = -l / (2.0 * l + 1.0) * ckH / dtau * Theta[l - 1]

        # E-mode polarization initial conditions (Callin): ThetaP_0=5/4 Theta_2,
        # ThetaP_1=-ck/(4 H tau') Theta_2, ThetaP_2=1/4 Theta_2, recursion above.
        ThetaP = np.zeros(self.lmax + 1)
        ThetaP[0] = 1.25 * Theta[2]
        ThetaP[1] = -ckH / (4.0 * dtau) * Theta[2]
        ThetaP[2] = 0.25 * Theta[2]
        for l in range(3, self.lmax + 1):
            ThetaP[l] = -l / (2.0 * l + 1.0) * ckH / dtau * ThetaP[l - 1]

        N = np.zeros(self.lmax_nu + 1)
        N[0] = -0.5 * Psi
        N[1] = ckH / 6.0 * Psi
        a = np.exp(x0)
        if p.Omega_nu > 0.0:       # Phi + Psi = 0 without neutrinos
            N[2] = -(const.c ** 2 * k ** 2 * a ** 2 * (Phi + Psi)) \
                / (12.0 * p.H0 ** 2 * p.Omega_nu)
        for l in range(3, self.lmax_nu + 1):
            N[l] = ckH / ((2.0 * l + 1.0)) * N[l - 1]

        y = np.zeros(self._idx()["n_full"])
        i = self._idx()
        y[i["delta_c"]] = delta_c
        y[i["v_c"]] = v_c
        y[i["delta_b"]] = delta_b
        y[i["v_b"]] = v_b
        y[i["Phi"]] = Phi
        y[i["Theta"]:i["Theta"] + self.lmax + 1] = Theta
        y[i["ThetaP"]:i["ThetaP"] + self.lmax + 1] = ThetaP
        y[i["N"]:i["N"] + self.lmax_nu + 1] = N
        # Massive neutrinos are ultra-relativistic at x_start: same values.
        y[i["Nq"]:] = np.tile(N, self.n_q)
        return y

    # --- common gravity & RHS pieces ------------------------------------------
    def _R_coupling(self, x):
        """Coupling coefficient :math:`R=4\\Omega_{\\gamma0}/(3\\Omega_{b0})e^{-x}` (= 1/R_s)."""
        return 4.0 * self.p.Omega_gamma / (3.0 * self.p.Omega_b) * np.exp(-x)

    def _Phi_prime(self, x, k, Phi, Psi, delta_c, delta_b, Theta0, N0,
                   massive=0.0):
        """(G1); ``massive`` is the massive counterpart of 4 Omega_nu N_0."""
        p = self.p
        Hp = float(self.bg.Hp(x))
        a = np.exp(x)
        ck2H2 = (const.c * k / Hp) ** 2
        src = (
            p.Omega_c * np.exp(-x) * delta_c
            + p.Omega_b * np.exp(-x) * delta_b
            + 4.0 * p.Omega_gamma * np.exp(-2.0 * x) * Theta0
            + (4.0 * p.Omega_ur * N0 + massive) * np.exp(-2.0 * x)
        )
        return Psi - ck2H2 / 3.0 * Phi + (p.H0 ** 2) / (2.0 * Hp ** 2) * src

    # --- full hierarchy RHS ----------------------------------------------------
    def _rhs_full(self, x, y, k):
        p = self.p
        i = self._idx()
        Hp = float(self.bg.Hp(x))
        dtau = float(self.rec.dtau(x))
        ckH = const.c * k / Hp

        delta_c = y[i["delta_c"]]
        v_c = y[i["v_c"]]
        delta_b = y[i["delta_b"]]
        v_b = y[i["v_b"]]
        Phi = y[i["Phi"]]
        Th = y[i["Theta"]:i["Theta"] + self.lmax + 1]
        ThP = y[i["ThetaP"]:i["ThetaP"] + self.lmax + 1]
        N = y[i["N"]:i["N"] + self.lmax_nu + 1]

        Nq = y[i["Nq"]:].reshape(self.n_q, self.lmax_nu + 1)
        S0, S2 = self._massive_sources(x, Nq)

        Psi = self._Psi(x, Phi, Th[2], N[2], k, S2)
        Phip = self._Phi_prime(x, k, Phi, Psi, delta_c, delta_b, Th[0], N[0],
                               S0)

        # Polarization source Pi = Theta_2 + ThetaP_0 + ThetaP_2.
        Pi = Th[2] + ThP[0] + ThP[2]

        dy = np.zeros_like(y)
        # Matter (M1-M4).
        dy[i["delta_c"]] = ckH * v_c - 3.0 * Phip
        dy[i["v_c"]] = -v_c - ckH * Psi
        dy[i["delta_b"]] = ckH * v_b - 3.0 * Phip
        R = self._R_coupling(x)
        dy[i["v_b"]] = -v_b - ckH * Psi + dtau * R * (3.0 * Th[1] + v_b)

        L = self.lmax
        eta = float(self.bg.eta(x))

        # Photons (P1-P4); the quadrupole collision uses Pi.
        dTh = np.zeros(self.lmax + 1)
        dTh[0] = -ckH * Th[1] - Phip
        dTh[1] = (ckH / 3.0) * Th[0] - (2.0 * ckH / 3.0) * Th[2] \
            + (ckH / 3.0) * Psi + dtau * (Th[1] + v_b / 3.0)
        for l in range(2, L):
            src = dtau * (Th[l] - 0.1 * Pi * (1 if l == 2 else 0))
            dTh[l] = (l * ckH / (2.0 * l + 1.0)) * Th[l - 1] \
                - ((l + 1.0) * ckH / (2.0 * l + 1.0)) * Th[l + 1] + src
        dTh[L] = ckH * Th[L - 1] \
            - const.c * (L + 1.0) / (Hp * eta) * Th[L] + dtau * Th[L]
        dy[i["Theta"]:i["Theta"] + self.lmax + 1] = dTh

        # E-mode polarization hierarchy: source -1/2 Pi at l=0, -1/10 Pi at l=2.
        dThP = np.zeros(self.lmax + 1)
        dThP[0] = -ckH * ThP[1] + dtau * (ThP[0] - 0.5 * Pi)
        for l in range(1, L):
            src = dtau * (ThP[l] - 0.1 * Pi * (1 if l == 2 else 0))
            dThP[l] = (l * ckH / (2.0 * l + 1.0)) * ThP[l - 1] \
                - ((l + 1.0) * ckH / (2.0 * l + 1.0)) * ThP[l + 1] + src
        dThP[L] = ckH * ThP[L - 1] \
            - const.c * (L + 1.0) / (Hp * eta) * ThP[L] + dtau * ThP[L]
        dy[i["ThetaP"]:i["ThetaP"] + self.lmax + 1] = dThP

        # Neutrinos (N1-N4): photon eqns with tau'->0, Theta->N.
        dN = np.zeros(self.lmax_nu + 1)
        dN[0] = -ckH * N[1] - Phip
        dN[1] = (ckH / 3.0) * N[0] - (2.0 * ckH / 3.0) * N[2] + (ckH / 3.0) * Psi
        for l in range(2, self.lmax_nu):
            dN[l] = (l * ckH / (2.0 * l + 1.0)) * N[l - 1] \
                - ((l + 1.0) * ckH / (2.0 * l + 1.0)) * N[l + 1]
        Ln = self.lmax_nu
        dN[Ln] = ckH * N[Ln - 1] - const.c * (Ln + 1.0) / (Hp * eta) * N[Ln]
        dy[i["N"]:i["N"] + self.lmax_nu + 1] = dN
        if self.n_q:
            dy[i["Nq"]:] = self._massive_rhs(x, Nq, ckH, eta * Hp, Psi,
                                             Phip).ravel()

        dy[i["Phi"]] = Phip
        return dy

    # --- the same RHS in matrix form (used for integration) -------------------
    # The system is linear, y' = A(x; k) y, and every x-dependence enters through
    # the ten k-independent functions of _coefficient_functions(). Writing
    # A = sum_j c_j(x) M_j(k) with constant matrices M_j replaces the per-term
    # Python arithmetic of _rhs_full by one matrix product, and gives LSODA the
    # exact Jacobian A. _rhs_full stays as the readable reference; the two are
    # compared in tests/test_perturbations.py.
    _N_COEF = 10

    def _coefficient_functions(self, x):
        """The ``x``-dependent coefficients c_j(x), shape ``(len(x), 10)``."""
        Hp = self.bg.Hp(x)
        dtau = self.rec.dtau(x)
        cH = const.c / Hp
        h2 = (self.p.H0 / Hp) ** 2
        return np.stack([
            np.ones_like(x),                # 0: constant terms
            cH,                             # 1: c/Hp
            cH ** 2,                        # 2: (c/Hp)^2
            dtau,                           # 3: tau'
            dtau * self._R_coupling(x),     # 4: tau' R
            cH / self.bg.eta(x),            # 5: c/(Hp eta)
            h2 * np.exp(-x),                # 6: matter source of (G1)
            h2 * np.exp(-2.0 * x),          # 7: radiation source of (G1)
            np.exp(-2.0 * x),               # 8: anisotropic stress in (G2)
            cH * np.exp(-2.0 * x),          # 9: (c/Hp) times 8
        ], axis=-1)

    def _coefficients(self):
        """Cubic-spline table of c_j(x) on a uniform grid: ``(x0, 1/dx, C)``."""
        if self._coef_table is None:
            xs = np.linspace(self.x_start, 0.0, 24001)
            C = CubicSpline(xs, self._coefficient_functions(xs)).c
            # (interval, power, j), powers in descending order.
            C = np.ascontiguousarray(np.transpose(C, (1, 0, 2)))
            self._coef_table = (xs[0], 1.0 / (xs[1] - xs[0]), C)
        return self._coef_table

    def _system_matrices(self, k):
        """Constant matrices M_j(k), shape ``(10, n, n)``, of y' = sum c_j M_j y.

        Covers everything except the massive neutrinos (n is the size without
        them), whose coefficients depend on the momentum as well.
        """
        p = self.p
        i = self._idx()
        n = i["Nq"]
        L, Ln = self.lmax, self.lmax_nu
        T, P, Nu = i["Theta"], i["ThetaP"], i["N"]
        dc, vc, db, vb, ph = (i["delta_c"], i["v_c"], i["delta_b"], i["v_b"],
                              i["Phi"])
        M = np.zeros((self._N_COEF, n, n))
        ck = k  # c is already inside c_1, c_2, c_5, c_9

        # Psi = -Phi - K e^{-2x} (Omega_gamma Theta_2 + Omega_nu N_2).
        K = 12.0 * p.H0 ** 2 / (const.c ** 2 * k ** 2)
        aniso = np.zeros(n)
        aniso[T + 2] = -K * p.Omega_gamma
        aniso[Nu + 2] = -K * p.Omega_ur

        def add_ckH_Psi(row, w):
            """Add w (ck/Hp) Psi to equation ``row``."""
            M[1, row, ph] -= w * ck
            M[9, row] += w * ck * aniso

        def add_Phip(row, w):
            """Add w Phi' (equation G1) to equation ``row``."""
            M[0, row, ph] -= w
            M[8, row] += w * aniso
            M[2, row, ph] -= w * k ** 2 / 3.0
            M[6, row, dc] += w * 0.5 * p.Omega_c
            M[6, row, db] += w * 0.5 * p.Omega_b
            M[7, row, T] += w * 2.0 * p.Omega_gamma
            M[7, row, Nu] += w * 2.0 * p.Omega_ur

        def add_streaming(base, lmax):
            """Free streaming of a hierarchy, including the truncation row."""
            M[1, base, base + 1] -= ck
            for l in range(1, lmax):
                M[1, base + l, base + l - 1] += l * ck / (2.0 * l + 1.0)
                M[1, base + l, base + l + 1] -= (l + 1.0) * ck / (2.0 * l + 1.0)
            M[1, base + lmax, base + lmax - 1] += ck
            M[5, base + lmax, base + lmax] -= lmax + 1.0

        def add_Pi(row, w):
            """Add w tau' Pi, Pi = Theta_2 + ThetaP_0 + ThetaP_2."""
            for col in (T + 2, P, P + 2):
                M[3, row, col] += w

        # Matter (M1-M4) and Phi (G1).
        for d, v in ((dc, vc), (db, vb)):
            M[1, d, v] += ck
            add_Phip(d, -3.0)
            M[0, v, v] -= 1.0
            add_ckH_Psi(v, -1.0)
        M[4, vb, T + 1] += 3.0
        M[4, vb, vb] += 1.0
        add_Phip(ph, 1.0)

        # Photon temperature (P1-P4).
        add_streaming(T, L)
        add_Phip(T, -1.0)
        add_ckH_Psi(T + 1, 1.0 / 3.0)
        M[3, T + 1, vb] += 1.0 / 3.0
        for l in range(1, L + 1):
            M[3, T + l, T + l] += 1.0
        add_Pi(T + 2, -0.1)

        # E-mode polarization.
        add_streaming(P, L)
        for l in range(L + 1):
            M[3, P + l, P + l] += 1.0
        add_Pi(P, -0.5)
        add_Pi(P + 2, -0.1)

        # Neutrinos (N1-N4).
        add_streaming(Nu, Ln)
        add_Phip(Nu, -1.0)
        add_ckH_Psi(Nu + 1, 1.0 / 3.0)
        return M

    def _full_system(self, k):
        """Return ``(rhs, jac)`` of the full hierarchy in matrix form."""
        x0, inv_dx, C = self._coefficients()
        n_int = len(C)
        dx = 1.0 / inv_dx
        M = self._system_matrices(k)
        m, n, _ = M.shape
        # Only the non-zero rows are multiplied (this also keeps the product
        # below OpenBLAS's threading threshold inside the k-parallel workers).
        M_rows = M.reshape(m * n, n)
        rows = np.flatnonzero(np.any(M_rows != 0.0, axis=1))
        M_rows = np.ascontiguousarray(M_rows[rows])
        M_flat = np.ascontiguousarray(M.reshape(m, n * n))

        def coef(x):
            j = min(max(int((x - x0) * inv_dx), 0), n_int - 1)
            s = x - x0 - j * dx
            c3, c2, c1, c0 = C[j]
            return ((c3 * s + c2) * s + c1) * s + c0

        def rhs(x, y):
            My = np.zeros(m * n)
            My[rows] = M_rows @ y
            return coef(x) @ My.reshape(m, n)

        def jac(x, y):
            return (coef(x) @ M_flat).reshape(n, n)

        if not self.n_q:
            return rhs, jac

        # Massive neutrinos add S0, S2 to (G1), (G2). The equations are linear
        # in Psi and Phi', so the extra pieces dPsi, dPhip enter the other
        # variables through two constant vectors.
        i = self._idx()
        K = 12.0 * self.p.H0 ** 2 / (const.c ** 2 * k ** 2)
        u_Phip, u_Psi = np.zeros(n), np.zeros(n)
        u_Phip[[i["delta_c"], i["delta_b"]]] = -3.0
        u_Phip[i["Phi"]] = 1.0
        u_Phip[[i["Theta"], i["N"]]] = -1.0
        u_Psi[[i["v_c"], i["v_b"]]] = -1.0
        u_Psi[[i["Theta"] + 1, i["N"] + 1]] = 1.0 / 3.0
        shape = (self.n_q, self.lmax_nu + 1)

        def rhs_massive(x, y):
            matrix = y.ndim == 2
            Nq = y[n:].reshape(shape + y.shape[1:])
            c = coef(x)
            ckH, em2x = c[1] * k, c[8]
            S0, S2 = self._massive_sources(x, Nq)
            dPsi = -K * em2x * S2
            dPhip = dPsi + 0.5 * c[7] * S0
            base = jac(x, y) @ y[:n] if matrix else rhs(x, y[:n])
            base = base + np.multiply.outer(u_Phip, dPhip) \
                + np.multiply.outer(u_Psi, ckH * dPsi)
            Psi = -y[i["Phi"]] + dPsi - K * em2x * (
                self.p.Omega_gamma * y[i["Theta"] + 2]
                + self.p.Omega_ur * y[i["N"] + 2])
            dNq = self._massive_rhs(x, Nq, ckH, const.c / c[5], Psi,
                                    base[i["Phi"]])
            return np.concatenate([base, dNq.reshape((-1,) + y.shape[1:])])

        identity = np.eye(i["n_full"])
        return rhs_massive, lambda x, y: rhs_massive(x, identity)

    # --- tight-coupling RHS ----------------------------------------------------
    # TC state: [delta_c, v_c, delta_b, v_b, Phi, Theta0, Theta1, N_0..N_lmax_nu]
    def _tc_idx(self):
        i = {}
        i["delta_c"], i["v_c"], i["delta_b"], i["v_b"], i["Phi"] = 0, 1, 2, 3, 4
        i["Theta0"], i["Theta1"] = 5, 6
        i["N"] = 7
        i["Nq"] = 7 + self.lmax_nu + 1
        i["n_tc"] = i["Nq"] + self.n_q * (self.lmax_nu + 1)
        return i

    def _tc_theta2(self, x, k, Theta1):
        # Polarized tight-coupling closure (8/15; no-polarization value 20/45).
        Hp = float(self.bg.Hp(x))
        dtau = float(self.rec.dtau(x))
        ckH = const.c * k / Hp
        return -8.0 * ckH / (15.0 * dtau) * Theta1

    def _rhs_tc(self, x, y, k):
        p = self.p
        i = self._tc_idx()
        bg = self.bg
        Hp = float(bg.Hp(x))
        dHp = float(bg.dHp(x))
        dtau = float(self.rec.dtau(x))
        ddtau = float(self.rec.ddtau(x))
        ckH = const.c * k / Hp

        delta_c = y[i["delta_c"]]
        v_c = y[i["v_c"]]
        delta_b = y[i["delta_b"]]
        v_b = y[i["v_b"]]
        Phi = y[i["Phi"]]
        Th0 = y[i["Theta0"]]
        Th1 = y[i["Theta1"]]
        N = y[i["N"]:i["N"] + self.lmax_nu + 1]
        Th2 = self._tc_theta2(x, k, Th1)

        Nq = y[i["Nq"]:].reshape(self.n_q, self.lmax_nu + 1)
        S0, S2 = self._massive_sources(x, Nq)
        Psi = self._Psi(x, Phi, Th2, N[2], k, S2)
        Phip = self._Phi_prime(x, k, Phi, Psi, delta_c, delta_b, Th0, N[0],
                               S0)

        dy = np.zeros_like(y)
        R = self._R_coupling(x)

        # Theta0' from (P1).
        dTh0 = -ckH * Th1 - Phip

        # q and v_b', Theta1' from TC equations (Callin 70-72).
        num = (
            -((1.0 - R) * dtau + (1.0 + R) * ddtau) * (3.0 * Th1 + v_b)
            - ckH * Psi
            + (1.0 - dHp / Hp) * ckH * (-Th0 + 2.0 * Th2)
            - ckH * dTh0
        )
        den = (1.0 + R) * dtau + dHp / Hp - 1.0
        q = num / den

        dv_b = (1.0 / (1.0 + R)) * (
            -v_b - ckH * Psi
            + R * (q + ckH * (-Th0 + 2.0 * Th2) - ckH * Psi)
        )
        dTh1 = (q - dv_b) / 3.0

        dy[i["delta_c"]] = ckH * v_c - 3.0 * Phip
        dy[i["v_c"]] = -v_c - ckH * Psi
        dy[i["delta_b"]] = ckH * v_b - 3.0 * Phip
        dy[i["v_b"]] = dv_b
        dy[i["Phi"]] = Phip
        dy[i["Theta0"]] = dTh0
        dy[i["Theta1"]] = dTh1

        # Neutrinos evolve fully even in TC.
        dN = np.zeros(self.lmax_nu + 1)
        eta = float(bg.eta(x))
        dN[0] = -ckH * N[1] - Phip
        dN[1] = (ckH / 3.0) * N[0] - (2.0 * ckH / 3.0) * N[2] + (ckH / 3.0) * Psi
        for l in range(2, self.lmax_nu):
            dN[l] = (l * ckH / (2.0 * l + 1.0)) * N[l - 1] \
                - ((l + 1.0) * ckH / (2.0 * l + 1.0)) * N[l + 1]
        Ln = self.lmax_nu
        dN[Ln] = ckH * N[Ln - 1] - const.c * (Ln + 1.0) / (Hp * eta) * N[Ln]
        dy[i["N"]:i["N"] + self.lmax_nu + 1] = dN
        if self.n_q:
            dy[i["Nq"]:] = self._massive_rhs(x, Nq, ckH, eta * Hp, Psi,
                                             Phip).ravel()
        return dy

    # --- tight coupling end ----------------------------------------------------
    def _x_tc_end(self, k):
        """Largest x where TC still holds (§3.3 conditions)."""
        xs = np.linspace(self.x_start, 0.0, 4000)
        Hp = self.bg.Hp(xs)
        dtau = np.abs(self.rec.dtau(xs))
        ckH = const.c * k / Hp
        Xe = self.rec.Xe(xs)
        cond = (dtau > 10.0) & (dtau > 10.0 * ckH) & (Xe > 0.99)
        if not cond.any():
            return self.x_start  # TC never valid
        # First x where condition fails after start.
        idx = np.argmax(~cond)
        if idx == 0:
            return self.x_start
        return xs[idx]

    # --- solve a single k ------------------------------------------------------
    def solve(self, k: float) -> PerturbationResult:
        """Integrate the hierarchy for SI wavenumber ``k`` [1/m].

        Two phases (tight coupling, then full hierarchy) are integrated and the
        recorded variables are reconstructed with vectorized array operations
        (no per-point Python loop) for speed.
        """
        x_grid = np.linspace(self.x_start, 0.0, self.n_x)
        x_tc = self._x_tc_end(k)

        i_tc = self._tc_idx()
        i_full = self._idx()
        nnu = self.lmax_nu + 1

        # Initial conditions (full layout), then project to TC layout.
        y0_full = self._initial_conditions(self.x_start, k)
        y0_tc = np.zeros(i_tc["n_tc"])
        y0_tc[i_tc["delta_c"]] = y0_full[i_full["delta_c"]]
        y0_tc[i_tc["v_c"]] = y0_full[i_full["v_c"]]
        y0_tc[i_tc["delta_b"]] = y0_full[i_full["delta_b"]]
        y0_tc[i_tc["v_b"]] = y0_full[i_full["v_b"]]
        y0_tc[i_tc["Phi"]] = y0_full[i_full["Phi"]]
        y0_tc[i_tc["Theta0"]] = y0_full[i_full["Theta"] + 0]
        y0_tc[i_tc["Theta1"]] = y0_full[i_full["Theta"] + 1]
        y0_tc[i_tc["N"]:i_tc["N"] + nnu] = \
            y0_full[i_full["N"]:i_full["N"] + nnu]
        y0_tc[i_tc["Nq"]:] = y0_full[i_full["Nq"]:]

        names = (["delta_c", "v_c", "delta_b", "v_b", "Phi"]
                 + [f"Theta{l}" for l in range(self.lmax + 1)]
                 + [f"ThetaP{l}" for l in range(self.lmax + 1)]
                 + ["Pi"]
                 + [f"N{l}" for l in range(self.lmax_nu + 1)]
                 + ["Psi"])
        cols = {nm: [] for nm in names}
        x_chunks = []

        mask_tc = x_grid <= x_tc
        have_tc = mask_tc.sum() >= 2

        # Phase 1: tight coupling.
        if have_tc:
            xt = x_grid[mask_tc]
            sol = solve_ivp(
                lambda xx, yy: self._rhs_tc(xx, yy, k),
                (xt[0], xt[-1]), y0_tc, t_eval=xt,
                method="LSODA", rtol=self.rtol, atol=self.atol,
            )
            self._collect_tc(cols, x_chunks, sol.t, sol.y, k)
            y0_full = self._tc_to_full(xt[-1], sol.y[:, -1], k)
            x_full_start = xt[-1]
        else:
            x_full_start = self.x_start

        # Phase 2: full hierarchy.
        xf = x_grid[x_grid > x_full_start]
        if len(xf) >= 1:
            xf = np.concatenate(([x_full_start], xf))
            rhs, jac = self._full_system(k)
            sol = solve_ivp(
                rhs, (xf[0], xf[-1]), y0_full, t_eval=xf,
                method="LSODA", jac=jac, rtol=self.rtol, atol=self.atol,
            )
            sl = slice(1, None) if have_tc else slice(None)
            self._collect_full(cols, x_chunks, sol.t[sl], sol.y[:, sl], k)

        x_out = np.concatenate(x_chunks)
        splines = {nm: CubicSpline(x_out, np.concatenate(cols[nm]))
                   for nm in names}
        return PerturbationResult(k=k, x=x_out, splines=splines)

    def _tc_to_full(self, x, y_tc, k):
        i_tc = self._tc_idx()
        i_full = self._idx()
        y = np.zeros(i_full["n_full"])
        y[i_full["delta_c"]] = y_tc[i_tc["delta_c"]]
        y[i_full["v_c"]] = y_tc[i_tc["v_c"]]
        y[i_full["delta_b"]] = y_tc[i_tc["delta_b"]]
        y[i_full["v_b"]] = y_tc[i_tc["v_b"]]
        y[i_full["Phi"]] = y_tc[i_tc["Phi"]]
        Th0 = y_tc[i_tc["Theta0"]]
        Th1 = y_tc[i_tc["Theta1"]]
        y[i_full["Theta"] + 0] = Th0
        y[i_full["Theta"] + 1] = Th1
        Hp = float(self.bg.Hp(x))
        dtau = float(self.rec.dtau(x))
        ckH = const.c * k / Hp
        Th2 = -8.0 * ckH / (15.0 * dtau) * Th1
        y[i_full["Theta"] + 2] = Th2
        for l in range(3, self.lmax + 1):
            y[i_full["Theta"] + l] = \
                -l / (2.0 * l + 1.0) * ckH / dtau * y[i_full["Theta"] + l - 1]
        # Polarization closures at the TC handoff.
        ThP_full = np.zeros(self.lmax + 1)
        ThP_full[0] = 1.25 * Th2
        ThP_full[1] = -ckH / (4.0 * dtau) * Th2
        ThP_full[2] = 0.25 * Th2
        for l in range(3, self.lmax + 1):
            ThP_full[l] = -l / (2.0 * l + 1.0) * ckH / dtau * ThP_full[l - 1]
        y[i_full["ThetaP"]:i_full["ThetaP"] + self.lmax + 1] = ThP_full
        y[i_full["N"]:i_full["N"] + self.lmax_nu + 1] = \
            y_tc[i_tc["N"]:i_tc["N"] + self.lmax_nu + 1]
        y[i_full["Nq"]:] = y_tc[i_tc["Nq"]:]
        return y

    def _collect_tc(self, cols, x_chunks, xs, Y, k):
        """Vectorized recording of a tight-coupling solution block."""
        i = self._tc_idx()
        nnu = self.lmax_nu + 1
        Hp = self.bg.Hp(xs)
        dtau = self.rec.dtau(xs)
        ckH = const.c * k / Hp

        Th1 = Y[i["Theta1"]]
        # Polarized TC quadrupole closure (8/15), consistent with the dynamics,
        # the handoff and the initial conditions.
        Th2 = -8.0 * ckH / (15.0 * dtau) * Th1
        N = Y[i["N"]:i["N"] + nnu]
        Phi = Y[i["Phi"]]
        Nq = Y[i["Nq"]:].reshape(self.n_q, nnu, len(xs))
        Psi = self._Psi(xs, Phi, Th2, N[2], k, self._massive_sources(xs, Nq)[1])

        # Polarization closures (algebraic during tight coupling).
        ThP0 = 1.25 * Th2
        ThP1 = -ckH / (4.0 * dtau) * Th2
        ThP2 = 0.25 * Th2
        Pi = Th2 + ThP0 + ThP2

        x_chunks.append(xs)
        cols["delta_c"].append(Y[i["delta_c"]])
        cols["v_c"].append(Y[i["v_c"]])
        cols["delta_b"].append(Y[i["delta_b"]])
        cols["v_b"].append(Y[i["v_b"]])
        cols["Phi"].append(Phi)
        cols["Theta0"].append(Y[i["Theta0"]])
        cols["Theta1"].append(Th1)
        cols["Theta2"].append(Th2)
        prev = Th2
        for l in range(3, self.lmax + 1):
            prev = -l / (2.0 * l + 1.0) * ckH / dtau * prev
            cols[f"Theta{l}"].append(prev)
        cols["ThetaP0"].append(ThP0)
        cols["ThetaP1"].append(ThP1)
        cols["ThetaP2"].append(ThP2)
        prevp = ThP2
        for l in range(3, self.lmax + 1):
            prevp = -l / (2.0 * l + 1.0) * ckH / dtau * prevp
            cols[f"ThetaP{l}"].append(prevp)
        cols["Pi"].append(Pi)
        for l in range(nnu):
            cols[f"N{l}"].append(N[l])
        cols["Psi"].append(Psi)

    def _collect_full(self, cols, x_chunks, xs, Y, k):
        """Vectorized recording of a full-hierarchy solution block."""
        i = self._idx()
        nnu = self.lmax_nu + 1
        Th = Y[i["Theta"]:i["Theta"] + self.lmax + 1]
        ThP = Y[i["ThetaP"]:i["ThetaP"] + self.lmax + 1]
        N = Y[i["N"]:i["N"] + nnu]
        Phi = Y[i["Phi"]]
        Nq = Y[i["Nq"]:].reshape(self.n_q, nnu, len(xs))
        Psi = self._Psi(xs, Phi, Th[2], N[2], k,
                        self._massive_sources(xs, Nq)[1])
        Pi = Th[2] + ThP[0] + ThP[2]

        x_chunks.append(xs)
        cols["delta_c"].append(Y[i["delta_c"]])
        cols["v_c"].append(Y[i["v_c"]])
        cols["delta_b"].append(Y[i["delta_b"]])
        cols["v_b"].append(Y[i["v_b"]])
        cols["Phi"].append(Phi)
        for l in range(self.lmax + 1):
            cols[f"Theta{l}"].append(Th[l])
        for l in range(self.lmax + 1):
            cols[f"ThetaP{l}"].append(ThP[l])
        cols["Pi"].append(Pi)
        for l in range(nnu):
            cols[f"N{l}"].append(N[l])
        cols["Psi"].append(Psi)
