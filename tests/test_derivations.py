"""Symbolic checks of the textbook derivations (chapters 4-10, appendices A, B, E).

Each test expands the left-hand side from its definition and compares it with the
formula printed in the book.
"""

import pytest

sp = pytest.importorskip("sympy")

X = t, x, y, z = sp.symbols("eta x y z")
e = sp.Symbol("epsilon")                         # order of the perturbation
a = sp.Function("a")(t)
Phi, Psi = sp.Function("Phi")(*X), sp.Function("Psi")(*X)
H = sp.diff(a, t) / a
Hd = sp.diff(H, t)


def d(f, n=1):
    return sp.diff(f, t, n)


def lap(f):
    return sum(sp.diff(f, q, 2) for q in X[1:])


def linear(q):
    q = sp.expand(sp.series(sp.expand(q), e, 0, 2).removeO())
    return q


def zero(q):
    return sp.simplify(sp.expand(q)) == 0


@pytest.fixture(scope="module")
def geometry():
    """Christoffel symbols and Ricci tensor of the conformal Newtonian metric."""
    g = sp.diag(-a**2 * (1 + 2*e*Psi), *[a**2 * (1 + 2*e*Phi)] * 3)
    gi = sp.diag(-(1 - 2*e*Psi) / a**2, *[(1 - 2*e*Phi) / a**2] * 3)
    n = range(4)
    G = [[[linear(gi[i, i] * (sp.diff(g[i, j], X[k]) + sp.diff(g[i, k], X[j])
                              - sp.diff(g[j, k], X[i])) / 2)
           for k in n] for j in n] for i in n]

    def ricci(j, k):
        return linear(sum(sp.diff(G[i][j][k], X[i]) - sp.diff(G[i][j][i], X[k])
                          + sum(G[i][i][l] * G[l][j][k] - G[i][k][l] * G[l][j][i]
                                for l in n) for i in n))
    R = {jk: ricci(*jk) for jk in ((0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (1, 2))}
    return G, gi, R


def test_christoffel(geometry):
    G = geometry[0]
    assert zero(G[0][0][0] - (H + e*d(Psi)))
    assert zero(G[0][1][1] - (H + e*(2*H*(Phi - Psi) + d(Phi))))


def test_ricci_tensor(geometry):
    R = geometry[2]
    assert zero(R[0, 0] - (-3*Hd + e*(lap(Psi) - 3*d(Phi, 2) + 3*H*(d(Psi) - d(Phi)))))
    assert zero(R[0, 1] + 2*e*sp.diff(d(Phi) - H*Psi, x))
    diagonal = Hd + 2*H**2 + e*((2*Hd + 4*H**2)*(Phi - Psi) + d(Phi, 2)
                                + 5*H*d(Phi) - H*d(Psi) - lap(Phi))
    assert zero(R[1, 1] - diagonal + e*sp.diff(Phi + Psi, x, 2))
    assert zero(R[1, 2] + e*sp.diff(Phi + Psi, x, y))


def test_einstein_tensor(geometry):
    _, gi, R = geometry
    time = linear(gi[0, 0] * R[0, 0])
    space = sum(linear(gi[i, i] * R[i, i]) for i in (1, 2, 3))
    G00 = sp.expand((time - space) / 2).coeff(e, 1)
    Gii = sp.expand(space - sp.Rational(3, 2) * (time + space)).coeff(e, 1)
    assert zero(G00 - 2/a**2 * (lap(Phi) - 3*H*(d(Phi) - H*Psi)))
    assert zero(Gii + 6/a**2 * (d(Phi, 2) + 2*H*d(Phi) - H*d(Psi)
                                - (2*Hd + H**2)*Psi - lap(Phi + Psi)/3))
    assert zero(a**2 * sp.expand(time + space).coeff(e, 1)
                - (6*d(Phi, 2) + 18*H*d(Phi) - 6*H*d(Psi) - 2*lap(Psi) - 4*lap(Phi)
                   - 12*(Hd + H**2)*Psi))


def test_radiation_era_solution():
    """Potential and monopole of a mode entering in the radiation era (chapter 8)."""
    q = sp.Symbol("q", positive=True)            # k eta / sqrt(3)
    P = 3*(sp.sin(q) - q*sp.cos(q)) / q**3
    assert zero(sp.diff(P, q, 2) + 4/q*sp.diff(P, q) + P)
    T = (q**2*P + q*sp.diff(P, q) + P) / 2
    assert sp.limit(T, q, 0) == sp.Rational(1, 2)
    assert sp.limit(T + sp.Rational(3, 2)*sp.cos(q), q, sp.oo) == 0


def test_tight_coupling_slip():
    """Equation for (3 Theta_1 + v_b)' used by ``_rhs_tc`` (chapter 8)."""
    k, t1, t2, R, s0, s1, s2, T0, T2, T0p, T2p, S, r = sp.symbols(
        "kappa tau1 tau2 R s s1 s2 T0 T2 T0p T2p Psi r")    # r = H'/H
    vb = -(s1 - k*(T0 - 2*T2) - (1 + R)*t1*s0)
    vbp = s1 - k*(T0 - 2*T2) - t1*s0 - k*S
    assert zero(vbp - (-vb - k*S + t1*R*s0))
    second = (-k*r*(T0 - 2*T2) + k*(T0p - 2*T2p) - vbp
              + ((1 + R)*t2 - R*t1)*s0 + (1 + R)*t1*s1 - s2)
    book = s2 + 2*k*T2p - ((1 - R)*t1 + (1 + R)*t2)*s0 - k*S \
        + (1 - r)*k*(-T0 + 2*T2) - k*T0p
    assert zero(second - (((1 + R)*t1 - 1)*s1 - book))


def test_e_mode_bessel_identity():
    """(1 + d^2/dz^2)^2 [z^2 j_l] = (l+2)!/(l-2)! j_l / z^2 (appendix E)."""
    s, L = sp.symbols("s L")                     # L = l(l+1)
    w = sp.Function("j")(s)
    w2 = -2/s*sp.diff(w, s) + (L/s**2 - 1)*w     # Bessel equation

    def reduce(f):
        while f.has(sp.Derivative(w, (s, 4))) or f.has(sp.Derivative(w, (s, 3))) \
                or f.has(sp.Derivative(w, (s, 2))):
            for n in (4, 3, 2):
                f = f.subs(sp.Derivative(w, (s, n)), sp.diff(w2, s, n - 2)).doit()
        return sp.simplify(f)

    f = s**2 * w
    for _ in range(2):
        f = reduce(f + sp.diff(f, s, 2))
    assert zero(f - L*(L - 2)*w/s**2)
