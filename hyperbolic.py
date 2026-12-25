"""Numerical spectrum of the oscillator for the translations of the hyperbolic plane (Section 7, Appendix B).

Units: theta = 1; tk denotes theta*kappa, and c = theta*kappa/2.
The operator Omega^2 is discretized in the variable d, with rho = cosh(d), on the interval [0, L],
with the functions tanh(d/2)^|m| * (Legendre polynomial). The eigenvalues mu of rho*w(Omega) are the inverses
of those of the compact operator w(Omega)^(-1/2) rho^(-1) w(Omega)^(-1/2).
"""
import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ellipk


def weighted_operator(tk, m, w, size=80, length=None, count=4, functions=False):
    """Lowest eigenvalues of rho*w(Omega, c) on the functions f(r) exp(i m phi).
    With functions=True, also return the points d and the values of the eigenfunctions."""
    c, m0 = tk / 2, abs(m)
    length = length or min(14.0, 3 + 14 * np.sqrt(c))
    z, wz = leggauss(4 * size)
    d = (z + 1) * length / 2
    measure = wz * length / 2 * np.sinh(d)
    V = legvander(z, size - 1)
    dV = np.zeros_like(V)
    for j in range(1, size):
        dV[:, j] = j * (V[:, j - 1] - z * V[:, j]) / (1 - z * z) * 2 / length
    h = np.tanh(d / 2) ** m0
    dh = m0 * np.tanh(d / 2) ** (m0 - 1) / (2 * np.cosh(d / 2) ** 2) if m0 else 0 * d
    P, dP = V * h[:, None], dV * h[:, None] + V * dh[:, None]
    R = np.linalg.inv(np.linalg.qr(P * np.sqrt(measure)[:, None])[1])      # orthonormal basis
    P, dP = P @ R, dP @ R
    q, U = np.linalg.eigh((dP.T * measure) @ dP + (P.T * (measure * (m / np.tanh(d)) ** 2)) @ P)
    omega = np.minimum(np.sqrt(np.maximum(q, 1e-30)), 600 / c)            # the bound avoids overflows
    weight = np.sqrt(w(omega, c))
    T = (U.T @ ((P.T * (measure / np.cosh(d))) @ P) @ U) / weight[:, None] / weight
    e, v = np.linalg.eigh(T)
    mu = 1 / e[::-1][:count]
    if not functions:
        return mu
    return mu, d, P @ (U @ (v[:, ::-1][:, :count] / weight[:, None]))


def energies(tk, m, zeta=0.0, **options):
    """E/theta for S_zeta: zeta = 0 half-sum, zeta = 1 left product, zeta = -1 right product."""
    w = lambda o, c: np.cosh(c * o) - zeta * m * np.sinh(c * o) / o
    return (weighted_operator(tk, m, w, **options) - 1) / tk


def frequencies(tk, m, **options):
    """Eigenvalues of rho sinh(c Omega)/(c Omega), the numbers lambda of Theorem 7.5(2)."""
    return weighted_operator(tk, m, lambda o, c: np.sinh(c * o) / (c * o), **options)


def eigenfunctions(tk, m, count=3, **options):
    """E/theta, r/sqrt(theta) and the first eigenfunctions of the half-sum."""
    mu, d, f = weighted_operator(tk, m, lambda o, c: np.cosh(c * o), count=count, functions=True, **options)
    return (mu - 1) / tk, np.sqrt(2 * (np.cosh(d) - 1) / tk), f


def area(mu):
    """a(mu) of Proposition 7.6."""
    return quad(lambda u: ellipk(1 - 1 / u ** 2) / u, 1, mu, epsabs=1e-11, epsrel=1e-11, limit=200)[0]


def semiclassical_rule(tk, m, n):
    """E/theta given by the semiclassical rule of Section 7.2."""
    v = tk / 2
    if m == 0:
        return (brentq(lambda mu: area(mu) - np.pi * v * (n + .5), 1 + 1e-14, 1e6, xtol=1e-13) - 1) / tk

    def integral(mu):
        g = lambda d: np.arccosh(max(mu / np.cosh(d), 1)) ** 2 - (v * m / np.tanh(d)) ** 2
        end = np.arccosh(mu)
        grid = np.linspace(1e-6, end, 4001)
        values = np.array([g(d) for d in grid])
        i = np.argmax(values)
        if values[i] <= 0:
            return 0.0
        d1, d2 = brentq(g, 1e-9, grid[i]), brentq(g, grid[i], end)
        mid, half = (d1 + d2) / 2, (d2 - d1) / 2
        return quad(lambda s: np.sqrt(max(g(mid + half * np.sin(s)), 0)) * half * np.cos(s),
                    -np.pi / 2, np.pi / 2, limit=400)[0]
    return (brentq(lambda mu: integral(mu) - np.pi * v * (n + .5), 1 + 1e-9, 1e4, xtol=1e-10) - 1) / tk


def asymptotic_law(tk, n):
    """E/theta given by the law for large n, for m = 0."""
    return (.25 * np.exp(np.sqrt(np.pi * tk * (n + .5) + np.pi ** 2 / 6)) - 1) / tk
