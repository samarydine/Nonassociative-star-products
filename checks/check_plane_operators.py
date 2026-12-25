"""Theorem 4.3, Proposition 4.5, Theorem 5.2, Corollary 5.3 and Theorem 6.1.

The operators are polynomials in x1, x2, d1, d2 and in a parameter e of the fields, with rational coefficients:
{(a, b, c, d, k): coefficient} stands for the sum of coefficient * e^k x1^a x2^b d1^c d2^d.
"""
import itertools
from fractions import Fraction as F
from math import comb, factorial, perm, sqrt
import numpy as np
import sympy as sp
from common import check

ORDER = 2                       # largest power of e that is kept


def mul(A, B):
    R = {}
    for (a, b, c, d, k), p in A.items():
        for (a2, b2, c2, d2, k2), q in B.items():
            if k + k2 > ORDER:
                continue
            for i in range(min(c, a2) + 1):
                for j in range(min(d, b2) + 1):
                    t = (a + a2 - i, b + b2 - j, c + c2 - i, d + d2 - j, k + k2)
                    R[t] = R.get(t, 0) + p*q*comb(c, i)*perm(a2, i)*comb(d, j)*perm(b2, j)
    return {k: v for k, v in R.items() if v}


def add(*terms):
    R = {}
    for s, A in terms:
        for k, v in A.items():
            R[k] = R.get(k, 0) + s*v
    return {k: v for k, v in R.items() if v}


mono = lambda *k: {tuple(k): F(1)}
apply = lambda A, h: {k: v for k, v in mul(A, h).items() if k[2] == k[3] == 0}
ONE, H = mono(0, 0, 0, 0, 0), {(2, 0, 0, 0, 0): F(1, 2), (0, 2, 0, 0, 0): F(1, 2)}
D1, D2, E1 = mono(0, 0, 1, 0, 0), mono(0, 0, 0, 1, 0), mono(0, 0, 0, 0, 1)
R2 = add((1, mono(2, 0, 0, 0, 0)), (1, mono(0, 2, 0, 0, 0)))
EU = add((1, mono(1, 0, 1, 0, 0)), (1, mono(0, 1, 0, 1, 0)))
LAP = add((1, mono(0, 0, 2, 0, 0)), (1, mono(0, 0, 0, 2, 0)))
PHI = add((1, mono(1, 0, 0, 1, 0)), (-1, mono(0, 1, 1, 0, 0)))


def half_sum(X1, X2, delta=None, top=6):
    """S for theta = 2 and, if the divergences delta_a = rho d(e_a/rho) are given, also K."""
    X, S, K = {1: X1, 2: X2}, {}, {}
    if delta:
        T = {a: add((-1, X[a]), (-1, delta[a])) for a in (1, 2)}
    for n in range(0, top + 1, 2):
        s, q = {}, {}
        for w in itertools.product((1, 2), repeat=n):
            sign, right, h, left = (-1)**w.count(2), ONE, H, ONE
            for a in w:
                right = mul(right, X[3 - a])
                if delta:
                    left = mul(T[a], left)
            for a in reversed(w):
                h = apply(X[a], h)
            s = add((1, s), (sign, mul(h, right)))
            if delta:
                q = add((1, q), (sign, mul(left, mul(H, right))))
        c = F((-1)**(n//2), factorial(n))
        S, K = add((1, S), (c, s)), add((1, K), (c, q))
    return S, K


def adjoint(A):
    R = {}
    for (a, b, c, d, k), v in A.items():
        R = add((1, R), ((-1)**(c + d)*v, mul(mono(0, 0, c, d, 0), mono(a, b, 0, 0, k))))
    return R


def matrix(A, n, k):
    """Matrix of the coefficient of e^k in the Hermite basis with n functions for each variable."""
    a = np.diag(np.sqrt(np.arange(1, n)), 1)
    y, d, P = (a + a.T)/2**.5, (a - a.T)/2**.5, np.linalg.matrix_power
    return sum(float(v)*np.kron(P(y, t[0]) @ P(d, t[2]), P(y, t[1]) @ P(d, t[3])) for t, v in A.items() if t[4] == k)


part = lambda A, k: {t: v for t, v in A.items() if t[4] == k}

# Theorem 4.3, for one pair of polynomial fields and one function H
x, y = sp.symbols('x y')
f, h = sp.Function('f')(x, y), x**3/3 + x*y + y**2/2
e1, e2 = (1 + x*y, y**2 - x), (x**2, 2 + x + y)
X = [lambda g, e=e: e[0]*sp.diff(g, x) + e[1]*sp.diff(g, y) for e in (e1, e2)]
rho = e1[0]*e2[1] - e1[1]*e2[0]
dl = [rho*(sp.diff(e[0]/rho, x) + sp.diff(e[1]/rho, y)) for e in (e1, e2)]
ep, T = [[0, 1], [-1, 0]], lambda c, g: -X[c](g) - dl[c]*g
idx = list(itertools.product((0, 1), repeat=4))
DS = sum(ep[a][b]*ep[c][d]*X[a](X[c](h))*X[b](X[d](f)) for a, b, c, d in idx)
DK = sum(ep[a][b]*ep[c][d]*T(c, T(a, h*X[b](X[d](f)))) for a, b, c, d in idx)
Cf = X[0](X[1](f)) - X[1](X[0](f))
rest = DK - DS - rho*(sp.diff(h, x)*sp.diff(Cf, y) - sp.diff(h, y)*sp.diff(Cf, x))
check('Theorem 4.3: term of order theta^2 of K - S', sp.simplify(sp.expand(sp.together(rest))) == 0)

# Proposition 4.5, polar frame
r, th = sp.symbols('r theta', positive=True)
ph, m = sp.symbols('phi m', real=True)
f = sp.Function('f')(r)*sp.exp(sp.I*m*ph)
Y = [lambda g: sp.diff(g, r), lambda g: sp.diff(g, ph)/r]
words, total = [(1, r**2/2, f)], 0
for n in range(5):
    total += (sp.I*th/2)**n/sp.factorial(n)*sum(c*u*v for c, u, v in words)
    words = [(c*s, Y[a](u), Y[1 - a](v)) for c, u, v in words for a, s in ((0, 1), (1, -1))]
check('Proposition 4.5: product by H for the polar frame', sp.simplify((total - (r - th*m/(2*r))**2/2*f)/f) == 0)

# Theorem 5.2 and Corollary 5.3, theta = 2
ORDER = 1


def rotation_fields(c, c1):
    return [add((1, d), (c, mul(E1, mul(R2, d))), (c1, mul(E1, mul(xa, EU))))
            for d, xa in ((D1, mono(1, 0, 0, 0, 0)), (D2, mono(0, 1, 0, 0, 0)))]


U = add((-2, mul(EU, EU)), (-2, EU), (-3, mul(PHI, PHI)), (F(1, 3), mul(LAP, LAP)))
V = add((F(-3, 2), mul(EU, EU)), (-2, EU), (-2, mul(PHI, PHI)), (F(1, 3), mul(LAP, LAP)))
for c, c1 in ((F(1), F(0)), (F(0), F(1)), (F(3, 8), F(-1, 4))):
    S, _ = half_sum(*rotation_fields(c, c1))
    check("Theorem 5.2: operator for c = %s, c' = %s" % (c, c1),
          add((1, part(S, 1)), (-c, mul(E1, U)), (-c1, mul(E1, V))) == {})


def level_values(A, N, n=16):
    P = [n*(N - j) + j for j in range(N + 1)]
    return np.sort(np.linalg.eigvals(matrix(A, n, 1)[np.ix_(P, P)]).real)


S, K = half_sum(*rotation_fields(F(1), F(0)), delta={1: {(1, 0, 0, 0, 1): F(-2)}, 2: {(0, 1, 0, 0, 1): F(-2)}})
for name, A, a, b, c in (('S', S, 3/2, 11/6, 7/6), ('K', K, 2, 8/3, 4/3)):
    error = max(np.abs(level_values(A, N) - np.sort(a*(N + 1)**2 + b*np.arange(-N, N + 1, 2)**2 + c)).max() for N in range(6))
    check('Corollary 5.3: eigenvalues of %s, levels N < 6' % name, error < 1e-9)
S, _ = half_sum(*rotation_fields(F(0), F(1)))
error = max(np.abs(level_values(S, N) - np.sort(5/4*(N + 1)**2 + 13/12*np.arange(-N, N + 1, 2)**2 + 17/12)).max() for N in range(6))
check("Theorem 5.2: eigenvalues for c = 0, c' = 1, levels N < 6", error < 1e-9)

# Theorem 6.1, theta = 2, e = nu
ORDER = 2
S, _ = half_sum(add((1, D1), (-1, mono(0, 1, 0, 1, 1))), add((1, D2), (1, mono(1, 0, 0, 1, 1))))
S1 = {(1, 0, 2, 0, 1): F(-1), (1, 0, 0, 2, 1): F(-1)}
S2 = {(2, 0, 2, 0, 2): F(-1, 2), (1, 1, 1, 1, 2): F(-1, 2), (2, 0, 0, 2, 2): F(-1, 2), (0, 2, 0, 2, 2): F(-1, 2), (0, 1, 0, 1, 2): F(-3, 2)}
check('Lemma 6.2: operators S_1 and S_2', part(S, 1) == S1 and part(S, 2) == S2)

n = 20
level = np.add.outer(np.arange(n), np.arange(n)).ravel()


def second_order(A, N):
    A1, A2 = matrix(A, n, 1), matrix(A, n, 2)
    P = np.array([n*(N - j) + j for j in range(N + 1)])
    Q = np.where((level != N) & (level <= N + 4))[0]
    return A2[np.ix_(P, P)] + A1[np.ix_(P, Q)] @ np.diag(1/(N - level[Q])) @ A1[np.ix_(Q, P)]


def Lambda(N):
    M = np.zeros((N + 1, N + 1))
    for j in range(N + 1):
        i = N - j
        M[j, j] = -(6*i*i + 14*i*j + 2*j*j + 13*i + 9*j - 2)/12
        if j > 1:
            M[j, j - 2] = M[j - 2, j] = sqrt((i + 1)*(i + 2)*j*(j - 1))/4
    return M


check('Theorem 6.1(1): matrix Lambda, levels N < 7', max(np.abs(second_order(S, N) - Lambda(N)).max() for N in range(7)) < 1e-9)
rho = add((1, ONE), (1, mono(1, 0, 0, 0, 1)))
inverse = {(0, 0, 0, 0, 0): F(1), (1, 0, 0, 0, 1): F(-1), (2, 0, 0, 0, 2): F(1)}
symmetric = add((F(1, 2), S), (F(1, 2), mul(rho, mul(adjoint(S), inverse))))
values = lambda M: np.sort(np.linalg.eigvals(M).real)
check('Theorem 6.1(4): shift by -1/8 for the symmetric part, levels N < 7',
      max(np.abs(values(second_order(symmetric, N)) - values(Lambda(N)) + 1/8).max() for N in range(7)) < 1e-8)
s, t = sp.symbols('s t')
q = 1 + s
delta = q**2 + q*t**2 - s**2*t**2/4
W1, W2 = -(q*(q + t**2)*(s + 4)/2 + s*t**2/4)/(q*delta), t*(s**2 + 4*s + 2)/(4*delta)
curl = t*(s**4 + 5*s**3 + 4*s**2 + 2*s**2*t**2 + 3*s*t**2 + 2*t**2)/(4*delta**2)
check('Theorem 6.1(3): the field W is not a gradient', sp.simplify(sp.diff(W2, s) - sp.diff(W1, t) - curl) == 0)
