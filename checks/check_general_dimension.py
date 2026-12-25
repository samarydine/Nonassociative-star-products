"""Dimension 2D+1 for D = 2: Theorems 8.5, 9.11, 9.12 and 10.6(1).

Exact calculation: polynomials in x1, ..., x4 with complex rational coefficients, {monomial: (real, imaginary)}.
"""
import itertools
from fractions import Fraction as Fr
from math import factorial
import numpy as np
import sympy as sp
from common import check
N = 4


def anti(v):
    M = [[Fr(0)]*N for _ in range(N)]
    for (i, j), c in zip(itertools.combinations(range(N), 2), v): M[i][j] = Fr(c); M[j][i] = -Fr(c)
    return M
mm = lambda A, B: [[sum(A[i][k]*B[k][j] for k in range(N)) for j in range(N)] for i in range(N)]
s = lambda M, c: [[c*z for z in r] for r in M]


def add(P, Q, c=(1, 0)):
    R = dict(P)
    for m, (a, b) in Q.items():
        u, v = R.get(m, (0, 0)); u += a*c[0]-b*c[1]; v += a*c[1]+b*c[0]
        if u or v: R[m] = (u, v)
        else: R.pop(m, None)
    return R


def mul(P, Q):
    R = {}
    for m, (a, b) in P.items():
        for n, (c, d) in Q.items():
            k = tuple(i+j for i, j in zip(m, n)); u, v = R.get(k, (0, 0)); R[k] = (u+a*c-b*d, v+a*d+b*c)
    return {k: v for k, v in R.items() if v[0] or v[1]}


def X(a, P, b):                                   # X_a = d_a - (i/2) b_ac x_c
    R = {}
    for m, (u, v) in P.items():
        if m[a]: q = list(m); q[a] -= 1; R = add(R, {tuple(q): (u*m[a], v*m[a])})
        for c in range(N):
            if b[a][c]: q = list(m); q[c] += 1; h = b[a][c]/2; R = add(R, {tuple(q): (v*h, -u*h)})
    return R


def words(P, b, n):
    out = [{(): P}]
    for _ in range(n): out.append({(a,)+w: X(a, Q, b) for w, Q in out[-1].items() for a in range(N)})
    return out


def symz(d):
    acc = {}
    for w, P in d.items(): acc.setdefault(tuple(sorted(w)), []).append(P)
    m = {}
    for k, L in acc.items():
        t = {}
        for P in L: t = add(t, P, (Fr(1, len(L)), 0))
        m[k] = t
    return {w: m[tuple(sorted(w))] for w in d}


def contr(F, G, Ms):
    for ax in range(len(Ms)):
        H = {}
        for w, Q in G.items():
            for a in range(N):
                c = Ms[ax][a][w[ax]]
                if c: k = w[:ax]+(a,)+w[ax+1:]; H[k] = add(H.get(k, {}), Q, (c, 0))
        G = H
    R = {}
    for w, Q in G.items(): R = add(R, mul(F[w], Q))
    return R


def coef(n):
    c = [(1, 0), (0, 1), (-1, 0), (0, -1)][n % 4]; c = tuple(z*Fr(1, 2**n*factorial(n)) for z in c)
    return lambda L: {m: (a*c[0]-b*c[1], a*c[1]+b*c[0]) for m, (a, b) in L.items()}
e = lambda *k: {tuple(1 if i in k else 0 for i in range(4)): (Fr(1), Fr(0))}
nul = lambda P, Q: add(P, Q, (-1, 0)) == {}
Th, B = anti([1, 2, 0, 1, -1, 3]), anti([2, -1, 1, 0, 1, 1]); f, g, f3 = add(e(0, 1), e(2)), add(e(3, 0), e(1), (-1, 0)), add(e(0, 2), e(3))

# 1. Theorem 8.5, orders 0 to 4 in Theta
k1, k2 = Fr(3), Fr(-2); Wf, Wg = words(f, s(B, k1), 4), words(g, s(B, k2), 4); Sf, Sg = [symz(d) for d in Wf], [symz(d) for d in Wg]
BT = mm(B, Th); S2 = s(mm(BT, BT), k1*k2/16); T3 = s(mm(Th, S2), Fr(1, 3)); tr = lambda M: sum(M[i][i] for i in range(N))
c2 = tr(S2)/2; c4 = tr(mm(S2, S2))/12+c2**2/2; h = {0: mul(f, g)}
for n in range(1, 5): h[n] = coef(n)(contr(Sf[n], Sg[n], [Th]*n))
h13 = coef(1)(contr(Sf[1], Sg[1], [T3])); h24 = coef(2)(add(contr(Sf[2], Sg[2], [Th, T3]), contr(Sf[2], Sg[2], [T3, Th])))
rhs = {0: h[0], 1: h[1], 2: add(h[2], h[0], (c2, 0)), 3: add(add(h[3], h13), h[1], (c2, 0)), 4: add(add(add(h[4], h24), h[2], (c2, 0)), h[0], (c4, 0))}
check('Theorem 8.5: orders 0 to 4, for two matrices that do not commute',
      all(nul(h[0] if n == 0 else coef(n)(contr(Wf[n], Wg[n], [Th]*n)), rhs[n]) for n in range(5)))

# 2. Theorem 10.6(1), orders 0 to 3
Q = lambda M: sp.Matrix([[sp.Rational(z.numerator, z.denominator) for z in r] for r in M])
W0 = Q(anti([1, 1, 0, 2, 1, 3])); Wi = W0.inv(); G = Wi*Q(B); ep, u = sp.symbols('ep u')


def Tser(ta, tb, tc):
    A, M, C = [sp.sqrt(1+ep*u*z) for z in (ta, tb, tc)]; z = ep/((A+M)*(M+C)); om = (ta-tb)*(tb-tc)*u**2
    E = sp.expand(sp.series(-4*(z-om*z**3/3), ep, 0, 4).removeO()); out = {}
    for n in (1, 2, 3):
        Mx = sp.zeros(4)
        for (d,), co in sp.Poly(E.coeff(ep, n), u).terms(): Mx += co*G**d
        Mx = Mx*Wi; out[n] = [[Fr(int(sp.numer(Mx[i, j])), int(sp.denom(Mx[i, j]))) for j in range(4)] for i in range(4)]
    return out


def star(F, K, kf, kg, T):
    R = {}
    for i, P in F.items():
        for j, L in K.items():
            if i+j > 3: continue
            R[i+j] = add(R.get(i+j, {}), mul(P, L)); wP, wQ = words(P, s(B, kf), 3-i-j), words(L, s(B, kg), 3-i-j)
            for n in range(1, 4-i-j):
                for o in itertools.product((1, 2, 3), repeat=n):
                    if sum(o)+i+j <= 3: R[sum(o)+i+j] = add(R.get(sum(o)+i+j, {}), coef(n)(contr(wP[n], wQ[n], [T[q] for q in o])))
    return R
K1, K2, K3 = Fr(1), Fr(-2), Fr(3); d, c, b, a = 0, 3, 1, 2                 # the planes d, d+K3, d+K3+K2, d+K3+K2+K1
L = star(star({0: f}, {0: g}, K1, K2, Tser(a, b, c)), {0: f3}, K1+K2, K3, Tser(a, c, d))
R = star({0: f}, star({0: g}, {0: f3}, K2, K3, Tser(b, c, d)), K1, K2+K3, Tser(a, b, d))
check('Theorem 10.6(1): associativity up to order 3, for polynomials', all(nul(L[n], R[n]) for n in range(4)))

# 3. Theorem 9.11: eigenvalues of J for D = 1, and matrices that anticommute


def mu(T, k_B):
    M = T@k_B@T/4; return np.sort(np.abs(np.linalg.eigvals(np.block([[0*T, T/2], [T/2, M]])).imag))[::2]
e2 = np.array([[0, 1.], [-1, 0]]); th, k = 1.3, .9; sg = np.sqrt(1+(th*k/4)**2)
check('Theorem 9.11: eigenvalues of J for D = 1',
      np.allclose(mu(th*e2, k*e2), [th/2*(sg-th*k/4), th/2*(sg+th*k/4)]))
I4, L4 = np.kron(np.eye(2), e2), np.kron(e2, np.diag([1, -1.]))
check('Theorem 9.12: the two matrices anticommute', np.allclose(I4@L4+L4@I4, 0))

# 4. Theorem 9.12: common solutions with a nonzero charge, D = 2
xs = sp.symbols('x1:5'); t, bb = sp.symbols('theta b', positive=True); sig = sp.sqrt(1+(t*bb/4)**2); r2 = sum(x**2 for x in xs)
IT, LB = t*sp.Matrix(I4.astype(int).tolist()), bb*sp.Matrix(L4.astype(int).tolist())
Xb = lambda a, P: sp.diff(P, xs[a])-sp.I/2*sum(LB[a, c]*xs[c] for c in range(N))*P


def side(F, z):
    XF = [Xb(a, F) for a in range(N)]
    return r2/2*F+z*sp.I/2*sum(xs[a]*IT[a, b]*XF[b] for a in range(N) for b in range(N))-t**2/8*sum(Xb(b, XF[b]) for b in range(N))
for n in (0, 1, 2):
    F = sp.assoc_laguerre(n, 1, 2*sig*r2/t)*sp.exp(-sig*r2/t)
    check('Theorem 9.12(1): both equations, n = %d' % n,
          all(sp.simplify(sp.expand(sp.simplify(side(F, z)/F))-t*sig*(n+1)) == 0 for z in (1, -1)))
