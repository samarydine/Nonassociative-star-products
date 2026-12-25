"""Proposition 7.1, Theorem 7.2 up to order theta^5, formula (7.11) and Theorem 7.7(1) up to order theta^3."""
import os
import sys
import numpy as np
import sympy as sp
from common import check
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from hyperbolic import energies                                     # noqa: E402

x, y = sp.symbols('x y', real=True)
ka = sp.symbols('kappa', positive=True)
I, D, co = sp.I, sp.diff, (x, y)
r2 = x**2 + y**2
w, rho, H = sp.sqrt(1 + ka*r2/4), 1 + ka*r2/2, r2/2
X = lambda a, f: (rho*D(f, co[a]) - ka/4*co[a]*(x*D(f, x) + y*D(f, y)))/w
dphi = lambda f: x*D(f, y) - y*D(f, x)
F = sp.Function('F')(x, y)
check('Proposition 7.1: commutator', sp.simplify(X(0, X(1, F)) - X(1, X(0, F)) - ka*dphi(F)) == 0)
check('Proposition 7.1: second derivatives of H',
      all(sp.simplify(X(a, X(b, H)) - (rho if a == b else 0)) == 0 for a in (0, 1) for b in (0, 1)))

f = x**3*y + x*y + x
square = lambda g: X(0, X(0, g)) + X(1, X(1, g))
powers = [f]
for j in range(2):
    powers.append(sp.simplify(square(powers[-1])))
point, words, ok = {x: sp.Rational(3, 5), y: sp.Rational(-4, 7), ka: sp.Rational(1, 3)}, [(1, H, f)], True
for n in range(1, 6):
    words = [(c*s, sp.together(X(a, u)), X(1 - a, v)) for c, u, v in words for a, s in ((0, 1), (1, -1))]
    series = sum(c*u*v for c, u, v in words)/sp.factorial(n)*(I/2)**n
    j = n//2
    closed = (-ka)**j*sp.Rational(1, 2)**n/sp.factorial(n)*(rho*powers[j]/ka if n % 2 == 0 else I*rho*dphi(powers[j]))
    ok &= abs(sp.N((series - closed).subs(point), 30)) < 1e-20
check('Theorem 7.2: product by H up to order theta^5, at one point', ok)

ok = True
for m in (0, 1, 2):
    M = 2*np.arange(3) + m + 1
    slope = (energies(1e-3, m, size=60, length=.7)[:3] - M/2)/1e-3
    ok &= np.abs(slope - (M*M/4 + 5*m*m/12 + 1/12)/4).max() < 2e-2
check('(7.11): first correction, compared with the numerical eigenvalues', ok)

# Theorem 7.7(1) in dimension 4, at one point
z = sp.symbols('x1:5')
N, rh = 4, sp.sqrt(1 + sum(t**2 for t in z))
Y = lambda a, P: rh*D(P, z[a])
partner, sign = (1, 0, 3, 2), (1, -1, 1, -1)
P0, at = z[0]**2*z[2] + z[1]*z[3]**2, dict(zip(z, (.3, -.7, .5, .2)))
lap = lambda P: sum(Y(a, Y(a, P)) for a in range(N))
rot = lambda P: sum(sign[a]*z[a]*D(P, z[partner[a]]) for a in range(N))


def derivatives(P, n):
    out = {(): P}
    for _ in range(n):
        out = {(a,) + w_: Y(a, Q) for w_, Q in out.items() for a in range(N)}
    return out


for n, expected in ((1, rh*rot(P0)), (2, rh*lap(P0)), (3, rh*rot(lap(P0)))):
    A, B = derivatives(rh, n), derivatives(P0, n)
    value = sum(A[u].subs(at)*int(np.prod([sign[i] for i in u]))*B[tuple(partner[i] for i in u)].subs(at) for u in A)
    check('Theorem 7.7(1): dimension 4, order theta^%d, at one point' % n, abs(value - expected.subs(at)) < 1e-9)
