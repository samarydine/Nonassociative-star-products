"""Theorem 11.2: integrals of products of opposite charges, up to order theta^5 (a few minutes)."""
import sympy as sp
from common import check

x, y, t, beta = sp.symbols('x y t beta')                            # t = theta, beta = kB
I, N = sp.I, 5


def X(i, P, b):
    """Action of X_i on P(x, y) exp(-r^2/2), for the charge b/B."""
    return (sp.expand(sp.diff(P, x) - x*P - I*b/2*y*P) if i == 1 else sp.expand(sp.diff(P, y) - y*P + I*b/2*x*P))


def mean(P):
    """Integral of P exp(-r^2), divided by pi."""
    s = 0
    for (i, j), c in sp.Poly(P, x, y).terms():
        if i % 2 == 0 and j % 2 == 0:
            s += c*sp.gamma(sp.Rational(i + 1, 2))*sp.gamma(sp.Rational(j + 1, 2))
    return sp.expand(s/sp.pi)


def integral(F, G, b1, b2, weight):
    words, total = [(1, F, G)], 0
    for n in range(N + 1):
        total += (I*t/2)**n/sp.factorial(n)*sum(s*mean(sp.expand(weight*u*v)) for s, u, v in words)
        words = [(s*e, X(i, u, b1), X(3 - i, v, b2)) for s, u, v in words for i, e in ((1, 1), (2, -1))]
    return sp.expand(total)


series = lambda e: sp.series(e, t, 0, N + 1).removeO()
g = t*beta/4
H, F, Gb = (x**2 + y**2)/2, x + I*y + x**2, x - I*y + x**2
lap = lambda P: sp.expand(X(1, X(1, P, 0), 0) + X(2, X(2, P, 0), 0))
dphi = lambda P: sp.expand(x*sp.diff(P, y) - y*sp.diff(P, x))
tau, against = t*sp.tanh(g)/g, lambda P: mean(sp.expand(Gb*P))
for s, (a, b, b1, b2) in ((1, (Gb, F, -beta, beta)), (-1, (F, Gb, beta, -beta))):
    name = '+' if s > 0 else '-'
    check('Theorem 11.2(1): factor exp(%s2 gamma)' % name,
          sp.expand(integral(a, b, b1, b2, 1) - series(sp.exp(2*s*g)*against(F))) == 0)
    right = sp.exp(4*s*g)*sp.cosh(g)**2*(against(H*F) - tau**2/8*against(lap(F)) - s*I*tau/2*against(dphi(F)))
    check('Theorem 11.2(2): operator K_%s' % name, sp.simplify(sp.expand(integral(a, b, b1, b2, H) - series(right))) == 0)
