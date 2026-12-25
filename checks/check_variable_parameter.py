"""Theorem 10.1 up to order 3 and Theorem 10.2, with B = 1."""
import sympy as sp
from common import check

I, half, N = sp.I, sp.Rational(1, 2), 3
x, y, e, K1, K2, K3 = sp.symbols('x y e K1 K2 K3')
a, b, c, d = sp.symbols('a b c d', positive=True)

w = lambda u, v, z: 2/((u + v)*(v + z))
k1, k2, k3 = a**2 - b**2, b**2 - c**2, c**2 - d**2
v, w1, w2, v2 = w(a, b, c), w(a, c, d), w(a, b, d), w(b, c, d)
check('Theorem 10.1, step 3: equality of the three coefficients', all(sp.simplify(t) == 0 for t in (
    v - w2*(1 - half*v2*k3), w1*(1 - half*v*k2) - w2*(1 + half*v2*k2), w1*(1 + half*v*k1) - v2)))

X = lambda i, P, k: (sp.expand(sp.diff(P, x) - I*k/2*y*P) if i == 1 else sp.expand(sp.diff(P, y) + I*k/2*x*P))
truncate = lambda E: sum(sp.expand(E).coeff(e, n)*e**n for n in range(N + 1))


def theta(ka, kb, offset):
    """Series in e of the parameter (10.2); the square of the middle plane is 1/e + offset."""
    A, M, C = [sp.sqrt(1 + e*(offset + s)) for s in (ka, 0, -kb)]
    z = e/((A + M)*(M + C))
    return sp.expand(sp.series(4*(z - ka*kb*z**3/3), e, 0, N + 1).removeO())


def star(f, g, kf, kg, parameter):
    out, words, power = 0, [(1, f, g)], 1
    for n in range(N + 1):
        out += truncate(power*sum(s*u*z for s, u, z in words))/sp.factorial(n)
        power = truncate(power*I*parameter/2)
        words = [(s*t, X(i, u, kf), X(3 - i, z, kg)) for s, u, z in words for i, t in ((1, 1), (2, -1))]
    return truncate(out)


f1, f2, f3 = x + x*y, y + x**2, x*y + y
left = star(star(f1, f2, K1, K2, theta(K1, K2, K2 + K3)), f3, K1 + K2, K3, theta(K1 + K2, K3, K3))
right = star(f1, star(f2, f3, K2, K3, theta(K2, K3, K3)), K1, K2 + K3, theta(K1, K2 + K3, K2 + K3))
check('Theorem 10.1: associativity up to order 3, for polynomials', sp.expand(left - right) == 0)
left = star(star(f1, f2, K1, K2, e), f3, K1 + K2, K3, e)
right = star(f1, star(f2, f3, K2, K3, e), K1, K2 + K3, e)
check('With a constant parameter, the same functions do not associate', sp.expand(left - right) != 0)

r2, beta, tau = x**2 + y**2, a**2 - b**2, 4/(a + b)**2
Y = lambda i, P: sp.diff(P, x) - I*beta/2*y*P if i == 1 else sp.diff(P, y) + I*beta/2*x*P


def side(F, t, s):
    return r2/2*F + s*I*t/2*(x*Y(2, F) - y*Y(1, F)) - t**2/8*(Y(1, Y(1, F)) + Y(2, Y(2, F)))


ok = True
for n, m in ((0, 0), (0, 1), (1, -1), (2, 0)):
    F = (x + sp.sign(m)*I*y)**abs(m)*sp.assoc_laguerre(n, abs(m), 2*r2/tau)*sp.exp(-r2/tau)
    n_plus, n_minus = n + max(m, 0), n + max(-m, 0)
    ok &= sp.simplify(side(F, 2/(a*(a + b)), 1)/F - (n_minus + half)/a**2) == 0
    ok &= sp.simplify(side(F, 2/(b*(a + b)), -1)/F - (n_plus + half)/b**2) == 0
check('Theorem 10.2: common eigenfunctions, four examples', ok)
