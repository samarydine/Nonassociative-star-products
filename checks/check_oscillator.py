"""Theorems 9.1 and 9.3, Propositions 9.2, 9.8 and 9.10, formula (9.22) and Theorem 11.1."""
import sympy as sp
from common import check

x, y, z = sp.symbols('x y z', real=True)
th, r, nu = sp.symbols('theta r nu', positive=True)
k, B, B2, ze = sp.symbols('k B B2 zeta', real=True)
I, D = sp.I, sp.diff
X = {1: lambda f: D(f, x) - B/2*y*D(f, z), 2: lambda f: D(f, y) + B/2*x*D(f, z)}
MOYAL = {1: lambda f: D(f, x), 2: lambda f: D(f, y)}


def star(f, g, top, X=X, t=th):
    words, out = [(1, f, g)], 0
    for n in range(top + 1):
        out += sum(c*u*v for c, u, v in words)*(I*t/2)**n/sp.factorial(n)
        words = [(c*s, sp.expand(X[a](u)), X[3 - a](v)) for c, u, v in words for a, s in ((1, 1), (2, -1))]
        words = [q for q in words if q[1] != 0 and q[2] != 0]
        if not words:
            break
    return out


H, wave = (x**2 + y**2)/2, sp.exp(I*k*z)
g = th*k*B/4
sigma = sp.sqrt(1 + g**2)
G = sp.Function('G')(x, y)
f = G*wave
square = lambda f: X[1](X[1](f)) + X[2](X[2](f))
strip = lambda e: sp.simplify(sp.expand(e/wave))
S = lambda f: H*f - th**2/8*square(f)
A = lambda f: I*th/2*(x*X[2](f) - y*X[1](f))
check('(8.2): the half-sum', strip((star(H, f, 4) + star(f, H, 4))/2 - S(f)) == 0)

ok, weights = True, True
s_z = sp.sqrt(1 + g**2 - 2*ze*g)
for n in range(3):
    for m in range(-2, 3):
        F = (x + I*y if m >= 0 else x - I*y)**abs(m)*wave
        F1 = F*sp.assoc_laguerre(n, abs(m), 4*sigma*H/th)*sp.exp(-2*sigma*H/th)
        ok &= sp.simplify(S(F1)/F1 - th/2*(sigma*(2*n + abs(m) + 1) + g*m)) == 0
        if n < 2:
            F2 = F*sp.assoc_laguerre(n, abs(m), 4*s_z*H/th)*sp.exp(-2*s_z*H/th)
            weights &= sp.simplify((S(F2) + ze*A(F2))/F2 - th/2*(s_z*(2*n + abs(m) + 1) + (g - ze)*m)) == 0
check('Theorem 9.1: eigenvalues, n < 3 and |m| < 3', ok)
check('Theorem 11.1: eigenvalues for the weights zeta, n < 2 and |m| < 3', weights)

for sign, name in ((1, 'left'), (-1, 'right')):
    t = sign*th/2
    Q, P = lambda f: x*f + I*t*X[2](f), lambda f: y*f - I*t*X[1](f)
    product = star(H, f, 4) if sign == 1 else star(f, H, 4)
    check('Proposition 9.2: %s product' % name, strip(Q(P(f)) - P(Q(f)) - I*sign*th*(1 - sign*g)*f) == 0
          and strip((Q(Q(f)) + P(P(f)))/2 - product) == 0)
check('(9.6): commutator of S and A', strip(S(A(f)) - A(S(f)) - th**2*g/2*(x*D(f, x) + y*D(f, y) + f)) == 0)

poly = (x**3 + 2*x*y**2 - y + 3*x*y + 1)*wave
ok = True
for a, b in ((x, y), (x**2, y**2), (x*y, x**2 + y)):
    ok &= strip(star(a, star(b, poly, 8), 8) - star(sp.expand(star(a, b, 6, MOYAL, th*(1 - g))), poly, 8)) == 0
    ok &= strip(star(star(poly, a, 8), b, 8) - star(poly, sp.expand(star(a, b, 6, MOYAL, th*(1 + g))), 8)) == 0
check('Theorem 9.3: formulas (9.7)', ok)
t1 = th/sigma
right_side = sigma/2*((sigma - g)*star(H, G, 4, MOYAL, t1) + (sigma + g)*star(G, H, 4, MOYAL, t1))
check('Theorem 9.3: formula (9.8)', sp.simplify(sp.expand(sp.expand(S(f)/wave) - right_side)) == 0)

ok = True
for s in (1, -1):                                                   # mu = s nu
    for n in range(3):
        F = r**nu*sp.assoc_laguerre(n, nu, 2*sigma*r**2/th)*sp.exp(-sigma*r**2/th)
        SF = r**2/2*F - th**2/8*(D(F, r, 2) + D(F, r)/r - (s*nu + k*B*r**2/2)**2/r**2*F)
        ok &= sp.simplify(sp.expand(sp.simplify((SF - th/2*(sigma*(2*n + nu + 1) + g*s*nu)*F)
                                                * sp.exp(sigma*r**2/th)*r**(-nu)))) == 0
check('Proposition 9.8: flux line, n < 3', ok)

H3, F = (x**2 + y**2 + z**2)/2, sp.Function('F')(x, y, z)
E = lambda f: x*D(f, x) + y*D(f, y)
expected = (H3*F - th**2/8*square(F) - th**2*B**2/32*(E(E(F)) - E(F) + 2*z*D(F, z)) + th**4*B**4/384*D(F, z, 2))
check('Proposition 9.10: half-sum for H with (x^3)^2', sp.expand((star(H3, F, 8) + star(F, H3, 8))/2 - expected) == 0)

u, v, w, th2 = *sp.symbols('u v w', real=True), sp.symbols('theta2', positive=True)
planes = [(th, lambda f: D(f, x) - B/2*y*D(f, w), lambda f: D(f, y) + B/2*x*D(f, w)),
          (th2, lambda f: D(f, u) - B2/2*v*D(f, w), lambda f: D(f, v) + B2/2*u*D(f, w))]
H4, F = (x**2 + y**2 + u**2 + v**2)/2, sp.Function('G')(x, y, u, v)*sp.exp(I*k*w)
words, half = [(1, H4, F)], 0
for n in range(3):
    if n % 2 == 0:
        half += (I/2)**n/sp.factorial(n)*sum(c*p*q for c, p, q in words)
    words = [(c*t*s, sp.expand(P(p)), Q(q)) for c, p, q in words for t, P1, P2 in planes
             for P, Q, s in ((P1, P2, 1), (P2, P1, -1))]
separate = H4*F - sum(t**2/8*(P(P(F)) + Q(Q(F))) for t, P, Q in planes)
check('(9.22): the half-sums of two separate planes add', sp.simplify(sp.expand((half - separate)/sp.exp(I*k*w))) == 0)
