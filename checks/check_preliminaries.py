"""Theorem 2.1, formula (2.7), and the calculations of Propositions 3.6, 3.7 and 6.4."""
import numpy as np
import sympy as sp
from common import check

x, y, th, nu = sp.symbols('x y theta nu', real=True)
I, D = sp.I, sp.diff
H = (x**2 + y**2)/2


def star(X, f, g, order):
    out, words = f*g, [(sp.Integer(1), f, g)]
    for n in range(1, order + 1):
        words = [(s*c, X[a](u), X[1 - a](v)) for c, u, v in words for a, s in ((0, 1), (1, -1))]
        out += (I*th/2)**n/sp.factorial(n)*sum(c*u*v for c, u, v in words)
    return sp.expand(out)


field = lambda e: lambda F: e[0]*D(F, x) + e[1]*D(F, y)
X = [field((1 + y**2, x*y)), field((x**2, 2 + x*y))]
f, g, h = x**2 + y*x, x*y**2 + y, x**3 - y
C = lambda F: X[0](X[1](F)) - X[1](X[0](F))
bracket = lambda F, G: X[0](F)*X[1](G) - X[1](F)*X[0](G)
A = sp.expand(star(X, star(X, f, g, 2), h, 2) - star(X, f, star(X, g, h, 2), 2))
check('Theorem 2.1: first term of the associator, for polynomial fields',
      A.coeff(th, 1) == 0 and sp.expand(A.coeff(th, 2) + bracket(f, h)*C(g)/8) == 0)

lap = lambda G: D(G, x, 2) + D(G, y, 2)
dphi = lambda G: x*D(G, y) - y*D(G, x)
ok = True
for n in range(3):
    for m in range(-2, 3):
        a = abs(m)
        F = (x + I*y if m >= 0 else x - I*y)**a*sp.assoc_laguerre(n, a, 4*H/th)*sp.exp(-2*H/th)
        for sign, level in ((1, n + sp.Rational(a - m, 2)), (-1, n + sp.Rational(a + m, 2))):
            value = sp.simplify((H*F - th**2/8*lap(F) + sign*I*th/2*dphi(F))/F)
            ok &= sp.simplify(value - th*(level + sp.Rational(1, 2))) == 0
check('(2.7): levels of the usual oscillator, n < 3 and |m| < 3', ok)

# Proposition 3.6(2): the bracket and the example in dimension 4
z = sp.symbols('x1:5', real=True)
a4 = 1 + z[0]**2*z[2]**2
br4 = lambda F, G: D(F, z[0])*D(G, z[1]) - D(F, z[1])*D(G, z[0]) + a4*(D(F, z[2])*D(G, z[3]) - D(F, z[3])*D(G, z[2]))
jac = br4(z[1], br4(z[2], z[3])) + br4(z[2], br4(z[3], z[1])) + br4(z[3], br4(z[1], z[2]))
check('Proposition 3.6(2): the Jacobi identity fails', sp.expand(jac + D(a4, z[0])) == 0 and sp.expand(jac) != 0)

# Proposition 3.7: coefficients of [P12, P13] and the anticommuting matrices
rng = np.random.default_rng(0)
anti = lambda n: (lambda M: M - M.T)(rng.normal(size=(n, n)))
defect = lambda M, T: np.linalg.norm(M - T*np.sum(M*T)/np.sum(T*T))/np.linalg.norm(M)
result = []
for dim in (2, 4, 6):
    T, B = anti(dim), anti(dim)
    N = np.einsum('ac,be,ab->ce', T, T, B)
    result.append((np.allclose(N, -T@B@T), defect(N, T)))
check('Proposition 3.7(1,2): closed relations for D = 1, not for random matrices with D = 2, 3',
      all(r[0] for r in result) and result[0][1] < 1e-12 and min(result[1][1], result[2][1]) > 1e-3)
qi = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]])
qj = np.array([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]])
check('Proposition 3.7(3): anticommuting matrices for D = 2', not (qi@qj + qj@qi).any() and not (qi + qi.T).any()
      and not (qj + qj.T).any())

# Proposition 6.4: S, A and [S, A] at first order in nu
F = sp.Function('F')(x, y)
XL = [field((1, -nu*y)), field((0, 1 + nu*x))]
first = lambda e: (lambda q: q.coeff(nu, 0) + nu*q.coeff(nu, 1))(sp.expand(e))
left = star(XL, H, F, 4)
right = left.subs(th, -th)
S = lambda G: H*G - th**2/8*lap(G) - nu*th**2/4*x*lap(G)
As = lambda G: I*th/2*(1 + nu*x)*dphi(G)
check('Proposition 6.4: S and A at first order', sp.expand(first((left + right)/2) - S(F)) == 0
      and sp.expand(first((left - right)/2) - As(F)) == 0)
check('Proposition 6.4: commutator [S, A] at first order',
      sp.expand(first(S(As(F)) - As(S(F))) + I*nu*th**3/8*(D(dphi(F), x) + y*lap(F))) == 0)
