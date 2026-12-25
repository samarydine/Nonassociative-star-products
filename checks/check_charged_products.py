"""Theorem 8.2 up to order theta^6, formula (8.12), Proposition 8.4 and Proposition 9.4."""
import sympy as sp
from common import check

x, y, z, t, B, k1, k2, k3 = sp.symbols('x y z t B k1 k2 k3')        # t = theta
D, I = sp.diff, sp.I


def X(a, F, k):
    return sp.expand(D(F, x) - I*k*B/2*y*F) if a == 1 else sp.expand(D(F, y) + I*k*B/2*x*F)


def truncate(e, N):
    e = sp.expand(e)
    return sum(e.coeff(t, i)*t**i for i in range(N + 1))


def star(F, G, k, l, N):
    """Product of F exp(ikz) and G exp(ilz), without the exponential, up to order theta^N."""
    words, r = [(1, F, G)], 0
    for n in range(N + 1):
        r += sum(c*u*v for c, u, v in words)*(I*t/2)**n/sp.factorial(n)
        words = [(c*s, X(i, u, k), X(3 - i, v, l)) for c, u, v in words for i, s in ((1, 1), (2, -1))]
        words = [q for q in words if q[1] != 0 and q[2] != 0]
    return truncate(r, N)


def symmetrized(F, k, n):
    """Mean over the permutations of the words with j letters X_1 and n - j letters X_2."""
    L = {0: F}
    for _ in range(n):
        M = {}
        for j, u in L.items():
            M[j + 1] = M.get(j + 1, 0) + X(1, u, k)
            M[j] = M.get(j, 0) + X(2, u, k)
        L = M
    return {j: sp.expand(u/sp.binomial(n, j)) for j, u in L.items()}


def closed_formula(F, G, k, l, N):
    s, w = sp.symbols('s'), t**2*B**2*k*l/16                        # w = gamma_12^2
    even = lambda e: sum(sp.series(e, s, 0, N + 2).removeO().coeff(s, 2*i)*w**i for i in range(N//2 + 1))
    factor, tau, r = even(1/sp.cos(s)**2), t*even(sp.tan(s)/s), 0
    for n in range(N + 1):
        a, b = symmetrized(F, k, n), symmetrized(G, l, n)
        r += (I*tau/2)**n/sp.factorial(n)*sum(sp.binomial(n, j)*(-1)**(n - j)*a[j]*b[n - j] for j in range(n + 1))
    return truncate(factor*r, N)


F, G, K = x + 2*x*y, y**2 + x, 1 + y
check('Theorem 8.2: orders 0 to 6', sp.expand(star(F, G, k1, k2, 6) - closed_formula(F, G, k1, k2, 6)) == 0)
defect = star(star(F, G, k1, k2, 2), K, k1 + k2, k3, 2) - star(F, star(G, K, k2, k3, 2), k1, k2 + k3, 2)
br = lambda f, g, k, l: sp.expand(X(1, f, k)*X(2, g, l) - X(2, f, k)*X(1, g, l))
expected = I*t**2*B/8*(k3*br(F, G, k1, k2)*K + k1*F*br(G, K, k2, k3) - 2*k2*br(F, K, k1, k3)*G)
check('(8.12): associator at the lowest order', sp.expand(defect - expected) == 0)

Z = {1: lambda f: D(f, x) - B/2*y*D(f, z), 2: lambda f: D(f, y) + B/2*x*D(f, z)}


def star3(f, g, N=6):
    words, r = [(1, f, g)], 0
    for n in range(N + 1):
        r += sum(c*u*v for c, u, v in words)*(I*t/2)**n/sp.factorial(n)
        words = [(c*s, sp.expand(Z[a](u)), sp.expand(Z[3 - a](v))) for c, u, v in words for a, s in ((1, 1), (2, -1))]
        words = [q for q in words if q[1] != 0 and q[2] != 0]
    return sp.expand(r)


com = lambda f, g: sp.expand(star3(f, g) - star3(g, f))
check('Proposition 8.4: commutators of the coordinates', com(x, y) == I*t and com(x, z) == sp.expand(I*t*B*x/2)
      and com(y, z) == sp.expand(I*t*B*y/2))
check('Proposition 8.4: Jacobi sum and associator',
      sp.expand(com(x, com(y, z)) + com(y, com(z, x)) + com(z, com(x, y)) + t**2*B) == 0
      and sp.expand(star3(star3(x, z), y) - star3(x, star3(z, y)) + t**2*B/4) == 0)


def S(a, f):
    """Half-sum of the products of f, of charge k1, by the function a of the plane."""
    words, r = [(1, a, f)], 0
    for n in range(5):
        if n % 2 == 0:
            r += sum(c*u*v for c, u, v in words)*(I*t/2)**n/sp.factorial(n)
        words = [(c*s, X(i, u, 0), X(3 - i, v, k1)) for c, u, v in words for i, s in ((1, 1), (2, -1))]
        words = [q for q in words if q[1] != 0]
    return sp.expand(r)


H, f = (x**2 + y**2)/2, x**2*y + x + 1
H2 = sp.expand(H**2 - t**2/4)
A = lambda f: sp.expand(I*t/2*(x*D(f, y) - y*D(f, x) + I*k1*B/2*(x**2 + y**2)*f))
E = lambda f: x*D(f, x) + y*D(f, y) + f
check('Proposition 9.4: defect of the identity (3.5)',
      sp.expand(S(H, S(H2, f)) - S(H2, S(H, f)) - t**2*(t*k1*B/4)/2*(E(A(f)) + A(E(f)))) == 0)
