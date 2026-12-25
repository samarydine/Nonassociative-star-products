"""Theorem 10.4: the product with four coordinates."""
import itertools
import sympy as sp
from common import check

I = sp.I; x, y, z, s, B = sp.symbols('x y z s B', positive=True); K1, K2, S = sp.symbols('K1 K2 S'); N = 3; D = sp.diff

# 1. Associativity for polynomials, series in theta_0 up to order 3
a2, b2, c2 = [1+S*d for d in ((K1+K2)*B/2, (K2-K1)*B/2, -(K1+K2)*B/2)]      # S = theta_0/s
A, M, C = map(sp.sqrt, (a2, b2, c2)); w = 1/((A+M)*(M+C)); om = K1*K2*B**2*S**2
th = sp.expand(sp.series(4*(w-om*w**3/3), S, 0, 3).removeO())               # theta_abc = S * th
X = lambda i, P: sp.expand(D(P, x)-B*y/2*D(P, z)) if i == 1 else sp.expand(D(P, y)+B*x/2*D(P, z))
kk = lambda P, n: sp.expand((-I)**n*D(P, z, n)) if n else P
net = lambda L: [(c, u, v) for c, u, v in L if u != 0 and v != 0]
PX = lambda L: net([(c*e, X(i, u), X(3-i, v)) for c, u, v in L for i, e in ((1, 1), (2, -1))])
SH = lambda L: net([t for c, u, v in L for t in ((c, D(u, z), D(v, s)), (-c, D(u, s), D(v, z)))])


def star(f, g):
    out = {n: 0 for n in range(N+1)}; L = [(sp.Integer(1), f, g)]
    for m in range(N+1):
        cur = L; out[m] += sum(c*u*v for c, u, v in cur)
        for n in range(1, N-m+1):
            cur = PX(cur); pol = sp.expand(th**n)
            for j in range(N-m-n+1):
                q = pol.coeff(S, j)
                if q == 0: continue
                for (p1, p2), co in sp.Poly(q, K1, K2).terms():
                    out[m+n+j] += (I/2)**n/sp.factorial(n)*co*s**(-n-j)*sum(c*kk(u, p1)*kk(v, p2) for c, u, v in cur)
        L = [(c*I*B/2/(m+1), u, v) for c, u, v in SH(L)]
    return {n: sp.expand(e) for n, e in out.items()}


def triple(f, g, h, left):
    T = {n: 0 for n in range(N+1)}
    for i, e in (star(f, g) if left else star(g, h)).items():
        if e != 0:
            for j, v in (star(e, h) if left else star(f, e)).items():
                if i+j <= N: T[i+j] += v
    return T
f, g, h = x*z+s*y, z**2+x*s, y*z+x**2


G, R = triple(f, g, h, True), triple(f, g, h, False)
check('Theorem 10.4(1): associativity up to order 3, for polynomials', all(sp.simplify(G[n]-R[n]) == 0 for n in range(N+1)))

# 2. Symmetrized product of two exponentials (step 4 of the proof), series in tau up to order 3
l1, l2, m1, m2, T, h1, h2 = sp.symbols('l1 l2 m1 m2 T h1 h2')
Y = lambda i, P, b: D(P, x)-I*b/2*y*P if i == 1 else D(P, y)+I*b/2*x*P


def symmetrized(P, b, word):
    L = list(itertools.permutations(word)); r = 0
    for p in L:
        q = P
        for i in reversed(p): q = Y(i, q, b)
        r += q
    return r/len(L)


F, K = sp.exp(I*(l1*x+l2*y)), sp.exp(I*(m1*x+m2*y)); lw = l1*m2-l2*m1; series = 0
for n in range(4):
    series += (I*T/2)**n/sp.factorial(n)*sum(
        sp.prod([1 if i == 1 else -1 for i in w])*symmetrized(F, h1, w)*symmetrized(K, h2, tuple(3-i for i in w))
        for w in itertools.product((1, 2), repeat=n))
ex = sp.exp(-I*T/2*(lw+h2/2*(l1*x+l2*y)-h1/2*(m1*x+m2*y)))
check('Theorem 10.4, step 4: product of two exponentials',
      sp.simplify(sp.expand(sp.simplify(series/(F*K)))-sp.expand(sp.series(ex, T, 0, 4).removeO())) == 0)

# 3. Step 5 of the proof: phase and factor
a, b, c, u1, u2 = sp.symbols('a b c u1 u2', positive=True); tau = 4/((a+b)*(b+c)); X1, X2 = 2*u1/(a+c), 2*u2/(a+c); n = lambda p, q: 2*sp.sqrt(p*q)/(p+q)
right = (l1+m1)*X1+(l2+m2)*X2-tau/2*(lw+(b**2-c**2)/2*(l1*X1+l2*X2)-(a**2-b**2)/2*(m1*X1+m2*X2))
left = 2*(l1*u1+l2*u2)/(a+b)+2*(m1*u1+m2*u2)/(b+c)-2*lw/((a+b)*(b+c))
check('Theorem 10.4, step 5: phase and factor', sp.simplify(left-right) == 0
      and sp.simplify(n(a, b)*n(b, c)/(n(a, c)*2*b*(a+c)/((a+b)*(b+c)))) == 1)
