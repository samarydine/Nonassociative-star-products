"""Smallest error in the two equations of the oscillator (Appendix A.1), for theta = 1 and n = m = 0.

The minimum is a local one: the search starts from the eigenfunction of the half-sum. The best constants and the
best function are computed alternately."""
import numpy as np


def smallest_error(gamma, size=80):
    s = np.sqrt(1 + gamma ** 2)
    j = np.arange(size)
    off = -j[1:].astype(float)
    r2 = (np.diag(2 * j + 1.0) + np.diag(off, 1) + np.diag(off, -1)) / (2 * s)
    S, A, one = np.diag(s * (2 * j + 1.0) / 2), -gamma * r2, np.eye(size)
    v = one[0]
    for _ in range(60):
        e, a = v @ S @ v, v @ A @ v
        w, U = np.linalg.eigh((S - e * one) @ (S - e * one) + (A - a * one) @ (A - a * one))
        v = U[:, 0]
    return np.sqrt(w[0]), gamma / s / 2


print("gamma   numerical minimum   eigenfunction of the half-sum")
for gamma in (.1, .5, 1.0, 2.0):
    print("%4.1f   %.4f              %.4f" % ((gamma,) + smallest_error(gamma)))
