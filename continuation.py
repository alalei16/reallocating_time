import settings as cfg

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse.linalg import eigsh
from model import shares


def graph_branch(A, B, p):

    def capacity(i):
        a, b = shares(i, p)
        return (p.b1 * a * A + p.b2 * b * B).tocsr()

    radius = eigsh(
        capacity(0),
        k=1,
        which="LA",
        return_eigenvectors=False,
        tol=1e-11,
        v0=np.ones(A.shape[0]),
    )[0]

    def solve(i):
        C = capacity(i)
        y = np.full(A.shape[0], i)
        for _ in range(2500):
            pressure = C @ y
            mu = brentq(
                lambda m: np.mean(pressure / (pressure + m)) - i,
                1e-15,
                1.001 * pressure.max() / i,
                xtol=1e-13,
            )
            target = pressure / (mu + pressure)
            if np.max(abs(target - y)) < 2e-9:
                res = np.max(abs((1 - y) * (C @ y) - mu * y))
                if not np.isfinite(res) or res > cfg.RESIDUAL_TOL:
                    raise RuntimeError("branch residual")
                return radius / mu, res
            y = (target + y) / 2
        raise RuntimeError("branch iteration failed")

    mesh = np.unique(np.r_[np.geomspace(0.0001, 0.04, 12), np.linspace(0.05, 0.70, 27)])
    values = [solve(i) for i in mesh]
    refined = []
    for j in range(1, len(mesh) - 1):
        if values[j][0] < min(values[j - 1][0], values[j + 1][0]):
            opt = minimize_scalar(
                lambda i: solve(i)[0],
                bounds=(mesh[j - 1], mesh[j + 1]),
                method="bounded",
            )
            if not opt.success:
                raise ArithmeticError(opt.message)
            refined.append((opt.x, *solve(opt.x)))
    return [(i, *v) for i, v in zip(mesh, values)], refined
