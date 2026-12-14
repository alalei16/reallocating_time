import settings as cfg

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


from settings import Params


def response(i, p):
    x = np.maximum(i, 0) / p.ic
    if p.form == "Hill":
        return x**p.h / (1 + x**p.h)
    if p.form == "Exponential":
        return -np.expm1(-np.log(2) * x)
    if p.form == "Linear":
        return np.minimum(x / 2, 1)
    raise ValueError(p.form)


def shares(i, p):
    drop = (p.a0 - p.amin) * response(i, p)
    return p.a0 - drop, 1 - p.a0 + p.q * drop


def g(i, p):
    return (1 - i) * (p.B0 + p.M * (p.a0 - p.amin) * response(i, p))


def gp(i, p):
    x = np.asarray(i) / p.ic
    if p.form == "Hill":
        if p.h < 1 and np.ndim(x) == 0 and x == 0:
            return np.copysign(np.inf, p.M) if p.M != 0 else -p.B0
        slope = p.h * x ** (p.h - 1) / (p.ic * (1 + x**p.h) ** 2)
    elif p.form == "Exponential":
        slope = np.log(2) * np.exp(-np.log(2) * x) / p.ic
    else:
        slope = np.where(x < 2, 0.5 / p.ic, 0.0)
    return -p.B0 + p.M * (p.a0 - p.amin) * ((1 - i) * slope - response(i, p))


def turns(p):
    grid = np.unique(np.r_[np.geomspace(1e-14, 0.01, 200), np.linspace(0.01, 1, 1200)])
    v = gp(grid, p)
    roots = [
        brentq(lambda i: gp(i, p), a, b)
        for a, b in zip(grid[:-1][v[:-1] * v[1:] < 0], grid[1:][v[:-1] * v[1:] < 0])
    ]
    if p.form == "Linear" and 2 * p.ic < 1:
        roots = [z for z in roots if abs(z - 2 * p.ic) > 1e-8] + [2 * p.ic]
    return sorted(roots)


def equilibria(p):
    knots = [0.0, *turns(p), 1.0]
    roots = []
    for left, right in zip(knots, knots[1:]):
        lo, hi = g(left, p) - p.mu, g(right, p) - p.mu
        if left > 0 and abs(lo) < 1e-13:
            roots.append(left)
        elif lo * hi < 0:
            roots.append(brentq(lambda i: g(i, p) - p.mu, left, right, xtol=1e-14))
    if any(not 0 < z < 1 or abs(g(z, p) - p.mu) > 1e-10 for z in roots):
        raise ArithmeticError("equilibrium residual")
    return roots


def pair_rhs(t, y, p):
    i = y[0]
    prob = np.asarray(y[1:])
    rate = np.array(shares(i, p)) * [p.b1, p.b2]
    force = np.dot(rate * prob, [p.k1, p.k2])
    other_edges = force - rate * prob
    di = (1 - i) * force - p.mu * i
    dp = (
        (1 - 2 * prob) * other_edges
        - rate * prob
        + prob * force
        + p.mu * (i * (1 - prob) / (1 - i) - 2 * prob)
    )
    return np.r_[di, dp]


def jacobian(p):
    t1, t2 = np.array(shares(0, p)) * [p.b1, p.b2]
    c1, c2 = t1 * p.k1, t2 * p.k2
    return np.array(
        [
            [-p.mu, c1, c2],
            [p.mu, c1 - 2 * t1 - 2 * p.mu, c2],
            [p.mu, c1, c2 - 2 * t2 - 2 * p.mu],
        ]
    )


def integrate(rhs, y0, times, args=(), method="LSODA"):
    sol = solve_ivp(
        rhs,
        (0, times[-1]),
        y0,
        args=args,
        t_eval=times,
        method=method,
        rtol=cfg.ODE_TOL[0],
        atol=cfg.ODE_TOL[1],
    )
    if not sol.success or not np.isfinite(sol.y).all():
        raise RuntimeError(sol.message)
    if sol.y.shape[1] != len(times) or sol.y.min() < -1e-8 or sol.y.max() > 1 + 1e-8:
        raise ArithmeticError("invalid trajectory or incomplete integration")
    if rhs is pair_rhs:
        i = sol.y[0]
        e = (1 - i) * sol.y[1:]
        if (i >= 1).any() or (e > np.minimum(i, 1 - i) + 1e-8).any():
            raise ArithmeticError("edge count constraint")
    return sol.y.T


def layer_flow(y, p):
    i, p1, p2 = np.asarray(y).T
    a1, a2 = shares(i, p)
    return (1 - i) * p.k1 * p.b1 * a1 * p1, (1 - i) * p.k2 * p.b2 * a2 * p2
