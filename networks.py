import settings as cfg

import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.integrate import solve_ivp
from dataclasses import replace
from model import Params, shares
from output import plt, table, save, BLUE, RED
from graphs import graph, configuration


def endpoints(graphs, p, r_values, n, seed, label, level, T=cfg.NODE_TIME):
    A, B = graphs
    d1, d2 = (np.asarray(G.sum(axis=1)).ravel() for G in graphs)
    spec = eigsh(
        p.b1 * p.a0 * A + p.b2 * (1 - p.a0) * B,
        k=1,
        which="LA",
        return_eigenvectors=False,
        v0=np.ones(n),
        tol=1e-10,
    )[0]
    for r in r_values:
        mu = spec / r

        def rhs(t, y):
            a, b = shares(y.mean(), p)
            return (1 - y) * (p.b1 * a * (A @ y) + p.b2 * b * (B @ y)) - mu * y

        for initial in cfg.NODE_INITIAL:
            sol = solve_ivp(
                rhs,
                (0, T),
                np.full(n, initial),
                rtol=cfg.NODE_TOL[0],
                atol=cfg.NODE_TOL[1],
                t_eval=[T / 2, T],
                method="RK45",
            )
            if (
                not sol.success
                or not np.isfinite(sol.y).all()
                or sol.y.shape != (n, 2)
                or sol.y.min() < -1e-8
                or sol.y.max() > 1 + 1e-8
            ):
                raise RuntimeError("node integration failed")
            yield dict(
                graph=label,
                level=level,
                n=n,
                seed=seed,
                h=p.h,
                R_node=r,
                R_mean=(p.b1 * p.a0 * d1.mean() + p.b2 * (1 - p.a0) * d2.mean()) / mu,
                mu=mu,
                k1=d1.mean(),
                k2=d2.mean(),
                cv2=d2.std() / d2.mean(),
                init=initial,
                T=T,
                I_half=sol.y[:, 0].mean(),
                I_end=sol.y[:, 1].mean(),
                rhs_max=np.max(np.abs(rhs(T, sol.y[:, -1]))),
            )


def regular_time_check(graphs, p, n, seed):
    from model import g, gp, equilibria
    t1, t2 = cfg.REGULAR_TIMES
    ratio = cfg.REGULAR_RATIO
    if t2 != 2*t1:
        raise ValueError("endpoints samples at half and full time")
    par = replace(p, mu=p.B0/ratio)
    roots = equilibria(par)
    if len(roots) != 1 or gp(roots[0], par) >= 0:
        raise ArithmeticError("expected one stable positive equilibrium")
    for row in endpoints(graphs, p, [ratio], n, seed, "Regular", "Regular", T=t2):
        sol = solve_ivp(lambda t, x: x*(g(x, par)-par.mu), (0, t2), [row["init"]],
                        t_eval=[t1, t2], method="DOP853", rtol=1e-11, atol=1e-13, max_step=2.)
        if not sol.success or abs(row["mu"]-par.mu) > 1e-11:
            raise ArithmeticError("regular-network reduction")
        for t, node, scalar in zip((t1, t2), (row["I_half"], row["I_end"]), sol.y[0]):
            if abs(node-scalar) > 1e-6 or (t == t2 and abs(node-roots[0]) > 1e-6):
                raise ArithmeticError("M08 endpoint check")
            yield dict(n=n, seed=seed, R_node=ratio, mu=par.mu, init=row["init"],
                       t=t, I_node=node, I_scalar=scalar, abs_error=abs(node-scalar),
                       I_equilibrium=roots[0])


def run(e):
    rows = []
    extended = []
    branches = []
    folds = []
    levels = cfg.LEVELS[e]
    p = cfg.BASE[e]
    from output import log
    import time

    start = time.monotonic()
    count = 0
    total = len(levels) * len(cfg.SIZES[e]) * len(cfg.GRAPH_SEEDS)
    for level in levels:
        for n in cfg.SIZES[e]:
            for seed in cfg.GRAPH_SEEDS:
                rng = np.random.default_rng(seed)
                grp = (
                    (graph(n, p.k1, level, rng), graph(n, p.k2, level, rng))
                    if e == 5
                    else (
                        graph(n, p.k1, "Regular", rng),
                        configuration(n, p.k2, level, rng),
                    )
                )
                if e == 5 and level == "Regular":
                    extended.extend(regular_time_check(grp, p, n, seed))
                for h in ([p.h] if e == 5 else cfg.NODE_H):
                    rows.extend(
                        endpoints(
                            grp, replace(p, h=h), cfg.NODE_R, n, seed, str(level), level
                        )
                    )
                    if n == cfg.SIZES[e][0] and seed == cfg.GRAPH_SEEDS[0]:
                        from continuation import graph_branch

                        curve, refined = graph_branch(*grp, replace(p, h=h))
                        for i, value, res in curve:
                            branches.append(
                                dict(
                                    level=level,
                                    n=n,
                                    seed=seed,
                                    h=h,
                                    I=i,
                                    R_node=value,
                                    residual=res,
                                )
                            )
                        folds.append(
                            dict(
                                level=level,
                                n=n,
                                seed=seed,
                                h=h,
                                interior_minima=len(refined),
                                I_at_min=(
                                    min(refined, key=lambda v: v[1])[0]
                                    if refined
                                    else None
                                ),
                                R_at_min=(
                                    min(v[1] for v in refined) if refined else None
                                ),
                            )
                        )
                count += 1
                log(
                    f"Graph {count}/{total} ETA={(time.monotonic()-start)*(total-count)/count:.1f}s"
                )
    name = f"E{e:02}"
    if e == 5:
        table("E05_regular_time", extended)
    table(name, rows)
    table(name + "_branches", branches)
    table(name + "_minima", folds)
    plot_network(e, rows, levels, name)


def plot_network(e, rows, levels, name):
    if e == 5:
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), sharey=True)
        for ax, level in zip(axes, levels):
            for init, color in zip(cfg.NODE_INITIAL, (BLUE, RED)):
                for n, style in zip(cfg.SIZES[e], (":", "-")):
                    groups = [
                        [
                            a["I_end"]
                            for a in rows
                            if a["level"] == level
                            and a["n"] == n
                            and a["init"] == init
                            and a["R_node"] == r
                        ]
                        for r in cfg.NODE_R
                    ]
                    mean = np.mean(groups, axis=1)
                    ax.errorbar(
                        cfg.NODE_R,
                        mean,
                        yerr=np.maximum(
                            0,
                            [
                                mean - np.min(groups, axis=1),
                                np.max(groups, axis=1) - mean,
                            ],
                        ),
                        color=color,
                        ls=style,
                        marker=".",
                        capsize=2,
                    )
            ax.axvline(1, c=".55", lw=0.8)
            ax.set(xlabel="Node spectral ratio")
        axes[0].set_ylabel(f"Mean probability at t = {cfg.NODE_TIME}")
    else:
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8), sharey=True)
        for ax, h in zip(axes, cfg.NODE_H):
            for r, color in zip(cfg.NODE_R, (BLUE, RED, ".35", "#558740")):
                pairs = []
                for a, b in zip(rows[::2], rows[1::2]):
                    if a["h"] == h and a["R_node"] == r:
                        pairs.append((a["cv2"], b["I_end"] - a["I_end"]))
                x, y = np.array(pairs).T
                if r == cfg.NODE_R[-1]:
                    ax.scatter(
                        x, y, s=39, edgecolors=color, facecolors="none", label=str(r)
                    )
                else:
                    ax.scatter(x, y, s=10, color=color, label=str(r))
            ax.set(xlabel="Realised layer-2 degree CV")
        axes[0].set_ylabel("High minus low endpoint")
        axes[-1].legend(title="Spectral ratio", fontsize=9)
    save(name, fig)
