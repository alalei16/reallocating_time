import settings as cfg

from dataclasses import replace
import numpy as np
from scipy.optimize import brentq
from model import Params, pair_rhs, integrate, jacobian, layer_flow, shares
from graphs import regular
from output import plt, table, save, BLUE, RED, GREEN


def steady(p):
    y = integrate(pair_rhs, [0.6] * 3, [0, 200], (p,))[-1]
    assert np.max(abs(pair_rhs(0, y, p))) < 1e-9
    return y


def threshold(p):

    def growth(mu):
        return max(np.linalg.eigvals(jacobian(replace(p, mu=mu))).real)

    return brentq(growth, 0.001, 5)


def e07():
    p = cfg.BASE[12]
    target = steady(p)[0]
    b2 = cfg.ALT_B2
    alt = replace(
        p, b2=b2, b1=(p.B0 - p.k2 * (1 - p.a0) * b2) / (p.k1 * p.a0), h=cfg.ALT_H
    )
    ic = brentq(lambda x: steady(replace(alt, ic=x))[0] - target, *cfg.MATCH_IC)
    rows = []
    sensitivity = []
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    for num, par, c in [(1, p, BLUE), (2, replace(alt, ic=ic), RED)]:
        y = steady(par)
        flow = layer_flow(y, par)
        post = replace(par, b1=par.b1 - cfg.INTERVENTION)
        t = np.linspace(*cfg.PAIR_GRID)
        traj = integrate(pair_rhs, y, t, (post,))
        axes[0].scatter([0, 1], y[1:], marker="o" if num == 1 else "s", color=c, s=43)
        for layer, value in enumerate(y[1:]):
            axes[0].annotate(
                f"{value:.3f}",
                (layer, value),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                color=c,
            )
        axes[1].plot(t, traj[:, 0], c=c, label=f"Set {num}")
        for reduction in cfg.REDUCTIONS:
            alternative = replace(par, b1=par.b1 - reduction)
            for ti, state in zip(
                [10, 30, 60], integrate(pair_rhs, y, [10, 30, 60], (alternative,))
            ):
                sensitivity.append(
                    dict(
                        set=num,
                        rate_reduction=reduction,
                        t=ti,
                        pre_I=y[0],
                        post_I=state[0],
                    )
                )
        mu_pa = threshold(par)
        for ti, yi in zip(t, traj):
            rows.append(
                dict(
                    set=num,
                    t=ti,
                    post_I=yi[0],
                    post_p1=yi[1],
                    post_p2=yi[2],
                    I0=y[0],
                    p10=y[1],
                    p20=y[2],
                    J10=flow[0],
                    J20=flow[1],
                    R_MF=par.B0 / par.mu,
                    mu=par.mu,
                    b1=par.b1,
                    b2=par.b2,
                    Ic=par.ic,
                    h=par.h,
                    mu_PA_critical=mu_pa,
                    pre_resid=max(abs(pair_rhs(0, y, par))),
                )
            )
    axes[0].set(
        xticks=[0, 1],
        xlim=(-0.45, 1.45),
        xticklabels=["Layer 1", "Layer 2"],
        ylabel="Conditional infection probability",
    )
    axes[0].margins(y=0.20)
    axes[1].legend(loc="upper right")
    axes[1].set(xlabel="Time after common rate reduction", ylabel="Prevalence")
    table("E07", rows)
    table("E07_sensitivity", sensitivity)
    save("E07_PA", fig)



def stochastic_check(p):
    times = np.arange(0, 31, 2)
    rows = []
    for n in cfg.BINARY_N:
        for graph_seed in cfg.BINARY_SEEDS:
            rg = np.random.default_rng(graph_seed)
            A = regular(n, p.k1, rg)
            B = regular(n, p.k2, rg)
            for dt in cfg.BINARY_DT:
                seed = cfg.BINARY_FACTOR * n + graph_seed + int(1000 * dt)
                rng = np.random.default_rng(seed)
                status = np.zeros((n, cfg.BINARY_REPS))
                for rep in range(cfg.BINARY_REPS):
                    status[rng.choice(n, int(0.1 * n), replace=False), rep] = 1.0
                for step in range(round(30 / dt) + 1):
                    mean = status.mean(axis=0)
                    if step % round(2 / dt) == 0:
                        for rep, val in enumerate(mean):
                            rows.append(
                                dict(
                                    n=n,
                                    graph_seed=graph_seed,
                                    seed=seed,
                                    rep=rep,
                                    dt=dt,
                                    t=round(step * dt),
                                    I=val,
                                )
                            )
                    if step == round(30 / dt):
                        break
                    a, b = shares(mean, p)
                    force = p.b1 * a * (A @ status) + p.b2 * b * (B @ status)
                    flip = np.where(
                        status == 0, -np.expm1(-dt * force), -np.expm1(-dt * p.mu)
                    )
                    if not np.isfinite(force).all() or force.min() < 0:
                        raise ArithmeticError("invalid hazard")
                    status = np.where(
                        rng.random(status.shape) < flip, 1 - status, status
                    )
    table("E10_binary", rows)
    return rows


def near_zero_check(p, critical_mu):
    rows = []
    dt = 0.05
    for n in cfg.BINARY_N:
        for graph_seed in cfg.BINARY_SEEDS:
            rg = np.random.default_rng(graph_seed)
            A = regular(n, p.k1, rg)
            B = regular(n, p.k2, rg)
            for ratio in cfg.SEED_RATIO:
                mu = critical_mu / ratio
                seed = cfg.NEAR_FACTOR * n + graph_seed + round(ratio * 100)
                rng = np.random.default_rng(seed)
                status = np.zeros((n, cfg.BINARY_REPS))
                status[
                    rng.integers(n, size=cfg.BINARY_REPS), np.arange(cfg.BINARY_REPS)
                ] = 1
                for step in range(801):
                    if step in [200, 400, 800]:
                        for rep, count in enumerate(status.sum(axis=0)):
                            rows.append(
                                dict(
                                    n=n,
                                    graph_seed=graph_seed,
                                    seed=seed,
                                    rep=rep,
                                    PA_ratio=ratio,
                                    mu=mu,
                                    t=step * dt,
                                    dt=dt,
                                    infected=int(count),
                                )
                            )
                    if step == 800:
                        break
                    a, b = shares(status.mean(axis=0), p)
                    force = p.b1 * a * (A @ status) + p.b2 * b * (B @ status)
                    probs = np.where(
                        status == 0, -np.expm1(-dt * force), -np.expm1(-dt * mu)
                    )
                    if not np.isfinite(force).all() or force.min() < 0:
                        raise ArithmeticError("invalid hazard")
                    status = np.where(
                        rng.random(status.shape) < probs, 1 - status, status
                    )
    table("E10_one_seed", rows)


def e10():
    p = cfg.BASE[10]
    t = np.linspace(*cfg.FLOW_GRID)
    y = integrate(pair_rhs, [0.001] * 3, t, (p,))
    j1, j2 = layer_flow(y, p)
    fig, axes = plt.subplots(1, 3, figsize=(11.7, 4))
    for j, c in [(1, BLUE), (2, RED)]:
        axes[0].plot(t, y[:, j], c=c, label=f"Layer {j}")
        axes[1].plot(t, [j1, j2][j - 1], c=c)
    axes[0].legend()
    axes[0].set(ylabel="Neighbour infection probability", xlabel="Time")
    axes[1].set(ylabel="Incidence per person-time", xlabel="Time")
    table(
        "E10",
        (
            dict(t=ti, I=i, p1=v1, p2=v2, J1=f1, J2=f2)
            for ti, (i, v1, v2), f1, f2 in zip(t, y, j1, j2)
        ),
    )
    mu_c = threshold(p)
    table("E10_threshold", [dict(mu_critical=mu_c, R_MF_at_PA_threshold=p.B0 / mu_c)])
    near_zero_check(p, mu_c)
    rows = stochastic_check(p)
    tt = np.arange(0, 31, 2)
    axes[2].plot(tt, integrate(pair_rhs, [0.1] * 3, tt, (p,))[:, 0], c=BLUE, label="PA")
    for n, c in zip(cfg.BINARY_N, (RED, GREEN)):
        samples = np.array(
            [
                [
                    v["I"]
                    for v in rows
                    if v["n"] == n and v["dt"] == 0.05 and v["t"] == ti
                ]
                for ti in tt
            ]
        )
        axes[2].plot(tt, samples.mean(axis=1), ".", ms=3, c=c, label=f"N={n}")
        axes[2].fill_between(
            tt,
            *np.quantile(samples, [0.1, 0.9], axis=1),
            color=c,
            facecolor="none",
            edgecolor=c,
            hatch="///" if c == RED else "...",
            linewidth=0.45,
        )
    axes[2].set(xlabel="Time", ylabel="Prevalence, initial 0.1")
    axes[2].legend(fontsize=9)
    save("E10", fig)
