import settings as cfg

from dataclasses import replace
import numpy as np
from scipy.optimize import minimize_scalar, brentq, root
from model import Params, g, gp, turns, equilibria, shares, integrate
from output import plt, save, table, BLUE, RED, GREEN


def mu_curve(ax, p, name, limits):
    vals = np.unique(np.r_[np.linspace(0.000001, 0.85, cfg.BRANCH_POINTS), turns(p)])
    R = p.B0 / g(vals, p)
    slope = gp(vals, p)
    for stable, color, style in [(True, BLUE, "-"), (False, RED, "--")]:
        ax.plot(R, np.where((slope < 0) == stable, vals, np.nan), color=color, ls=style)
    for point in turns(p):
        ax.scatter(p.B0 / g(point, p), point, c="black", s=15, zorder=4)
    ax.plot([limits[0], 1], [0, 0], color=BLUE)
    ax.plot([1, limits[1]], [0, 0], color=RED, ls="--")
    ax.set(
        xlim=limits,
        ylim=(-0.015, 0.65),
        xlabel="Mean-field reproduction number",
        ylabel="Equilibrium prevalence",
    )
    table(
        name + "_branches",
        (
            dict(I=i, R0=r, mu=g(i, p), eigenvalue=i * v)
            for i, r, v in zip(vals, R, slope)
        ),
    )
    table(name + "_folds", (dict(I=i, g=g(i, p), R0=p.B0 / g(i, p)) for i in turns(p)))


def e01():
    p = cfg.BASE[1]
    fig, grid = plt.subplots(2, 2, figsize=(9.4, 7.2))
    axes = grid[0]
    mu_curve(axes[0], p, "E01", (0.74, 1.3))
    rows = []
    for a in cfg.SHARES:
        qs = np.linspace(0, 1, cfg.Q_COUNT)
        widths = []
        for q in qs:
            par = replace(p, a0=a, q=q)
            candidates = [0, *turns(par)]
            peak = max(candidates, key=lambda i: g(i, par))
            width = 1 - par.B0 / g(peak, par)
            widths.append(width)
            rows.append(
                dict(a0=a, q=q, M=par.M, I_peak=peak, R_lower=1 - width, width=width)
            )
        axes[1].plot(qs, widths, label=f"{a:g}")
    axes[1].set(
        xlabel="Fraction reallocated, q",
        ylabel="Subthreshold window width",
        yscale="symlog",
        ylim=(-1e-6, 0.3),
    )
    axes[1].set_yscale("symlog", linthresh=0.0001)
    axes[1].legend(title="Baseline share", fontsize=9)
    table("E01_sensitivity", rows)
    rows = []
    for a in cfg.SHARES[:-1]:
        for ratio in cfg.RATE_RATIOS:
            for q in cfg.RATE_Q:
                for ic in cfg.RATE_IC:
                    par = replace(
                        p,
                        b2=cfg.HAZARD_SCALE,
                        b1=cfg.HAZARD_SCALE * ratio,
                        a0=a,
                        q=q,
                        ic=ic,
                    )
                    peak = max([0, *turns(par)], key=lambda i: g(i, par))
                    rows.append(
                        dict(
                            a0=a,
                            b1=par.b1,
                            b2=par.b2,
                            k1=par.k1,
                            k2=par.k2,
                            ratio=ratio,
                            q=q,
                            Ic=ic,
                            M=par.M,
                            I_fold_or_zero=peak,
                            R_lower=par.B0 / g(peak, par),
                        )
                    )
    table("E01_rate_scenarios", rows)
    sigmoidal = []
    for a in cfg.SHARES:
        for q in cfg.SIG_Q:
            par = replace(cfg.BASE[4], a0=a, q=q)
            extrema = turns(par)
            peak = max([0, *extrema], key=lambda i: g(i, par))
            sigmoidal.append(
                dict(
                    a0=a,
                    q=q,
                    h=par.h,
                    Ic=par.ic,
                    B0=par.B0,
                    M=par.M,
                    turns=len(extrema),
                    I_peak=peak,
                    width=1 - par.B0 / g(peak, par),
                )
            )
    table("E01_sigmoidal", sigmoidal)
    from transfer import compare_transfer
    compare_transfer(p, grid)
    save("E01", fig)


def critical_delta(h):
    p = replace(cfg.BASE[2], h=h)
    if h < 1:
        return 0.0
    if h == 1:
        gain = (p.a0 - p.amin) / p.ic
    else:

        def gain_at(i):
            return (p.a0 - p.amin) * (1 - i) * i ** (h - 1) / (p.ic**h + i**h)

        sol = minimize_scalar(
            lambda i: -gain_at(i),
            bounds=(0, 1),
            method="bounded",
            options={"xatol": 1e-14},
        )
        if not sol.success:
            raise ArithmeticError(sol.message)
        gain = -sol.fun
    return p.b2 * p.k2 / (p.a0 + gain)


def e02():
    hs = np.linspace(*cfg.H_GRID)
    d = np.array([critical_delta(h) for h in hs])
    peak = minimize_scalar(
        lambda h: -critical_delta(h), bounds=(1.01, 4), method="bounded"
    )
    fig, ax = plt.subplots(figsize=cfg.SINGLE_SIZE)
    if not peak.success:
        raise ArithmeticError(peak.message)
    ax.fill_between([0.2, 1], [0, 0], [0.72, 0.72], color="#d4e6dc")
    ax.fill_between(
        hs, d, 0.72, color="#d4e6dc", label="Subthreshold coexistence possible"
    )
    ax.plot(hs, d, c=BLUE)
    ax.plot([0.2, 1], [0, 0], c=BLUE)
    ax.scatter(1, 0, facecolors="white", edgecolors=BLUE, zorder=3)
    ax.scatter([1, peak.x], [d[0], -peak.fun], c=BLUE, s=15)
    ax.set(
        xlim=(0.2, 5),
        ylim=(-0.025, 0.72),
        xlabel="Hill exponent",
        ylabel="Capacity difference",
    )
    ax.legend(fontsize=8)
    table(
        "E02",
        (
            dict(h=h, critical_delta=critical_delta(h))
            for h in np.r_[0.2, 0.5, 0.99, hs, peak.x]
        ),
    )
    save("E02", fig)


def e03():
    p = cfg.BASE[3]
    roots = equilibria(p)
    times = np.linspace(*cfg.BASIN_GRID)
    fig, ax = plt.subplots(figsize=cfg.SINGLE_SIZE)
    rows = []
    for y0 in [0.02, 0.08, roots[0] - 0.002, roots[0] + 0.002, 0.18, 0.35, 0.5]:
        y = integrate(lambda t, y: y * (g(y, p) - p.mu), [y0], times)[:, 0]
        rows.extend(dict(init=y0, t=t, I=i) for t, i in zip(times, y))
        ax.plot(times, y, c=BLUE if y0 < roots[0] else RED, lw=1)
    ax.axhline(roots[0], color=".4", ls="--", label="Unstable equilibrium")
    ax.set(xlabel="Time", ylabel="Prevalence")
    ax.legend()
    table("E03", rows)
    table(
        "E03_roots",
        [dict(I=i, residual=g(i, p) - p.mu, lambda_I=i * gp(i, p)) for i in roots],
    )
    save("E03", fig)


def e04():
    p = cfg.BASE[4]
    fig = plt.figure()
    fig.set_size_inches(9.2, 3.9)
    ax, inset = fig.subplots(1, 2)
    mu_curve(ax, p, "E04", (0.8, 1.12))
    i = np.linspace(0.000001, 0.065, 400)
    rr = p.B0 / g(i, p)
    for mask, c, style in [(gp(i, p) < 0, BLUE, "-"), (gp(i, p) > 0, RED, "--")]:
        inset.plot(rr, np.where(mask, i, np.nan), color=c, ls=style)
    inset.set(xlim=(0.999, 1.009), ylim=(0, 0.029))
    upper = turns(p)[0]
    inset.scatter(p.B0 / g(upper, p), upper, c="black", s=15, zorder=4)
    inset.set(xlabel="Mean-field reproduction number", ylabel="Low endemic branch")
    inset.tick_params(labelsize=8)
    save("E04", fig)


def e08():
    p = cfg.BASE[8]
    base = max(equilibria(p))
    a, b = shares(base, p)
    rows = []
    for ratio in np.linspace(*cfg.RETAINED_GRID):
        par = replace(p, b1=p.b1 * ratio)
        fixed_beta = par.b1 * p.k1 * a + par.b2 * p.k2 * b
        fixed = integrate(
            lambda t, y: y * ((1 - y) * fixed_beta - par.mu),
            [base],
            [0, cfg.MATCH_TIME],
        )[-1, 0]
        assert abs(fixed - max(0, 1 - p.mu / fixed_beta)) < 1e-9
        adapt = integrate(
            lambda t, y: y * (g(y, par) - par.mu), [base], [0, cfg.MATCH_TIME]
        )[-1, 0]
        aa, bb = shares(adapt, par)
        rows.append(
            dict(
                retained=ratio,
                I_adaptive=adapt,
                I_fixed=fixed,
                a1=aa,
                a1_fixed=a,
                J1=(1 - adapt) * adapt * par.b1 * par.k1 * aa,
                J2=(1 - adapt) * adapt * par.b2 * par.k2 * bb,
            )
        )
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    for key, c, ls in [("I_adaptive", BLUE, "-"), ("I_fixed", RED, "--")]:
        axes[0].plot(
            [r["retained"] for r in rows],
            [r[key] for r in rows],
            label=key[2:],
            color=c,
            ls=ls,
        )
    axes[1].plot(
        [r["retained"] for r in rows],
        [r["I_adaptive"] - r["I_fixed"] for r in rows],
        c=GREEN,
    )
    for ax in axes:
        ax.set_xlabel("Fraction of layer-1 rate retained")
        ax.axvspan(0, p.b2 / p.b1, color=".945", zorder=-1)
    axes[0].set_ylabel(f"Prevalence at t = {cfg.MATCH_TIME}")
    axes[1].set_ylabel("Adaptive minus fixed")
    axes[0].legend()
    table("E08", rows)
    save("E08", fig)


def rate_at(i, p):
    a, b = shares(i, p)
    return (p.mu / (1 - i) - p.k2 * p.b2 * b) / (p.k1 * a)


def e09():
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.2), sharex=True, sharey=True)
    rows = []
    for row, ic in enumerate(cfg.SHAPE_IC):
        for col, form in enumerate(cfg.FORMS):
            p = replace(cfg.BASE[9], ic=ic, form=form)
            i = np.unique(np.r_[np.linspace(0.000001, 0.75, cfg.SHAPE_POINTS), 2 * ic])
            b1 = rate_at(i, p)
            r = (b1 * p.k1 * p.a0 + p.k2 * p.b2 * (1 - p.a0)) / p.mu
            stable = gp(i, replace(p, b1=b1)) < 0
            ax = axes[row, col]
            for mask, c, ls in [(stable, BLUE, "-"), (~stable, RED, "--")]:
                ax.plot(r, np.where(mask & (b1 > p.b2), i, np.nan), color=c, ls=ls)
            rmin = (p.b2 * p.k1 * p.a0 + p.k2 * p.b2 * (1 - p.a0)) / p.mu
            ax.plot([rmin, 1], [0, 0], color=BLUE)
            ax.plot([1, 1.3], [0, 0], color=RED, ls="--")
            ax.set(
                xlim=(rmin, 1.3), ylim=(-0.015, 0.65)
            )
            if row == 1:
                ax.set_xlabel("Mean-field ratio")
            if col == 0:
                ax.set_ylabel("Prevalence")
            rows.extend(
                dict(form=form, Ic=ic, I=y, b1=b, R0=v, stable=int(s))
                for y, b, v, s in zip(i, b1, r, stable)
                if b > p.b2
            )
    table("E09", rows)
    save("E09", fig)


def e11():
    p = cfg.BASE[11]

    def fold_eq(x):
        i, b = x
        par = replace(p, b1=b)
        return [g(i, par) - p.mu, gp(i, par)]

    sol = root(fold_eq, cfg.FOLD_START, tol=1e-11)
    assert sol.success and max(abs(np.array(fold_eq(sol.x)))) < 1e-10
    point, b = sol.x
    fold = replace(p, b1=b)
    rs = fold.B0 / fold.mu
    rows = []
    for delta in np.geomspace(*cfg.LOCAL_GRID):
        par = replace(p, b1=b + delta * p.mu / (p.a0 * p.k1))
        i = max(equilibria(par))
        lam = i * gp(i, par)
        noise = 2 * p.mu * i / cfg.POP
        rows.append(
            dict(
                delta=delta,
                I=i,
                b1=par.b1,
                fold_I=point,
                fold_R=rs,
                lam=lam,
                tau=-1 / lam,
                var=-noise / (2 * lam),
                acf=np.exp(lam * cfg.LAG),
            )
        )
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8))
    for ax, key, label in zip(
        axes,
        ["tau", "var", "acf"],
        ["Relaxation time", "Local variance", f"Lag-{cfg.LAG} correlation"],
    ):
        ax.plot([r["delta"] for r in rows], [r[key] for r in rows], color=BLUE)
        ax.set(xscale="log", xlabel="Distance above lower fold", ylabel=label)
        if key != "acf":
            ax.set_yscale("log")
    from fluctuations import simulate

    distances = cfg.DISTANCES
    simulate(fold, distances)
    from continuous_time import simulate_exact

    reps = simulate_exact(fold, distances)
    for ax, key in zip(axes[1:], ["variance", "acf"]):
        for d in distances:
            vals = [
                r[key]
                for r in reps
                if r["delta"] == d and not r["exited"] and np.isfinite(r[key])
            ]
            if vals:
                ax.scatter(d, np.median(vals), marker="o", s=12, c=RED)
    table("E11", rows)
    save("E11", fig)
