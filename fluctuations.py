import settings as cfg

from dataclasses import replace
import numpy as np
from model import response, equilibria
from output import table


def simulate(p, distances):
    summaries = []
    for idx, delta in enumerate(distances):
        par = replace(p, b1=p.b1 + delta * p.mu / (p.a0 * p.k1))
        roots = equilibria(par)
        upper = roots[-1]
        boundary = roots[-2]
        for dt in cfg.COUNT_STEPS:
            pop = cfg.POP
            count = np.full(cfg.TRIALS, round(pop * upper), int)
            exited = np.zeros(cfg.TRIALS, bool)
            seed = cfg.COUNT_SEED + idx * 331 + int(1000 * dt)
            rng = np.random.default_rng(seed)
            record = []
            for step in range(round(cfg.END / dt)):
                i = count / pop
                a, b = par.a0, par.amin
                beta = par.B0 + par.M * (a - b) * response(i, par)
                new = rng.binomial(pop - count, -np.expm1(-dt * i * beta))
                recovered = rng.binomial(count, -np.expm1(-dt * par.mu))
                count += new - recovered
                exited |= count / pop <= boundary
                if (step + 1) * dt >= cfg.BURN and (step + 1) % round(1 / dt) == 0:
                    record.append(count / pop)
            data = np.array(record)
            for rep, series in enumerate(data.T):
                ac = np.nan
                if np.ptp(series[: -cfg.LAG]) and np.ptp(series[cfg.LAG :]):
                    ac = np.corrcoef(series[: -cfg.LAG], series[cfg.LAG :])[0, 1]
                summaries.append(
                    dict(
                        delta=delta,
                        dt=dt,
                        seed=seed,
                        rep=rep,
                        upper=upper,
                        boundary=boundary,
                        exited=int(exited[rep]),
                        extinct=int(count[rep] == 0),
                        end=count[rep] / pop,
                        variance=np.var(series, ddof=1),
                        acf=ac,
                    )
                )
    table("E11_binary", summaries)
    return summaries
