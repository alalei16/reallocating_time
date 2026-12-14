import settings as cfg

from dataclasses import replace

import numpy as np

from model import equilibria, response
from output import table


def simulate_exact(fold, distances, pop=cfg.POP, trials=cfg.TRIALS, seed=cfg.CTMC_SEED):
    rng = np.random.default_rng(seed)
    grid = np.arange(pop + 1) / pop
    infection = []
    initial, threshold = [], []
    for delta in distances:
        par = replace(fold, b1=fold.b1 + delta * fold.mu / (fold.a0 * fold.k1))
        boundary, upper = equilibria(par)[-2:]
        threshold.append(boundary)
        initial.append(upper)
        beta = par.B0 + par.M * (par.a0 - par.amin) * response(grid, par)
        infection.append(pop * (1 - grid) * beta * grid)
    total = np.array(infection) + fold.mu * np.arange(pop + 1)
    probability = np.divide(infection, total, out=np.zeros_like(total), where=total > 0)
    group = np.repeat(np.arange(len(distances)), trials)
    unstable = np.array(threshold)[group]
    count = np.rint(pop * np.array(initial)[group]).astype(int)
    clock = np.zeros(len(group))
    exited = np.zeros(len(group), dtype=bool)
    samples = np.zeros((len(group), cfg.END - cfg.BURN + 1), dtype=np.int32)
    active = np.arange(len(group))
    import json, time, os
    from output import OUT, log, digest

    checkpoint = OUT / "events.npz"
    signature = digest(OUT / "config.json")
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as data:
            if str(data["signature"]) != signature:
                raise ValueError("checkpoint mismatch")
            count, clock, exited, samples, active = [
                data[k] for k in ("count", "clock", "exited", "samples", "active")
            ]
            rng.bit_generator.state = json.loads(str(data["rng"]))
            log("Restored continuous-time checkpoint")
    start = time.monotonic()
    initial_time = clock[active].min()
    batches = 0
    while active.size:
        batches += 1
        if batches % 100000 == 0:
            t = clock[active].min()
            log(
                f"CTMC t_min={t:.3f}/{cfg.END} active={len(active)} ETA={(time.monotonic()-start)*(cfg.END-t)/max(t-initial_time,1e-10):.1f}s"
            )
            with (OUT / "events.tmp").open("wb") as f:
                np.savez(
                    f,
                    count=count,
                    clock=clock,
                    exited=exited,
                    samples=samples,
                    active=active,
                    rng=json.dumps(rng.bit_generator.state),
                    signature=signature,
                )
            os.replace(OUT / "events.tmp", checkpoint)
        idx = group[active], count[active]
        next_time = clock[active] + rng.standard_exponential(active.size) / total[idx]
        previous = np.maximum(np.floor(clock[active]).astype(int), cfg.BURN - 1)
        last = np.minimum(np.floor(next_time).astype(int), cfg.END)
        hit = np.flatnonzero(last > previous)
        if hit.size:
            selected = active[hit]
            samples[selected, last[hit] - cfg.BURN] = count[selected]
            for j in hit[last[hit] - previous[hit] > 1]:
                samples[active[j], previous[j] - cfg.BURN + 1 : last[j] - cfg.BURN] = (
                    count[active[j]]
                )
        jump = np.where(rng.random(len(active)) < probability[idx], 1, -1)
        happened = next_time <= cfg.END
        active = active[happened]
        count[active] += jump[happened]
        clock[active] = next_time[happened]
        exited[active] |= count[active] <= pop * unstable[active]
        active = active[count[active] > 0]
    assert np.array_equal(count, samples[:, -1])
    assert np.all(exited[count == 0])
    np.savez_compressed(
        OUT / "E11_sample_counts.npz",
        counts=samples,
        times=np.arange(cfg.BURN, cfg.END + 1),
        group=group,
    )
    records = []
    for n, series in enumerate(samples / pop):
        k = group[n]
        ac = np.nan
        if np.ptp(series[: -cfg.LAG]) and np.ptp(series[cfg.LAG :]):
            ac = np.corrcoef(series[: -cfg.LAG], series[cfg.LAG :])[0, 1]
        records.append(
            dict(
                delta=distances[k],
                seed=seed,
                rep=n % trials,
                upper=initial[k],
                boundary=threshold[k],
                exited=int(exited[n]),
                extinct=int(count[n] == 0),
                end=series[-1],
                variance=series.var(ddof=1),
                acf=ac,
            )
        )
    table("E11_exact", records)
    return records
