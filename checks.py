import csv, math
from dataclasses import replace
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import settings as c
from model import g, gp, integrate, shares, pair_rhs, equilibria, turns, Params
from graphs import regular
from output import log


def require(test, message):
    if not test:
        raise ArithmeticError(message)


def preflight(e):
    p = c.BASE[e]
    require(
        all(np.isfinite(v) for v in vars(p).values() if not isinstance(v, str))
        and 0 < p.amin < p.a0 < 1
        and p.b1 > p.b2 > 0
        and 0 <= p.q <= 1
        and p.h > 0
        and p.mu > 0
        and 0 < p.ic < 1
        and all(isinstance(k, int) and k > 0 for k in (p.k1, p.k2)),
        "Invalid baseline",
    )
    z = np.linspace(0, 1, 41)
    for q in (0, 0.43, 1):
        par = replace(p, q=q)
        a, b = shares(z, par)
        require(np.max(abs(a + b + (1 - q) * (par.a0 - a) - 1)) < 1e-13, "budget")
        require(
            np.allclose(
                g(z, par),
                (1 - z) * (a * p.k1 * p.b1 + b * p.k2 * p.b2),
                atol=1e-13,
                rtol=0,
            ),
            "capacity",
        )
        if q == 0:
            require(max(g(z, par)) <= par.B0, "no compensation")
        for name, j in (("b1", 1), ("b2", 2)):
            y = np.array([0.21, 0.15, 0.15])
            y[j] = y[0]
            f = pair_rhs(0, y, replace(par, **{name: 0}))
            require(abs(f[j] - f[0]) < 1e-12, "passive layer")
    constant = replace(p, b1=0, b2=0)
    require(np.allclose(g(z, constant), 0), "zero rates")
    if e in (12, 10):
        rhs = lambda t, y: pair_rhs(t, y, p)
        initial = [0.08] * 3
    else:
        rhs = lambda t, y: y * (g(y, p) - p.mu)
        initial = [0.08]
    t = np.linspace(0, 12, 25)
    y = integrate(rhs, initial, t)
    tight = solve_ivp(
        rhs, (0, 12), initial, t_eval=t, method="DOP853", rtol=2e-12, atol=2e-14
    )
    require(tight.success, "DOP853 failed")
    err = float(np.max(abs(tight.y.T - y)))
    require(err < 2e-7, "ODE crosscheck")
    if e in (5, 6, 10):
        from networks import endpoints

        rng = np.random.default_rng(c.CHECK_SEED)
        ab = [regular(60, k, rng) for k in (p.k1, p.k2)]
        for G, k in zip(ab, (p.k1, p.k2)):
            require(
                (G != G.T).nnz == 0
                and G.diagonal().sum() == 0
                and (G.sum(axis=1) == k).all(),
                "graph",
            )
        for row in endpoints(ab, p, [0.94], 60, c.CHECK_SEED, "test", 0, T=5):
            require(abs(row["R_mean"] - 0.94) < 1e-9, "regular spectral ratio")
            ref = integrate(
                lambda t, y: y * (g(y, p) - row["mu"]), [row["init"]], [0, 5]
            )
            require(abs(ref[-1, 0] - row["I_end"]) < 1e-6, "node vs homogeneous")
    log(f"preflight PASS limits, LSODA vs tighter DOP853 max={err:.4g}")
    return err


def validate(e, path):
    tag = "E07" if e == 12 else f"E{e:02}"

    def data(suffix=""):
        with (path / (tag + suffix + ".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    def col(key, suffix=""):
        return np.array([float(r[key]) for r in data(suffix)])

    p = c.BASE[e]
    results = {}

    def check(key, value, ok=True):
        require(ok and math.isfinite(value), key + " failed " + str(value))
        results[key] = float(value)

    for ext in ("pdf", "png", "eps"):
        require((path / (f"Fig{c.FIGURE_IDS[e][0]}." + ext)).stat().st_size > 1000, "missing image")
    if e in (1, 4):
        folds = col("I", "_folds")
        require(len(folds) == (1 if e == 1 else 2), "fold count")
        for i in folds:
            require(abs(gp(i, p)) < 1e-8, "fold residual")
        check("R_lower", min(col("R0", "_folds")))
        if e == 1:
            L = p.M * (p.a0 - p.amin)
            theory = np.sqrt(L * p.ic * (1 + p.ic) / (p.B0 + L)) - p.ic
            check("fold_I", folds[0], abs(folds[0] - theory) < 1e-10)
            fixed = data("_fixed")
            bounds = data("_bounds")
            check("q_fixed", float(fixed[0]["q_fixed"]),
                  {r["regime"] for r in fixed} == {"fold", "coexistence", "clearance"}
                  and np.ptp(col("R_MF","_fixed")) < 1e-13)
            check("max_boundary_error", max(col("peak_error","_bounds")),
                  max(col("peak_error","_bounds")) < 1e-11)
            selected = [r for r in bounds if float(r['a0']) == 0.16]
            require(len(selected)==2 and all((float(r["Ic"])==.01)==
                    (float(r["q_crit"])<1) for r in selected), "diary sensitivity")
            for r in data("_sensitivity"):
                par = replace(p, a0=float(r["a0"]), q=float(r["q"]))
                require(
                    (float(r["width"]) > 1e-12)
                    == (par.M * (par.a0 - par.amin) > par.B0 * par.ic + 1e-12),
                    "q threshold",
                )
            require(
                len(data("_rate_scenarios")) == 160 and len(data("_sigmoidal")) == 15,
                "scenario count",
            )
        else:
            roots = equilibria(replace(p, mu=p.B0 / 1.004))
            check(
                "R_upper",
                max(col("R0", "_folds")),
                len(roots) == 3
                and list(np.sign([gp(i, p) for i in roots])) == [-1, 1, -1],
            )
    if e == 2:
        err = 0
        for r in data():
            h = float(r["h"])
            if h > 1:
                i = brentq(lambda x: (x / p.ic) ** h + h * x - (h - 1), 0, 1)
                K = (1 - i) * i ** (h - 1) / (p.ic**h + i**h)
            else:
                K = math.inf if h < 1 else 1 / p.ic
            err = max(
                err,
                abs(
                    p.k2 * p.b2 / (p.a0 + (p.a0 - p.amin) * K)
                    - float(r["critical_delta"])
                ),
            )
        check("boundary_error", err, err < 1e-9)
        check("max_delta", max(col("critical_delta")))
    if e == 3:
        err = max(abs(col("residual", "_roots")))
        check(
            "max_residual",
            err,
            err < 1e-10 and list(np.sign(col("lambda_I", "_roots"))) == [1, -1],
        )
        roots = col("I", "_roots")
        for r in data():
            if float(r["t"]) == c.BASIN_GRID[1]:
                require(
                    abs(
                        float(r["I"]) - (roots[1] if float(r["init"]) > roots[0] else 0)
                    )
                    < 1e-6,
                    "basin",
                )
    if e in (5, 6):
        expected = (
            len(c.LEVELS[e])
            * len(c.SIZES[e])
            * len(c.GRAPH_SEEDS)
            * len(c.NODE_R)
            * 2
            * (1 if e == 5 else 3)
        )
        require(len(data()) == expected, "node run count")
        err = max(abs(col("residual", "_branches")))
        check("max_branch_residual", err, err < c.RESIDUAL_TOL)
        check("largest_endpoint_derivative", max(col("rhs_max")))
        check("unresolved_minima", sum(col("interior_minima", "_minima") == 0))
    if e == 5:
        ext = data("_regular_time")
        expected = len(c.SIZES[5])*len(c.GRAPH_SEEDS)*len(c.NODE_INITIAL)*2
        require(len(ext) == expected, "M08 rows")
        err = max(col("abs_error", "_regular_time"))
        check("M08_node_scalar_error", err, err < 1e-6)
        for t, separated in zip(c.REGULAR_TIMES, (True, False)):
            gap = np.ptp([float(r["I_node"]) for r in ext if float(r["t"]) == t])
            check(f"M08_gap_at_{t}", gap, gap > 0.45 if separated else gap < 1e-6)
    if e == 7:
        small = data("_small_budget")
        require([r["pop"] for r in small] == ["X", "Y"] and
                [int(r["roots"]) for r in small] == [0, 2], "M07 roots")
        width = float(small[0]["mu_interval_width"])
        check("M07_mu_interval_width", width, 0 < width < 1e-4)
        check("M07_Y_limit", float(small[1]["limit"]),
              float(small[0]["limit"]) == 0 < float(small[1]["limit"]) < float(small[1]["I0"]))
        mf = data("_MF")
        require([r["pop"] for r in mf]==["X","Y"] and
                all(np.ptp(col(k,"_MF")) < 1e-13 for k in ("B0","C","R_post","I0")),
                "MF coefficients or common state")
        err = max(abs(col("post_gap","_fields")-col("predicted_gap","_fields")))
        check("field_identity_error",err,err<1e-13 and len(data("_fields"))==c.MF_GRID)
        check("uniform_error",max(abs(col("scaled_gap","_fields"))),
              max(abs(col("scaled_gap","_fields")))<1e-13)
        check("solver_error",max(col("solver_error","_MF")),
              max(col("solver_error","_MF"))<c.MF_COMPARE_TOL)
        traces=data("_trajectories")
        def untreated(label):
            return np.array([float(r["I"]) for r in traces
                             if r["phase"]=="untreated" and r["pop"]==label])
        diff=max(abs(untreated("X")-untreated("Y")))
        check("untreated_error",diff,diff<c.MF_COMPARE_TOL)
        for row in mf:
            v = c.MF_COMMON
            b = float(row["B0"])-v["k1"]*v["a0"]*c.INTERVENTION
            coef = float(row["C"])+v["k1"]*(v["a0"]-float(row["m"]))*c.INTERVENTION
            roots = np.roots([b+coef, v["mu"]+b*v["ic"]-b-coef, v["ic"]*(v["mu"]-b)])
            pos = [z.real for z in roots if abs(z.imag)<1e-12 and 0<z.real<1]
            target = max([0.,*pos])
            check("limit_"+row["pop"],target,len(pos)==int(row["roots"])
                  and abs(target-float(row["limit"]))<1e-10)
    if e == 12:
        err = np.ptp(col("I0"))
        check(
            "prevalence_match_error",
            err,
            err < 1e-9
            and np.ptp(col("R_MF")) < 1e-10
            and len(data("_sensitivity")) == 24,
        )
        check("max_PA_residual", max(col("pre_resid")), max(col("pre_resid")) < 1e-9)
    if e == 8:
        err = max(abs(col("I_adaptive") - col("I_fixed")))
        check(
            "max_gap",
            err,
            err < 1e-5 and abs(col("I_adaptive")[-1] - col("I_fixed")[-1]) < 1e-9,
        )
    if e == 9:
        err = 0
        for r in data():
            par = replace(p, b1=float(r["b1"]), ic=float(r["Ic"]), form=r["form"])
            require(par.b1 > p.b2, "hazard ordering")
            err = max(err, abs(g(float(r["I"]), par) - p.mu))
        check("max_equilibrium_residual", err, err < 1e-10)
    if e == 10:
        t = np.array(shares(0, p)) * [p.b1, p.b2]
        mu = col("mu_critical", "_threshold")[0]
        check("mu_PA", mu, abs(sum(t * [p.k1, p.k2] / (mu + t)) - 1) < 1e-9)
        ix = np.flatnonzero(col("J2") > col("J1"))[0]
        check("first_J2_larger", col("t")[ix], ix > 0)
        n = len(c.BINARY_N) * len(c.BINARY_SEEDS) * 2 * c.BINARY_REPS
        require(
            len(data("_binary")) == n * 16 and len(data("_one_seed")) == n * 3,
            "replicates",
        )
        for suffix, key in [("_binary", "I"), ("_one_seed", "infected")]:
            dead = set()
            for r in data(suffix):
                group = tuple(
                    r.get(k) for k in ("n", "graph_seed", "dt", "PA_ratio", "rep")
                )
                val = float(r[key])
                require(
                    0 <= val <= (1 if key == "I" else int(r["n"]))
                    and (group not in dead or val == 0),
                    "absorbing zero",
                )
                if val == 0:
                    dead.add(group)
    if e == 11:
        slope = np.polyfit(np.log(col("delta")[:15]), np.log(col("tau")[:15]), 1)[0]
        check("slope", slope, abs(slope + 0.5) < 0.02)
        for suffix, m in [("_binary", 2), ("_exact", 1)]:
            rows = data(suffix)
            require(len(rows) == len(c.DISTANCES) * c.TRIALS * m, "path count")
            for r in rows:
                require(
                    int(r["extinct"]) == int(float(r["end"]) == 0) <= int(r["exited"]),
                    "extinction",
                )
            check(
                suffix + "_undefined_acf",
                sum(math.isnan(float(r["acf"])) for r in rows),
            )
            check(suffix + "_exits", sum(int(r["exited"]) for r in rows))
        with np.load(path / "E11_sample_counts.npz", allow_pickle=False) as archive:
            counts = archive["counts"]
            require(
                counts.shape == (len(rows), c.END - c.BURN + 1)
                and (counts >= 0).all()
                and (counts <= c.POP).all()
                and np.array_equal(counts[:, -1] / c.POP, col("end", "_exact")),
                "sample counts",
            )
    return results
