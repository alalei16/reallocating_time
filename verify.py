import csv
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from model import (
    Params,
    g,
    gp,
    turns,
    equilibria,
    pair_rhs,
    jacobian,
    shares,
    integrate,
)
from scalar import critical_delta, rate_at
from pairs import threshold
from output import OUT


def verify(tasks):
    checks = {}

    def check(label, passed, value):
        checks[label] = value
        if not passed:
            raise ValueError(f"{label}: {value}")

    def rows(name):
        index = 12 if name in ("E07", "E07_sensitivity") else int(name[1:3])
        with (tasks[index] / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    p = Params()
    i = np.linspace(0, 1, 1001)
    budget_error = 0
    for q in (0, 0.43, 1):
        par = replace(p, q=q)
        a, b = shares(i, par)
        budget_error = max(
            budget_error, np.max(abs(a + b + (1 - q) * (par.a0 - a) - 1))
        )
        assert np.allclose(
            g(i, par), (1 - i) * (a * par.k1 * par.b1 + b * par.k2 * par.b2)
        )
    check("budget_identity_max_error", budget_error < 1e-13, float(budget_error))
    L = p.M * (p.a0 - p.amin)
    peak = np.sqrt(L * p.ic * (1 + p.ic) / (p.B0 + L)) - p.ic
    error = abs(float(rows("E01_folds")[0]["I"]) - peak)
    check("E01_closed_form_fold_I_error", error < 1e-11, error)
    for a in [0.146, 0.16, 0.17, 0.2, 0.9]:
        par = replace(p, a0=a)
        critical = (par.k1 * par.b1 + par.B0 * par.ic / (a - par.amin)) / (
            par.k2 * par.b2
        )
        vals = [r for r in rows("E01_sensitivity") if abs(float(r["a0"]) - a) < 1e-12]
        assert all(
            (float(r["width"]) > 1e-12) == (float(r["q"]) > critical + 1e-11)
            for r in vals
        )
    for h in [1, 1.5, 2.35, 4]:
        d = critical_delta(h)
        for mult in [0.99, 1.01]:
            par = replace(p, ic=0.15, h=h, b1=(1.2 - mult * d) / 6)
            gm = max(g(k, par) for k in [0, *turns(par)])
            assert (gm > par.B0 + 1e-11) == (mult > 1)
            if gm > par.B0:
                assert len(equilibria(replace(par, mu=(gm + par.B0) / 2))) == 2
    checks["E02_boundary_crosschecks"] = 8
    par = replace(p, ic=0.15, h=2, b1=0.1)
    roots = equilibria(replace(par, mu=par.B0 / 1.004))
    check(
        "E04_three_positive_roots",
        len(roots) == 3 and list(np.sign([gp(i, par) for i in roots])) == [-1, 1, -1],
        roots,
    )
    for i in turns(par):
        assert min(abs(r - i) for r in equilibria(replace(par, mu=g(i, par)))) < 1e-10
    passive_error = 0.0
    for q in [0, 0.4, 1]:
        for i in [0.001, 0.13, 0.51, 0.9]:
            for name, l in [("b1", 1), ("b2", 2)]:
                par = replace(p, **{name: 0}, q=q)
                y = np.array([i, 0.8 * i, 0.8 * i])
                y[l] = i
                f = pair_rhs(0, y, par)
                passive_error = max(passive_error, abs(f[l] - f[0]))
    check("passive_layer_derivative_max_error", passive_error < 1e-12, passive_error)
    from settings import CHECK_SEED

    rng = np.random.default_rng(CHECK_SEED)
    balance_err = 0.0
    physical = 0.0
    par = replace(p, h=2, ic=0.15, q=0.7)
    for _ in range(100):
        i = rng.uniform(0.001, 0.999)
        s = 1 - i
        e = rng.uniform(0, min(s, i), 2)
        v = e / s
        rt = np.array(shares(i, par)) * [par.b1, par.b2]
        k = np.array([par.k1, par.k2])
        phi = np.dot(k * rt, v)
        u = (k - 1) * rt * v + (k * rt * v)[::-1]
        de = (s - e) * u - e * (u + rt) + par.mu * (i - 2 * e)
        f = pair_rhs(0, np.r_[i, v], par)
        balance_err = max(balance_err, max(abs(s * f[1:] - v * f[0] - de)))
    for initial in [0.001, 0.25, 0.92]:
        y = integrate(pair_rhs, [initial] * 3, np.linspace(0, 60, 81), (par,))
        e = (1 - y[:, :1]) * y[:, 1:]
        physical = max(
            physical, np.max(-e), np.max(e - np.minimum(y[:, :1], 1 - y[:, :1]))
        )
    check("edge_event_identity_max_error", balance_err < 1e-12, balance_err)
    check("physical_edge_bound_violation", physical < 1e-10, float(physical))
    par = replace(p, h=2, ic=0.15)
    J = jacobian(par)
    unit = np.eye(3) * 1e-8
    Jnum = np.column_stack([pair_rhs(0, e, par) / 1e-8 for e in unit])
    jerr = np.max(abs(J - Jnum))
    check("PA_Jacobian_forward_difference_max_error", jerr < 1e-6, jerr)
    t = np.array(shares(0, par)) * [par.b1, par.b2]
    mu = brentq(lambda m: np.sum(t * [par.k1, par.k2] / (m + t)) - 1, 0.001, 4)
    check(
        "PA_threshold_difference",
        abs(threshold(par) - mu) < 1e-11,
        abs(threshold(par) - mu),
    )
    ratios = []
    for rate in (0.2, mu, 1.0):
        vals, vecs = np.linalg.eig(jacobian(replace(par, mu=rate)))
        k = vals.real.argmax()
        r = vals[k].real
        assert r > -rate
        predicted = (r + 2 * rate) / (r + 2 * rate + 2 * t)
        ratios.extend(abs(predicted - vecs[1:, k] / vecs[0, k]))
    check("PA_dominant_mode_max_error", max(ratios) < 1e-10, float(max(ratios)))
    checks["Fig11_R_MF_at_PA_invasion"] = par.B0 / mu
    case = replace(p, a0=0.2, amin=0.1, h=1, q=1, ic=0.03, mu=1.105)
    roots = equilibria(case)
    check("Sec4_1_R_MF", abs(case.B0 / case.mu - 0.999095) < 5e-7, case.B0 / case.mu)
    check("Sec4_1_rho_I_unstable_stable",
          len(roots) == 2 and np.allclose(roots, [0.002823, 0.009226], atol=5e-7, rtol=0)
          and gp(roots[0], case) > 0 > gp(roots[1], case), list(map(float, roots)))
    bounds = {(float(r["a0"]),float(r["Ic"])):r for r in rows("E01_bounds")}
    widths = [abs(float(r["width"])-float(bounds[float(r["a0"]),0.03]["width_full"]))
              for r in rows("E01_sensitivity") if float(r["q"])==1.]
    check("full_transfer_width_error", len(widths)==5 and max(widths)<1e-12, max(widths))
    fixed = rows("E01_fixed")
    fold = next(r for r in fixed if r["regime"] == "fold")
    check("fixed_q", abs(float(fold["q"])-float(fold["q_numeric"]))<1e-10, float(fold["q"]))
    mf = rows("E07_MF")
    check("E01_E07_same_untreated_R", all(abs(float(r["R_pre"])-float(fold["R_MF"]))<1e-12
          for r in mf), float(fold["R_MF"]))
    lo,hi = [float(r["critical_epsilon"]) for r in mf]
    check("E07_interval", lo<float(mf[0]["epsilon"])<hi, [lo,hi])
    for r in rows("E07_strength"):
        edge = lo if r["pop"]=="X" else hi
        assert abs(float(r["epsilon"])-edge)<1e-12 or (
            (float(r["epsilon"])<edge)==(float(r["peak_minus_mu"])>0))
    r7 = rows("E07")
    two = [r for r in r7 if float(r["t"]) == 0]
    err = abs(float(two[0]["I0"]) - float(two[1]["I0"]))
    check("E07_matched_prevalence_error", err < 1e-9, err)
    for n in [5, 6]:
        residual = max(float(r["residual"]) for r in rows(f"E{n:02}_branches"))
        check(f"E{n:02}_branch_residual_max", residual < 1e-8, residual)
    r8 = rows("E08")
    diff = max(abs(float(r["I_adaptive"]) - float(r["I_fixed"])) for r in r8)
    check("E08_max_abs_matched_comparator_difference", diff < 1e-5, diff)
    for ic, bracket in [(0.05, (0.005, 0.015)), (0.2, (0.055, 0.085))]:
        par = Params(b2=0.02, k2=25, h=4, ic=ic)
        i = brentq(lambda i: gp(i, replace(par, b1=rate_at(i, par))), *bracket)
        checks[f"E09_Hill_upper_fold_Ic_{ic}"] = (
            replace(par, b1=rate_at(i, par)).B0 / par.mu
        )
    r10 = rows("E10")
    j = next(j for j, r in enumerate(r10) if float(r["J2"]) > float(r["J1"]))
    checks["E10_first_incidence_crossing_bracket"] = [
        float(r10[j - 1]["t"]),
        float(r10[j]["t"]),
    ]
    r11 = rows("E11")[:15]
    slope = np.polyfit(
        np.log([float(r["delta"]) for r in r11]),
        np.log([float(r["tau"]) for r in r11]),
        1,
    )[0]
    check("E11_local_log_slope", abs(slope + 0.5) < 0.02, slope)
    assert len(rows("E10_binary")) == 2 * 3 * 2 * 12 * 16
    assert len(rows("E10_one_seed")) == 2 * 3 * 2 * 12 * 3
    assert len(rows("E07_sensitivity")) == 2 * 4 * 3
    assert len(rows("E11_binary")) == 6 * 2 * 80
    assert len(rows("E11_exact")) == 480
    assert all(
        float(r["width"]) == 0 for r in rows("E01_sigmoidal") if float(r["a0"]) <= 0.2
    )
    assert len(rows("E01_sigmoidal")) == 15
    for label in ("E11_exact", "E11_binary"):
        stats = {}
        for line in rows(label):
            key = line["delta"] + "_" + line.get("dt", "CTMC")
            n, e, x = stats.get(key, [0, 0, 0])
            assert int(line["extinct"]) <= int(line["exited"])
            assert int(line["extinct"]) == int(float(line["end"]) == 0)
            stats[key] = [n + 1, e + int(line["exited"]), x + int(line["extinct"])]
        assert all(v[0] == 80 for v in stats.values())
        checks[label + "_counts_n_exit_extinct"] = stats
    from settings import FIGURE_IDS
    assert sorted(n for ns in FIGURE_IDS.values() for n in ns) == list(range(1,14))
    for idx, numbers in FIGURE_IDS.items():
        for number in numbers:
            for ext in ("png", "eps", "pdf"):
                assert (tasks[idx] / f"Fig{number}.{ext}").stat().st_size > 1000
    from output import write_json

    for folder in tasks.values():
        write_json(folder / "verification.json", checks)
    return checks
