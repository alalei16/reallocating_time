from dataclasses import replace
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import settings as cfg
from model import g, gp, shares, equilibria
from output import plt, table, save, log, BLUE, RED
from checks import require


def parameters():
    return {tag: cfg.Params(amin=m, b1=b1, b2=b2, **cfg.MF_COMMON)
            for tag, m, b1, b2 in cfg.MF_SETS}


def peak(p):
    require(p.h == 1 and p.form == 'Hill', 'Hill h=1 required')
    c = p.M * (p.a0 - p.amin)
    i = 0.0
    if c > p.ic * p.B0:
        i = np.sqrt(c * p.ic * (1+p.ic)/(p.B0+c)) - p.ic
        require(0 < i < 1 and abs(gp(i, p)) < 1e-10, 'stationary point')
    return i, g(i, p)


def lower(p, eps):
    require(0 <= eps < p.b1, 'intervention range')
    return replace(p, b1=p.b1-eps)


def trajectory(p, i0, end):
    t = np.linspace(0, end, int(round(end/cfg.MF_DT))+1)
    def flow(_, u):
        i = np.exp(u)
        a, b = shares(i, p)
        return (1-i)*(p.k1*p.b1*a+p.k2*p.b2*b)-p.mu

    def total(_, u):
        return g(np.exp(u), p) - p.mu

    def solve(rhs, method, factor):
        r, a = cfg.MF_TOL
        result = solve_ivp(rhs, (0, end), [np.log(i0)], t_eval=t, method=method,
                           rtol=r*factor, atol=a*factor, max_step=cfg.MF_STEP)
        if not result.success:
            raise RuntimeError(result.message)
        require(result.y.shape == (1, len(t)) and np.isfinite(result.y).all(),
                'nonfinite or incomplete log trajectory')
        values = np.exp(result.y[0])
        require(np.all((values > 0) & (values <= 1)), 'prevalence bounds')
        return values

    first = solve(flow, 'DOP853', 1.)
    second = solve(total, 'Radau', 0.1)
    err = np.max(abs(first-second))
    require(err < cfg.MF_COMPARE_TOL, 'solver disagreement')
    return t, first, err


def scan(p, strengths):
    def margin(eps):
        return peak(lower(p, eps))[1] - p.mu

    critical = brentq(margin, 0, max(strengths), xtol=1e-14)
    z = lower(p, critical)
    fold, height = peak(z)
    require(fold > 0 and abs(height-p.mu) < 1e-12, 'fold residual')
    values = np.array([margin(e) for e in strengths])
    require(np.all(np.diff(values) < 0), 'peak must decrease')
    return critical, fold, values


def small_budget_control():
    eps = cfg.SMALL_EPS
    rows = []
    for label, m, b1, b2 in cfg.SMALL_SETS:
        p = cfg.Params(amin=m, b1=b1, b2=b2, **cfg.SMALL_COMMON)
        post = lower(p, eps)
        require(0 < m < p.a0 < 1 and post.b1 > b2 > 0 and p.mu > p.B0,
                "small-budget input")
        pre = equilibria(p)
        require(len(pre) == 2 and gp(pre[-1], p) < 0, "untreated upper equilibrium")
        roots = equilibria(post)
        at_peak, height = peak(post)
        for par, found in ((p, pre), (post, roots)):
            b, c = par.B0, par.M * (par.a0 - par.amin)
            values = np.roots([b+c, par.mu+b*par.ic-b-c, par.ic*(par.mu-b)])
            exact = sorted(float(v.real) for v in values if v.imag == 0 and 0 < v.real < 1)
            require(len(found) == len(exact) and np.allclose(found, exact, rtol=0, atol=1e-11),
                    "small-budget quadratic check")
        if height < p.mu:
            require(not roots, "unexpected positive equilibrium")
        else:
            require(len(roots) == 2 and roots[-1] < pre[-1] and
                    gp(roots[0], post) > 0 > gp(roots[-1], post), "treated basin")
        rows.append(dict(pop=label, a=p.a0, m=m, beta1=b1, beta2=b2, k1=p.k1, k2=p.k2,
                         q=p.q, h=p.h, Ic=p.ic, mu=p.mu, epsilon=eps, B0=p.B0,
                         C=p.M*(p.a0-m), I0=pre[-1], R_post=post.B0/p.mu,
                         peak_I=at_peak, post_peak=height, peak_minus_mu=height-p.mu,
                         roots=len(roots), unstable=roots[0] if roots else "",
                         limit=roots[-1] if roots else 0.0))
    x, y = rows
    require(all(abs(x[k]-y[k]) < 1e-12 for k in ("B0", "C", "I0", "R_post"))
            and x["R_post"] < 1 and x["post_peak"] < x["mu"] < y["post_peak"],
            "M07 matched fields and opposite outcomes")
    for row in rows:
        row["mu_interval_width"] = y["post_peak"] - x["post_peak"]
    table("E07_small_budget", rows)


def compare_mean_field():
    small_budget_control()
    pars = parameters()
    x, y = pars['X'], pars['Y']
    eps = cfg.INTERVENTION
    i0 = max(equilibria(x))
    z = np.linspace(0, 1, cfg.MF_GRID)
    sx, sy = shares(z, x)[0], shares(z, y)[0]
    require(all(0 < p.amin < p.a0 < 1 and 0 < p.ic < 1 and p.mu > p.B0
                and p.b1-max(cfg.REDUCTIONS) > p.b2 > 0 for p in pars.values()), 'M01 input')
    pre_gap = z*(g(z, x)-g(z, y))
    post_gap = z*(g(z, lower(x, eps))-g(z, lower(y, eps)))
    prediction = -eps*x.k1*z*(1-z)*(sx-sy)
    require(max(abs(pre_gap)) < 1e-13 and max(abs(post_gap-prediction)) < 1e-13,
            'field identities')
    factor = 1-eps/y.b1
    def both(p):
        return replace(p, b1=p.b1*factor, b2=p.b2*factor)
    uniform = z*(g(z, both(x))-g(z, both(y)))
    require(max(abs(uniform)) < 1e-13, 'uniform intervention')
    table('E07_fields', (dict(I=i, alpha1_X=a, alpha1_Y=b, pre_gap=u, post_gap=v,
                              predicted_gap=w, common_factor=factor, scaled_gap=d)
                        for i,a,b,u,v,w,d in zip(z,sx,sy,pre_gap,post_gap,prediction,uniform)))
    grid_eps = np.linspace(0, max(cfg.REDUCTIONS), cfg.MF_STRENGTHS)
    explicit = np.unique(np.r_[cfg.REDUCTIONS, eps])
    same = np.isclose(grid_eps[:,None],explicit,rtol=4*np.finfo(float).eps,atol=0.)
    levels = np.sort(np.r_[grid_eps[~same.any(axis=1)],explicit])
    require(np.all(np.diff(levels)>0) and eps in levels, 'strength grid')
    fig, grid = plt.subplots(2, 2, figsize=(9.4, 7.0))
    (a,b),(c,d) = grid
    traces, summary, margins = [], [], []
    for label, color, style in [('X',BLUE,'-'), ('Y',RED,'--')]:
        p = pars[label]
        post = lower(p, eps)
        require(abs(i0-max(equilibria(p))) < 1e-12, 'common upper root')
        tp, pre, ep = trajectory(p, p.ic, cfg.MF_PRE_TIME)
        t, after, ea = trajectory(post, i0, cfg.MF_POST_TIME)
        for phase, times, data, model in [('untreated',tp,pre,p), ('treated',t,after,post)]:
            for ti, i in zip(times, data):
                a1, a2 = shares(i, model)
                traces.append(dict(pop=label, phase=phase, t=ti, I=i, alpha1=a1, alpha2=a2,
                                   J1=(1-i)*i*a1*model.k1*model.b1,
                                   J2=(1-i)*i*a2*model.k2*model.b2))
        critical, fold, gap = scan(p, levels)
        for delta, diff in zip(levels, gap):
            margins.append(dict(pop=label, epsilon=delta, peak_minus_mu=diff,
                                R_post=lower(p,delta).B0/p.mu))
        roots = equilibria(post)
        height = peak(post)[1]
        if height < p.mu:
            require(not roots, 'unexpected positive root')
            limit = 0.0
        else:
            require(len(roots)==2 and roots[-1] < i0 and gp(roots[-1],post)<0, 'root type')
            limit = roots[-1]
        require(abs(after[-1]-limit) < cfg.MF_COMPARE_TOL, 'terminal error')
        summary.append(dict(pop=label, a=p.a0, m=p.amin, beta1=p.b1, beta2=p.b2,
                            B0=p.B0, C=p.M*(p.a0-p.amin), mu=p.mu, R_pre=p.B0/p.mu,
                            R_post=post.B0/post.mu, epsilon=eps, I0=i0, share_start=shares(i0,p)[0],
                            post_peak=height, roots=len(roots), limit=limit, terminal=after[-1],
                            critical_epsilon=critical, fold_I=fold, solver_error=max(ep,ea)))
        a.plot(tp,pre,style,color=color,label=label,lw=2.6 if label=='X' else 1.8)
        domain = z[z<=.2]
        b.plot(domain, shares(domain,p)[0],style,color=color,label=label,lw=2)
        b.scatter(i0,shares(i0,p)[0],color=color,s=26,zorder=4)
        c.plot(t,after,style,color=color,label=label,lw=2)
        d.plot(levels,gap,style,color=color,label=label,lw=2)
        d.scatter(critical,0,color=color,s=30,zorder=5)
    table('E07_MF',summary)
    table('E07_trajectories',traces)
    table('E07_strength',margins)
    lo,hi = [r['critical_epsilon'] for r in summary]
    require(lo < eps < hi, 'opposite-outcome interval')
    log(f'MF critical reductions {lo}, {hi}, initial rho_I={i0}')
    a.set(xlabel='Time without intervention',ylabel='Prevalence',xlim=(0,tp[-1]))
    b.set(xlabel='Prevalence',ylabel='Time share in layer 1',xlim=(0,.2))
    c.set(xlabel='Time since intervention',ylabel='Prevalence',xlim=(0,t[-1]),ylim=(-.004,.155))
    d.axhline(0,color='0.3',lw=.85)
    d.axvspan(lo,hi,color='#e2efe9',zorder=-2)
    d.axvline(eps,color='0.3',ls=':',lw=1.2)
    d.set(xlabel=r'Absolute reduction in $\beta_1$',ylabel=r'Peak growth margin $G^\varepsilon-\mu$',
          xlim=(0,max(levels)),xticks=np.linspace(0,max(levels),5))
    for ax, loc in zip(grid.flat, ['lower right','upper right','upper right','lower left']):
        ax.legend(loc=loc,ncol=2,fontsize=10)
    save('E07',fig)
