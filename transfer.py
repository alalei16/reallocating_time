from dataclasses import replace
import numpy as np
from scipy.optimize import brentq
import settings as cfg
from model import g, turns, equilibria
from matched import peak
from checks import require
from output import table, log, BLUE, RED, GREEN


def limits(p):
    b1, b2 = p.k1*p.b1, p.k2*p.b2
    require(b2>b1>0 and p.h==1 and p.form=='Hill' and 0<p.amin<p.a0<1, 'E01 parameters')
    gain = b1/b2
    return gain, gain+p.ic*p.B0/((p.a0-p.amin)*b2), p.a0-p.ic*p.B0/(b2-b1)


def fixed_scan(p, ax):
    gain, crit, _ = limits(p)
    require(p.mu>p.B0, 'subthreshold fixed-rate example')
    cstar = (np.sqrt(p.mu*p.ic)+np.sqrt((p.mu-p.B0)*(1+p.ic)))**2
    fixed = gain + cstar/((p.a0-p.amin)*p.b2*p.k2)

    def margin(q):
        par = replace(p, q=q)
        return max(g(z, par) for z in [0., *turns(par), 1.])-p.mu

    numeric = brentq(margin, 0., 1., xtol=1e-14)
    require(abs(numeric-fixed)<1e-11 and gain<crit<fixed<1, 'fixed-rate threshold')
    rows = []
    qs = np.unique(np.r_[np.linspace(0,1,cfg.Q_COUNT), cfg.SIG_Q, gain, crit])
    for q in sorted([*qs, fixed]):
        v = replace(p,q=q)
        i, height = peak(v)
        err = abs(height-p.mu-margin(q))
        require(err<1e-11 and v.B0==p.B0, 'peak consistency')
        if abs(q-fixed)<1e-12:
            mode = 'fold'
        elif q > fixed:
            mode = 'coexistence'
            require(len(equilibria(v))==2,'expected two roots')
        else:
            mode = 'clearance'
            require(not equilibria(v),'unexpected positive root')
        rows.append(dict(q=q, mu=v.mu, B0=v.B0, R_MF=v.B0/v.mu, M=v.M, q_gain=gain,
                         q_crit=crit, q_fixed=fixed, q_numeric=numeric, peak_I=i,
                         peak=height, peak_error=err, regime=mode))
    table('E01_fixed', rows)
    log(f'gain={gain}, scan={crit}, fixed={fixed}, R_MF={p.B0/p.mu}')
    ax.axvspan(gain,crit,color='#f9e8da')
    ax.axvspan(fixed,1,color='#e2efe9')
    ax.plot([r['q'] for r in rows],[r['peak'] for r in rows],color=BLUE,lw=2,label=r'$g_{\max}$')
    ax.axhline(p.mu,color=RED,ls='--',label=r'$\mu$')
    ax.axvline(fixed,color=GREEN,ls=':',lw=1.2)
    ax.scatter(fixed,p.mu,color=GREEN,zorder=4)
    ax.set(xlabel='Fraction reallocated, q', ylabel='Rate per unit time', xlim=(.55,1.0),
           ylim=(.747,.99))
    ax.legend(loc='upper left',ncol=2,fontsize=10)
    ax.text(fixed-.012,p.mu-.065,f'{fixed:.3f}',ha='right',color=GREEN,fontsize=10)
    ax.text(.565,p.B0+.038,'Gain only',fontsize=10)


def small_shares(p, ax):
    base = np.linspace(*cfg.SHARE_RANGE)
    levels = np.sort(np.r_[base[~np.isclose(base[:,None],cfg.SHARES,rtol=0,atol=1e-14).any(axis=1)],cfg.SHARES])
    rows = []
    b1,b2 = p.b1*p.k1, p.b2*p.k2
    for ic, color, style in zip(cfg.RATE_IC,[BLUE,RED],['--','-']):
        boundary = (p.amin+ic*b2/(b2-b1))/(1+ic)
        series = []
        for a in levels:
            v = replace(p,a0=a,ic=ic,q=1.)
            gain, crit, floor = limits(v)
            i, height = peak(v)
            width = (height-v.B0)/height
            numeric = max(g(t,v) for t in [0.,*turns(v),1.])
            require(abs(height-numeric)<1e-11 and (crit<1)==(a>boundary)==(p.amin<floor)
                    and (height>v.B0)==(crit<1), 'small-share boundary')
            rows.append(dict(a0=a, m=v.amin, A=a-v.amin, Ic=ic, B0=v.B0, q_gain=gain,
                             q_crit=crit, a_min_full=boundary, m_max_full=floor,
                             Ic_max_full=v.M*(a-v.amin)/v.B0, I_peak_full=i,
                             width_full=width, R_lower_full=v.B0/height,
                             peak_error=abs(height-numeric)))
            if base[0]<=a<=base[-1]:
                series.append((a,crit))
        xx,yy = zip(*series)
        ax.plot(xx,yy,style,color=color,lw=2,label=rf'$I_c={ic:g}$')
        if base[0] < boundary < base[-1]:
            ax.scatter(boundary,1,color=color,zorder=5)
    table('E01_bounds',rows)
    ax.axhline(1,color='0.25',ls=':',lw=1.3)
    ax.axhline(gain,color=GREEN,ls='-.',label=r'$q_{\rm gain}$')
    ax.axvspan(cfg.SHARES[0],cfg.SHARES[2],color='#ebeff1',zorder=-2)
    ax.set(xlabel='Baseline share, a',ylabel=r'Required fraction $q_{\rm crit}$',
           xlim=(base[0],base[-1]),ylim=(.54,1.64))
    ax.legend(loc='upper right',fontsize=10)
    ax.text(.183,1.045,'Full transfer',fontsize=10)


def compare_transfer(p, grid):
    fixed_scan(replace(p,mu=cfg.MF_MU),grid[1,0])
    small_shares(p,grid[1,1])
