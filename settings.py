from dataclasses import dataclass
import os

VERSION = "2.5.0"
ENABLE_PARALLEL = True
MAX_WORKERS = 3
TRANSPARENT = False
DPI = 600
FONT = "Times New Roman"
SINGLE_SIZE = (7.2, 4.8)
SMOKE = os.environ.get("SIS_MODE", "full") == "smoke"
ODE_TOL = (2e-9, 2e-11)
NODE_TOL = (2e-7, 1e-11)
RESIDUAL_TOL = 1e-8
CHECK_SEED = 7041


@dataclass(frozen=True)
class Params:
    b1: float = 0.12
    b2: float = 0.08
    k1: int = 6
    k2: int = 15
    a0: float = 0.9
    amin: float = 0.1
    ic: float = 0.03
    h: float = 1
    q: float = 1
    mu: float = 0.2
    form: str = "Hill"

    @property
    def B0(self):
        return self.k1 * self.b1 * self.a0 + self.k2 * self.b2 * (1 - self.a0)

    @property
    def M(self):
        return self.q * self.b2 * self.k2 - self.b1 * self.k1


BASE = {
    1: Params(),
    2: Params(ic=0.15),
    3: Params(b1=0.03, b2=0.02, ic=0.15, h=2),
    4: Params(b1=0.1, ic=0.15, h=2),
    5: Params(b1=0.035, b2=0.02, k2=25, ic=0.15, h=2),
    6: Params(b1=0.2, b2=0.14, k1=2, k2=4, amin=0.3, ic=0.03, h=1),
    12: Params(k1=12, k2=13, b1=0.1, b2=0.095, ic=0.3, h=1, mu=0.5),
    8: Params(b2=0.1, ic=0.15, h=4),
    9: Params(b2=0.02, k2=25, h=4, ic=0.05),
    10: Params(ic=0.15, h=2),
    11: Params(b2=0.02, k2=15, ic=0.15, h=2),
}
SHARES = (0.146, 0.16, 0.17, 0.2, 0.9)
Q_COUNT = 11 if SMOKE else 101
SIG_Q = (0.75, 0.9, 1.0)
HAZARD_SCALE = 0.011
RATE_RATIOS = (1.25, 1.5, 2.5, 3.0)
RATE_Q = (0, 0.5, 0.75, 0.9, 1)
RATE_IC = (0.01, 0.03)
BRANCH_POINTS = 250 if SMOKE else 2500
H_GRID = (1, 5, 41 if SMOKE else 401)
BASIN_GRID = (0, 1800, 361)
LEVELS = {5: ("Regular", "ER", "BA"), 6: (0, 4, 1, 0.4)}
SIZES = {5: (80, 120) if SMOKE else (500, 5000), 6: (80, 120) if SMOKE else (500, 1500)}
GRAPH_SEEDS = (41,) if SMOKE else (41, 51, 61)
NODE_R = (0.82, 0.94, 1.06, 1.18)
NODE_INITIAL = (0.001, 0.65)
NODE_H = (1, 2, 4)
NODE_TIME = 8 if SMOKE else 240
REGULAR_RATIO = 1.06
REGULAR_TIMES = (240, 480)
ALT_B2 = 0.098
ALT_H = 2
MATCH_IC = (0.4, 0.99)
REDUCTIONS = (0.005, 0.01, 0.015, 0.02)
INTERVENTION = 0.015
PAIR_GRID = (0, 60, 241)
RETAINED_GRID = (0, 1, 11 if SMOKE else 51)
MATCH_TIME = 150
SHAPE_IC = (0.05, 0.2)
FORMS = ("Hill", "Exponential", "Linear")
SHAPE_POINTS = 350 if SMOKE else 3500
FLOW_GRID = (0, 60, 601)
BINARY_N = (80, 120) if SMOKE else (500, 2000)
BINARY_SEEDS = (101,) if SMOKE else (101, 202, 303)
BINARY_REPS = 2 if SMOKE else 12
BINARY_DT = (0.1, 0.05)
SEED_RATIO = (0.95, 1.05)
BINARY_FACTOR = 100000
NEAR_FACTOR = 70000
FOLD_START = (0.18, 0.028)
LOCAL_GRID = (1e-6, 0.06, 61)
DISTANCES = (0.001, 0.003, 0.007, 0.015, 0.035, 0.06)
POP = 300 if SMOKE else 10000
TRIALS = 3 if SMOKE else 80
COUNT_SEED = 60401
CTMC_SEED = 735541
COUNT_STEPS = (0.1, 0.05)
END = 800
BURN = 200
LAG = 10

SMALL_COMMON = dict(a0=0.2, k1=6, k2=15, q=1., ic=0.03, h=1., mu=1.104225)
SMALL_SETS = (("X", 0.12, 0.104, 0.0816), ("Y", 0.10, 0.12, 0.08))
SMALL_EPS = 0.001

MF_MU = 0.93
MF_SETS = (("X", 0.26, 0.118, 0.0872), ("Y", 0.10, 0.12, 0.08))
MF_COMMON = dict(a0=0.9, k1=6, k2=15, q=1., ic=0.03, h=1., mu=MF_MU)
BASE[7] = Params(amin=MF_SETS[0][1], b1=MF_SETS[0][2], b2=MF_SETS[0][3], **MF_COMMON)
MF_PRE_TIME = 200
MF_POST_TIME = 400
MF_DT = 2 if SMOKE else 0.5
MF_GRID = 101 if SMOKE else 2001
MF_STRENGTHS = 21 if SMOKE else 401
MF_TOL = (2e-10, 2e-12)
MF_STEP = 2.
MF_COMPARE_TOL = 2e-8
SHARE_RANGE = (0.13, 0.22, 31 if SMOKE else 451)

FIGURE_IDS = {i: (i+1,) for i in range(13)}
PANEL_SIZE = 12
PANEL_COLOR = "#162e43"
PANEL_TITLES = {
    2: ("Recovery-rate scan", "Coexistence window", "Fixed recovery rate", "Small time budgets"),
    5: ("Equilibrium branches", "Upper fold in detail"),
    6: ("Regular networks", "Random networks (ER)", "Preferential attachment (BA)"),
    7: tuple(rf"Hill response, $h={h}$" for h in NODE_H),
    8: ("Untreated trajectories", "Allocation at equal prevalence",
        "Control from the upper equilibrium", "Intervention strength"),
    9: ("Prevalence after control", "Effect of adaptation"),
    10: tuple(("Clipped linear" if form=="Linear" else form) +
             rf", $I_c={ic:g}$" for ic in SHAPE_IC for form in FORMS),
    11: ("Infectious neighbours", "Incidence by layer", "Pair model and simulations"),
    12: ("Return to equilibrium", "Fluctuation size", "Temporal dependence"),
    13: ("Infectious neighbours by layer", "Response to targeted control"),
}
