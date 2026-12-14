# When disease avoidance backfires: How reallocating contact time shapes transmission, persistence and targeted control

[中文](README_zh.md)

## Figure scripts

| File | Purpose |
| --- | --- |
| `Fig1.py` | Two-layer SIS model, contact time allocation and transmission feedback. |
| `Fig2.py` | Partial time transfer, transmission gain and coexistence thresholds. |
| `Fig3.py` | Critical difference in layer capacities across Hill exponents. |
| `Fig4.py` | Basins of attraction for different initial prevalences. |
| `Fig5.py` | Endemic branches, stability and both folds. |
| `Fig6.py` | Finite-time outcomes on regular, ER and BA networks at matched invasion ratios. |
| `Fig7.py` | Degree heterogeneity and sensitivity to initial prevalence at a fixed time. |
| `Fig8.py` | Targeted control in two populations with identical untreated trajectories. |
| `Fig9.py` | Adaptive allocation versus time shares fixed at the pre-intervention endemic state. |
| `Fig10.py` | Equilibrium branches for Hill, exponential and clipped linear responses. |
| `Fig11.py` | Neighbour infection probabilities and incidence by layer, with a simulation check of the pair approximation. |
| `Fig12.py` | Critical slowing down and fluctuations near the loss of the high endemic state. |
| `Fig13.py` | Pair approximation under targeted control with matched mean-field invasion ratio and endemic prevalence. |

## Shared modules

| File | Purpose |
| --- | --- |
| `run_all.py` | Schedules figure runs, parallel workers, checkpoint recovery and figure export. |
| `settings.py` | Defines parameters, scan ranges, random seeds and run options. |
| `model.py` | Implements time allocation, equilibrium solvers, pair equations and integration. |
| `scalar.py` | Computes mean-field branches, intervention effects and fluctuations near folds. |
| `transfer.py` | Computes transfer thresholds and tests coexistence with small time budgets. |
| `matched.py` | Matches untreated mean-field dynamics and compares control outcomes. |
| `graphs.py` | Builds network layers and sparse adjacency matrices. |
| `networks.py` | Computes spectral thresholds and tracks node infection probabilities. |
| `continuation.py` | Traces network endemic branches by mean prevalence and refines minima. |
| `pairs.py` | Computes pair thresholds and intervention responses, and simulates individual infection states. |
| `fluctuations.py` | Estimates fluctuations, basin exits and extinction using discrete-time binomial sampling. |
| `continuous_time.py` | Simulates continuous-time SIS counts event by event. |
| `checks.py` | Checks numerical behaviour before each run and validates figure outputs. |
| `verify.py` | Tests equations and full-run outputs for consistency and regressions. |
| `output.py` | Applies plot styles and saves figures, data and logs. |
