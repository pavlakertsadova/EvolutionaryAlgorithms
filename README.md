# Evolutionary Optimization of QAOA Parameters for Max-Cut

Compares multi-start COBYLA, a real-coded genetic algorithm (DEAP) and CMA-ES (`cma`) at optimizing
the 2p parameters of QAOA. All three get the same budget of circuit evaluations.

## Installation

Python 3.9 or newer is required. Qiskit 2.3 will drop Python 3.9, so use 3.10+ if you can.

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

## Commands

App:

```bash
.venv/bin/streamlit run app.py
```

Tests:

```bash
.venv/bin/pytest -q
```

One experiment:

```bash
.venv/bin/python experiments/run.py --graph regular --n 8 --p 2 --algo cmaes --runs 20
```

The full plan (1440 runs, a few minutes; an interrupted run resumes where it stopped):

```bash
.venv/bin/python experiments/run.py --all --jobs 8
```

Summary, Wilcoxon tests and Holm correction:

```bash
.venv/bin/python experiments/analyze.py
```

Heatmap at p = 1:

```bash
.venv/bin/python experiments/heatmap.py --graph weighted --out results/heatmap_p1_weighted
```

## Structure

| File | Contents |
|---|---|
| `src/graphs.py` | Seeded graphs and the exact optimum by brute force |
| `src/qaoa.py` | Qiskit circuit, fast numpy simulation, AerSimulator and shots |
| `src/optimizers.py` | COBYLA, GA, CMA-ES, shared interface and the `Fitness` counter |
| `src/runner.py` | One run, used by both the app and the experiments |
| `experiments/` | Experiments, analysis and heatmap |
| `results/` | CSV files, summaries and images |
| `docs/` | Demo script, backup video and screenshots |
| `tests/` | Automated tests |

## Results format

`results/results.csv` has one row per run:
`algorithm, graph_type, n, p, graph_seed, run_seed, evals, best_value, approx_ratio, p_optimal`.

`results/results_history.csv` stores the convergence curve every 25 evaluations:
`algorithm, graph_type, n, p, graph_seed, run_seed, evals, approx_ratio`.

Repetition `i` uses `graph_seed = run_seed = seed + i`, so the algorithms are compared in pairs.

## Results

Median approximation ratio over 1440 runs (8 and 12 nodes, p = 1, 2, 3, 5, budget 1000, 20 graphs per setting):

| Graph | COBYLA | GA | CMA-ES |
|---|---|---|---|
| 3-regular | **0.877** | 0.861 | 0.836 |
| Erdős–Rényi | **0.868** | 0.859 | 0.828 |
| Weighted | 0.779 | **0.813** | 0.763 |

Over all runs, the medians of COBYLA and GA are nearly equal (0.839 and 0.840), and CMA-ES is lower (0.813).

`results/summary.csv` has the medians, paired Wilcoxon p-values against COBYLA and Holm-adjusted
p-values for each of the 24 configurations. Tests are per configuration, because pooling them would
count dependent pairs as independent. After Holm correction over 48 tests, 21 differences remain significant:

| Compared with COBYLA | Significantly better | Significantly worse |
|---|---|---|
| GA | 4 (all weighted) | 9 (3 Erdős–Rényi, 6 3-regular) |
| CMA-ES | 0 | 8 |

Five of the nine GA losses are practically zero, with a median difference of about 0.001 or less
(all four p = 1 cases and one p = 2 case).

## Implementation notes

- The optimizers search in normalized [0, 1]^d. `boundary` selects `wrap` (periodic, the default) or `clip`.
- The GA uses DEAP: tournament selection, BLX-α crossover, Gaussian mutation and elitism.
- CMA-ES uses the `cma` library and has a built-in fallback implementation. It does not restart: on tuning
  graphs (seeds 100–109) it rarely converged before the budget at p ≥ 2, and IPOP restarts brought no improvement.
- Only `boundary="wrap"` was run in the experiments, so the results say nothing about wrap versus clip.
- COBYLA restarts until the budget is spent. `maxiter` enforces the limit because raising an exception
  inside its callback aborts Python with the Fortran COBYLA in SciPy < 1.16.
- The large experiments use a numpy simulation of the same circuit because it is fast. A test proves
  that it matches Qiskit `Statevector` up to a global phase.
- Edge weights are integers, so ⟨C⟩ is periodic: γ in [0, 2π) and β in [0, π).
- With shots, the optimizer sees the noisy estimate, while the final result is reported exactly.
