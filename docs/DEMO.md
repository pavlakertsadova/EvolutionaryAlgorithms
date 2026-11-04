# Demo script (5 minutes)

## Before the presentation

- [ ] Start `.venv/bin/streamlit run app.py` and wait for the page to load.
- [ ] Press **Run** once so the result is cached.
- [ ] Open `docs/demo_backup.webm` in a browser and leave it in a separate tab as a backup.
- [ ] Open `src/optimizers.py` if you want to show code live.

## Flow

| Time | What you show | What you say |
|---|---|---|
| 0:00–0:30 | "Architecture" slide | The app and the experiments share the same code. |
| 0:30–1:00 | "Code" slide | Every algorithm goes through one counter, so the budget is equal. |
| 1:00–1:40 | **Live demo**: the settings | I choose a weighted graph with 8 nodes, p = 3 and a budget of 1000. |
| 1:40–2:40 | Press **Run** | On the left is convergence, on the right is the cut that was found. |
| 2:40–3:20 | **Fitness landscape** | The parameters form a landscape with several separate peaks. |
| 3:20–4:00 | **Saved results**: Weighted, 12 nodes, p = 3 | One graph proves little, so here are 20. GA leads: 0.818 against 0.787 for COBYLA. |
| 4:00–4:30 | **Saved results**: 3-regular, 12 nodes, p = 5 | On unweighted graphs it reverses: COBYLA 0.916, GA 0.888. |
| 4:30–5:00 | Conclusion | No optimizer wins everywhere. Overall COBYLA and GA are nearly tied; GA is better on weighted graphs. |

## What you will see

With the default settings (seed 1), the live run shows GA leading with a median of 0.840. Other seeds
can show a different leader. That is expected, because one graph is not a statistical conclusion, and it
makes a good transition to **Saved results**.

## If something goes wrong

1. The app does not start: play `docs/demo_backup.webm`.
2. There is no video: show the images in `docs/screenshots/`.
3. A calculation is slow: lower the budget to 200 and the repetitions to 1.

## Likely questions

**Why not use only Qiskit?** The plan needs over a million evaluations. numpy simulates the same circuit
much faster, and a test confirms that it matches Qiskit.

**Why does COBYLA do so well?** It restarts here until the budget runs out. A plausible explanation is
that unweighted landscapes are smoother, so local search from several starts works well. We did not test this directly.

**Why is CMA-ES last?** We don't know for certain. It is never significantly better than COBYLA and is worse in 8
configurations. IPOP restarts did not help on separate tuning graphs, because at p ≥ 2 it rarely converges within 1000 evaluations.

**Is the GA result significant?** After Holm correction over 48 tests, GA is better than COBYLA in 4 configurations,
all on weighted graphs, and worse in 9. Five of those nine are practically zero. Overall the medians are nearly equal (0.839 and 0.840).

**Which libraries do you use?** DEAP for the GA and `cma` for CMA-ES. pymoo's own CMA-ES is built on the same `cma` library.

**Is this real quantum hardware?** No, it is a simulation of up to 12 qubits. Shots mode simulates only
the noise from a finite number of measurements, not hardware noise.
