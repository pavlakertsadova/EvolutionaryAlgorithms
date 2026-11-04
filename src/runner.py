"""One run of an algorithm on a graph: shared by the app and the experiments."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import networkx as nx
import numpy as np

from .optimizers import optimize
from .qaoa import MaxCutQAOA


@dataclass
class RunOutcome:
    params: np.ndarray
    best_value: float       # exact ⟨C⟩ at the parameters found
    approx_ratio: float     # ⟨C⟩ / C_max
    p_optimal: float        # probability of an optimal cut in one measurement
    evals: int
    seconds: float
    history: np.ndarray     # best approximation ratio after each evaluation


def run_once(graph: nx.Graph, p: int, algorithm: str, budget: int, seed: int,
             shots: Optional[int] = None, backend: str = "fast") -> RunOutcome:
    problem = MaxCutQAOA(graph, p, backend=backend, shots=shots, seed=seed)
    start = time.perf_counter()
    result = optimize(algorithm, problem.expectation, problem.bounds, budget, seed)
    seconds = time.perf_counter() - start
    # With shots the observed value is noisy, so the result is reported exactly.
    params = result["best_x"]
    value = problem.exact_expectation(params)
    return RunOutcome(params, value, value / problem.exact.value,
                      problem.optimal_probability(params), result["evals"], seconds,
                      np.array(result["history"]) / problem.exact.value)
