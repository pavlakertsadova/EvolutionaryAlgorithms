"""Graph generation and the exact Max-Cut solution by exhaustive search."""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

GRAPH_TYPES = ("regular", "erdos", "weighted")
MAX_BRUTE_FORCE_NODES = 22


def make_graph(kind: str, n: int, seed: int) -> nx.Graph:
    """Return a reproducible connected graph with integer edge weights.

    Integer weights guarantee that ⟨C⟩ is periodic in γ with period 2π.
    """
    if n < 3:
        raise ValueError("A graph needs at least 3 nodes.")
    if kind == "regular":
        if n % 2:
            raise ValueError("A 3-regular graph exists only for an even number of nodes.")
        graph = _first_connected(lambda s: nx.random_regular_graph(3, n, seed=s), seed)
    elif kind in ("erdos", "weighted"):
        graph = _first_connected(lambda s: nx.gnp_random_graph(n, 0.5, seed=s), seed)
    else:
        raise ValueError(f"Unknown graph type: {kind!r}. Available: {GRAPH_TYPES}")

    rng = np.random.default_rng(seed)
    for u, v in sorted(graph.edges()):
        graph[u][v]["weight"] = int(rng.integers(1, 11)) if kind == "weighted" else 1
    return graph


def _first_connected(factory, seed: int, attempts: int = 1000) -> nx.Graph:
    for offset in range(attempts):
        graph = factory(seed + offset)
        if nx.is_connected(graph):
            return graph
    raise RuntimeError("No connected graph was found.")


def cut_values(graph: nx.Graph) -> np.ndarray:
    """The cut value of each of the 2^n bitstrings (bit i = node i)."""
    n = graph.number_of_nodes()
    if n > MAX_BRUTE_FORCE_NODES:
        raise ValueError(f"At most {MAX_BRUTE_FORCE_NODES} nodes are supported.")
    indices = np.arange(2**n, dtype=np.int64)
    values = np.zeros(2**n, dtype=np.float64)
    for u, v, weight in graph.edges(data="weight", default=1):
        values += weight * (((indices >> u) ^ (indices >> v)) & 1)
    return values


@dataclass(frozen=True)
class ExactSolution:
    value: float
    optimal_mask: np.ndarray


def solve_exact(graph: nx.Graph) -> ExactSolution:
    """Find the exact maximum cut by exhaustive search."""
    values = cut_values(graph)
    best = float(values.max())
    return ExactSolution(best, np.isclose(values, best))
