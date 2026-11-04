"""QAOA for Max-Cut: Qiskit circuit, fast simulation and finite-shots estimation.

Parameter vector: [γ1, ..., γp, β1, ..., βp]  (2p numbers in total).
State: |γ,β⟩ = Π_k exp(-i βk ΣX) exp(-i γk C) |+⟩^n,
where C = Σ w_uv (1 - Z_u Z_v) / 2.
"""
from __future__ import annotations

from typing import Optional

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from .graphs import cut_values, solve_exact

BACKENDS = ("fast", "qiskit", "aer")


class MaxCutQAOA:
    """QAOA objective function for a given graph and depth p.

    backend:
      fast    numpy simulation of the same circuit, for large experiments;
      qiskit  exact simulation of the circuit with qiskit Statevector;
      aer     runs the circuit in AerSimulator (requires shots).
    If shots is set, ⟨C⟩ is estimated from samples instead of computed exactly.
    """

    def __init__(self, graph: nx.Graph, p: int, backend: str = "fast",
                 shots: Optional[int] = None, seed: Optional[int] = None):
        if p < 1:
            raise ValueError("p must be at least 1.")
        if backend not in BACKENDS:
            raise ValueError(f"Unknown backend: {backend!r}. Available: {BACKENDS}")
        if backend == "aer" and not shots:
            raise ValueError("Backend 'aer' requires shots.")
        self.graph = graph
        self.p = p
        self.backend = backend
        self.shots = shots
        self.n = graph.number_of_nodes()
        self.costs = cut_values(graph)
        self.exact = solve_exact(graph)
        self._rng = np.random.default_rng(seed)
        self._seed = seed
        self._flips = [np.arange(2**self.n) ^ (1 << q) for q in range(self.n)]
        self._aer = None

    @property
    def dim(self) -> int:
        return 2 * self.p

    @property
    def bounds(self) -> np.ndarray:
        """One full period: γ in [0, 2π), β in [0, π)."""
        return np.array([[0.0, 2 * np.pi]] * self.p + [[0.0, np.pi]] * self.p)

    def split(self, params) -> tuple:
        params = np.asarray(params, dtype=float)
        if params.shape != (self.dim,):
            raise ValueError(f"Expected {self.dim} parameters, got {params.shape}.")
        return params[: self.p], params[self.p:]

    def circuit(self, params, measure: bool = False) -> QuantumCircuit:
        """Build the QAOA circuit: Hadamards, then p layers of RZZ (cost) and RX (mixer)."""
        gammas, betas = self.split(params)
        qc = QuantumCircuit(self.n)
        qc.h(range(self.n))
        for gamma, beta in zip(gammas, betas):
            for u, v, weight in self.graph.edges(data="weight", default=1):
                # exp(-iγw(1-ZZ)/2) = RZZ(-γw) up to a global phase
                qc.rzz(-gamma * weight, u, v)
            qc.rx(2 * beta, range(self.n))
        if measure:
            qc.measure_all()
        return qc

    def statevector(self, params) -> np.ndarray:
        if self.backend == "fast":
            return self._fast_state(params)
        return np.asarray(Statevector(self.circuit(params)).data)

    def _fast_state(self, params) -> np.ndarray:
        gammas, betas = self.split(params)
        state = np.full(2**self.n, 2 ** (-self.n / 2), dtype=np.complex128)
        for gamma, beta in zip(gammas, betas):
            state = state * np.exp(-1j * gamma * self.costs)
            cos, sin = np.cos(beta), -1j * np.sin(beta)
            for flip in self._flips:
                state = cos * state + sin * state[flip]
        return state

    def probabilities(self, params) -> np.ndarray:
        return np.abs(self.statevector(params)) ** 2

    def expectation(self, params) -> float:
        """⟨C⟩: the exact value, or a sampled estimate if shots is set."""
        if self.backend == "aer":
            return self._aer_expectation(params)
        probs = self.probabilities(params)
        if self.shots:
            counts = self._rng.multinomial(self.shots, probs / probs.sum())
            return float(counts @ self.costs / self.shots)
        return float(probs @ self.costs)

    def exact_expectation(self, params) -> float:
        """Exact noiseless ⟨C⟩: for fair reporting of the final result."""
        return float(np.abs(self._fast_state(params)) ** 2 @ self.costs)

    def _aer_expectation(self, params) -> float:
        from qiskit import transpile
        from qiskit_aer import AerSimulator

        if self._aer is None:
            self._aer = AerSimulator(seed_simulator=self._seed)
        job = self._aer.run(transpile(self.circuit(params, measure=True), self._aer),
                            shots=self.shots)
        counts = job.result().get_counts()
        return sum(c * self.costs[int(b, 2)] for b, c in counts.items()) / self.shots

    def approximation_ratio(self, params) -> float:
        return self.exact_expectation(params) / self.exact.value

    def optimal_probability(self, params) -> float:
        """Probability that one measurement returns an optimal cut."""
        probs = np.abs(self._fast_state(params)) ** 2
        return float(probs[self.exact.optimal_mask].sum())

    def most_likely_partition(self, params) -> np.ndarray:
        """The cut most likely to be measured: 0/1 for each node."""
        index = int(np.argmax(np.abs(self._fast_state(params)) ** 2))
        return np.array([(index >> q) & 1 for q in range(self.n)])
