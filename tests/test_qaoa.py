import networkx as nx
import numpy as np
import pytest

from src.graphs import GRAPH_TYPES, cut_values, make_graph, solve_exact
from src.optimizers import OPTIMIZERS, BudgetExceeded, Fitness, optimize
from src.qaoa import MaxCutQAOA
from src.runner import run_once


def cycle(n):
    graph = nx.cycle_graph(n)
    nx.set_edge_attributes(graph, 1, "weight")
    return graph


def test_four_cycle_max_cut_is_four():
    assert solve_exact(cycle(4)).value == 4


def test_cut_values_match_hand_count():
    values = cut_values(cycle(4))
    assert values[0b0101] == 4 and values[0b0011] == 2 and values[0] == 0


@pytest.mark.parametrize("kind", GRAPH_TYPES)
def test_graphs_are_reproducible_and_connected(kind):
    first, second = make_graph(kind, 8, 3), make_graph(kind, 8, 3)
    assert nx.is_connected(first)
    assert sorted(first.edges(data="weight")) == sorted(second.edges(data="weight"))


def test_regular_graph_needs_even_nodes():
    with pytest.raises(ValueError):
        make_graph("regular", 7, 1)


def test_even_cycle_p1_optimum_is_three_quarters():
    problem = MaxCutQAOA(cycle(8), p=1)
    gammas = np.linspace(0, 2 * np.pi, 121)
    betas = np.linspace(0, np.pi, 121)
    best = max(problem.approximation_ratio([g, b]) for g in gammas for b in betas)
    assert best == pytest.approx(0.75, abs=1e-3)


@pytest.mark.parametrize("kind", GRAPH_TYPES)
def test_fast_simulation_matches_qiskit_circuit(kind):
    graph = make_graph(kind, 6, 2)
    params = np.array([0.7, 1.9, 0.4, 2.2])
    fast = MaxCutQAOA(graph, 2).statevector(params)
    circuit = MaxCutQAOA(graph, 2, backend="qiskit").statevector(params)
    assert abs(np.vdot(fast, circuit)) == pytest.approx(1.0, abs=1e-9)  # equal up to a global phase


def test_aer_shots_agree_with_exact_expectation():
    graph = make_graph("regular", 6, 1)
    params = [0.6, 0.4]
    aer = MaxCutQAOA(graph, 1, backend="aer", shots=20000, seed=1)
    assert aer.expectation(params) == pytest.approx(aer.exact_expectation(params), abs=0.1)


def test_uniform_state_gives_half_of_total_weight():
    graph = make_graph("weighted", 6, 1)
    problem = MaxCutQAOA(graph, 1)
    total = sum(w for _, _, w in graph.edges(data="weight"))
    assert problem.expectation([0.0, 0.0]) == pytest.approx(total / 2)


def test_period_of_parameters():
    problem = MaxCutQAOA(make_graph("weighted", 6, 1), 1)
    value = problem.expectation([1.1, 0.3])
    assert problem.expectation([1.1 + 2 * np.pi, 0.3]) == pytest.approx(value)
    assert problem.expectation([1.1, 0.3 + np.pi]) == pytest.approx(value)


def test_fitness_refuses_extra_calls_and_tracks_best():
    # The search runs in normalized [0, 1], mapped here to [0, 10].
    tracked = Fitness(lambda x: float(x[0]), np.array([[0.0, 10.0]]), 2, "clip")
    tracked([0.1])
    tracked([0.3])
    with pytest.raises(BudgetExceeded):
        tracked([0.5])
    assert tracked.best == pytest.approx(3.0)
    assert tracked.history == pytest.approx([1.0, 3.0])


@pytest.mark.parametrize("boundary, expected", [("wrap", 0.25), ("clip", 1.0)])
def test_fitness_boundary_handling(boundary, expected):
    tracked = Fitness(lambda x: float(x[0]), np.array([[0.0, 1.0]]), 1, boundary)
    assert tracked([1.25]) == pytest.approx(expected)


@pytest.mark.parametrize("algorithm", OPTIMIZERS)
@pytest.mark.parametrize("boundary", ["wrap", "clip"])
@pytest.mark.parametrize("budget", [1, 7, 137, 500])
def test_optimizers_use_exactly_the_budget(algorithm, boundary, budget):
    problem = MaxCutQAOA(make_graph("regular", 6, 1), 2)
    calls = []

    def fitness(x):
        calls.append(x)
        return problem.expectation(x)

    result = optimize(algorithm, fitness, problem.bounds, budget, seed=1, boundary=boundary)
    assert len(calls) == budget == result["evals"] == len(result["history"])
    assert np.all(np.diff(result["history"]) >= 0)
    assert np.all(result["best_x"] >= problem.bounds[:, 0])
    assert np.all(result["best_x"] <= problem.bounds[:, 1])


@pytest.mark.parametrize("algorithm", OPTIMIZERS)
def test_optimizers_are_reproducible(algorithm):
    graph = make_graph("regular", 6, 1)
    first = run_once(graph, 2, algorithm, 200, seed=5)
    second = run_once(graph, 2, algorithm, 200, seed=5)
    assert first.best_value == second.best_value


@pytest.mark.parametrize("algorithm", OPTIMIZERS)
def test_optimizers_reach_p1_cycle_optimum(algorithm):
    outcome = run_once(cycle(8), 1, algorithm, 600, seed=1)
    assert outcome.approx_ratio == pytest.approx(0.75, abs=0.01)


def test_regular_graph_beats_p1_worst_case_guarantee():
    # Farhi et al.: at p = 1 on 3-regular graphs the ratio is at least 0.6924
    outcome = run_once(make_graph("regular", 10, 1), 1, "cmaes", 400, seed=1)
    assert outcome.approx_ratio >= 0.6924


def test_shots_report_exact_value():
    graph = make_graph("regular", 6, 1)
    outcome = run_once(graph, 1, "ga", 100, seed=1, shots=100)
    exact = MaxCutQAOA(graph, 1).exact_expectation(outcome.params)
    assert outcome.best_value == pytest.approx(exact)
