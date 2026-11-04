"""Demo app: evolutionary optimization of QAOA parameters for Max-Cut.

Run with:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from experiments.heatmap import landscape
from src.graphs import make_graph
from src.qaoa import MaxCutQAOA
from src.runner import run_once

RESULTS_FILE = Path("results/results.csv")
HISTORY_FILE = Path("results/results_history.csv")
TIE_MARGIN = 0.005

ALGORITHM_LABELS = {"cobyla": "COBYLA", "ga": "GA", "cmaes": "CMA-ES"}
# The color follows the algorithm everywhere, regardless of which ones are selected.
ALGORITHM_COLORS = {"cobyla": "#2a78d6", "ga": "#eb6834", "cmaes": "#1baf7a"}
BAND_COLORS = {"cobyla": "rgba(42,120,214,.15)", "ga": "rgba(235,104,52,.15)",
               "cmaes": "rgba(27,175,122,.15)"}
SIDE_COLORS = ("#2a78d6", "#eb6834")
GRAPH_LABELS = {"regular": "3-regular", "erdos": "Erdős–Rényi", "weighted": "Weighted"}
SEQUENTIAL_BLUE = [[0, "#f4f8fd"], [0.2, "#cfe1f7"], [0.4, "#8fbaec"],
                   [0.6, "#4a8fe0"], [0.8, "#2a78d6"], [1, "#14447f"]]
CHART_LAYOUT = dict(template="plotly_white", font=dict(size=14),
                    margin=dict(l=60, r=20, t=30, b=55), hovermode="x unified",
                    legend=dict(orientation="h", y=1.08, x=0))


@st.cache_data(show_spinner=False)
def run_comparison(kind: str, n: int, graph_seed: int, p: int, algorithms: tuple,
                   budget: int, repeats: int, shots) -> dict:
    """Run each algorithm repeats times on the same graph and budget."""
    graph = make_graph(kind, n, graph_seed)
    return {name: [run_once(graph, p, name, budget, seed=seed, shots=shots)
                   for seed in range(1, repeats + 1)] for name in algorithms}


@st.cache_data(show_spinner=False)
def load_landscape(kind: str, n: int, graph_seed: int):
    return landscape(make_graph(kind, n, graph_seed), resolution=81)


@st.cache_data(show_spinner=False)
def load_csv(path: Path, modified: float) -> pd.DataFrame:
    """modified refreshes the cache when the file changes."""
    return pd.read_csv(path)


def headline(medians: dict) -> str:
    """Name a leader only if the medians differ by at least 0.005."""
    ranked = sorted(medians, key=medians.get, reverse=True)
    if len(ranked) == 1:
        return f"{ALGORITHM_LABELS[ranked[0]]}: median ratio {medians[ranked[0]]:.3f}"
    if medians[ranked[0]] - medians[ranked[1]] < TIE_MARGIN:
        tied = [ALGORITHM_LABELS[a] for a in ranked if medians[ranked[0]] - medians[a] < TIE_MARGIN]
        return f"No clear leader: {' and '.join(tied)} are around {medians[ranked[0]]:.3f}"
    return f"{ALGORITHM_LABELS[ranked[0]]} leads with a median ratio of {medians[ranked[0]]:.3f}"


def best_run(runs: list):
    return max(runs, key=lambda run: run.best_value)


def convergence_chart(outcomes: dict) -> go.Figure:
    fig = go.Figure()
    for name, runs in outcomes.items():
        histories = np.array([run.history for run in runs])
        low, median, high = np.percentile(histories, [25, 50, 75], axis=0)
        x = np.arange(1, histories.shape[1] + 1)
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[high, low[::-1]], fill="toself",
                                 fillcolor=BAND_COLORS[name], line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=median, name=ALGORITHM_LABELS[name],
                                 line=dict(color=ALGORITHM_COLORS[name], width=2),
                                 hovertemplate="%{y:.3f}"))
    fig.update_layout(height=430, xaxis_title="Circuit evaluations",
                      yaxis_title="Approximation ratio", **CHART_LAYOUT)
    return fig


def cut_chart(graph: nx.Graph, partition: np.ndarray) -> go.Figure:
    """Draw the cut: color is the side, a solid line is a cut edge."""
    pos = nx.spring_layout(graph, seed=7, weight=None)
    fig = go.Figure()
    for is_cut, color, width, dash, label in (
            (False, "#c3c2b7", 1.5, "dot", "Uncut edge"),
            (True, "#0b0b0b", 2.5, "solid", "Cut edge")):
        xs, ys = [], []
        for u, v in graph.edges():
            if bool(partition[u] != partition[v]) == is_cut:
                xs += [pos[u][0], pos[v][0], None]
                ys += [pos[u][1], pos[v][1], None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=label, hoverinfo="skip",
                                 line=dict(color=color, width=width, dash=dash)))
    for side, name in ((0, "Side A"), (1, "Side B")):
        nodes = [v for v in graph.nodes() if partition[v] == side]
        fig.add_trace(go.Scatter(
            x=[pos[v][0] for v in nodes], y=[pos[v][1] for v in nodes],
            mode="markers+text", name=name, text=[str(v) for v in nodes],
            textfont=dict(color="white", size=13), hovertemplate=f"Node %{{text}}: {name}<extra></extra>",
            marker=dict(size=30, color=SIDE_COLORS[side], line=dict(color="white", width=2))))
    fig.update_layout(height=430, template="plotly_white", font=dict(size=14),
                      margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.08, x=0),
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


def summary_table(outcomes: dict, c_max: float) -> pd.DataFrame:
    rows = []
    for name, runs in outcomes.items():
        ratios = [run.approx_ratio for run in runs]
        rows.append({
            "Algorithm": ALGORITHM_LABELS[name],
            "Median ratio": np.median(ratios),
            "Best ratio": np.max(ratios),
            "Best ⟨C⟩": best_run(runs).best_value,
            "C_max": c_max,
            "P(optimal cut)": best_run(runs).p_optimal,
            "Evaluations": runs[0].evals,
            "Runtime, s": np.mean([run.seconds for run in runs]),
        })
    return pd.DataFrame(rows)


def live_tab() -> None:
    with st.form("settings"):
        col1, col2, col3, col4 = st.columns(4)
        kind = col1.selectbox("Graph", list(GRAPH_LABELS), index=2, format_func=GRAPH_LABELS.get)
        n = col2.selectbox("Nodes", [6, 8, 10, 12], index=1)
        p = col3.selectbox("Depth p", [1, 2, 3, 5], index=2)
        graph_seed = col4.number_input("Graph seed", 1, 9999, 1)
        col5, col6, col7 = st.columns([2, 1, 1])
        algorithms = col5.multiselect("Algorithms", list(ALGORITHM_LABELS),
                                      default=list(ALGORITHM_LABELS),
                                      format_func=ALGORITHM_LABELS.get)
        budget = col6.select_slider("Evaluation budget", [100, 200, 500, 1000, 2000], 1000)
        repeats = col7.select_slider("Repetitions", [1, 3, 5, 10], 5)
        use_shots = st.checkbox("Simulate finite-measurement noise (1024 shots)")
        submitted = st.form_submit_button("Run", type="primary")

    if kind == "regular" and n % 2:
        st.error("A 3-regular graph needs an even number of nodes.")
        return
    if submitted:
        if not algorithms:
            st.warning("Select at least one algorithm.")
            return
        ordered = tuple(a for a in ALGORITHM_LABELS if a in algorithms)
        st.session_state.run = dict(kind=kind, n=n, graph_seed=int(graph_seed), p=p,
                                    algorithms=ordered, budget=budget, repeats=repeats,
                                    shots=1024 if use_shots else None)
    if "run" not in st.session_state:
        st.info("Choose the settings and press Run.")
        return

    cfg = st.session_state.run
    with st.spinner("Optimizing..."):
        outcomes = run_comparison(**cfg)
    graph = make_graph(cfg["kind"], cfg["n"], cfg["graph_seed"])
    problem = MaxCutQAOA(graph, cfg["p"])
    c_max = problem.exact.value

    winner = max(outcomes, key=lambda a: np.median([r.approx_ratio for r in outcomes[a]]))
    st.subheader(headline({a: float(np.median([r.approx_ratio for r in runs]))
                           for a, runs in outcomes.items()}))
    noise = f", {cfg['shots']} shots" if cfg["shots"] else ""
    st.caption(f"{GRAPH_LABELS[cfg['kind']]} graph, {cfg['n']} nodes, p = {cfg['p']} "
               f"({2 * cfg['p']} parameters), budget {cfg['budget']}, "
               f"{cfg['repeats']} repetitions{noise}. Exact optimum: C_max = {c_max:g}. "
               "One graph and a few repetitions are not a statistical conclusion; see Saved results.")
    if cfg["shots"]:
        st.caption("With shots, the curves show the noisy values the algorithm sees. "
                   "The table reports the exact ⟨C⟩ at the parameters found.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Convergence:** median and interquartile range")
        st.plotly_chart(convergence_chart(outcomes))
    with right:
        shown = st.radio("**Cut found by**", list(outcomes), horizontal=True,
                         format_func=ALGORITHM_LABELS.get, index=list(outcomes).index(winner))
        partition = problem.most_likely_partition(best_run(outcomes[shown]).params)
        value = problem.costs[sum(int(b) << q for q, b in enumerate(partition))]
        st.plotly_chart(cut_chart(graph, partition))
        st.caption(f"The cut most likely to be measured has a value of {value:g} out of {c_max:g}.")

    st.dataframe(summary_table(outcomes, c_max).style.format({
        "Median ratio": "{:.3f}", "Best ratio": "{:.3f}", "Best ⟨C⟩": "{:.2f}",
        "C_max": "{:g}", "P(optimal cut)": "{:.3f}", "Runtime, s": "{:.2f}",
    }), hide_index=True, width="stretch")
    st.caption("Runtime is the average for one run of the algorithm.")


def landscape_tab() -> None:
    st.subheader("The fitness landscape at p = 1 has several separate peaks")
    col1, col2, col3 = st.columns(3)
    kind = col1.selectbox("Graph", list(GRAPH_LABELS), format_func=GRAPH_LABELS.get, key="l_kind")
    n = col2.selectbox("Nodes", [6, 8, 10], index=1, key="l_n")
    seed = col3.number_input("Graph seed", 1, 9999, 1, key="l_seed")
    gammas, betas, ratios = load_landscape(kind, n, int(seed))
    i, j = np.unravel_index(np.argmax(ratios), ratios.shape)
    fig = go.Figure(go.Heatmap(
        x=gammas, y=betas, z=ratios, colorscale=SEQUENTIAL_BLUE,
        colorbar=dict(title="Ratio"),
        hovertemplate="γ = %{x:.2f}<br>β = %{y:.2f}<br>ratio = %{z:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[gammas[j]], y=[betas[i]], mode="markers", showlegend=False,
                             marker=dict(size=13, color="white", line=dict(color="#0b0b0b", width=2)),
                             hovertemplate=f"Best: {ratios[i, j]:.3f}<extra></extra>"))
    fig.update_layout(height=500, template="plotly_white", font=dict(size=14),
                      margin=dict(l=60, r=20, t=20, b=55), xaxis_title="γ", yaxis_title="β",
                      xaxis=dict(tickvals=np.pi * np.arange(0, 2.01, 0.5),
                                 ticktext=["0", "π/2", "π", "3π/2", "2π"]),
                      yaxis=dict(tickvals=np.pi * np.arange(0, 1.01, 0.25),
                                 ticktext=["0", "π/4", "π/2", "3π/4", "π"]))
    st.plotly_chart(fig)
    st.caption(f"The best ratio on the grid is {ratios[i, j]:.3f}.")


def saved_tab() -> None:
    if not RESULTS_FILE.exists() or not HISTORY_FILE.exists():
        st.info("No saved results. Run `python experiments/run.py --all --jobs 8`.")
        return
    results = load_csv(RESULTS_FILE, RESULTS_FILE.stat().st_mtime)
    history = load_csv(HISTORY_FILE, HISTORY_FILE.stat().st_mtime)
    col1, col2, col3 = st.columns(3)
    kind = col1.selectbox("Graph", list(GRAPH_LABELS), index=2, format_func=GRAPH_LABELS.get,
                          key="s_kind")
    n = col2.selectbox("Nodes", sorted(results.n.unique()), index=1, key="s_n")
    p = col3.selectbox("Depth p", sorted(results.p.unique()), index=2, key="s_p")

    mask = lambda df: df[(df.graph_type == kind) & (df.n == n) & (df.p == p)]  # noqa: E731
    subset, curves = mask(results), mask(history)
    if subset.empty:
        st.warning("No results for this combination.")
        return
    st.subheader(headline(subset.groupby("algorithm").approx_ratio.median().to_dict()))
    st.caption(f"{subset.graph_seed.nunique()} different graphs and an equal budget of "
               f"{subset.evals.max()} evaluations for each algorithm.")

    fig = go.Figure()
    for name in ALGORITHM_LABELS:
        data = curves[curves.algorithm == name]
        if data.empty:
            continue
        stats = data.groupby("evals").approx_ratio.quantile([0.25, 0.5, 0.75]).unstack()
        x = stats.index.to_numpy()
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]],
                                 y=np.r_[stats[0.75].to_numpy(), stats[0.25].to_numpy()[::-1]],
                                 fill="toself", fillcolor=BAND_COLORS[name], line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=stats[0.5], name=ALGORITHM_LABELS[name],
                                 line=dict(color=ALGORITHM_COLORS[name], width=2),
                                 hovertemplate="%{y:.3f}"))
    fig.update_layout(height=430, xaxis_title="Circuit evaluations",
                      yaxis_title="Approximation ratio", **CHART_LAYOUT)
    st.plotly_chart(fig)

    table = subset.groupby("algorithm").agg(
        median=("approx_ratio", "median"), best=("approx_ratio", "max"),
        p_opt=("p_optimal", "median"), runs=("run_seed", "count")).reindex(
        [a for a in ALGORITHM_LABELS if a in set(subset.algorithm)])
    table.index = [ALGORITHM_LABELS[a] for a in table.index]
    table.columns = ["Median ratio", "Best ratio", "Median P(optimal)", "Runs"]
    st.dataframe(table.style.format({"Median ratio": "{:.3f}", "Best ratio": "{:.3f}",
                                     "Median P(optimal)": "{:.3f}"}),
                 width="stretch")


def main() -> None:
    st.set_page_config(page_title="QAOA Max-Cut", layout="wide")
    st.title("Evolutionary Optimization of QAOA for Max-Cut")
    live, surface, saved = st.tabs(["Live demo", "Fitness landscape", "Saved results"])
    with live:
        live_tab()
    with surface:
        landscape_tab()
    with saved:
        saved_tab()


main()
