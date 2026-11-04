"""QAOA fitness landscape at p = 1: a heatmap of the approximation ratio over γ and β.

  python experiments/heatmap.py --graph regular --n 8 --seed 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graphs import GRAPH_TYPES, make_graph  # noqa: E402
from src.qaoa import MaxCutQAOA  # noqa: E402

GRAPH_NAMES = {"regular": "3-regular", "erdos": "Erdős–Rényi", "weighted": "weighted"}
# Sequential scale in one hue: from light to dark
SEQUENTIAL_BLUE = ["#f4f8fd", "#cfe1f7", "#8fbaec", "#4a8fe0", "#2a78d6", "#14447f"]


def landscape(graph, resolution: int = 121):
    """Return γ, β and a matrix ratio[β, γ] over one full period."""
    problem = MaxCutQAOA(graph, 1)
    gammas = np.linspace(0, 2 * np.pi, resolution)
    betas = np.linspace(0, np.pi, resolution)
    ratios = np.array([[problem.approximation_ratio([g, b]) for g in gammas] for b in betas])
    return gammas, betas, ratios


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", choices=GRAPH_TYPES, default="regular")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resolution", type=int, default=121)
    parser.add_argument("--out", type=Path, default=Path("results/heatmap_p1"))
    args = parser.parse_args(argv)

    gammas, betas, ratios = landscape(make_graph(args.graph, args.n, args.seed), args.resolution)
    i, j = np.unravel_index(np.argmax(ratios), ratios.shape)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    grid_g, grid_b = np.meshgrid(gammas, betas)
    pd.DataFrame({"gamma": grid_g.ravel(), "beta": grid_b.ravel(),
                  "approx_ratio": ratios.ravel()}).round(6).to_csv(
        args.out.with_suffix(".csv"), index=False)

    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL_BLUE)
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    mesh = ax.pcolormesh(gammas, betas, ratios, cmap=cmap, shading="auto", rasterized=True)
    ax.scatter(gammas[j], betas[i], s=70, facecolor="white", edgecolor="#0b0b0b", zorder=3)
    ax.annotate(f"best: {ratios[i, j]:.3f}", (gammas[j], betas[i]),
                xytext=(-10, 8) if j > len(gammas) / 2 else (10, 8),
                ha="right" if j > len(gammas) / 2 else "left",
                textcoords="offset points", fontsize=10, color="#0b0b0b",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
    ax.set_xlabel("γ")
    ax.set_ylabel("β")
    ax.set_xticks(np.pi * np.arange(0, 2.01, 0.5), ["0", "π/2", "π", "3π/2", "2π"])
    ax.set_yticks(np.pi * np.arange(0, 1.01, 0.25), ["0", "π/4", "π/2", "3π/4", "π"])
    ax.set_title(f"Fitness landscape at p = 1 ({GRAPH_NAMES[args.graph]} graph, {args.n} nodes)",
                 loc="left", fontsize=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(mesh, ax=ax, label="Approximation ratio", shrink=0.9)
    fig.tight_layout()
    fig.savefig(args.out.with_suffix(".png"))
    print(f"Maximum {ratios[i, j]:.4f} at γ={gammas[j]:.3f}, β={betas[i]:.3f}")
    print(f"Files: {args.out.with_suffix('.png')}, {args.out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
