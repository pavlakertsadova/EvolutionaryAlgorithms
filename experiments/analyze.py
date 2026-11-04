"""Summary of the results: medians and paired Wilcoxon tests against COBYLA with Holm correction.

  python experiments/analyze.py --results results/results.csv

Tests are run per configuration (graph type, n, p). Configurations are not pooled, because
pooling would count dependent pairs as independent.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ALPHA = 0.05
COMPARED = ("ga", "cmaes")


def holm(pvalues) -> np.ndarray:
    """Holm-adjusted p-values, in the original order."""
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    adjusted = np.maximum.accumulate(pvalues[order] * (len(pvalues) - np.arange(len(pvalues))))
    result = np.empty(len(pvalues))
    result[order] = np.minimum(adjusted, 1.0)
    return result


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """One row per configuration; pairs are matched by graph_seed."""
    rows = []
    for (kind, n, p), group in results.groupby(["graph_type", "n", "p"]):
        pivot = group.pivot(index="graph_seed", columns="algorithm", values="approx_ratio")
        row = {"graph_type": kind, "n": n, "p": p}
        for name in pivot.columns:
            row[f"median_{name}"] = round(pivot[name].median(), 4)
        for name in COMPARED:
            difference = pivot[name] - pivot["cobyla"]
            row[f"median_diff_{name}"] = round(difference.median(), 6)
            row[f"pvalue_{name}_vs_cobyla"] = (
                wilcoxon(pivot[name], pivot["cobyla"]).pvalue if (difference != 0).any() else 1.0)
        rows.append(row)
    summary = pd.DataFrame(rows)
    columns = [f"pvalue_{name}_vs_cobyla" for name in COMPARED]
    adjusted = holm(summary[columns].to_numpy().ravel()).reshape(-1, len(columns))
    for index, name in enumerate(COMPARED):
        summary[f"holm_{name}_vs_cobyla"] = adjusted[:, index].round(6)
        summary[columns[index]] = summary[columns[index]].round(6)
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/results.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/summary.csv"))
    args = parser.parse_args(argv)
    results = pd.read_csv(args.results)
    summary = summarize(results)
    summary.to_csv(args.out, index=False)
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(summary.to_string(index=False))
    print("\nMedian by algorithm and p:")
    print(results.groupby(["p", "algorithm"]).approx_ratio.median().unstack().round(4))
    print(f"\nSignificant after Holm (alpha = {ALPHA}), {len(COMPARED) * len(summary)} tests:")
    for name in COMPARED:
        hits = summary[summary[f"holm_{name}_vs_cobyla"] < ALPHA]
        better = hits[hits[f"median_diff_{name}"] > 0]
        print(f"  {name}: better than COBYLA in {len(better)}, worse in {len(hits) - len(better)}")


if __name__ == "__main__":
    main()
