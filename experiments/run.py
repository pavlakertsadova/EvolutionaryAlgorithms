"""Run the experiments and write the results to CSV.

One experiment:
  python experiments/run.py --graph regular --n 8 --p 2 --algo cmaes --runs 20

The full plan (1440 runs), in parts and resuming after an interruption:
  python experiments/run.py --all --jobs 8

Repetition i uses graph_seed = run_seed = seed + i, so all algorithms are compared
on the same graphs (paired data for the Wilcoxon test).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.graphs import GRAPH_TYPES, make_graph  # noqa: E402
from src.optimizers import OPTIMIZERS  # noqa: E402
from src.runner import run_once  # noqa: E402

RESULT_COLUMNS = ["algorithm", "graph_type", "n", "p", "graph_seed", "run_seed",
                  "evals", "best_value", "approx_ratio", "p_optimal"]
HISTORY_COLUMNS = ["algorithm", "graph_type", "n", "p", "graph_seed", "run_seed",
                   "evals", "approx_ratio"]
KEY_COLUMNS = ["algorithm", "graph_type", "n", "p", "graph_seed", "run_seed"]
FULL_PLAN = dict(graph=list(GRAPH_TYPES), n=[8, 12], p=[1, 2, 3, 5],
                 algo=list(OPTIMIZERS), runs=20, budget=1000)


def execute(task: dict) -> tuple:
    graph = make_graph(task["graph_type"], task["n"], task["graph_seed"])
    outcome = run_once(graph, task["p"], task["algorithm"], task["budget"],
                       task["run_seed"], shots=task["shots"])
    key = {name: task[name] for name in KEY_COLUMNS}
    row = {**key, "evals": outcome.evals, "best_value": round(outcome.best_value, 6),
           "approx_ratio": round(outcome.approx_ratio, 6),
           "p_optimal": round(outcome.p_optimal, 6)}
    step = task["history_step"]
    checkpoints = sorted({*range(step, outcome.evals + 1, step), outcome.evals})
    history = [{**key, "evals": e, "approx_ratio": round(float(outcome.history[e - 1]), 6)}
               for e in checkpoints]
    return row, history


def build_tasks(args) -> list:
    return [dict(algorithm=algo, graph_type=kind, n=n, p=p, graph_seed=args.seed + i,
                 run_seed=args.seed + i, budget=args.budget, shots=args.shots,
                 history_step=args.history_step)
            for kind, n, p, algo, i in itertools.product(
                args.graph, args.n, args.p, args.algo, range(args.runs))]


def completed_keys(path: Path) -> set:
    if not path.exists():
        return set()
    with path.open(newline="") as handle:
        return {tuple(row[c] for c in KEY_COLUMNS) for row in csv.DictReader(handle)}


def open_writer(path: Path, columns: list):
    is_new = not path.exists() or path.stat().st_size == 0
    handle = path.open("a", newline="")
    writer = csv.DictWriter(handle, fieldnames=columns)
    if is_new:
        writer.writeheader()
    return handle, writer


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--graph", nargs="+", choices=GRAPH_TYPES, default=["regular"])
    parser.add_argument("--n", nargs="+", type=int, default=[8])
    parser.add_argument("--p", nargs="+", type=int, default=[1])
    parser.add_argument("--algo", nargs="+", choices=list(OPTIMIZERS), default=list(OPTIMIZERS))
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--budget", type=int, default=1000)
    parser.add_argument("--shots", type=int, default=None,
                        help="estimate ⟨C⟩ from samples; without it the calculation is exact")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--history-step", type=int, default=25)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("results/results.csv"))
    parser.add_argument("--all", action="store_true", help="the full experiment plan")
    args = parser.parse_args(argv)
    if args.all:
        for name, value in FULL_PLAN.items():
            setattr(args, name, value)
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    history_path = args.out.with_name(args.out.stem + "_history.csv")
    done = completed_keys(args.out)
    tasks = [t for t in build_tasks(args)
             if tuple(str(t[c]) for c in KEY_COLUMNS) not in done]
    print(f"To run: {len(tasks)}; already done: {len(done)}")

    result_file, result_writer = open_writer(args.out, RESULT_COLUMNS)
    history_file, history_writer = open_writer(history_path, HISTORY_COLUMNS)
    with result_file, history_file, ProcessPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(execute, task) for task in tasks]
        for count, future in enumerate(as_completed(futures), 1):
            row, history = future.result()
            history_writer.writerows(history)
            history_file.flush()
            # History is written first: a row in results means a completed run.
            result_writer.writerow(row)
            result_file.flush()
            if count % 20 == 0 or count == len(tasks):
                print(f"{count}/{len(tasks)}", flush=True)
    print(f"Results: {args.out}\nHistory: {history_path}")


if __name__ == "__main__":
    main()
