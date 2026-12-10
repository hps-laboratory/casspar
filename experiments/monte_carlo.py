"""Monte Carlo simulation of the numerical example.

Runs ``run_one`` for every (W_type, P, T, seed) and appends one JSON line per
run to ``<out>/results.jsonl``. Finished runs are skipped when re-running, so
the simulation can be interrupted and resumed. At the end, the results are
aggregated over seeds into ``mae_beta.csv``, ``mae_W.csv`` and ``mae_y.csv``
in ``<out>`` (see ``aggregate.py``).

Usage::

    python experiments/monte_carlo.py --quick              # a few minutes
    python experiments/monte_carlo.py --n-jobs -1          # full grid of the paper (very long)
"""

import argparse
import json
import time
import traceback
from itertools import product
from pathlib import Path

from joblib import Parallel, delayed

try:
    from .run_one import run_one
    from .simulation import W_TYPES
except ImportError:
    from run_one import run_one
    from simulation import W_TYPES

# Grid of the paper
PAPER_GRID = dict(
    W_type=list(W_TYPES),
    P=[9, 25, 49, 81],
    T=[200, 400, 600, 800, 1000, 1500, 2000],
    seed=list(range(200)),
)
# Small grid to check that everything works
QUICK_GRID = dict(W_type=list(W_TYPES), P=[9, 25], T=[400, 600], seed=list(range(3)))
# Grids of the revision (run with --n-seeds 200)
REVISION_GRID = dict(W_type=list(W_TYPES), P=[9, 25, 49], T=[400, 1000, 2000],
                     seed=list(range(10)), x_spatial=[0.0, 1.5])
LARGE_T_GRID = dict(W_type=list(W_TYPES), P=[25], T=[6000], seed=list(range(10)), x_spatial=[0.0, 1.5])
DIAGNOSTICS_GRID = dict(W_type=list(W_TYPES), P=[25], T=[2000, 6000], seed=list(range(10)),
                        x_spatial=[1.5], diagnostics=[True])
# Step 2 with sample splitting (V = 2) vs without (V = 1), P = 49 (Supplementary Table S2)
SPLITTING_GRID = dict(W_type=list(W_TYPES), P=[49], T=[1000, 2000], seed=list(range(10)),
                      x_spatial=[0.0, 1.5], n_splits=[2])
GRIDS = dict(paper=PAPER_GRID, quick=QUICK_GRID, revision=REVISION_GRID, large_t=LARGE_T_GRID,
             diagnostics=DIAGNOSTICS_GRID, splitting=SPLITTING_GRID)

DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "mc"


def _run_id(W_type, P, T, seed, x_spatial=0.0, diagnostics=False, n_splits=None):
    return (f"{W_type}_P{P}_T{T}_seed{seed}_xs{x_spatial}" + ("_diag" if diagnostics else "")
            + (f"_V{n_splits}" if n_splits else ""))


def _job(W_type, P, T, seed, x_spatial=0.0, diagnostics=False, n_splits=None):
    t0 = time.time()
    row = {"run_id": _run_id(W_type, P, T, seed, x_spatial, diagnostics, n_splits), "W_type": W_type, "P": P,
           "T": T, "seed": seed, "x_spatial": x_spatial, "n_splits": n_splits}
    try:
        row.update(run_one(W_type=W_type, P=P, T=T, seed=seed, x_spatial=x_spatial,
                           diagnostics=diagnostics, n_splits=n_splits))
        row["status"] = "ok"
    except Exception as exc:  # keep the other runs going
        row.update(status="error", error=f"{type(exc).__name__}: {exc}",
                   traceback=traceback.format_exc())
    row["elapsed_s"] = time.time() - t0
    return row


def load_results(out_dir, only_ok=True):
    """Read ``results.jsonl`` as a DataFrame."""
    import pandas as pd

    path = Path(out_dir) / "results.jsonl"
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    df = pd.DataFrame(rows).drop_duplicates("run_id", keep="last")
    return df[df["status"] == "ok"].reset_index(drop=True) if only_ok else df


def run_monte_carlo(grid, out_dir=DEFAULT_OUT, n_jobs=1):
    """Run all combinations of ``grid`` that are not yet in ``<out_dir>/results.jsonl``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "results.jsonl"

    done = set()
    if path.exists():
        with open(path) as f:
            done = {json.loads(line)["run_id"] for line in f if line.strip()}

    jobs = [c for c in product(grid["seed"], grid["P"], grid["T"], grid["W_type"],
                               grid.get("x_spatial", [0.0]), grid.get("diagnostics", [False]),
                               grid.get("n_splits", [None]))]
    jobs = [(w, p, t, s, x, d, v) for s, p, t, w, x, d, v in jobs]  # seed by seed, so partial results are balanced
    jobs = [c for c in jobs if _run_id(*c) not in done]
    print(f"{len(jobs)} runs to do ({len(done)} already done) -> {path}")

    with open(path, "a") as f:
        for i, row in enumerate(Parallel(n_jobs=n_jobs, return_as="generator")(
                delayed(_job)(*c) for c in jobs), start=1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if row["status"] != "ok":
                print(f"  [error] {row['run_id']}: {row['error']}")
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} done")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="run a small grid (P=9,25, T=400,600, 3 seeds)")
    parser.add_argument("--grid", choices=sorted(GRIDS), default=None,
                        help="grid to run (default: paper; --quick is the same as --grid quick)")
    parser.add_argument("--n-seeds", type=int, default=None, help="number of seeds (default: 200)")
    parser.add_argument("--n-jobs", type=int, default=1, help="number of parallel jobs (-1: all cores)")
    parser.add_argument("--out", type=Path, default=None, help=f"output directory (default: {DEFAULT_OUT})")
    args = parser.parse_args()

    name = args.grid or ("quick" if args.quick else "paper")
    grid = dict(GRIDS[name])
    if args.n_seeds is not None:
        grid["seed"] = list(range(args.n_seeds))
    out = args.out or (DEFAULT_OUT if name == "paper" else DEFAULT_OUT.parent / f"mc_{name}")
    run_monte_carlo(grid, out_dir=out, n_jobs=args.n_jobs)

    try:  # imported here because aggregate.py imports load_results from this module
        from .aggregate import aggregate_results
    except ImportError:
        from aggregate import aggregate_results
    aggregate_results(out)


if __name__ == "__main__":
    main()
