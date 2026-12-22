"""Monte Carlo simulation of the numerical examples (version 1.1).

Runs ``run_one`` for every (W_type, P, T, x_spatial, seed) of a grid and appends one JSON line per run
to ``results/v1_1_<grid>/results.jsonl``; finished runs are skipped, so an interrupted run resumes.

Usage::

    python monte_carlo.py revision [--methods CASSPAR] [--n-seeds 200] [--n-jobs 2]
    python monte_carlo.py large_t
    python monte_carlo.py quick                 # a few minutes
"""

import argparse
import json
import time
import traceback
from itertools import product
from pathlib import Path

from joblib import Parallel, delayed

from run_one import METHODS, run_one
from simulation import W_TYPES

GRIDS = {
    "revision": dict(W_type=list(W_TYPES), P=[9, 25, 49], T=[400, 1000, 2000], x_spatial=[0.0, 1.5]),
    "large_t": dict(W_type=list(W_TYPES), P=[25], T=[6000], x_spatial=[0.0, 1.5]),
    "check": dict(W_type=list(W_TYPES), P=[9], T=[400], x_spatial=[1.5]),
    "quick": dict(W_type=list(W_TYPES), P=[9, 25], T=[400, 1000], x_spatial=[1.5]),
}
HERE = Path(__file__).resolve().parent


def run_id(W_type, P, T, x_spatial, seed):
    return f"{W_type}_P{P}_T{T}_xs{x_spatial}_seed{seed}"


def _job(c, methods):
    w, P, T, xs, s = c
    t0 = time.time()
    row = {"run_id": run_id(*c)}
    try:
        row.update(run_one(W_type=w, P=P, T=T, seed=s, x_spatial=xs, methods=methods), status="ok")
    except Exception as exc:  # noqa: BLE001
        row.update(W_type=w, P=P, T=T, x_spatial=xs, seed=s, status="error",
                   error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    row["elapsed_s"] = time.time() - t0
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", choices=list(GRIDS))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--types", default=None, help="comma-separated W types (default: all)")
    ap.add_argument("--x-spatial", default=None, help="comma-separated bandwidths (default: those of the grid)")
    ap.add_argument("--n-seeds", type=int, default=200)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    methods = tuple(a.methods.split(","))
    g = GRIDS[a.grid]
    types = a.types.split(",") if a.types else g["W_type"]
    x_spatial = [float(v) for v in a.x_spatial.split(",")] if a.x_spatial else g["x_spatial"]
    out = HERE / "results" / (f"v1_1_{a.grid}" + (f"_{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # line cut off by an interruption
                continue
            if row.get("status") == "ok":  # failed runs are repeated
                done[row["run_id"]] = row
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in done.values()))
        tmp.replace(path)
    jobs = [c for c in product(types, g["P"], g["T"], x_spatial, range(a.n_seeds)) if run_id(*c) not in done]
    jobs.sort(key=lambda c: c[4])  # seed-major: partial results cover all conditions
    print(f"{a.grid}{a.tag}: {len(jobs)} runs to do, {len(done)} done, {a.n_jobs} parallel", flush=True)
    t0 = time.time()
    with open(path, "a") as fh:
        for i, row in enumerate(Parallel(n_jobs=a.n_jobs, return_as="generator_unordered")(
                delayed(_job)(c, methods) for c in jobs), start=1):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if i % 20 == 0 or i == len(jobs):
                h = (time.time() - t0) / 3600
                print(f"  {i}/{len(jobs)}  elapsed {h:.1f} h, remaining about {h * (len(jobs) - i) / i:.1f} h", flush=True)
