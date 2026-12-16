"""Recompute grids with the normalization option (default "auto") and Type 4.

Usage: python run_norm.py GRID [--only M1,M2] [--x-spatial XS] [--types t1,t2] [--n-jobs J]
GRID: revision | large_t | diagnostics | splitting (200 seeds). Output: results/norm_<GRID>[_<tag>]/results.jsonl,
phase-1 estimates in results/norm_<GRID>/A/. Resumes by run_id; Type 4 runs first.
"""
import argparse, json, time, traceback, warnings
from itertools import product
from pathlib import Path
from joblib import Parallel, delayed
from monte_carlo import GRIDS, _run_id
from run_one import run_one
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent


def job(c, only, save_A):
    warnings.filterwarnings("ignore")
    w, p, t, s, x, d, v = c
    t0 = time.time()
    row = {"run_id": _run_id(*c), "W_type": w, "P": p, "T": t, "seed": s, "x_spatial": x, "n_splits": v}
    try:
        row.update(run_one(W_type=w, P=p, T=t, seed=s, x_spatial=x, diagnostics=d, n_splits=v,
                           only=only, save_A=save_A))
        row["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        row.update(status="error", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    row["elapsed_s"] = time.time() - t0
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grid"); ap.add_argument("--only"); ap.add_argument("--x-spatial", type=float)
    ap.add_argument("--types"); ap.add_argument("--n-jobs", type=int, default=2); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    g = dict(GRIDS[a.grid]); g["seed"] = list(range(50 if a.grid == "splitting" else 200))  # splitting: 50 seeds (cost)
    if a.types:
        g["W_type"] = a.types.split(",")
    if a.x_spatial is not None:
        g["x_spatial"] = [a.x_spatial]
    only = a.only.split(",") if a.only else None
    out = HERE / "results" / (f"norm_{a.grid}" + (f"_{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.jsonl"
    done = set()
    if path.exists():
        for l in path.read_text().splitlines():
            try:
                done.add(json.loads(l)["run_id"])
            except Exception:  # noqa: BLE001
                pass
    jobs = [(w, p, t, s, x, d, v) for s, p, t, w, x, d, v in product(
        g["seed"], g["P"], g["T"], g["W_type"], g.get("x_spatial", [0.0]), g.get("diagnostics", [False]),
        g.get("n_splits", [None]))]
    jobs = sorted([c for c in jobs if _run_id(*c) not in done], key=lambda c: (c[0] != "hub", c[3]))
    print(f"{a.grid}{a.tag}: {len(jobs)} runs to do", flush=True)
    with open(path, "a") as fh:
        for i, row in enumerate(Parallel(n_jobs=a.n_jobs, return_as="generator_unordered")(
                delayed(job)(c, only, str(out / "A")) for c in jobs), start=1):
            fh.write(json.dumps(row) + "\n"); fh.flush()
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
