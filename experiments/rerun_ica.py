"""Recompute CASSPAR-ICA (and the diagnostics) in stored results after a change of CASSPAR-ICA.

Other methods are deterministic and unchanged, so each stored row is updated with the
CASSPAR-ICA keys (and, for the diagnostics grid, the outputs of ``diagnose``).
Usage: python rerun_ica.py GRID [n_jobs]   ->  results/mc_GRID_bic/results.jsonl
       python rerun_ica.py GRID n_jobs --redo-diverged
           recomputes only the rows of results/mc_GRID_bic whose CASSPAR-ICA estimate diverged
           (relative error > 1.5), e.g. after the box constraint was added to the quasi-ML refit;
           a random sample of the other rows was checked to be unchanged (differences < 1e-3).
"""
import json, sys, warnings
from pathlib import Path
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_one import run_one  # noqa: E402
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent


def job(row, diagnostics):
    new = run_one(W_type=row["W_type"], P=row["P"], T=row["T"], seed=row["seed"], x_spatial=row["x_spatial"],
                  n_splits=row.get("n_splits"), diagnostics=diagnostics, only=["CASSPAR-ICA"])
    for k in [k for k in row if "CASSPAR-ICA" in k]:
        row.pop(k)
    row.update({k: v for k, v in new.items() if k not in ("W_type", "P", "T", "seed", "x_spatial")})
    return row


if __name__ == "__main__":
    grid = sys.argv[1]; n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    src = HERE / "results" / f"mc_{grid}" / "results.jsonl"
    dst = HERE / "results" / f"mc_{grid}_bic" / "results.jsonl"; dst.parent.mkdir(exist_ok=True)
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    done = set()
    if dst.exists():
        for l in dst.read_text().splitlines():
            try:
                done.add(json.loads(l)["run_id"])
            except Exception:  # noqa: BLE001
                pass
    if "--redo-diverged" in sys.argv:
        stored = [json.loads(l) for l in dst.read_text().splitlines() if l.strip()]
        keep = [r for r in stored if not r.get("A_relerr_CASSPAR-ICA", 0) > 1.5]
        todo = [r for r in stored if r.get("A_relerr_CASSPAR-ICA", 0) > 1.5]
        dst.write_text("".join(json.dumps(r) + "\n" for r in keep))
    else:
        todo = [r for r in rows if r["run_id"] not in done and r.get("status") == "ok"]
    print(f"{grid}: {len(todo)} rows to update", flush=True)
    with open(dst, "a") as fh:
        for i, r in enumerate(Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
                delayed(job)(r, grid == "diagnostics") for r in todo)):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
