"""Add CASSPAR-ICA-local (ICA with the locality constraint) to stored results.

Usage: python add_local.py GRID [n_jobs]
reads results/mc_GRID_bic/results.jsonl and writes results/mc_GRID_local/results.jsonl
(the same rows with the CASSPAR-ICA-local keys added; resumes by run_id).
"""
import json, sys, warnings
from pathlib import Path
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_one import run_one  # noqa: E402
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
M = "CASSPAR-ICA-local"


def job(row):
    warnings.filterwarnings("ignore")
    new = run_one(W_type=row["W_type"], P=row["P"], T=row["T"], seed=row["seed"], x_spatial=row["x_spatial"],
                  n_splits=row.get("n_splits"), only=[M])
    row.update({k: v for k, v in new.items() if M in k})
    return row


if __name__ == "__main__":
    grid = sys.argv[1]; n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    src = HERE / "results" / f"mc_{grid}_bic" / "results.jsonl"
    dst = HERE / "results" / f"mc_{grid}_local" / "results.jsonl"; dst.parent.mkdir(exist_ok=True)
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    done = set()
    if dst.exists():
        for l in dst.read_text().splitlines():
            try:
                done.add(json.loads(l)["run_id"])
            except Exception:  # noqa: BLE001
                pass
    todo = [r for r in rows if r["run_id"] not in done]
    # cheap rows first so that partial results cover all conditions early
    todo.sort(key=lambda r: (r["P"], r["T"]))
    print(f"{grid}: {len(todo)} rows to update", flush=True)
    with open(dst, "a") as fh:
        for i, r in enumerate(Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
                delayed(job)(r) for r in todo)):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
