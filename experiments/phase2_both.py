"""Redo phase 2 from the saved phase-1 estimates with both normalizations ("row", "max_row").

Usage: python phase2_both.py GRID [n_jobs] -> results/norm_<GRID>/phase2_both.jsonl
For each run: beta MAE (original scale), rho_hat and structural residual MSE under each normalization.
"""
import json, sys, warnings
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import simulation as sim
import sys as _s; _s.path.insert(0, str(Path(__file__).resolve().parent.parent))
from casspar.casspar import _two_stage_least_squares, _structural_mse, _max_row_normalize, _row_standardize
HERE = Path(__file__).resolve().parent


def one(path, K=3, rho=0.7):
    warnings.filterwarnings("ignore")
    tag = path.name.split("__")[0]
    w, P, T, s, xs = tag.split("_")[:5]
    P, T, seed, xs = int(P[1:]), int(T[1:]), int(s[4:]), float(xs[2:])
    cfg = sim.SimulationConfig(grid_size=int(round(P ** 0.5)), W_type=w, T=T, K=K, rho=rho, x_spatial=xs)
    beta = sim.make_beta(seed, scale=10.0)[:K]
    Y, X, _ = sim.simulate(cfg, sim.make_W(cfg), beta, seed=seed)
    sx, sy = StandardScaler(), StandardScaler()
    X = sx.fit_transform(X.reshape(-1, K)).reshape(X.shape); Y = sy.fit_transform(Y.reshape(-1, 1)).reshape(Y.shape)
    tr, _ = train_test_split(np.arange(T), test_size=0.2, random_state=seed)
    Yt, Xt = Y[tr], X[tr]
    out = {"run_id": tag, "W_type": w, "P": P, "T": T, "seed": seed, "x_spatial": xs}
    A = np.load(path)
    for m in A.files:
        for kind, f in (("row", _row_standardize), ("max_row", _max_row_normalize)):
            Wk = f(np.asarray(A[m], float))
            coef, r, ic = _two_stage_least_squares(Yt, Xt, Wk, n_lags=10)
            b = np.asarray(coef) * sy.scale_[0] / np.maximum(sx.scale_, 1e-12)
            out[f"beta_MAE_{m}_{kind}"] = float(np.mean(np.abs(b - beta)))
            out[f"rho_{m}_{kind}"] = float(r)
            out[f"res_{m}_{kind}"] = _structural_mse(Yt, Xt, Wk, coef, r, ic)
    return out


if __name__ == "__main__":
    grid = sys.argv[1]; nj = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    files = []
    for d in (HERE / "results" / f"norm_{grid}" / "A", HERE / "results" / f"norm_{grid}_cv" / "A"):
        files += sorted(d.glob("*.npz")) if d.exists() else []
    out = HERE / "results" / f"norm_{grid}" / "phase2_both_parts.jsonl"
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            try:
                done.add(json.loads(l)["file"])
            except Exception:  # noqa: BLE001
                pass
    todo = [f for f in files if f.name not in done]
    print(len(todo), "files to do", flush=True)
    with open(out, "a") as fh:
        for f, r in zip(todo, Parallel(n_jobs=nj, return_as="generator")(delayed(one)(f) for f in todo)):
            fh.write(json.dumps(dict(r, file=f.name)) + "\n"); fh.flush()
    merged = {}
    for l in out.read_text().splitlines():
        try:
            r = json.loads(l)
        except Exception:  # noqa: BLE001
            continue
        r.pop("file", None); merged.setdefault(r["run_id"], {}).update(r)
    (HERE / "results" / f"norm_{grid}" / "phase2_both.jsonl").write_text("".join(json.dumps(r) + "\n" for r in merged.values()))
    print(len(merged), "runs")
