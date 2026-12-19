"""Validation of the procedure used by R. Tanaka for the injection-molding data (Slack, 2026-12-19).

Compares, on the same data sets and the same ICA fits:
  base     : ICA + BIC support selection (default of the paper)
  nonneg   : base, negative elements set to zero
  thr      : ICA + MAD threshold ("auto", version 0.2.0)
  ebic1    : ICA + extended BIC (gamma = 1)
  bmed_bic : bootstrap (B fits) -> element-wise median of the unpruned fits -> BIC
  bmed_thr : bootstrap -> median -> MAD threshold                       (Tanaka 3 + 4)
  tanaka   : bmed_thr + negative elements set to zero                   (Tanaka 3 + 4 + 5)
  beach_bic: bootstrap -> BIC on every fit -> median (current n_bootstrap); only if --each
Step 2 is run with "row", "max_row" and the "auto" choice for every estimate. The ridge residualization
(Tanaka 2) is examined separately with base: ridge_alpha in RIDGE (per-sample penalty, i.e. alpha * N).
Usage: python tanaka_variants.py OUT.jsonl [n_jobs] [--seeds S] [--B B] [--each]
"""
import argparse, json, warnings
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
import simulation as sim
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from casspar.casspar import (_residualize, _ica_adjacency, _prune, _two_stage_least_squares, _structural_mse,
                             _row_standardize, _max_row_normalize)

RIDGE = (1e-3, 1e-2, 1e-1)
CONDS = [(w, P, T) for w in ("point", "column", "queen", "hub") for P, T in ((25, 1000), (25, 2000), (49, 2000), (25, 6000), (49, 1000))]


def phase2(Yt, Xt, A, beta, sx, sy):
    out = {}
    res = {}
    for kind, f in (("row", _row_standardize), ("max_row", _max_row_normalize)):
        Wk = f(np.asarray(A, float))
        coef, r, ic = _two_stage_least_squares(Yt, Xt, Wk, n_lags=10)
        b = np.asarray(coef) * sy.scale_[0] / np.maximum(sx.scale_, 1e-12)
        out[f"beta_{kind}"] = float(np.mean(np.abs(b - beta)))
        out[f"rho_{kind}"] = float(r)
        res[kind] = _structural_mse(Yt, Xt, Wk, coef, r, ic)
    pick = "max_row" if res["max_row"] < res["row"] * (1 - 1e-9) else "row"
    out["beta_auto"], out["rho_auto"], out["auto"] = out[f"beta_{pick}"], out[f"rho_{pick}"], pick
    return out


def one(w, P, T, seed, B, each, xs=1.5, K=3, rho=0.7):
    warnings.filterwarnings("ignore")
    cfg = sim.SimulationConfig(grid_size=int(round(P ** 0.5)), W_type=w, T=T, K=K, rho=rho, x_spatial=xs)
    beta = sim.make_beta(seed, scale=10.0)[:K]
    W = sim.make_W(cfg)
    Y, X, _ = sim.simulate(cfg, W, beta, seed=seed)
    sx, sy = StandardScaler(), StandardScaler()
    X = sx.fit_transform(X.reshape(-1, K)).reshape(X.shape); Y = sy.fit_transform(Y.reshape(-1, 1)).reshape(Y.shape)
    tr, _ = train_test_split(np.arange(T), test_size=0.2, random_state=seed)
    Yt, Xt = Y[tr], X[tr]
    A_true = rho * W; off = ~np.eye(P, dtype=bool); nA = np.linalg.norm(A_true[off])
    row = {"W_type": w, "P": P, "T": T, "seed": seed}

    def record(name, A):
        A = np.asarray(A, float)
        row[f"RE_{name}"] = float(np.linalg.norm((A_true - A)[off]) / nA)
        row[f"nnz_{name}"] = int((A[off] != 0).sum())
        row[f"neg_{name}"] = int((A[off] < 0).sum())
        for k, v in phase2(Yt, Xt, A, beta, sx, sy).items():
            row[f"{k}_{name}"] = v

    R = _residualize(Yt, Xt, 0.0)
    A0 = _ica_adjacency(R, prune_threshold=None, random_state=seed)
    base = _prune(A0, "bic", R=R)
    record("base", base)
    record("nonneg", np.maximum(base, 0))
    record("thr", _prune(A0, "auto"))
    record("ebic1", _prune(A0, "bic", R=R, gamma=1.0))
    rng = np.random.RandomState(seed)
    reps, raws = [], []
    for b in range(B):
        sb = int(rng.randint(0, 2 ** 31 - 1))
        Rb = resample(R, random_state=sb)
        Ab = _ica_adjacency(Rb, prune_threshold=None, random_state=sb)
        raws.append(Ab)
        if each:
            reps.append(_prune(Ab, "bic", R=Rb))
    med = np.median(raws, axis=0)
    record("bmed_bic", _prune(med, "bic", R=R))
    bt = _prune(med, "auto")
    record("bmed_thr", bt)
    record("tanaka", np.maximum(bt, 0))
    if each:
        record("beach_bic", np.median(reps, axis=0))
    for a in RIDGE:
        Ra = _residualize(Yt, Xt, a)
        Aa = _ica_adjacency(Ra, prune_threshold="bic", random_state=seed)
        record(f"ridge{a:g}", Aa)
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("n_jobs", nargs="?", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--B", type=int, default=10)
    ap.add_argument("--each", action="store_true"); ap.add_argument("--conds")
    a = ap.parse_args()
    conds = CONDS if not a.conds else [c for c in CONDS if f"{c[0]}_{c[1]}_{c[2]}" in a.conds.split(",")]
    out = Path(a.out); done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            try:
                r = json.loads(l); done.add((r["W_type"], r["P"], r["T"], r["seed"]))
            except Exception:  # noqa: BLE001
                pass
    jobs = [(w, P, T, s) for s in range(a.seeds) for (w, P, T) in conds if (w, P, T, s) not in done]
    print(len(jobs), "jobs", flush=True)
    with open(out, "a") as fh:
        for r in Parallel(n_jobs=a.n_jobs, return_as="generator_unordered")(
                delayed(one)(w, P, T, s, a.B, a.each) for (w, P, T, s) in jobs):
            fh.write(json.dumps(r) + "\n"); fh.flush()
