"""Common or location-specific covariate coefficients in Step 1 (P = 49, K = 4).

The true coefficients of location i are beta_k (1 + h g_ik) with spatially smooth g (mean 0, SD 1), so
h = 0 means equal effects at all locations. Writes ``data_v1_3/heterogeneity.csv``.

Usage::  python covariate_effects.py [--n-seeds 8] [--n-jobs 2]
"""
import argparse
import sys
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import simulation as sim
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # also works if casspar is not installed
from casspar import CASSPAR  # noqa: E402


def run(W_type, ratio, N, h, seed, n=7, K=4, rho=0.7):
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(1000 + seed)
    P = n * n
    A = rho * sim.make_W(sim.SimulationConfig(grid_size=n, W_type=W_type))
    S = sim.smoothing_matrix(n, 1.5)
    X = np.einsum("pq,nqk->npk", S, sim._sample_X_from_dag(sim._build_x_dag(K, 0.2, -1, 1, rng), N, P, 1, rng))
    beta = rng.normal(size=K)
    beta *= ratio / (X @ beta).std()
    E = rng.uniform(-1, 1, (N, P)) * np.sqrt(3)
    G = S @ np.random.default_rng(seed + 77).normal(size=(P, K))
    G = (G - G.mean(0)) / G.std(0)
    Y = (np.einsum("npk,pk->np", X, beta * (1 + h * G)) + E) @ np.linalg.inv(np.eye(P) - A).T
    out = dict(type=sim.W_TYPE_LABELS[W_type], sd_ratio=ratio, N=N, h=h, seed=seed)
    coords = np.array([(i, j) for i in range(n) for j in range(n)], float)
    score = {}
    for c in ("common", "local"):
        m = CASSPAR(coords=coords, covariate_effects=c).fit(Y, X)
        out[f"RE_{c}"] = np.linalg.norm(m.adjacency_matrix_ - A) / np.linalg.norm(A)
        score[c] = m.effects_scores_[c]
    out["common_chosen"] = float(score["common"] <= score["local"])  # the rule of covariate_effects="auto"
    out["RE_auto"] = out["RE_common"] if out["common_chosen"] else out["RE_local"]
    return out


def summarize(r):
    g = r.groupby(["type", "sd_ratio", "N", "h"])
    return g[["RE_common", "RE_local", "RE_auto"]].median().join(g["common_chosen"].mean()).join(g.size().rename("n_seed"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=8)
    ap.add_argument("--n-jobs", type=int, default=2)
    a = ap.parse_args()
    grid = product(("queen", "hub"), ((1.0, 280), (10.0, 800)), (0, 0.05, 0.1, 0.2, 0.4), range(a.n_seeds))
    r = pd.DataFrame(Parallel(a.n_jobs)(delayed(run)(w, s, N, h, k) for w, (s, N), h, k in grid))
    path = Path(__file__).resolve().parent / "data_v1_3" / "heterogeneity.csv"
    path.parent.mkdir(exist_ok=True)
    out = summarize(r).round(4)
    out.to_csv(path)
    print(out.to_string())
