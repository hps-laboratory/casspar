"""Numerical example in the regime of the injection-molding data: few samples and weak covariates.

P = 49, K = 4 and N = 280, so that N is close to P K = 196, and sd(X beta) / sd(e) = 0.5 or 1 (the
examples of ``monte_carlo.py`` have about 10). Spatially smooth covariates, uniform disturbances.
All samples are used for the estimation. Writes the medians to ``data_v1_3/small_sample_spc<value>.csv``.

Usage::  python small_sample.py [--n-seeds 20] [--n-jobs 2] [--samples-per-candidate 12]
"""
import argparse
import sys
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import simulation as sim
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # also works if casspar is not installed
from casspar import CASSPAR  # noqa: E402


def run(W_type, snr, seed, spc=12.0, n=7, N=280, K=4, rho=0.7):
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(1000 + seed)
    P = n * n
    A = rho * sim.make_W(sim.SimulationConfig(grid_size=n, W_type=W_type))
    X = sim._sample_X_from_dag(sim._build_x_dag(K, 0.2, -1, 1, rng), N, P, 1, rng)
    X = np.einsum("pq,nqk->npk", sim.smoothing_matrix(n, 1.5), X)
    beta = rng.normal(size=K)
    beta *= snr / (X @ beta).std()
    E = rng.uniform(-1, 1, (N, P)) * np.sqrt(3)
    Y = (X @ beta + E) @ np.linalg.inv(np.eye(P) - A).T
    m = CASSPAR(coords=np.array([(i, j) for i in range(n) for j in range(n)], float),
                samples_per_candidate=spc).fit(Y, X)
    return dict(type=sim.W_TYPE_LABELS[W_type], snr=snr, seed=seed,
                RE=np.linalg.norm(m.adjacency_matrix_ - A) / np.linalg.norm(A),
                beta_MAE_rel=np.abs(m.coef_ - beta).mean() / np.abs(beta).mean(),
                zero=float(not m.adjacency_matrix_.any()), radius=m.locality_radius_,
                sub_chosen=float(m.disturbances_ == "sub"),
                common_chosen=float(m.covariate_effects_ == "common"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--samples-per-candidate", type=float, default=12.0)
    a = ap.parse_args()
    r = pd.DataFrame(Parallel(a.n_jobs)(delayed(run)(*c, a.samples_per_candidate) for c in product(sim.W_TYPES, (0.5, 1.0), range(a.n_seeds))))
    g = r.groupby(["type", "snr"])
    out = g[["RE", "beta_MAE_rel", "radius"]].median().join(g[["zero", "sub_chosen", "common_chosen"]].mean()).join(g.size().rename("n_seed"))
    path = Path(__file__).resolve().parent / "data_v1_3" / f"small_sample_spc{a.samples_per_candidate:g}.csv"
    path.parent.mkdir(exist_ok=True)
    out.round(4).to_csv(path)
    print(out.round(3).to_string())
