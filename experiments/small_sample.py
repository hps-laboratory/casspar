"""Numerical examples in the regime of the injection-molding data: P = 49, K = 4 and few samples.

Spatially smooth covariates, uniform disturbances, sd(X beta) / sd(e) given by ``ratio``. Scenarios:

- ``Type 1`` ... ``Type 4``: the structures of the paper.
- ``source``: one location affects all others (a_ij = 0.7); ``mix a:b``: a parts Type 3 and b parts source.
- ``+ factor``: the disturbances also contain a common factor that decays from the same location.
  This violates the assumption of independent disturbances: the location is not a source in ``Type 3 + factor``.
- ``h = ...``: the coefficients of location i are beta_k (1 + h g_ik) with spatially smooth g (mean 0, SD 1).

Every run fits CASSPAR with common and with location-specific coefficients (``auto`` is the one with the
smaller cross-validation score) and, for the first three groups, also without the Lasso supports
(``near``, pairs within a distance d only). One JSON line per run is appended to
``results/v1_5_small_sample/results.jsonl``; an interrupted run resumes. Medians: ``data_v1_5/small_sample.csv``.

Usage::  python small_sample.py [--n-seeds 200] [--n-jobs 2]
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import simulation as sim
from monte_carlo import run_jobs
from run_one import fit_variants
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # also works if casspar is not installed
from casspar import CASSPAR  # noqa: E402

HERE = Path(__file__).resolve().parent
SOURCE = 16  # index of the source location, (2, 2) on the 7 x 7 grid
TYPE = {v: k for k, v in sim.W_TYPE_LABELS.items()}
# scenario, ratio, N, h
CONDITIONS = (
    [(t, r, 280, 0.0) for t in ("Type 1", "Type 2", "Type 3", "Type 4") for r in (0.5, 1.0)]
    + [("Type 3", 10.0, 280, 0.0), ("source", 1.0, 280, 0.0), ("mix 50:50", 1.0, 280, 0.0), ("mix 75:25", 1.0, 280, 0.0), ("mix 50:50", 10.0, 280, 0.0)]
    + [("Type 3 + factor", 1.0, 280, 0.0), ("mix 50:50 + factor", 1.0, 280, 0.0)]
    + [(t, r, N, h) for t in ("Type 3", "Type 4") for r, N, hs in ((1.0, 280, (0.05, 0.1, 0.2, 0.4)), (10.0, 800, (0.0, 0.05, 0.1, 0.2, 0.4)))
       for h in hs]
)


def generate(scenario, ratio, N, h, seed, n=7, K=4, rho=0.7):
    rng, rng2 = np.random.default_rng(1000 + seed), np.random.default_rng(seed + 77)
    P = n * n
    coords = np.array([(i, j) for i in range(n) for j in range(n)], float)
    base = scenario.replace(" + factor", "")
    queen = rho * sim.make_W(sim.SimulationConfig(grid_size=n, W_type="queen"))
    source = np.zeros((P, P))
    source[:, SOURCE] = rho
    source[SOURCE, SOURCE] = 0.0
    if base in TYPE:
        A = rho * sim.make_W(sim.SimulationConfig(grid_size=n, W_type=TYPE[base]))
    else:
        w = {"source": 0.0, "mix 50:50": 0.5, "mix 75:25": 0.75}[base]
        A = w * queen + (1 - w) * source
    S = sim.smoothing_matrix(n, 1.5)
    X = np.einsum("pq,nqk->npk", S, sim._sample_X_from_dag(sim._build_x_dag(K, 0.2, -1, 1, rng), N, P, 1, rng))
    beta = rng.normal(size=K)
    beta *= ratio / (X @ beta).std()
    E = rng.uniform(-1, 1, (N, P)) * np.sqrt(3)
    if scenario.endswith("+ factor"):
        d = np.linalg.norm(coords - coords[SOURCE], axis=1)
        E = E + rng2.uniform(-1, 1, (N, 1)) * np.sqrt(3) * 1.5 * np.exp(-d / 2)
    G = S @ rng2.normal(size=(P, K)) if h else np.zeros((P, K))
    G = (G - G.mean(0)) / G.std(0) if h else G
    Y = (np.einsum("npk,pk->np", X, beta * (1 + h * G)) + E) @ np.linalg.inv(np.eye(P) - A).T
    return Y, X, A, beta, coords


def metrics(m, A, beta, coords, tag):
    H = m.adjacency_matrix_
    D = np.linalg.norm(coords[:, None] - coords[None], axis=2)
    near, far = (A != 0) & (D < 1.5), (A != 0) & (D >= 1.5)
    return {f"Werr_{tag}": float(np.linalg.norm(m.spatial_weight_matrix_ - A / .7) / np.linalg.norm(A / .7)),
            f"RE_{tag}": float(np.linalg.norm(H - A) / np.linalg.norm(A)),
            f"beta_MAE_rel_{tag}": float(np.abs(m.coef_ - beta).mean() / np.abs(beta).mean()),
            f"source_share_{tag}": float(np.abs(H[:, SOURCE]).sum() / max(np.abs(H).sum(), 1e-12)),
            f"found_near_{tag}": float((H[near] != 0).mean()) if near.any() else None,
            f"found_far_{tag}": float((H[far] != 0).mean()) if far.any() else None,
            f"precision_{tag}": float((A[H != 0] != 0).mean()) if H.any() else None,
            f"rho_{tag}": m.rho_, f"zero_{tag}": float(not H.any()), f"support_{tag}": m.support_type_}


def run(scenario, ratio, N, h, seed):
    warnings.simplefilter("ignore")
    Y, X, A, beta, coords = generate(scenario, ratio, N, h, seed)
    out = dict(scenario=scenario, ratio=ratio, N=N, h=h, seed=seed,
               source_share_true=float(np.abs(A[:, SOURCE]).sum() / np.abs(A).sum()))
    heterogeneity = N == 800 or h > 0
    auto, fits = fit_variants(Y, X, coords)
    for tag in ("common", "local"):
        out.update(metrics(fits[tag], A, beta, coords, tag))
    out.update(metrics(auto, A, beta, coords, "auto"))
    out["common_chosen_auto"] = float(auto.covariate_effects_ == "common")
    out["converged"] = all(m.converged_ for m in fits.values())
    if not heterogeneity:
        near = CASSPAR(coords=coords, covariate_effects="auto", long_range=False).fit(Y, X)
        out.update(metrics(near, A, beta, coords, "near"))
        out["common_chosen_near"] = float(near.covariate_effects_ == "common")
    return out


def summarize(path):
    r = pd.read_json(path, lines=True)
    r = r[r["status"] == "ok"]
    g = r.groupby(["scenario", "ratio", "N", "h"])
    med = [c for c in r if c.startswith(("Werr_", "RE_", "beta_MAE", "source_share", "found_", "precision_", "rho_"))]
    r_ = [c for c in r if c.startswith(("converged", "common_chosen", "zero_"))]
    out = g[med].median().join(g[r_].mean()).join(g.size().rename("n_seed"))
    out["lasso_chosen"] = g["support_common"].agg(lambda s: s.fillna("").str.startswith("lasso").mean())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=200)
    ap.add_argument("--n-jobs", type=int, default=2)
    a = ap.parse_args()
    path = HERE / "results" / "v1_5_small_sample" / "results.jsonl"
    jobs = [("_".join(map(str, c)) + f"_seed{s}", dict(zip(("scenario", "ratio", "N", "h", "seed"), (*c, s))))
            for s in range(a.n_seeds) for c in CONDITIONS]
    run_jobs("small_sample", run, jobs, path, a.n_jobs)
    out = summarize(path)
    csv = HERE / "data_v1_5" / "small_sample.csv"
    csv.parent.mkdir(exist_ok=True)
    out.round(4).to_csv(csv)
    cols = ["RE_common", "RE_local", "RE_auto", "RE_near", "source_share_true", "source_share_common", "source_share_auto", "common_chosen_auto", "n_seed"]
    print(out[[c for c in cols if c in out]].round(3).to_string())
