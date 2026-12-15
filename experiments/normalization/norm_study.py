"""Row-standardization vs normalization by the largest absolute row sum (Phase 2 only differs).

For each data set, phase 1 is run once; Phase 2 (2SLS) is then run with W = row-standardized A_hat
and with W = A_hat / max_i sum_j |a_hat_ij|. Structures: Types 1-3 of the paper and Type 4 (hub):
a left-to-right chain (row sum 0.4) plus a hub at the lower-left corner that receives edges from all
points within distance 2.5 (row sum 1), so that the true W is not row-standardized.

Usage: python norm_study.py W_TYPE P T N_SEEDS METHOD [OUT]
"""
import json, sys, warnings
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import simulation as sim  # noqa: E402
from casspar import CASSPAR  # noqa: E402
from casspar.casspar import _row_standardize, _max_row_normalize, _two_stage_least_squares  # noqa: E402


def hub_W(n, chain=0.4, radius=2.5):
    P = n * n
    idx = lambda r, c: r * n + c
    W = np.zeros((P, P))
    for r in range(n):
        for c in range(1, n):
            W[idx(r, c), idx(r, c - 1)] = chain
    h = idx(n - 1, 0)  # lower-left corner
    coords = np.array([(r, c) for r in range(n) for c in range(n)], float)
    d = np.linalg.norm(coords - coords[h], axis=1)
    par = np.where((d > 0) & (d <= radius))[0]
    W[h, :] = 0
    W[h, par] = 1.0 / len(par)
    return W


def run(W_type, P, T, seed, method, x_spatial=1.5, rho=0.7, K=3):
    n = int(round(np.sqrt(P)))
    cfg = sim.SimulationConfig(grid_size=n, T=T, K=K, W_type=("queen" if W_type == "hub" else W_type),
                               rho=rho, x_spatial=x_spatial)
    beta = sim.make_beta(seed, scale=10.0)[:K]
    W_true = hub_W(n) if W_type == "hub" else sim.make_W(cfg)
    Y, X, _ = sim.simulate(cfg, W_true, beta, seed=seed)
    sx, sy = StandardScaler(), StandardScaler()
    X = sx.fit_transform(X.reshape(-1, K)).reshape(X.shape)
    Y = sy.fit_transform(Y.reshape(-1, 1)).reshape(Y.shape)
    tr, te = train_test_split(np.arange(T), test_size=0.2, random_state=seed)
    Yt, Xt = Y[tr], X[tr]
    to_orig = lambda c: np.asarray(c) * (sy.scale_[0] / np.maximum(sx.scale_, 1e-12))
    coords = np.array([(i, j) for i in range(n) for j in range(n)], float)
    kw = dict(method="dag") if method == "dag" else dict(method="ica")
    if method == "cv":
        kw.update(candidate_mask="auto", coords=coords)
    model = CASSPAR(n_lags=10, random_state=seed, normalization="row", **kw).fit(Yt, Xt)
    A_hat = model.adjacency_matrix_
    A_true = rho * W_true
    off = ~np.eye(P, dtype=bool)
    nA = np.linalg.norm(A_true[off])
    out = dict(W_type=W_type, P=P, T=T, seed=seed, method=method,
               A_relerr=float(np.linalg.norm((A_hat - A_true)[off]) / nA),
               maxrow_true=float(np.abs(A_true).sum(1).max()), maxrow_hat=float(np.abs(A_hat).sum(1).max()))
    for name, f in (("row", _row_standardize), ("max_row", _max_row_normalize)):
        W_hat = f(A_hat)
        coef, rho_hat, _ = _two_stage_least_squares(Yt, Xt, W_hat, n_lags=10)
        out[f"beta_MAE_{name}"] = float(np.mean(np.abs(to_orig(coef) - beta)))
        out[f"rho_{name}"] = float(rho_hat)
        out[f"rhoW_relerr_{name}"] = float(np.linalg.norm((rho_hat * W_hat - A_true)[off]) / nA)
        M = np.linalg.inv(np.eye(P) - rho_hat * W_hat)
        pred = np.einsum("pq,tq->tp", M, X[te] @ np.asarray(coef))
        out[f"test_mse_{name}"] = float(np.mean((Y[te] - pred) ** 2))
        # 2SLS second-stage residual on the training data (a cheaper criterion)
        predt = Xt @ np.asarray(coef) + rho_hat * np.einsum("pq,tq->tp", W_hat, Yt)
        out[f"train_resid_{name}"] = float(np.mean((Yt - predt) ** 2))
    return out


if __name__ == "__main__":
    W_type, P, T, ns, method = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    out = Path(sys.argv[6]) if len(sys.argv) > 6 else Path(__file__).with_name("results.jsonl")
    with open(out, "a") as fh:
        for s in range(ns):
            fh.write(json.dumps(run(W_type, P, T, s, method)) + "\n"); fh.flush()
