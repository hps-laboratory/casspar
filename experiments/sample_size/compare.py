"""Exploratory comparison: estimators of A = rho W that may need fewer samples than CASSPAR-ICA.

Type 3 (queen, cyclic) mainly; relative error of A over off-diagonal elements.
Usage: python compare.py out.jsonl [n_jobs]
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import FastICA
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent))
import simulation as sim  # noqa: E402
from casspar.casspar import _residualize, _prune  # noqa: E402

warnings.filterwarnings("ignore")
K, RHO = 3, 0.7


def relerr(Ah, A):
    off = ~np.eye(A.shape[0], dtype=bool)
    return float(np.linalg.norm((Ah - A)[off]) / np.linalg.norm(A[off]))


def unit_diag_to_A(B):
    d = np.diag(B)
    if np.any(np.abs(d) < 1e-12):
        return np.full_like(B, np.nan)
    A = np.eye(B.shape[0]) - B / d[:, None]
    np.fill_diagonal(A, 0.0)
    return A


def ica_A(R, fun, seed):
    ica = FastICA(whiten="unit-variance", fun=fun, max_iter=5000, tol=1e-7, random_state=seed).fit(R)
    U = ica.components_
    rows, cols = linear_sum_assignment(-np.log(np.abs(U) + 1e-300))
    B = np.zeros_like(U); B[cols] = U[rows]
    return unit_diag_to_A(B)


def pi_rank1_A(Y, X):
    """Reduced form Pi = M kron beta^T: rank-1 fit of the (P*P) x K rearrangement gives M up to scale."""
    T, P, _ = X.shape
    Xi = X.reshape(T, -1); Xi = Xi - Xi.mean(0); Yc = Y - Y.mean(0)
    Pi = np.linalg.lstsq(Xi, Yc, rcond=None)[0].T          # P x PK, Pi[i, j*K+k] = m_ij beta_k
    Mt = Pi.reshape(P, P, K).reshape(P * P, K)
    u, s, vt = np.linalg.svd(Mt, full_matrices=False)
    M = (u[:, 0] * s[0]).reshape(P, P)
    return unit_diag_to_A(np.linalg.inv(M))


def iv_eq_A(Y, X):
    """Equation-by-equation 2SLS: y_i on [y_-i, x_i] with instruments vec(X)."""
    T, P, _ = X.shape
    H = X.reshape(T, -1); H = H - H.mean(0); Yc = Y - Y.mean(0); Xc = X - X.mean(0)
    Q, _ = np.linalg.qr(H)
    A = np.zeros((P, P))
    for i in range(P):
        others = [j for j in range(P) if j != i]
        Yo = Yc[:, others]
        Yo_hat = Q @ (Q.T @ Yo)
        Z = np.column_stack([Yo_hat, Xc[:, i, :]])
        coef = np.linalg.lstsq(Z, Yc[:, i], rcond=None)[0]
        A[i, others] = coef[:P - 1]
    return A


def ml_A(R, support=None, A0=None):
    """Quasi-ML of r = A r + e with unit-diagonal B = I - A; e_i ~ exp(-G(e/sigma))/sigma.
    G(u) = u^4/4 (sub-Gaussian) or log cosh(u) (super-Gaussian), chosen by the kurtosis of an initial fit."""
    T, P = R.shape
    if support is None:
        support = ~np.eye(P, dtype=bool)
    idx = np.where(support)
    A0 = np.zeros((P, P)) if A0 is None else A0
    E0 = R - R @ A0.T
    kurt = np.mean((E0 / E0.std(0)) ** 4) - 3
    if kurt < 0:
        G = lambda u: u ** 4 / 4; dG = lambda u: u ** 3
    else:
        G = lambda u: np.logaddexp(u, -u); dG = np.tanh
    na = len(idx[0])

    def f(theta):
        A = np.zeros((P, P)); A[idx] = theta[:na]
        s = theta[na:]; sig = np.exp(s)
        B = np.eye(P) - A
        sign, logdet = np.linalg.slogdet(B)
        if sign <= 0:
            return 1e10, np.zeros_like(theta)
        E = R - R @ A.T
        U = E / sig
        val = -logdet + s.sum() + G(U).mean(0).sum()
        Binv_T = np.linalg.inv(B).T
        gA = Binv_T - ((dG(U) / sig).T @ R) / T
        gs = 1.0 - (dG(U) * U).mean(0)
        return val, np.concatenate([gA[idx], gs])

    theta0 = np.concatenate([A0[idx], np.log(E0.std(0))])
    res = minimize(f, theta0, jac=True, method="L-BFGS-B", options=dict(maxiter=3000))
    A = np.zeros((P, P)); A[idx] = res.x[:na]
    return A


def local_support(n, radius):
    xy = np.array([(i, j) for i in range(n) for j in range(n)], float)
    D = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    return (D > 0) & (D <= radius + 1e-9)


def run(W_type, P, T, xs, seed):
    n = int(round(np.sqrt(P)))
    cfg = sim.SimulationConfig(grid_size=n, T=T, K=K, W_type=W_type, rho=RHO, x_spatial=xs)
    beta = sim.make_beta(seed, scale=10.0)[:K]
    W = sim.make_W(cfg); A_true = RHO * W
    Y, X, _ = sim.simulate(cfg, W, beta, seed=seed)
    Y, X = Y[:int(0.8 * T)], X[:int(0.8 * T)]   # same estimation samples as the paper
    X = StandardScaler().fit_transform(X.reshape(-1, K)).reshape(X.shape)
    Y = StandardScaler().fit_transform(Y.reshape(-1, 1)).reshape(Y.shape)
    out = dict(W_type=W_type, P=P, T=T, x_spatial=xs, seed=seed)
    R = _residualize(Y, X)

    def rec(name, fn):
        t0 = time.time()
        try:
            A = fn()
            out[f"{name}_raw"] = relerr(A, A_true)
            Ap = _prune(A, "auto")
            out[f"{name}_pruned"] = relerr(Ap, A_true)
            out[f"{name}_nnz"] = int(np.count_nonzero(Ap))
        except Exception as e:  # noqa: BLE001
            out[f"{name}_error"] = repr(e)[:200]
        out[f"{name}_sec"] = time.time() - t0
        return locals().get("A")

    rec("ica_logcosh", lambda: ica_A(R, "logcosh", seed))
    rec("ica_cube", lambda: ica_A(R, "cube", seed))
    rec("pi_rank1", lambda: pi_rank1_A(Y, X))
    A_iv = rec("iv_eq", lambda: iv_eq_A(Y, X))
    rec("ml_full", lambda: ml_A(R))
    rec("ml_local2", lambda: ml_A(R, local_support(n, 2.0)))
    rec("ml_oracle", lambda: ml_A(R, local_support(n, np.sqrt(2))))
    return out


if __name__ == "__main__":
    out_path = Path(sys.argv[1]); n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    jobs = [("queen", P, T, xs, s) for s in range(20) for P in (9, 25) for T in (400, 1000, 2000) for xs in (0.0, 1.5)]
    jobs += [("point", 25, 1000, xs, s) for s in range(20) for xs in (0.0, 1.5)]
    done = set()
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            try:
                r = json.loads(l); done.add((r["W_type"], r["P"], r["T"], r["x_spatial"], r["seed"]))
            except Exception:  # noqa: BLE001
                pass
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} jobs to run", flush=True)
    with open(out_path, "a") as fh:
        for i, r in enumerate(Parallel(n_jobs=n_jobs, return_as="generator_unordered")(delayed(run)(*j) for j in jobs)):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
