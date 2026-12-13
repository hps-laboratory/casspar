"""Candidate pruning rules for the ICA estimate of A (CASSPAR-ICA).

Rules applied to the unpruned estimate A0 from ICA + assignment:
  raw      no pruning
  mad      current rule: |a| < 3 * 1.4826 * MAD(off-diagonal)  (assumes > 50% zeros)
  bic      threshold path over quantiles of |a0|; quasi-log-likelihood of the
           ICA model at the thresholded A (no refit), BIC = 2 N nll + log(N) k
  bic_ref  same path, but each support is refitted by quasi-ML (more costly)
  boot     bootstrap SE (B = 30 resamples of the residuals): keep |a0| > 2 SE
Usage: python prune_study.py out.jsonl
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent))
import simulation as sim  # noqa: E402
from compare import ica_A, ml_A, relerr  # noqa: E402
from casspar.casspar import _residualize, _prune, _two_stage_least_squares, _row_standardize  # noqa: E402

warnings.filterwarnings("ignore")
K, RHO = 3, 0.7


def quasi_nll(A, R, sub):
    """Per-sample negative quasi-log-likelihood of r = A r + e, sigma_i profiled out."""
    B = np.eye(A.shape[0]) - A
    sign, logdet = np.linalg.slogdet(B)
    if sign <= 0:
        return np.inf
    E = R - R @ A.T
    if sub:  # density exp(-u^4/4)/sigma: sigma^4 = mean(e^4), value log sigma + 1/4
        return -logdet + np.sum(0.25 * np.log(np.mean(E ** 4, 0)) + 0.25)
    lo, hi = np.log(E.std(0)) - 3, np.log(E.std(0)) + 3   # log cosh density: solve mean(u tanh u) = 1
    for _ in range(50):
        mid = (lo + hi) / 2; U = E / np.exp(mid)
        f = np.mean(U * np.tanh(U), 0) - 1.0
        lo, hi = np.where(f > 0, mid, lo), np.where(f > 0, hi, mid)
    s = (lo + hi) / 2; U = E / np.exp(s)
    return -logdet + np.sum(s + np.mean(np.logaddexp(U, -U), 0))


def is_sub(A, R):
    E = R - R @ A.T
    return np.mean((E / E.std(0)) ** 4) - 3 < 0


def thresholds(A0, n=40):
    off = np.abs(A0[~np.eye(A0.shape[0], dtype=bool)])
    return np.unique(np.r_[0.0, np.quantile(off, np.linspace(0, 1, n + 1)[1:-1])])


def prune_bic(A0, R, refit=False, n=40, gamma=0.0):
    """BIC (gamma = 0) or extended BIC (Chen and Chen, 2008): + 2 gamma log C(p, k), p = P(P - 1)."""
    from scipy.special import gammaln
    N = R.shape[0]; P = A0.shape[0]; p = P * (P - 1); sub = is_sub(A0, R); best = (np.inf, A0)
    for t in thresholds(A0, 15 if refit else n):
        A = np.where(np.abs(A0) > t, A0, 0.0); np.fill_diagonal(A, 0.0)
        if refit:
            supp = A != 0
            A = ml_A(R, supp, A0=A) if supp.any() else A
        k = np.count_nonzero(A)
        logC = gammaln(p + 1) - gammaln(k + 1) - gammaln(p - k + 1)
        bic = 2 * N * quasi_nll(A, R, sub) + np.log(N) * k + 2 * gamma * logC
        if bic < best[0]:
            best = (bic, A)
    return best[1]


def prune_boot(A0, R, seed, B=30, z=2.0):
    rng = np.random.default_rng(seed); boots = []
    for b in range(B):
        idx = rng.integers(0, R.shape[0], R.shape[0])
        try:
            boots.append(ica_A(R[idx], "logcosh", seed + 1000 + b))
        except Exception:  # noqa: BLE001
            pass
    se = np.nanstd(np.array(boots), 0)
    A = np.where(np.abs(A0) > z * se, A0, 0.0); np.fill_diagonal(A, 0.0)
    return A


def run(W_type, P, T, xs, seed, boot=False, refit=False):
    n = int(round(np.sqrt(P)))
    cfg = sim.SimulationConfig(grid_size=n, T=T, K=K, W_type=W_type, rho=RHO, x_spatial=xs)
    beta = sim.make_beta(seed, scale=10.0)[:K]
    W = sim.make_W(cfg); A_true = RHO * W
    Y, X, _ = sim.simulate(cfg, W, beta, seed=seed)
    Y, X = Y[:int(0.8 * T)], X[:int(0.8 * T)]
    X = StandardScaler().fit_transform(X.reshape(-1, K)).reshape(X.shape)
    Y = StandardScaler().fit_transform(Y.reshape(-1, 1)).reshape(Y.shape)
    R = _residualize(Y, X)
    out = dict(W_type=W_type, P=P, T=T, x_spatial=xs, seed=seed)
    A0 = ica_A(R, "logcosh", seed)
    zero = A_true == 0; off = ~np.eye(P, dtype=bool)
    rules = {"raw": lambda: A0, "mad": lambda: _prune(A0, "auto"),
             "bic": lambda: prune_bic(A0, R), "ebic05": lambda: prune_bic(A0, R, gamma=0.5),
             "ebic1": lambda: prune_bic(A0, R, gamma=1.0)}
    if refit:
        rules["bic_ref"] = lambda: prune_bic(A0, R, refit=True)
    if boot:
        rules["boot"] = lambda: prune_boot(A0, R, seed)
    for name, fn in rules.items():
        t0 = time.time(); A = fn(); out[f"{name}_sec"] = time.time() - t0
        out[f"{name}_re"] = relerr(A, A_true)
        nz = A != 0
        out[f"{name}_fpr"] = float((nz & zero & off).sum() / max((zero & off).sum(), 1))   # false positives
        out[f"{name}_tpr"] = float((nz & ~zero).sum() / max((~zero).sum(), 1))           # true positives
        Wh = _row_standardize(A)
        try:
            _, rho, _ = _two_stage_least_squares(Y, X, Wh); out[f"{name}_rho"] = rho
        except Exception:  # noqa: BLE001
            out[f"{name}_rho"] = np.nan
    return out


if __name__ == "__main__":
    out_path = Path(sys.argv[1])
    jobs = [(w, P, T, 1.5, s) for s in range(10) for w in ("point", "column", "queen")
            for P in (9, 25, 49) for T in (400, 1000, 2000)]
    done = set()
    if out_path.exists():
        for l in out_path.read_text().splitlines():
            try:
                r = json.loads(l); done.add((r["W_type"], r["P"], r["T"], r["x_spatial"], r["seed"]))
            except Exception:  # noqa: BLE001
                pass
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} jobs", flush=True)
    with open(out_path, "a") as fh:
        for i, r in enumerate(Parallel(n_jobs=2, return_as="generator_unordered")(delayed(run)(*j) for j in jobs)):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if (i + 1) % 10 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
