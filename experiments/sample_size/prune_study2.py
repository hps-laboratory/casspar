"""Second round: BIC path with quasi-ML refit (bic_ref) vs MAD, with the acyclicity index
kappa and a failure check based on Assumption 3 (max_i sum_j |a_ij| < 1)."""
import json, sys, time, warnings
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent))
import simulation as sim  # noqa: E402
from compare import ica_A, relerr  # noqa: E402
from prune_study import prune_bic  # noqa: E402
from casspar.casspar import _residualize, _prune, _two_stage_least_squares, _row_standardize, acyclicity_index  # noqa: E402
from casspar._fast_lingam import FastDirectLiNGAM  # noqa: E402
warnings.filterwarnings("ignore")
K, RHO = 3, 0.7


def run(W_type, P, T, xs, seed):
    n = int(round(np.sqrt(P)))
    cfg = sim.SimulationConfig(grid_size=n, T=T, K=K, W_type=W_type, rho=RHO, x_spatial=xs)
    beta = sim.make_beta(seed, scale=10.0)[:K]
    W = sim.make_W(cfg); A_true = RHO * W
    Y, X, _ = sim.simulate(cfg, W, beta, seed=seed)
    Y, X = Y[:int(0.8 * T)], X[:int(0.8 * T)]
    X = StandardScaler().fit_transform(X.reshape(-1, K)).reshape(X.shape)
    Y = StandardScaler().fit_transform(Y.reshape(-1, 1)).reshape(Y.shape)
    R = _residualize(Y, X)
    order = FastDirectLiNGAM(random_state=seed).fit(R).causal_order_
    A0 = ica_A(R, "logcosh", seed)
    out = dict(W_type=W_type, P=P, T=T, x_spatial=xs, seed=seed)
    zero = A_true == 0; off = ~np.eye(P, dtype=bool)
    for name, fn in {"mad": lambda: _prune(A0, "auto"), "bic_ref": lambda: prune_bic(A0, R, refit=True)}.items():
        t0 = time.time(); A = fn(); out[f"{name}_sec"] = time.time() - t0
        out[f"{name}_re"] = relerr(A, A_true)
        nz = A != 0
        out[f"{name}_fpr"] = float((nz & zero & off).sum() / max((zero & off).sum(), 1))
        out[f"{name}_tpr"] = float((nz & ~zero).sum() / max((~zero).sum(), 1))
        out[f"{name}_kappa"] = acyclicity_index(A, order)
        out[f"{name}_maxrow"] = float(np.abs(A).sum(1).max())
        try:
            _, rho, _ = _two_stage_least_squares(Y, X, _row_standardize(A)); out[f"{name}_rho"] = rho
        except Exception:  # noqa: BLE001
            out[f"{name}_rho"] = np.nan
    return out


if __name__ == "__main__":
    out_path = Path(sys.argv[1])
    jobs = [(w, P, T, 1.5, s) for s in range(10) for w in ("point", "column", "queen")
            for P in (9, 25, 49) for T in (400, 1000, 2000, 6000)]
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
