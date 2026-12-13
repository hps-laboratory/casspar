"""Third round: package implementation of the extended-BIC pruning, gamma in {0, 0.5, 1}."""
import json, sys, time, warnings
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent))
import simulation as sim  # noqa: E402
from compare import relerr  # noqa: E402
from casspar.casspar import (_residualize, _ica_adjacency, _prune, _prune_ebic, _two_stage_least_squares,  # noqa: E402
                             _row_standardize)
warnings.filterwarnings("ignore")


def run(W_type, P, T, seed):
    n = int(round(np.sqrt(P)))
    cfg = sim.SimulationConfig(grid_size=n, T=T, K=3, W_type=W_type, rho=0.7, x_spatial=1.5)
    beta = sim.make_beta(seed, scale=10.0)[:3]; W = sim.make_W(cfg); At = 0.7 * W
    Y, X, _ = sim.simulate(cfg, W, beta, seed=seed); Y, X = Y[:int(.8 * T)], X[:int(.8 * T)]
    X = StandardScaler().fit_transform(X.reshape(-1, 3)).reshape(X.shape)
    Y = StandardScaler().fit_transform(Y.reshape(-1, 1)).reshape(Y.shape)
    R = _residualize(Y, X); A0 = _ica_adjacency(R, None, random_state=seed)
    out = dict(W_type=W_type, P=P, T=T, seed=seed); zero = At == 0; off = ~np.eye(P, dtype=bool)
    for name, fn in {"mad": lambda: _prune(A0, "auto"), "g0": lambda: _prune_ebic(A0, R, 0.0),
                     "g05": lambda: _prune_ebic(A0, R, 0.5), "g1": lambda: _prune_ebic(A0, R, 1.0)}.items():
        t0 = time.time(); A = fn(); out[f"{name}_sec"] = time.time() - t0
        out[f"{name}_re"] = relerr(A, At); nz = A != 0
        out[f"{name}_fpr"] = float((nz & zero & off).sum() / max((zero & off).sum(), 1))
        out[f"{name}_maxrow"] = float(np.abs(A).sum(1).max())
        _, rho, _ = _two_stage_least_squares(Y, X, _row_standardize(A)); out[f"{name}_rho"] = rho
    return out


if __name__ == "__main__":
    jobs = [(w, P, T, s) for s in range(5) for w in ("point", "column", "queen") for P in (9, 25) for T in (1000, 6000)]
    jobs += [(w, 49, 2000, s) for s in range(3) for w in ("point", "column", "queen")]
    rows = Parallel(n_jobs=2)(delayed(run)(*j) for j in jobs)
    with open(sys.argv[1], "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
