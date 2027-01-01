"""One run of the numerical example: generate data, fit the methods, evaluate.

Methods:

* ``LR``: linear regression of y on X (pooled over locations).
* ``LiNGAM``: DirectLiNGAM on [X, y] (pooled over locations).
* ``CASSPAR-naive``: version 0.1 (DirectLiNGAM on Y itself, row-standardization, 2SLS); from ``legacy``.
* ``CASSPAR``: version 1.5 with common slopes. Also record the fixed and automatic modes separately.

Procedure: generate W, beta, Y and X (``simulation.py``); standardize X and Y (pooled); split the
samples into train (80%) and test (20%); fit the methods to the training data; evaluate beta (on the
original scale), A = rho W and the prediction of Y on the test data.
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # also works if casspar is not installed
from casspar import CASSPAR  # noqa: E402

try:
    from . import simulation as sim
except ImportError:
    import simulation as sim

METHODS = ("LR", "LiNGAM", "CASSPAR-naive", "CASSPAR")


def grid_coords(P):
    n = int(round(np.sqrt(P)))
    return np.array([(i, j) for i in range(n) for j in range(n)], dtype=float)


def fit_variants(Y, X, coords):
    """Reuse the full-data refit from auto mode for the selected fixed mode."""
    auto = CASSPAR(coords=coords, covariate_effects="auto").fit(Y, X)
    chosen = auto.covariate_effects_
    other = "local" if chosen == "common" else "common"
    return auto, {chosen: auto, other: CASSPAR(coords=coords, covariate_effects=other).fit(Y, X)}


def run_one(W_type="point", P=49, T=1000, seed=0, K=3, rho=0.7, beta_scale=10.0, x_spatial=0.0,
            methods=METHODS, return_arrays=False, compare_effects=True):
    """Run one condition with one seed. ``seed=None`` reproduces the single run of the paper
    (data: seed 0, split: seed 42, beta: ``RandomState(42)``). Returns a dict of metrics."""
    grid_size = int(round(np.sqrt(P)))
    if grid_size ** 2 != P:
        raise ValueError("P must be a square number.")
    sim_seed = 0 if seed is None else seed
    est_seed = 42 if seed is None else seed

    cfg = sim.SimulationConfig(grid_size=grid_size, T=T, K=K, W_type=W_type, rho=rho, x_spatial=x_spatial)
    beta = sim.make_beta(seed, scale=beta_scale)[:K]
    W_true = sim.make_W(cfg)
    Y, X, _ = sim.simulate(cfg, W_true, beta, seed=sim_seed)
    sx, sy = StandardScaler(), StandardScaler()
    X = sx.fit_transform(X.reshape(-1, K)).reshape(X.shape)
    Y = sy.fit_transform(Y.reshape(-1, 1)).reshape(Y.shape)
    tr, te = train_test_split(np.arange(T), test_size=0.2, random_state=est_seed)
    Xtr, Xte, Ytr, Yte = X[tr], X[te], Y[tr], Y[te]
    unscale = lambda c: np.asarray(c, dtype=float) * (sy.scale_[0] / np.maximum(sx.scale_, 1e-12))

    A_true = rho * W_true
    off = ~np.eye(P, dtype=bool)
    nA = np.linalg.norm(A_true[off])
    result = {"W_type": W_type, "P": P, "T": T, "seed": seed, "x_spatial": x_spatial}
    beta_hat, Y_pred, A_hat = {}, {}, {}
    if "LR" in methods:
        lr = LinearRegression().fit(Xtr.reshape(-1, K), Ytr.ravel())
        beta_hat["LR"] = unscale(lr.coef_)
        Y_pred["LR"] = lr.predict(Xte.reshape(-1, K)).reshape(Yte.shape)
    if "LiNGAM" in methods:
        from lingam import DirectLiNGAM
        B = DirectLiNGAM(measure="pwling").fit(np.column_stack([Xtr.reshape(-1, K), Ytr.ravel()])).adjacency_matrix_
        beta_hat["LiNGAM"] = unscale(B[K, :K])
        Y_pred["LiNGAM"] = (Xte.reshape(-1, K) @ B[K, :K]).reshape(Yte.shape)
    if "CASSPAR-naive" in methods:
        from legacy import CASSPARv02
        m = CASSPARv02(residualize=False, n_splits=None, normalization="row", random_state=est_seed).fit(Ytr, Xtr)
        beta_hat["CASSPAR-naive"] = unscale(m.coef_)
        Y_pred["CASSPAR-naive"] = m.predict(Xte)
        A_hat["CASSPAR-naive"] = m.adjacency_matrix_  # phase-1 estimate (DirectLiNGAM on Y)
        result["rho_hat_CASSPAR-naive"] = float(m.rho_)
    if "CASSPAR" in methods:
        try:
            if compare_effects:
                auto, fits = fit_variants(Ytr, Xtr, grid_coords(P))
                for c, f in {**fits, "auto": auto}.items():
                    beta_hat[f"CASSPAR-{c}"] = unscale(f.coef_)
                    Y_pred[f"CASSPAR-{c}"] = f.predict(Xte)
                    A_hat[f"CASSPAR-{c}"] = f.adjacency_matrix_
                for c, score in auto.effects_scores_.items():
                    result[f"score_CASSPAR-{c}"] = score
                result["effects_CASSPAR-auto"] = auto.covariate_effects_
                m = fits["common"]
            else:
                m = CASSPAR(coords=grid_coords(P)).fit(Ytr, Xtr)
                fits = {"common": m}
            beta_hat["CASSPAR"] = unscale(m.coef_)
            Y_pred["CASSPAR"] = m.predict(Xte)
            A_hat["CASSPAR"] = m.adjacency_matrix_
            result["converged_CASSPAR"] = all(f.converged_ for f in fits.values())
            result["lambda_CASSPAR"] = m.lambda_
            result["rho_hat_CASSPAR"] = m.rho_
            result["radius_CASSPAR"] = m.locality_radius_
            result["support_CASSPAR"] = m.support_type_
            result["disturbances_CASSPAR"] = m.disturbances_
            result["effects_CASSPAR"] = m.covariate_effects_
        except ValueError as exc:
            result["error_CASSPAR"] = str(exc)
    for name, A in A_hat.items():
        result[f"A_relerr_{name}"] = float(np.linalg.norm((A_true - A)[off]) / nA)
        W = A / max(np.abs(A).sum(axis=1).max(), 1e-15)
        result[f"W_relerr_{name}"] = float(np.linalg.norm(W_true - W) / np.linalg.norm(W_true))
        result[f"nnz_{name}"] = int((A[off] != 0).sum())
    for name in beta_hat:
        result[f"beta_MAE_{name}"] = float(mean_absolute_error(beta, beta_hat[name]))
        result[f"y_MAE_{name}"] = float(mean_absolute_error(Yte.ravel(), Y_pred[name].ravel()))
    if return_arrays:
        result.update(W_true=W_true, A_true=A_true, A_hat=A_hat, beta_true=beta,
                      **{f"beta_{k}": v for k, v in beta_hat.items()})
    return result
