"""One run of the numerical example: generate data, fit the methods, evaluate.

Methods:

* ``LR``: linear regression of y on X (pooled over locations).
* ``LiNGAM``: DirectLiNGAM on [X, y] (pooled over locations).
* ``CASSPAR-v0.1``: Step 1 of version 0.1 (DirectLiNGAM on Y itself), called
  CASSPAR-naive in the paper; 2SLS without sample splitting.
* ``CASSPAR-DAG``: covariates partialled out, DirectLiNGAM, 2SLS.
* ``CASSPAR-ICA``: covariates partialled out, ICA (no acyclicity), 2SLS.

All CASSPAR variants row-standardize the estimated W (no division by the
largest singular value). With ``n_splits >= 2``, Step 2 of CASSPAR-DAG /
CASSPAR-ICA uses sample splitting, and beta and rho of the 2SLS *without*
splitting (same W) are reported as ``..._nosplit``. With ``n_splits=None``
(default), the ``..._nosplit`` keys repeat the results without splitting.

Procedure:

1. Generate W, beta, Y and X (``simulation.py``).
2. Standardize X and Y (pooled over samples and locations).
3. Split the samples into train (80%) and test (20%).
4. Fit the three methods to the training data.
5. Evaluate beta (on the original scale), W and the prediction of Y (test data).
"""

import numpy as np
from lingam import DirectLiNGAM
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from casspar import CASSPAR, diagnose, neighbor_mask
from casspar.casspar import _two_stage_least_squares

try:
    from . import simulation as sim
except ImportError:
    import simulation as sim

METHODS = ("LR", "LiNGAM", "CASSPAR-v0.1", "CASSPAR-DAG", "CASSPAR-ICA", "CASSPAR-ICA-local", "CASSPAR-ICA-cv")
CASSPAR_VARIANTS = {
    "CASSPAR-v0.1": dict(residualize=False, n_splits=None),
    "CASSPAR-DAG": dict(method="dag"),
    "CASSPAR-ICA": dict(method="ica"),
    # locality constraint: rho W may be nonzero only between locations within LOCAL_RADIUS grid
    # units (the true neighbors are within sqrt(2)); only run when requested with ``only``
    "CASSPAR-ICA-local": dict(method="ica"),
    # locality radius chosen by 3-fold cross-validation (candidate_mask="auto")
    "CASSPAR-ICA-cv": dict(method="ica", candidate_mask="auto"),
}
ON_REQUEST = ("CASSPAR-ICA-local", "CASSPAR-ICA-cv")  # run only when requested with ``only``
LOCAL_RADIUS = 2.0


def run_one(W_type="point", P=49, T=1000, seed=0, K=3, rho=0.7, beta_scale=10.0,
            n_lags=10, x_spatial=0.0, n_splits=None, diagnostics=False, only=None, return_arrays=False,
            save_A=None):
    """Run one condition with one seed.

    Parameters
    ----------
    W_type : {"point", "column", "queen", "hub"}
        Spatial structure (Type 1, 2, 3).
    P : int
        Number of locations (a square number).
    T : int
        Number of samples.
    seed : int or None
        Seed of the data generation and of the estimation. ``None`` reproduces
        the single run of the paper (data: seed 0, estimation: seed 42,
        beta: ``RandomState(42)``).
    K, rho, beta_scale : DGP parameters.
    n_lags : int
        ``n_lags`` of CASSPAR.
    x_spatial : float
        Bandwidth of the spatial smoothing of X (0: independent over locations).
    n_splits : int
        Number of folds of the sample splitting of CASSPAR-DAG / CASSPAR-ICA.
        ``None`` (default): no splitting (``V = 1``, the default of the paper
        and of ``casspar.CASSPAR``). With ``n_splits >= 2``, the 2SLS without
        splitting is also run with the same W and reported in the
        ``*_nosplit`` keys.
    diagnostics : bool
        If True, also compute the acyclicity index and the independence tests.
    return_arrays : bool
        If True, also return the true / estimated W and beta.

    Returns
    -------
    result : dict
        MAE of beta, W and Y (test) for each method, and the estimated rho.
    """
    grid_size = int(round(np.sqrt(P)))
    if grid_size ** 2 != P:
        raise ValueError("P must be a square number.")
    sim_seed = 0 if seed is None else seed
    est_seed = 42 if seed is None else seed

    # 1. data
    cfg = sim.SimulationConfig(grid_size=grid_size, T=T, K=K, W_type=W_type, rho=rho,
                               x_spatial=x_spatial)
    beta = sim.make_beta(seed, scale=beta_scale)[:K]
    W_true = sim.make_W(cfg)
    Y, X, _ = sim.simulate(cfg, W_true, beta, seed=sim_seed)

    # 2. standardize
    scaler_X = StandardScaler()
    X = scaler_X.fit_transform(X.reshape(-1, K)).reshape(X.shape)
    scaler_Y = StandardScaler()
    Y = scaler_Y.fit_transform(Y.reshape(-1, 1)).reshape(Y.shape)

    # 3. split
    train_idx, test_idx = train_test_split(np.arange(T), test_size=0.2, random_state=est_seed)
    X_train, X_test, Y_train, Y_test = X[train_idx], X[test_idx], Y[train_idx], Y[test_idx]
    X_train_flat, X_test_flat = X_train.reshape(-1, K), X_test.reshape(-1, K)

    def to_original_scale(coef):
        return np.asarray(coef, dtype=float) * (scaler_Y.scale_[0] / np.maximum(scaler_X.scale_, 1e-12))

    # 4. fit (``only``: run only these CASSPAR variants, e.g. to recompute one method)
    beta_hat, Y_pred = {}, {}
    if only is None:
        lr = LinearRegression().fit(X_train_flat, Y_train.ravel())
        lingam = DirectLiNGAM(measure="pwling").fit(np.column_stack([X_train_flat, Y_train.ravel()]))
        B = lingam.adjacency_matrix_  # the last variable is Y
        beta_hat = {"LR": to_original_scale(lr.coef_), "LiNGAM": to_original_scale(B[K, :K])}
        Y_pred = {"LR": lr.predict(X_test_flat).reshape(Y_test.shape),
                  "LiNGAM": (X_test_flat @ B[K, :K]).reshape(Y_test.shape)}

    A_true = rho * W_true
    off_diag = ~np.eye(P, dtype=bool)
    norm_A = np.linalg.norm(A_true[off_diag])
    result = {"W_type": W_type, "P": P, "T": T, "seed": seed, "x_spatial": x_spatial}
    arrays, A_arrays = {}, {}
    for m, kwargs in CASSPAR_VARIANTS.items():
        if (only is not None and m not in only) or (only is None and m in ON_REQUEST):
            continue
        if m in ON_REQUEST:
            n_grid = int(round(np.sqrt(P)))
            coords = np.array([(i, j) for i in range(n_grid) for j in range(n_grid)], dtype=float)
            kwargs = dict(kwargs, candidate_mask=neighbor_mask(coords, LOCAL_RADIUS)) if m == "CASSPAR-ICA-local" \
                else dict(kwargs, coords=coords)
        if "n_splits" not in kwargs:
            kwargs = dict(kwargs, n_splits=n_splits)
        try:
            model = CASSPAR(n_lags=n_lags, random_state=est_seed, **kwargs).fit(Y_train, X_train)
        except ValueError as exc:  # e.g. too few samples to partial out the covariates
            result[f"error_{m}"] = str(exc)
            continue
        W_hat, A_hat = model.spatial_weight_matrix_, model.adjacency_matrix_
        beta_hat[m] = to_original_scale(model.coef_)
        Y_pred[m] = model.predict(X_test)
        result[f"rho_hat_{m}"] = model.rho_
        result[f"W_MAE_{m}"] = float(np.mean(np.abs(W_true[off_diag] - W_hat[off_diag])))
        result[f"A_MAE_{m}"] = float(np.mean(np.abs(A_true[off_diag] - A_hat[off_diag])))
        result[f"A_relerr_{m}"] = float(np.linalg.norm((A_true - A_hat)[off_diag]) / norm_A)
        result[f"rhoW_relerr_{m}"] = float(
            np.linalg.norm((A_true - model.rho_ * W_hat)[off_diag]) / norm_A)
        if kwargs["n_splits"]:  # 2SLS without sample splitting, with the same W
            coef, rho_ns, _ = _two_stage_least_squares(Y_train, X_train, W_hat, n_lags=n_lags)
            result[f"rho_hat_{m}_nosplit"] = rho_ns
            result[f"beta_MAE_{m}_nosplit"] = float(mean_absolute_error(beta, to_original_scale(coef)))
        elif m != "CASSPAR-v0.1":
            result[f"rho_hat_{m}_nosplit"] = model.rho_
        arrays[m] = W_hat
        result[f"norm_{m}"] = model.normalization_
        if model.normalization_scores_:
            result[f"normscore_row_{m}"] = model.normalization_scores_["row"]
            result[f"normscore_max_row_{m}"] = model.normalization_scores_["max_row"]
        if save_A is not None:
            A_arrays[m] = np.asarray(A_hat, dtype=np.float32)
        if m == "CASSPAR-ICA-cv":
            result[f"radius_{m}"] = model.locality_radius_

    # 5. evaluate
    for m in beta_hat:
        result[f"beta_MAE_{m}"] = float(mean_absolute_error(beta, beta_hat[m]))
        result[f"y_MAE_{m}"] = float(mean_absolute_error(Y_test.ravel(), Y_pred[m].ravel()))
        if m in ("CASSPAR-DAG", "CASSPAR-ICA") + ON_REQUEST and f"beta_MAE_{m}_nosplit" not in result:
            result[f"beta_MAE_{m}_nosplit"] = result[f"beta_MAE_{m}"]

    if diagnostics:
        try:
            d = diagnose(Y_train, X_train, random_state=est_seed)
            result.update({k: float(v) for k, v in d.items() if np.isscalar(v) and not isinstance(v, str)})
        except ValueError as exc:
            result["error_diagnostics"] = str(exc)

    if save_A is not None and A_arrays:  # phase-1 estimates, so that phase 2 can be redone cheaply
        from pathlib import Path
        Path(save_A).mkdir(parents=True, exist_ok=True)
        tag = f"{W_type}_P{P}_T{T}_seed{seed}_xs{x_spatial}" + (f"_V{n_splits}" if n_splits else "")
        np.savez_compressed(Path(save_A) / f"{tag}__{'_'.join(sorted(A_arrays))}.npz", **A_arrays)

    if return_arrays:
        result.update(W_true=W_true, W_hat=arrays, beta_true=beta,
                      **{f"beta_{m}": v for m, v in beta_hat.items()})
    return result
