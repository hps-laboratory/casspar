"""CASSPAR: Causal Structure Search for the Spatial Autoregressive Model (version 1.5).

Model, for every sample n:

    y = A y + X beta + alpha + e,    A = rho W,

where y has one element per location, X holds the covariates of all
locations, the disturbances e_i are mutually independent and non-Gaussian,
and A has a zero diagonal with sum_j |a_ij| < 1 for every row.

Estimation (see :class:`CASSPAR`):

1. Fit a Lasso on all ordered pairs. Refit its support without the L1
   penalty. Both stages use least-squares residuals and a log barrier
   on the absolute row sums. Prediction CV tunes the Lasso. Slopes are common
   by default. Optional blocked CV compares common and local slopes.
2. Coefficients. beta and alpha are estimated by least squares of (I - A) y
   on [1, X].

rho and W are reported as rho = max_i sum_j |a_ij| and W = A / rho; any
scalar normalization gives the same A, beta and predictions.
"""

import warnings

from joblib import Parallel, delayed
from scipy.sparse.linalg import LinearOperator, cg
from sklearn.model_selection import KFold

import numpy as np
from scipy.optimize import minimize
from sklearn.utils import check_array

__all__ = ["CASSPAR", "neighbor_mask", "candidate_radii", "quasi_ml", "is_sub_gaussian", "adaptive_support",
           "lasso_supports", "select_support"]


class CASSPAR:
    """Causal Structure Search for the Spatial Autoregressive Model.

    Parameters
    ----------
    coords : array-like, shape (n_locations, n_dims), optional
        Used for the disturbance pilot and the optional distance-only baseline.
    cv_folds : int, optional (default=3)
        Number of folds for Lasso tuning and, in auto mode, outer validation.
    samples_per_candidate : float, optional (default=12)
        A distance d is tried only if the mean number of candidates per
        location is at most ``n_samples / samples_per_candidate``.
    max_radii : int, optional (default=5)
        Maximum number of distances tried.
    disturbances : {"auto", "sub", "super"}, optional (default="auto")
        Sign of the excess kurtosis of the disturbances, which determines the function
        G of the quasi-likelihood: u^4 / 4 for ``"sub"`` (negative, e.g. uniform) and
        log cosh u for ``"super"`` (positive). The theory of the paper takes the sign as
        known; ``"auto"`` estimates it from the data (:func:`is_sub_gaussian`).
    covariate_effects : {"common", "local", "auto"}, optional (default="common")
        Use shared slopes while estimating A. Choose ``"local"`` to allow
        location-specific slopes, or ``"auto"`` to compare both by blocked CV.
        The final regression always uses pooled coefficients.
    long_range : bool, optional (default=True)
        Use post-Lasso. False reproduces the v1.4.0 distance-only control,
        without the log barrier. Only that control uses max_radii and
        samples_per_candidate.
    lambda_multipliers : array-like, optional
        Positive multipliers for the sample-scaled Lasso path.
    random_state : int, default=32
        Shuffle seed for inner K-fold splits. Outer blocks are contiguous.
    n_jobs : int, default=1
        Parallel workers for inner-fold fits. Use 1 in parallel simulations.

    Attributes
    ----------
    covariate_effects_ : str
        Slopes used to estimate A, ``"common"`` or ``"local"``.
    effects_scores_ : dict
        Outer scores in auto mode, empty for fixed post-Lasso fits.
        The distance-only control reports the support CV score per mode.
    rho_ : float
        Maximum absolute row sum of A.
    lambda_, lambda_multiplier_ : float or None
        Full-data penalty and selected multiplier for post-Lasso.
    initial_adjacency_matrix_ : ndarray or None
        Lasso fit before removing the L1 penalty.
    converged_ : bool or None
        Stationarity checks for the pilot, CV and refits. None for the
        distance-only baseline, which does not report this diagnostic.
    """

    def __init__(self, coords=None, cv_folds=3, samples_per_candidate=12.0, max_radii=5, disturbances="auto",
                 covariate_effects="common", long_range=True, *, lambda_multipliers=None,
                 random_state=32, n_jobs=1):
        grid = [0.5, 1, 2, 4, 6, 8] if lambda_multipliers is None else lambda_multipliers
        grid = np.asarray(grid, dtype=float)
        if grid.ndim != 1 or not grid.size or not np.all(np.isfinite(grid) & (grid > 0)):
            raise ValueError("lambda_multipliers must be a nonempty vector of positive numbers.")
        self._grid = np.unique(grid)
        self._random_state = random_state
        self._n_jobs = n_jobs
        if covariate_effects not in ("auto", "common", "local"):
            raise ValueError('covariate_effects must be "auto", "common" or "local".')
        if disturbances not in ("auto", "sub", "super"):
            raise ValueError('disturbances must be "auto", "sub" or "super".')
        self._coords = None if coords is None else np.asarray(coords, dtype=float)
        self._cv_folds = int(cv_folds)
        self._samples_per_candidate = float(samples_per_candidate)
        self._max_radii = int(max_radii)
        self._disturbances = disturbances
        self._covariate_effects = covariate_effects
        self._long_range = bool(long_range)
        self._A = None
        self._coef = None
        self._intercept = None
        self._selection = None

    def fit(self, Y, X):
        """Fit the model.

        Parameters
        ----------
        Y : array-like, shape (n_samples, n_locations)
        X : array-like, shape (n_samples, n_locations, n_covariates)

        Returns
        -------
        self : object
        """
        Y, X = _check_data(Y, X)
        self.lambda_ = self.lambda_multiplier_ = self.initial_adjacency_matrix_ = None
        self.converged_ = None
        if self._long_range:
            return self._fit_post_lasso(Y, X)
        # Distance-only benchmark: preserve the original v1.4.0 pipeline.
        # Centering at every location absorbs location-specific intercepts; the scaling is only numerical.
        scale = Y.std()
        if not scale > 0:
            raise ValueError("Y is constant.")
        Xc = X - X.mean(axis=0)
        sx = Xc.std(axis=(0, 1))
        Yc, Xc = (Y - Y.mean(axis=0)) / scale, Xc / np.where(sx > 0, sx, 1.0)
        effects = ("common", "local") if self._covariate_effects == "auto" else (self._covariate_effects,)
        fits = {c: select_support(Yc, Xc, self._coords, cv_folds=self._cv_folds,
                                  samples_per_candidate=self._samples_per_candidate, max_radii=self._max_radii,
                                  sub_gaussian=None if self._disturbances == "auto" else self._disturbances == "sub",
                                  common=c == "common", long_range=self._long_range) for c in effects}
        self.effects_scores_ = {c: min(f["scores"].values(), default=np.inf) for c, f in fits.items()}
        self.covariate_effects_ = min(self.effects_scores_, key=self.effects_scores_.get)
        sel = fits[self.covariate_effects_]
        A = sel["adjacency"]
        coef, intercept = _coefficients(Y, X, A)
        self._A, self._coef, self._intercept, self._selection = A, coef, intercept, sel
        if self.rho_ >= 1:
            warnings.warn(f"The largest absolute row sum of A is {self.rho_:.2f} >= 1: the assumptions may not hold "
                          "(e.g. spatially correlated disturbances), so A should be interpreted with care.")
        return self

    def _fit_post_lasso(self, Y, X):
        n, p = Y.shape
        if p < 2 or np.any(Y.std(0) == 0):
            raise ValueError("Need at least two locations, all nonconstant.")
        k = self._cv_folds
        if k < 2 or n < k:
            raise ValueError("cv_folds must be between 2 and the sample count.")
        if self._covariate_effects == "auto" and n - int(np.ceil(n / k)) < k:
            raise ValueError("Not enough samples for nested CV in auto mode.")
        coords = self._coords
        if coords is not None:
            if coords.ndim == 1:
                coords = coords[:, None]
            coords = check_array(coords)
            if len(coords) != p or len(np.unique(coords, axis=0)) != p:
                raise ValueError("Provide distinct coordinates for each location.")

        self.covariate_effects_ = self._covariate_effects
        self.effects_scores_ = {}
        ok = True
        if self._covariate_effects == "auto":
            # Repeat tuning within each training split to avoid leakage.
            scores = {"common": [], "local": []}
            for tr, te in KFold(k).split(Y):
                for mode, losses in scores.items():
                    result = self._tune(Y[tr], X[tr], coords, mode == "common")
                    ok &= result["ok"]
                    losses.append(_validation_loss(Y[tr], X[tr], Y[te], X[te], result))
            self.effects_scores_ = {m: float(np.mean(s)) for m, s in scores.items()}
            self.covariate_effects_ = min(self.effects_scores_, key=self.effects_scores_.get)
        sel = self._tune(Y, X, coords, self.covariate_effects_ == "common")
        self._A = sel["adjacency"]
        self._coef, self._intercept = _coefficients(Y, X, self._A)
        self._selection = sel
        self.initial_adjacency_matrix_ = sel["pilot"]
        self.lambda_ = sel["strength"]
        self.lambda_multiplier_ = sel["multiplier"]
        self.converged_ = bool(ok and sel["ok"])
        if not self.converged_:
            warnings.warn("At least one pilot, CV or final fit did not converge.", RuntimeWarning)
        return self

    def _tune(self, Y, X, coords, common):
        folds = KFold(self._cv_folds, shuffle=True, random_state=self._random_state)
        jobs = []
        ok = True
        for tr, te in folds.split(Y):
            y, x = Y[tr], X[tr]
            sub, success = _detect(y, x, coords, self._disturbances)
            ok &= success
            unit = _penalty_unit(y, x, sub, common)
            for c in self._grid:
                jobs.append(delayed(_prediction_error)(y, x, Y[te], X[te], unit * c, sub, common))
        fits = Parallel(n_jobs=self._n_jobs)(jobs)
        ok &= all(f[1] for f in fits)
        mse = np.array([f[0] for f in fits]).reshape(self._cv_folds, -1)
        multiplier = _select(mse, self._grid)
        sub, success = _detect(Y, X, coords, self._disturbances)
        strength = multiplier * _penalty_unit(Y, X, sub, common)
        pilot, b, alpha, first = _solve(Y, X, 1 - np.eye(Y.shape[1]), strength, sub, common)
        # Keep exactly the selected support eligible; remove only the L1 term.
        A, second = pilot, True
        if pilot.any():
            A, b, alpha, second = _solve(Y, X, pilot, 0., sub, common)
        return dict(adjacency=A, beta=b, alpha=alpha, sub_gaussian=sub, pilot=pilot,
                    scores=dict(zip(self._grid, mse.mean(0))), strength=strength, multiplier=multiplier,
                    ok=ok and success and first and second, radius=None, support="lasso-post")

    def predict(self, X):
        """Predict Y from X with the reduced form y = (I - A)^{-1} (X beta + alpha)."""
        if self._A is None:
            raise ValueError("This CASSPAR instance is not fitted yet. Call 'fit' first.")
        X = check_array(X, allow_nd=True)
        P = self._A.shape[0]
        if X.ndim != 3 or X.shape[1:] != (P, self._coef.shape[0]):
            raise ValueError("X must have shape (n_samples, n_locations, n_covariates) used in fit.")
        return np.linalg.solve(np.eye(P) - self._A, (X @ self._coef + self._intercept).T).T

    @property
    def adjacency_matrix_(self):
        """Estimate of A = rho W, shape (n_locations, n_locations); a_ij is the effect of location j on i."""
        return self._A

    @property
    def rho_(self):
        """rho = max_i sum_j |a_ij| (the normalization of W by its largest absolute row sum)."""
        return float(np.abs(self._A).sum(axis=1).max()) if self._A is not None else None

    @property
    def spatial_weight_matrix_(self):
        """W = A / rho (zero if A is zero)."""
        if self._A is None:
            return None
        rho = self.rho_
        return self._A / rho if rho > 0 else np.zeros_like(self._A)

    @property
    def coef_(self):
        """beta, shape (n_covariates,)."""
        return self._coef

    @property
    def intercept_(self):
        """alpha (common to all locations)."""
        return self._intercept

    @property
    def locality_radius_(self):
        """Selected distance d (None if a Lasso support was selected, or without coordinates)."""
        return None if self._selection is None else self._selection["radius"]

    @property
    def support_type_(self):
        """Selected support, lasso-post or all (distance control)."""
        return None if self._selection is None else self._selection["support"]

    @property
    def cv_scores_(self):
        """Inner MSE by multiplier, or held-out loss by radius for the distance control."""
        return None if self._selection is None else self._selection["scores"]

    @property
    def disturbances_(self):
        """``"sub"`` or ``"super"``: the sign of the excess kurtosis used for G (given or estimated)."""
        return None if self._selection is None else ("sub" if self._selection["sub_gaussian"] else "super")


def _check_data(Y, X):
    Y = check_array(Y)
    X = check_array(X, allow_nd=True)
    if X.ndim != 3:
        raise ValueError("X must be a 3D array of shape (n_samples, n_locations, n_covariates).")
    if X.shape[:2] != Y.shape:
        raise ValueError("The first two dimensions of X must match the shape of Y.")
    return Y, X


def _coefficients(Y, X, A):
    """Least squares of (I - A) y on [1, X], pooled over samples and locations."""
    N, P, K = X.shape
    S = Y - Y @ A.T
    Z = np.column_stack([np.ones(N * P), X.reshape(N * P, K)])
    theta = np.linalg.lstsq(Z, S.reshape(-1), rcond=None)[0]
    return theta[1:], float(theta[0])


def neighbor_mask(coords, radius):
    """Pairs (i, j), i != j, with ||coords_i - coords_j|| <= radius."""
    coords = np.asarray(coords, dtype=float)
    if coords.ndim == 1:
        coords = coords[:, np.newaxis]
    D = np.linalg.norm(coords[:, np.newaxis] - coords[np.newaxis], axis=2)
    return (D > 0) & (D <= radius * (1 + 1e-9))


def candidate_radii(coords, n_samples, samples_per_candidate=12.0, max_radii=5):
    """Distances d to try: the distinct inter-location distances from the smallest one
    that gives every location a candidate to the largest one whose mean number of
    candidates per location is at most ``n_samples / samples_per_candidate``; if there
    are more than ``max_radii``, the ``max_radii - 1`` smallest ones and the largest.
    Empty if no distance qualifies."""
    coords = np.asarray(coords, dtype=float)
    if coords.ndim == 1:
        coords = coords[:, np.newaxis]
    D = np.linalg.norm(coords[:, np.newaxis] - coords[np.newaxis], axis=2)
    P = len(D)
    np.fill_diagonal(D, np.inf)
    d_min = D.min(axis=1).max()
    levels = np.unique(np.round(D[np.isfinite(D)], 10))
    levels = levels[levels >= d_min - 1e-12]
    mean_cand = np.array([(D <= r * (1 + 1e-9)).sum() / P for r in levels])
    levels = levels[mean_cand <= n_samples / samples_per_candidate]
    if len(levels) > max_radii:
        levels = np.r_[levels[:max_radii - 1], levels[-1]]
    return levels


def _G(U, sub_gaussian):
    """-log density (up to a constant) and its derivative."""
    if sub_gaussian:
        U2 = U * U
        return 0.25 * U2 * U2, U2 * U
    return np.logaddexp(U, -U), np.tanh(U)


def _local_effects(X, b):
    """x_i' b_i for every sample and location."""
    return np.einsum("npk,pk->np", X, b)


def _effects(X, b):
    """x_i' b_i for b of length K (common to all locations) or P * K."""
    P, K = X.shape[1:]
    return X @ b if len(b) == K and P > 1 else _local_effects(X, b.reshape(P, K))


def _by_location(b, P, K):
    return np.tile(b, (P, 1)) if len(b) == K else b.reshape(P, K)


_REJECTED = 1e10  # value of the objective at inadmissible trial steps


def _slogdet(B):
    # macOS Accelerate may set floating-point flags even for regular matrices.
    with np.errstate(all="ignore"):
        return np.linalg.slogdet(B)


def _minimize(f, x0, **kwargs):
    """L-BFGS-B, restarted from the returned point until nothing is gained if a trial step was rejected.

    A rejected step (overflow or det(I - A) <= 0) can end the line search before convergence.
    """
    rejected = []

    def g(x):
        val, grad = f(x)
        if val >= _REJECTED:
            rejected.append(1)
        return val, grad

    res = minimize(g, x0, jac=True, method="L-BFGS-B", **kwargs)
    for _ in range(20):
        if not rejected:
            break
        rejected.clear()
        previous = res
        res = minimize(g, previous.x, jac=True, method="L-BFGS-B", **kwargs)
        if not previous.fun - res.fun > 1e-6:
            break
    return res


def quasi_ml(Y, X, support, A_init=None, sub_gaussian=False, maxiter=2000, common=True):
    """Joint quasi-ML of y_i = sum_j a_ij y_j + x_i' b_i + e_i, with A restricted to ``support`` and |a_ij| <= 1.

    Y (N, P) and X (N, P, K) must be centered at every location. The density of
    e_i / sigma_i is taken proportional to exp(-u^4 / 4) (sub-Gaussian) or
    1 / cosh(u) (super-Gaussian). With ``common`` the coefficients b_i are equal at all
    locations, otherwise they are free (version 1.1). Returns ``(A, b, sigma, nll)``: b has shape (P, K) and
    nll is the negative quasi-log-likelihood per sample (constant omitted).
    """
    N, P, K = X.shape
    idx = np.where(support & ~np.eye(P, dtype=bool))
    na, nb = len(idx[0]), K if common else P * K
    A0 = np.zeros((P, P))
    if A_init is not None:
        A0[idx] = np.clip(A_init[idx], -1.0, 1.0)

    def f(theta):
        # a trial step of the line search can overflow: report a large finite value so that it is shortened
        with np.errstate(all="ignore"):
            val, grad = objective(theta)
        if np.isfinite(val) and np.all(np.isfinite(grad)):
            return val, grad
        return _REJECTED, np.zeros_like(theta)

    def objective(theta):
        A = np.zeros((P, P))
        A[idx] = theta[:na]
        s = theta[na + nb:]
        sig = np.exp(s)
        B = np.eye(P) - A
        sign, logdet = _slogdet(B)
        if sign <= 0:
            return _REJECTED, np.zeros_like(theta)
        U = (Y - Y @ A.T - _effects(X, theta[na:na + nb])) / sig
        G, dG = _G(U, sub_gaussian)
        D = dG / sig / N
        gA = np.linalg.inv(B).T - D.T @ Y
        gb = -(X.reshape(-1, K).T @ D.ravel() if common else np.einsum("npk,np->pk", X, D))
        return -logdet + s.sum() + G.mean(0).sum(), np.concatenate([gA[idx], gb.ravel(), 1.0 - (dG * U).mean(0)])

    # b and sigma are started from least squares given the initial A
    E0 = Y - Y @ A0.T
    if common:
        b0 = np.linalg.lstsq(X.reshape(-1, K), E0.ravel(), rcond=None)[0]
    else:
        b0 = np.stack([np.linalg.lstsq(X[:, i], E0[:, i], rcond=None)[0] for i in range(P)]).ravel()
    E0 = E0 - _effects(X, b0)
    s0 = np.log(E0.std(0) + 1e-12)
    if np.any(A0):  # restart from an earlier fit: minimize without the box in whitened coordinates (faster)
        fit = (_whitened_fit_common if common else _whitened_fit)(f, idx, A0, b0, s0, Y, X, maxiter)
        if np.abs(fit[0]).max() < 1:
            return fit
    theta0 = np.concatenate([A0[idx], b0, s0])
    res = _minimize(f, theta0,
                    bounds=[(-1.0, 1.0)] * na + [(None, None)] * (nb + P), options=dict(maxiter=maxiter))
    A = np.zeros((P, P))
    A[idx] = res.x[:na]
    return A, _by_location(res.x[na:na + nb], P, K), np.exp(res.x[na + nb:]), float(res.fun)


def _whitened_fit(f, idx, A0, b0, s0, Y, X, maxiter):
    """Minimize the objective ``f`` of :func:`quasi_ml` from (A0, b0, s0) without the box.

    The coefficients of row i (a_ij on the support and b_i) are replaced by coordinates in
    which their regressors are uncorrelated with variance 1 / sigma_i^2, which greatly
    reduces the number of iterations. The box is a constraint on the original coordinates,
    so the caller discards the result if an element leaves it.
    """
    N, P, K = X.shape
    na = len(idx[0])
    m = np.bincount(idx[0], minlength=P).max() + K
    T = np.zeros((P, m, m))  # original = initial + T @ whitened
    where = np.full((P, m), -1)  # position of each coefficient in theta
    for i in range(P):
        k = np.flatnonzero(idx[0] == i)
        q = len(k) + K
        where[i, :q] = np.r_[k, na + i * K + np.arange(K)]
        Z = np.column_stack([Y[:, idx[1][k]], X[:, i]])
        H = Z.T @ Z / N
        d = np.sqrt(np.diag(H))
        d[d == 0] = 1.0
        L = np.linalg.cholesky(H / np.outer(d, d) + 1e-10 * np.eye(q))
        T[i, :q, :q] = np.linalg.inv(L).T / d[:, None] * np.exp(s0[i])
    used = where >= 0
    n = int(used.sum())
    theta0 = np.concatenate([A0[idx], b0, s0])

    def to_theta(t):
        phi = np.zeros((P, m))
        phi[used] = t[:n]
        theta = theta0.copy()
        theta[where[used]] += np.einsum("pij,pj->pi", T, phi)[used]
        theta[n:] = t[n:]
        return theta

    def g(t):
        val, grad = f(to_theta(t))
        G = np.zeros((P, m))
        G[used] = grad[where[used]]
        return val, np.concatenate([np.einsum("pij,pi->pj", T, G)[used], grad[n:]])

    res = _minimize(g, np.r_[np.zeros(n), s0], options=dict(maxiter=maxiter, maxcor=20))
    theta = to_theta(res.x)
    A = np.zeros((P, P))
    A[idx] = theta[:na]
    return A, theta[na:n].reshape(P, K), np.exp(theta[n:]), float(res.fun)


def _whitened_fit_common(f, idx, A0, b0, s0, Y, X, maxiter):
    """:func:`_whitened_fit` for coefficients common to all locations.

    The elements of each row of A are whitened, and the common coefficients are replaced
    by their deviations from the weighted least-squares solution given A.
    """
    N, P, K = X.shape
    na = len(idx[0])
    w = np.exp(-2 * s0)
    H = np.einsum("npk,npl,p->kl", X, X, w, optimize=True) / N
    Tb = np.linalg.inv(np.linalg.cholesky(H + 1e-10 * np.trace(H) / K * np.eye(K))).T
    XY = np.einsum("npk,nq->pqk", X, Y, optimize=True) / N
    M = Tb @ (Tb.T @ (XY[idx] * w[idx[0], None]).T)  # d b / d a = -M
    rows = [np.flatnonzero(idx[0] == i) for i in range(P)]
    Ts = []
    for i, k in enumerate(rows):
        C = Y[:, idx[1][k]].T @ Y[:, idx[1][k]] / N
        C = C + 1e-10 * np.trace(C) / max(len(k), 1) * np.eye(len(k))
        Ts.append(np.linalg.inv(np.linalg.cholesky(C)).T * np.exp(s0[i]) if len(k) else C)
    theta0 = np.concatenate([A0[idx], b0, s0])

    def to_theta(t):
        da = np.zeros(na)
        for k, T in zip(rows, Ts):
            da[k] = T @ t[k]
        return np.concatenate([theta0[:na] + da, b0 - M @ da + Tb @ t[na:na + K], t[na + K:]])

    def g(t):
        val, grad = f(to_theta(t))
        ga, gb = grad[:na] - M.T @ grad[na:na + K], grad[na:na + K]
        out = np.empty_like(t)
        for k, T in zip(rows, Ts):
            out[k] = T.T @ ga[k]
        out[na:na + K], out[na + K:] = Tb.T @ gb, grad[na + K:]
        return val, out

    res = _minimize(g, np.r_[np.zeros(na + K), s0], options=dict(maxiter=maxiter, maxcor=20))
    theta = to_theta(res.x)
    A = np.zeros((P, P))
    A[idx] = theta[:na]
    return A, np.tile(theta[na:na + K], (P, 1)), np.exp(theta[na + K:]), float(res.fun)


def is_sub_gaussian(Y, X, support, common=True):
    """Sign of the excess kurtosis of the disturbances: True if it is negative on average over the locations.

    The disturbances are estimated by :func:`quasi_ml` with G = log cosh on ``support``.
    This is a practical rule; the consistency proof takes the sign as known.
    """
    A, b, _, _ = quasi_ml(Y, X, support, None, sub_gaussian=False, common=common)
    E = Y - Y @ A.T - _local_effects(X, b)
    return bool(np.mean((E / E.std(0)) ** 4) - 3 < 0)


def _candidates(Y, X, masks, near, multipliers, sub_gaussian, common=True, only=None):
    """Quasi-ML fits (started from A = 0) on all candidate supports, or on the candidate ``only``.

    Keys: ``(d, "all")`` for the pairs within d; ``(c, "lasso")`` and ``(c, "lasso+near")`` for the Lasso support with multiplier c, alone
    and joined with the nearest neighbors ``near``.
    """
    out = {}
    for d, M in masks.items():
        if only is None or only == (d, "all"):
            out[(d, "all")] = quasi_ml(Y, X, M, None, sub_gaussian, common=common)[0]
    if multipliers and (only is None or "lasso" in only[1]):
        for c, S in lasso_supports(Y, X, multipliers, sub_gaussian, common).items():
            for key, T in (((c, "lasso"), S), ((c, "lasso+near"), None if near is None else S | near)):
                if T is not None and (only is None or only == key):
                    out[key] = quasi_ml(Y, X, T, None, sub_gaussian, common=common)[0]
    return out


def _residual_maker(X, common):
    """Function that removes the least-squares fit on the covariates from an (N, P) array."""
    if common:
        Q = np.linalg.qr(X.reshape(-1, X.shape[2]))[0]
        return lambda E: E - (Q @ (Q.T @ E.ravel())).reshape(E.shape)
    Q = np.linalg.qr(X.transpose(1, 0, 2))[0]  # (P, N, K)
    return lambda E: E - np.einsum("pnk,pk->np", Q, np.einsum("pnk,np->pk", Q, E))


def _penalized_ml(Y, residual, A0, s0, weights, sub_gaussian, maxiter=500):
    """Minimize the negative quasi-log-likelihood plus sum w_ij |a_ij| over the pairs with a finite weight.

    The coefficients of the covariates are eliminated by least squares. Starts from A0 and the
    logarithms s0 of the scales, and returns both estimates.
    """
    N, P = Y.shape
    idx = np.where(np.isfinite(weights))
    m, w = len(idx[0]), weights[idx]

    def f(z):  # A = U - V with U, V >= 0
        A = np.zeros((P, P))
        A[idx] = z[:m] - z[m:2 * m]
        B = np.eye(P) - A
        with np.errstate(all="ignore"):
            sign, logdet = _slogdet(B)
            sig = np.exp(z[2 * m:])
            R = residual(Y @ B.T) / sig
            G, dG = _G(R, sub_gaussian)
            val = -logdet + z[2 * m:].sum() + G.mean(0).sum() + w @ (z[:m] + z[m:2 * m])
            if sign <= 0 or not np.isfinite(val):
                return _REJECTED, np.zeros_like(z)
            g = (np.linalg.inv(B).T - residual(dG / sig).T @ Y / N)[idx]
        return val, np.concatenate([g + w, w - g, 1.0 - (dG * R).mean(0)])

    a = A0[idx]
    res = _minimize(f, np.concatenate([np.maximum(a, 0), np.maximum(-a, 0), s0]),
                    bounds=[(0.0, 1.0)] * (2 * m) + [(None, None)] * P,
                    options=dict(maxiter=maxiter, maxcor=20, ftol=1e-10))
    A = np.zeros((P, P))
    A[idx] = res.x[:m] - res.x[m:2 * m]
    return np.where(np.abs(A) > 1e-6, A, 0.0), res.x[2 * m:]


def adaptive_support(Y, X, A, sub_gaussian=False, common=True, log_scales=None, maxiter=500):
    """Support left by the second stage of the adaptive Lasso, started from the estimate A.

    The nonzero elements of A are fitted again with the penalty weights
    (log(N P^2) / N) / |a_ij|, where P^2 accounts for the number of pairs.
    """
    N, P = Y.shape
    S = np.abs(A) > 0
    if not S.any():
        return S
    residual = _residual_maker(X, common)
    s0 = np.log(residual(Y).std(0) + 1e-12) if log_scales is None else log_scales
    weights = np.full((P, P), np.inf)
    weights[S] = np.log(N * P ** 2) / N / np.abs(A[S])
    return _penalized_ml(Y, residual, A, s0, weights, sub_gaussian, maxiter)[0] != 0


def lasso_supports(Y, X, multipliers=(4.0, 2.0, 1.0, 0.5), sub_gaussian=False, common=True, maxiter=500):
    """Supports over all pairs of locations from the adaptive Lasso (proposed by R. Tanaka for version 1.2).

    For each lambda = multiplier * sqrt(log(P) / N), the negative quasi-log-likelihood plus
    lambda * sum |a_ij| is minimized, followed by :func:`adaptive_support`. The supports are only
    candidates; the multiplier is selected by cross-validation. Y and X must be centered at every
    location. Returns a dict multiplier -> boolean (P, P) array.
    """
    N, P = Y.shape
    residual = _residual_maker(X, common)
    off = np.where(np.eye(P, dtype=bool), np.inf, 1.0)
    A, s = np.zeros((P, P)), np.log(residual(Y).std(0) + 1e-12)
    out = {}
    for c in sorted(multipliers, reverse=True):  # each fit starts from the previous one
        A, s = _penalized_ml(Y, residual, A, s, off * c * np.sqrt(np.log(P) / N), sub_gaussian, maxiter)
        out[c] = adaptive_support(Y, X, A, sub_gaussian, common, s, maxiter)
    return out


def _heldout_nll(train, valid, A, sub_gaussian, common=True):
    """Held-out quasi-negative-log-likelihood of the support of A, with A, b and sigma fitted on ``train``."""
    A, b, sig, _ = quasi_ml(*train, A != 0, A, sub_gaussian, common=common)
    sign, logdet = _slogdet(np.eye(len(A)) - A)
    if sign <= 0:
        return np.inf
    Y, X = valid
    G, _ = _G((Y - Y @ A.T - _local_effects(X, b)) / sig, sub_gaussian)
    return float(-logdet + np.log(sig).sum() + G.mean(0).sum())


def select_support(Y, X, coords=None, cv_folds=3, samples_per_candidate=12.0, max_radii=5, sub_gaussian=None,
                   common=True, long_range=True):
    """Estimate A from the centered Y and X, choosing the support by blocked cross-validation.

    Candidate supports: for each distance d of :func:`candidate_radii` (all pairs
    if ``coords`` is None), all pairs within d; with ``long_range``, also those of :func:`lasso_supports`, alone and
    joined with the nearest neighbors. Each candidate is fitted to all blocks but one and
    scored by the quasi-negative-log-likelihood of the held-out block. If ``sub_gaussian`` is
    None, the function G is chosen once by :func:`is_sub_gaussian` with the nearest neighbors.
    The best candidate is refitted to all samples. Returns a dict with ``adjacency``,
    ``radius``, ``support``, ``scores`` and ``sub_gaussian``.
    """
    N, P = Y.shape
    if coords is None:
        near, masks = None, {None: ~np.eye(P, dtype=bool)}
    else:
        near = neighbor_mask(coords, candidate_radii(coords, np.inf, samples_per_candidate)[0])
        masks = {float(d): neighbor_mask(coords, d)
                 for d in candidate_radii(coords, N, samples_per_candidate, max_radii)}
    multipliers = (4.0, 2.0, 1.0, 0.5) if long_range else ()
    if not masks and not multipliers:
        warnings.warn("Too few samples for the smallest distance: A is set to zero.")
        return {"adjacency": np.zeros((P, P)), "radius": None, "support": None, "scores": {},
                "sub_gaussian": bool(sub_gaussian)}
    sub = (is_sub_gaussian(Y, X, near if near is not None else masks[None], common) if sub_gaussian is None
           else bool(sub_gaussian))
    blocks = np.array_split(np.arange(N), cv_folds)
    scores = {}
    for k in range(cv_folds):
        tr = np.concatenate([b for j, b in enumerate(blocks) if j != k])
        train, valid = (Y[tr], X[tr]), (Y[blocks[k]], X[blocks[k]])
        for c, A in _candidates(*train, masks, near, multipliers, sub, common).items():
            scores.setdefault(c, []).append(_heldout_nll(train, valid, A, sub, common))
    scores = {c: float(np.mean(v)) for c, v in scores.items()}
    best = min(scores, key=scores.get)
    A = _candidates(Y, X, masks, near, multipliers, sub, common, only=best)[best]
    return {"adjacency": A, "radius": None if "lasso" in best[1] else best[0], "support": best[1],
            "scores": scores, "sub_gaussian": sub}


# Sample-scaled Lasso and barrier-constrained post-selection refit.


def _projection(X, common):
    """Orthogonally remove the intercept and common or local covariate slopes."""
    n, p, k = X.shape
    if common:
        D = np.column_stack([np.ones(n*p), X.reshape(n*p, k)])
        rank = np.linalg.matrix_rank(D)
        Q = np.linalg.svd(D, full_matrices=False)[0][:, :rank] if rank < k+1 else np.linalg.qr(D)[0]
        return lambda e: e - (Q @ (Q.T @ e.ravel())).reshape(e.shape)

    # Partial out each local design first, then the shared intercept.
    Z = X.transpose(1, 0, 2)
    inverse = np.linalg.pinv(Z)
    def remove(e):
        t = e.T[:, :, None]
        return (t - Z @ (inverse @ t))[:, :, 0].T
    ones = remove(np.ones((n, p)))
    norm = (ones**2).sum()
    if norm < 1e-20:
        return remove
    return lambda e: remove(e) - ones * ((ones * e).sum() / norm)


def _slopes(Y, X, A, common):
    if common:
        return _coefficients(Y, X, A)
    Z = X.transpose(1, 0, 2)
    inverse = np.linalg.pinv(Z)
    t = (Y - Y @ A.T).T[:, :, None]
    u = np.ones_like(t)
    r = u - Z @ (inverse @ u)
    norm = (r*r).sum()
    alpha = (r*t).sum()/norm if norm > 1e-20 else 0.
    return (inverse @ (t-alpha))[:, :, 0], alpha


def _penalty_unit(Y, X, sub, common):
    # Zero-matrix stationarity threshold, adjusted for the barrier slope.
    n = len(Y)
    project = _projection(X, common)
    v = Y / Y.std()
    e = project(v)
    if np.any(np.linalg.norm(e, axis=0) < 1e-12):
        raise ValueError("Each location needs positive residual variance.")
    s = (e**4).mean(0)**.25 if sub else _scale(e)
    gradient = project(_G(e/s, sub)[1]/s).T @ v / n
    np.fill_diagonal(gradient, 0.)
    return max(0., abs(gradient).max() - n**-.5) / np.sqrt(n)


def _prediction_error(Y, X, V, Z, strength, sub, common):
    A, b, alpha, ok = _solve(Y, X, 1-np.eye(Y.shape[1]), strength, sub, common)
    rhs = (Z @ b if common else _local_effects(Z, b)) + alpha
    pred = np.linalg.solve(np.eye(len(A))-A, rhs.T).T
    return np.mean((V-pred)**2), ok


def _validation_loss(Y, X, V, Z, fit):
    A, b, alpha = fit["adjacency"], fit["beta"], fit["alpha"]
    sub = fit["sub_gaussian"]
    def residual(y, x):
        return y - y @ A.T - (x @ b if b.ndim == 1 else _local_effects(x, b)) - alpha
    e = residual(Y, X)
    s = (e**4).mean(0)**.25 if sub else _scale(e)
    G = _G(residual(V, Z)/s, sub)[0]
    return -_slogdet(np.eye(len(A))-A)[1] + np.log(s).sum() + G.mean(0).sum()


def _select(errors, grid):
    """Largest penalty within one standard error of the best mean MSE."""
    means = errors.mean(axis=0)
    best = means.argmin()
    se = errors.std(axis=0, ddof=1) / np.sqrt(len(errors))
    return float(grid[means <= means[best] + se[best]].max())


def _pilot(Y, X, support):
    """Fit the local log-cosh pilot used only to choose the contrast."""
    sub_gaussian = False
    N, P, K = X.shape
    idx = np.where(support)
    na, nb = len(idx[0]), P * K
    A0 = np.zeros((P, P))

    def f(theta):
        A = np.zeros((P, P))
        A[idx] = theta[:na]
        s = theta[na + nb :]
        sig = np.exp(s)
        B = np.eye(P) - A
        sign, logdet = _slogdet(B)
        if sign <= 0:
            return 1e10, np.zeros_like(theta)
        U = (Y - Y @ A.T - _local_effects(X, theta[na : na + nb].reshape(P, K))) / sig
        G, dG = _G(U, sub_gaussian)
        D = dG / sig / N
        gA = np.linalg.inv(B).T - D.T @ Y
        gb = -np.einsum("npk,np->pk", X, D)
        return -logdet + s.sum() + G.mean(0).sum(), np.concatenate(
            [gA[idx], gb.ravel(), 1.0 - (dG * U).mean(0)]
        )

    # b and sigma are started from least squares given the initial A
    E0 = Y - Y @ A0.T
    b0 = np.stack([np.linalg.lstsq(X[:, i], E0[:, i], rcond=None)[0] for i in range(P)])
    E0 = E0 - _local_effects(X, b0)
    s0 = np.log(E0.std(0) + 1e-12)
    theta0 = np.concatenate([A0[idx], b0.ravel(), s0])
    res = minimize(
        f,
        theta0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-1.0, 1.0)] * na + [(None, None)] * (nb + P),
        options={"maxiter": 80000, "maxfun": 240000},
    )
    A = np.zeros((P, P))
    A[idx] = res.x[:na]
    return A, res.x[na : na + nb].reshape(P, K), res.success


def _detect(Y, X, coords, disturbances):
    """Return the sub-Gaussian flag and convergence of the preliminary fit."""
    if disturbances != "auto":
        return disturbances == "sub", True
    support = ~np.eye(Y.shape[1], dtype=bool)
    if coords is not None:
        distances = np.linalg.norm(coords[:, None] - coords[None, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        # Smallest radius that gives every location at least one neighbor.
        radius = distances.min(1).max()
        support = neighbor_mask(coords, radius)
    v = (Y - Y.mean(0)) / Y.std()
    sx = X.std((0, 1))
    z = (X - X.mean(0)) / np.where(sx > 0, sx, 1)
    A, b, ok = _pilot(v, z, support)
    E = v - v @ A.T - _local_effects(z, b)
    if np.any(E.std(0) == 0):
        raise ValueError("Undefined pilot kurtosis.")
    return bool(np.mean((E / E.std(0)) ** 4) - 3 < 0), bool(ok)


# Penalized quasi-likelihood with pooled least-squares residuals


def _scale(e):
    """Profile the log-cosh scale at each location by Newton iteration."""
    s = 0.65 * np.sqrt(np.mean(e * e, 0))
    for _ in range(50):
        z = e / s
        t = np.tanh(z)
        h = (z * t).mean(0)
        d = (h - 1) / (h + (z * z * (1 - t * t)).mean(0))
        s = s * np.exp(d)
        if abs(d).max() < 1e-10:
            break
    return s


def _prox(z, th, mu):
    """Proximal map of weighted L1 plus the row-wise log barrier."""
    u = np.maximum(abs(z) - th, 0)
    k = np.arange(1, z.shape[1] + 1)
    d = np.sort(u, 1)[:, ::-1].cumsum(1) - 1
    t = ((d + np.sqrt(d * d + 4 * k * mu)) / (2 * k)).max(1)
    return np.sign(z) * np.maximum(0, u - t[:, None])


def _newton_step(A, active, out, v, k, u, C, hp, s, n, sign, mu, room, rhs):
    """Apply the profiled Hessian without constructing a dense matrix."""

    def mv(d):
        da = np.zeros_like(A)
        da[active] = d
        de = out(-v @ da.T)
        ds = (k * de).sum(0) / (k * u).sum(0)
        dg = C @ da.T @ C - out((hp * de - k * ds) / s**2).T @ v / n
        dg += sign * (mu * (sign * da).sum(1) / room**2)[:, None]
        return dg[active] + 1e-8 * d

    diag = (((hp.T @ (v * v)) / n / s[:, None] ** 2) + mu / room[:, None] ** 2)[active]
    H = LinearOperator((len(rhs),) * 2, matvec=mv, dtype=float)
    pre = LinearOperator(H.shape, matvec=lambda d: d / diag, dtype=float)
    return cg(H, rhs, M=pre, rtol=1e-4, atol=1e-10, maxiter=100)[0]


def _refine(A, off, penalties, mu, out, scale, v, sub, gap, tol):
    """Polish a stalled solution by Newton steps on the active coefficients."""
    n, p = v.shape
    best = A.copy()
    bestgap = gap(A)
    if bestgap > 0.05:
        return best
    for _ in range(18):
        if bestgap < tol:
            break
        B = np.eye(p) - A
        C = np.linalg.inv(B).T
        e = out(v @ B.T)
        s = scale(e)
        u = e / s
        h = u**3 if sub else np.tanh(u)
        hp = 3 * u**2 if sub else 1 - h * h
        k = h + u * hp
        g = C - out(h / s).T @ v / n
        room = 1 - abs(A).sum(1)
        threshold = penalties + mu / room[:, None]
        active = off & ((A != 0) | (abs(g) > threshold))
        sign = np.where(A != 0, np.sign(A), -np.sign(g)) * active
        rhs = -(g + threshold * sign)[active]
        if not rhs.size:
            break

        dx = _newton_step(A, active, out, v, k, u, C, hp, s, n, sign, mu, room, rhs)
        if not np.isfinite(dx).all():
            break
        trial = A.copy()
        trial[active] += dx
        trial[sign * trial <= 0] = 0
        if abs(trial).sum(1).max() >= 1:
            break
        A = trial
        err = gap(A)
        if err < bestgap:
            bestgap = err
            best = A.copy()
    return best


def _fit(Y, X, initial, strength, sub, history, common=True, limit=80000, tol=3e-5):
    """Fit on the supplied support, with a log barrier in both stages."""
    n, p = Y.shape
    v = Y / Y.std()
    out = _projection(X, common)
    e0 = out(v)
    if np.any(np.linalg.norm(e0, axis=0) < 1e-12):
        raise ValueError("Each location needs positive residual variance.")
    s0 = _scale(e0)
    scale = (lambda e: (e**4).mean(0) ** 0.25) if sub else _scale
    mu = 1 / np.sqrt(n)
    off = initial != 0
    penalties = np.zeros_like(initial)
    # Zero pilot entries are excluded from the optimization altogether.
    penalties[off] = strength
    # Split A into nonnegative parts U and V and optimize log scales.
    m = int(off.sum())
    row = np.nonzero(off)[0]
    sc, weights = (s0 / np.sqrt(np.mean(s0**2)))[row], penalties[off]

    def objective(z):
        U, V, t = z[:m] * sc, z[m : 2 * m] * sc, z[2 * m :]
        B, T = np.eye(p), np.zeros((p, p))
        B[off] -= U - V
        T[off] = U + V
        room = 1 - T.sum(1)
        sign, logdet = _slogdet(B)
        if room.min() <= 0 or sign <= 0:
            return 1e10, np.zeros_like(z)
        s = np.exp(t)
        w = out(v @ B.T) / s
        a = abs(w)
        G, h = (w**4 / 4, w**3) if sub else (a + np.log1p(np.exp(-2 * a)), np.tanh(w))
        f = -logdet + t.sum() + G.sum() / n + weights @ (U + V) - mu * np.log(room).sum()
        g = (np.linalg.inv(B).T - out(h / s).T @ v / n)[off]
        q = weights + (mu / room)[row]
        return f, np.concatenate([(g + q) * sc, (q - g) * sc, 1 - (w * h).mean(0)])

    def gap(A):
        """Measure stationarity after profiling the scales, including zero entries."""
        B = np.eye(p) - A
        e = out(v @ B.T)
        s = scale(e)
        g = np.linalg.inv(B).T - out(((e / s) ** 3 if sub else np.tanh(e / s)) / s).T @ v / n
        g[~off] = 0
        return abs(A - _prox(A - g, penalties, mu)).max()

    A, it, ok, ftol = np.zeros_like(initial), 0, False, 1e-11
    bounds = [(0, None)] * (2 * m) + [(None, None)] * p
    # Tighten the objective tolerance until the stationarity check passes.
    for _ in range(40):
        a = A[off] / sc
        z = np.concatenate(
            [np.maximum(a, 0), np.maximum(-a, 0), np.log(scale(out(v @ (np.eye(p) - A).T)))]
        )
        r = minimize(
            objective,
            z,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={
                "maxiter": limit - it,
                "maxfun": 3 * limit,
                "maxcor": history,
                "maxls": 20 if history == 30 else 80,
                "ftol": ftol,
                "gtol": 1e-6,
            },
        )
        it += r.nit
        A = np.zeros((p, p))
        A[off] = (r.x[:m] - r.x[m : 2 * m]) * sc
        ok = bool(gap(A) < tol)
        if ok or it >= limit:
            break
        ftol = max(ftol * 0.03, 1e-16)
    if not ok:
        A = _refine(A, off, penalties, mu, out, scale, v, sub, gap, tol)
        ok = bool(gap(A) < tol)
    b, alpha = _slopes(Y, X, A, common)
    return A, b, alpha, ok


def _solve(Y, X, initial, strength, sub, common=True):
    """Retry with different L-BFGS memory sizes if stationarity fails."""
    for history in (30, 12, 45, 7):
        result = _fit(Y, X, initial, strength, sub, history, common)
        if result[-1]:
            break
    return result
