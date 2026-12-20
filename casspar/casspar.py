"""CASSPAR: Causal Structure Search for the Spatial Autoregressive Model (version 1.0).

Model, for every sample n:

    y = A y + X beta + alpha + e,    A = rho W,

where y has one element per location, X holds the covariates of all
locations, the disturbances e_i are mutually independent and non-Gaussian,
and A has a zero diagonal with sum_j |a_ij| < 1 for every row.

Estimation (see :class:`CASSPAR`):

1. Residualization. y is regressed on the covariates of all locations by
   least squares; the residual estimates r = (I - A)^{-1} e.
2. Spatial structure. r = A r + e is fitted by quasi-maximum likelihood, with
   A restricted to a candidate support. The candidate supports are the pairs
   of locations within a distance d, for a few values of d, and the subsets
   of them chosen by BIC; the support is selected by blocked cross-validation
   of the held-out quasi-likelihood.
3. Coefficients. beta and alpha are estimated by least squares of (I - A) y
   on [1, X].

rho and W are reported as rho = max_i sum_j |a_ij| and W = A / rho; any
scalar normalization gives the same A, beta and predictions.
"""

import warnings

import numpy as np
from scipy.optimize import minimize
from sklearn.utils import check_array

__all__ = ["CASSPAR", "residualize", "neighbor_mask", "candidate_radii", "quasi_ml", "prune_bic",
           "select_support"]


class CASSPAR:
    """Causal Structure Search for the Spatial Autoregressive Model.

    Parameters
    ----------
    coords : array-like, shape (n_locations, n_dims), optional
        Coordinates of the locations. If given, the candidate supports are the
        pairs within a distance d (locality constraint) with d chosen by
        cross-validation; otherwise, all pairs are candidates.
    cv_folds : int, optional (default=3)
        Number of contiguous blocks of samples in the cross-validation.
    samples_per_candidate : float, optional (default=50)
        A distance d is tried only if the mean number of candidates per
        location is at most ``n_samples / samples_per_candidate``.
    max_radii : int, optional (default=5)
        Maximum number of distances tried.
    """

    def __init__(self, coords=None, cv_folds=3, samples_per_candidate=50.0, max_radii=5):
        self._coords = None if coords is None else np.asarray(coords, dtype=float)
        self._cv_folds = int(cv_folds)
        self._samples_per_candidate = float(samples_per_candidate)
        self._max_radii = int(max_radii)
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
        R = residualize(Y, X)
        sel = select_support(R, self._coords, cv_folds=self._cv_folds,
                             samples_per_candidate=self._samples_per_candidate, max_radii=self._max_radii)
        A = sel["adjacency"]
        coef, intercept = _coefficients(Y, X, A)
        self._A, self._coef, self._intercept, self._selection = A, coef, intercept, sel
        return self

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
        """Selected distance d (None without coordinates, or if no distance was feasible)."""
        return None if self._selection is None else self._selection["radius"]

    @property
    def support_type_(self):
        """``"all"`` if all candidate pairs within d were kept, ``"bic"`` if the BIC subset was selected."""
        return None if self._selection is None else self._selection["support"]

    @property
    def cv_scores_(self):
        """Mean held-out quasi-negative-log-likelihood per candidate support ``(d, type)``."""
        return None if self._selection is None else self._selection["scores"]


def _check_data(Y, X):
    Y = check_array(Y)
    X = check_array(X, allow_nd=True)
    if X.ndim != 3:
        raise ValueError("X must be a 3D array of shape (n_samples, n_locations, n_covariates).")
    if X.shape[:2] != Y.shape:
        raise ValueError("The first two dimensions of X must match the shape of Y.")
    return Y, X


def residualize(Y, X):
    """Residual of the least-squares regression of each y_i on the covariates of all locations.

    From the reduced form y = (I - A)^{-1} (X beta + alpha + e), the residual
    estimates r = (I - A)^{-1} e. Needs n_samples > n_locations * n_covariates + 1.
    """
    N = Y.shape[0]
    Xi = X.reshape(N, -1)
    Xi = Xi - Xi.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    if N <= Xi.shape[1] + 1:
        raise ValueError(f"The residualization needs n_samples > n_locations * n_covariates + 1 "
                         f"({N} <= {Xi.shape[1] + 1}).")
    return Yc - Xi @ np.linalg.lstsq(Xi, Yc, rcond=None)[0]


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


def candidate_radii(coords, n_samples, samples_per_candidate=50.0, max_radii=5):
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


def quasi_ml(R, support, A_init=None, sub_gaussian=False, maxiter=2000):
    """Quasi-ML of r = A r + e with A restricted to ``support`` and to |a_ij| <= 1.

    The density of e_i / sigma_i is taken proportional to exp(-u^4 / 4)
    (sub-Gaussian) or 1 / cosh(u) (super-Gaussian). Returns ``(A, nll, sigma)``,
    nll being the negative quasi-log-likelihood per sample (constant omitted).
    """
    N, P = R.shape
    idx = np.where(support & ~np.eye(P, dtype=bool))
    na = len(idx[0])
    A_init = np.zeros((P, P)) if A_init is None else A_init

    def f(theta):
        A = np.zeros((P, P))
        A[idx] = theta[:na]
        s = theta[na:]
        sig = np.exp(s)
        B = np.eye(P) - A
        sign, logdet = np.linalg.slogdet(B)
        if sign <= 0:
            return 1e10, np.zeros_like(theta)
        U = (R - R @ A.T) / sig
        G, dG = _G(U, sub_gaussian)
        gA = np.linalg.inv(B).T - ((dG / sig).T @ R) / N
        return -logdet + s.sum() + G.mean(0).sum(), np.concatenate([gA[idx], 1.0 - (dG * U).mean(0)])

    E0 = R - R @ A_init.T
    theta0 = np.concatenate([np.clip(A_init[idx], -1.0, 1.0), np.log(E0.std(0) + 1e-12)])
    res = minimize(f, theta0, jac=True, method="L-BFGS-B", bounds=[(-1.0, 1.0)] * na + [(None, None)] * P,
                   options=dict(maxiter=maxiter))
    A = np.zeros((P, P))
    A[idx] = res.x[:na]
    return A, float(res.fun), np.exp(res.x[na:])


def prune_bic(A0, R, sub_gaussian=False, n_thresholds=15, n_refine=12):
    """Subset of the support of A0 chosen by BIC along a threshold path.

    For thresholds at quantiles of |a_ij| (and refined around the best one),
    the elements above the threshold are refitted by :func:`quasi_ml` and the
    support minimizing 2 N nll + k log N (k: number of elements) is returned
    together with its fit.
    """
    N, P = R.shape
    S0 = (A0 != 0) & ~np.eye(P, dtype=bool)
    vals = np.abs(A0[S0])
    if len(vals) == 0:
        return A0
    fits = {}

    def evaluate(t, A_prev):
        S = S0 & (np.abs(A0) > t)
        A, nll, _ = quasi_ml(R, S, np.where(A_prev != 0, A_prev, A0) * S, sub_gaussian, maxiter=500)
        ok = np.abs(A).max() < 1 - 1e-6 if S.any() else True
        fits[t] = (2 * N * nll + S.sum() * np.log(N) if ok else np.inf, A)
        return A

    coarse = np.unique(np.r_[0.0, np.quantile(vals, np.linspace(0, 1, n_thresholds + 1)[1:-1])])[::-1]
    A_prev = np.zeros_like(A0)
    for t in coarse:
        A_prev = evaluate(t, A_prev)
    j = int(np.argmin([fits[t][0] for t in coarse]))
    hi = coarse[j - 1] if j > 0 else vals.max()
    lo = coarse[j + 1] if j + 1 < len(coarse) else 0.0
    between = np.sort(vals[(vals < hi) & (vals > lo)])[::-1]
    if len(between) > 0:
        A_prev = fits[coarse[j - 1]][1] if j > 0 else np.zeros_like(A0)
        for t in between[np.unique(np.linspace(0, len(between) - 1, min(n_refine, len(between))).astype(int))]:
            t = np.nextafter(t, -np.inf)  # keeps the picked value
            if t not in fits:
                A_prev = evaluate(t, A_prev)
    return min(fits.values(), key=lambda v: v[0])[1]


def _candidates(R, masks, sub_gaussian):
    """Quasi-ML fit on each mask (started from zero) and its BIC subset."""
    P = R.shape[1]
    out = {}
    for d, M in masks.items():
        A, _, _ = quasi_ml(R, M, None, sub_gaussian)
        if np.abs(A).max() >= 1 - 1e-6:  # the box is reached: Assumption 3 cannot be met with these data
            A = np.zeros((P, P))
            out[(d, "all")], out[(d, "bic")] = A, A
            continue
        out[(d, "all")] = A
        out[(d, "bic")] = prune_bic(A, R, sub_gaussian) if np.any(A) else A
    return out


def _heldout_nll(R_train, R_valid, A, sub_gaussian):
    """Held-out quasi-negative-log-likelihood of the support of A, with A and sigma fitted on R_train."""
    P = A.shape[0]
    S = (A != 0) & ~np.eye(P, dtype=bool)
    A, _, sig = quasi_ml(R_train, S, A, sub_gaussian)
    sign, logdet = np.linalg.slogdet(np.eye(P) - A)
    if sign <= 0:
        return np.inf
    G, _ = _G((R_valid - R_valid @ A.T) / sig, sub_gaussian)
    return float(-logdet + np.log(sig).sum() + G.mean(0).sum())


def select_support(R, coords=None, cv_folds=3, samples_per_candidate=50.0, max_radii=5):
    """Estimate A from the residuals R, choosing the support by blocked cross-validation.

    Candidate supports: for each distance d of :func:`candidate_radii` (all pairs
    if ``coords`` is None), all pairs within d and the subset of them chosen by
    :func:`prune_bic`. Each candidate is fitted to all blocks but one and scored by
    the quasi-negative-log-likelihood of the held-out block; the function G of the
    quasi-likelihood is fixed by the sign of the pooled excess kurtosis of R. The
    best candidate is refitted to all samples. Returns a dict with ``adjacency``,
    ``radius``, ``support`` and ``scores``.
    """
    N, P = R.shape
    off = ~np.eye(P, dtype=bool)
    if coords is None:
        masks = {None: off}
    else:
        radii = candidate_radii(coords, N, samples_per_candidate, max_radii)
        if len(radii) == 0:
            warnings.warn("Too few samples for the smallest distance: A is set to zero.")
            return {"adjacency": np.zeros((P, P)), "radius": None, "support": None, "scores": {}}
        masks = {float(d): neighbor_mask(coords, d) for d in radii}
    sub = bool(np.mean((R / R.std(0)) ** 4) - 3 < 0)
    blocks = np.array_split(np.arange(N), cv_folds)
    scores = {}
    for k in range(cv_folds):
        tr = np.concatenate([b for j, b in enumerate(blocks) if j != k])
        for c, A in _candidates(R[tr], masks, sub).items():
            scores.setdefault(c, []).append(_heldout_nll(R[tr], R[blocks[k]], A, sub))
    scores = {c: float(np.mean(v)) for c, v in scores.items()}
    best = min(scores, key=scores.get)
    A = _candidates(R, {best[0]: masks[best[0]]}, sub)[best]
    if not np.any(A):
        warnings.warn("The estimate of A is zero (the fit reached |a_ij| = 1 or no pair was selected).")
    return {"adjacency": A, "radius": best[0], "support": best[1], "scores": scores}
