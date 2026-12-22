"""CASSPAR: Causal Structure Search for the Spatial Autoregressive Model (version 1.1).

Model, for every sample n:

    y = A y + X beta + alpha + e,    A = rho W,

where y has one element per location, X holds the covariates of all
locations, the disturbances e_i are mutually independent and non-Gaussian,
and A has a zero diagonal with sum_j |a_ij| < 1 for every row.

Estimation (see :class:`CASSPAR`):

1. Spatial structure. The disturbances e = (I - A) y - [x_i' b_i]_i are fitted by
   quasi-maximum likelihood jointly in A, the coefficients b_i of the covariates of
   each location and the scales sigma_i, with A restricted to a candidate support.
   The candidate supports are the pairs of locations within a distance d, for a few
   values of d, and the subsets of them chosen by BIC; the support is selected by
   blocked cross-validation of the held-out quasi-likelihood. The b_i are nuisance
   parameters: they are not restricted to be equal, so A does not depend on the
   covariates having the same effect at all locations.
2. Coefficients. beta and alpha are estimated by least squares of (I - A) y
   on [1, X].

rho and W are reported as rho = max_i sum_j |a_ij| and W = A / rho; any
scalar normalization gives the same A, beta and predictions.
"""

import warnings

import numpy as np
from scipy.optimize import minimize
from sklearn.utils import check_array

__all__ = ["CASSPAR", "neighbor_mask", "candidate_radii", "quasi_ml", "prune_bic", "is_sub_gaussian",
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
    """

    def __init__(self, coords=None, cv_folds=3, samples_per_candidate=12.0, max_radii=5, disturbances="auto"):
        if disturbances not in ("auto", "sub", "super"):
            raise ValueError('disturbances must be "auto", "sub" or "super".')
        self._coords = None if coords is None else np.asarray(coords, dtype=float)
        self._cv_folds = int(cv_folds)
        self._samples_per_candidate = float(samples_per_candidate)
        self._max_radii = int(max_radii)
        self._disturbances = disturbances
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
        # Centering at every location absorbs location-specific intercepts; the scaling is only numerical.
        scale = Y.std()
        if not scale > 0:
            raise ValueError("Y is constant.")
        Xc = X - X.mean(axis=0)
        sx = Xc.std(axis=(0, 1))
        sel = select_support((Y - Y.mean(axis=0)) / scale, Xc / np.where(sx > 0, sx, 1.0), self._coords,
                             cv_folds=self._cv_folds, samples_per_candidate=self._samples_per_candidate,
                             max_radii=self._max_radii,
                             sub_gaussian=None if self._disturbances == "auto" else self._disturbances == "sub")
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


def quasi_ml(Y, X, support, A_init=None, sub_gaussian=False, maxiter=2000):
    """Joint quasi-ML of y_i = sum_j a_ij y_j + x_i' b_i + e_i, with A restricted to ``support`` and |a_ij| <= 1.

    Y (N, P) and X (N, P, K) must be centered at every location. The density of
    e_i / sigma_i is taken proportional to exp(-u^4 / 4) (sub-Gaussian) or
    1 / cosh(u) (super-Gaussian). Returns ``(A, b, sigma, nll)``: b has shape (P, K) and
    nll is the negative quasi-log-likelihood per sample (constant omitted).
    """
    N, P, K = X.shape
    idx = np.where(support & ~np.eye(P, dtype=bool))
    na, nb = len(idx[0]), P * K
    A0 = np.zeros((P, P))
    if A_init is not None:
        A0[idx] = np.clip(A_init[idx], -1.0, 1.0)

    def f(theta):
        A = np.zeros((P, P))
        A[idx] = theta[:na]
        s = theta[na + nb:]
        sig = np.exp(s)
        B = np.eye(P) - A
        sign, logdet = np.linalg.slogdet(B)
        if sign <= 0:
            return 1e10, np.zeros_like(theta)
        U = (Y - Y @ A.T - _local_effects(X, theta[na:na + nb].reshape(P, K))) / sig
        G, dG = _G(U, sub_gaussian)
        D = dG / sig / N
        gA = np.linalg.inv(B).T - D.T @ Y
        gb = -np.einsum("npk,np->pk", X, D)
        return -logdet + s.sum() + G.mean(0).sum(), np.concatenate([gA[idx], gb.ravel(), 1.0 - (dG * U).mean(0)])

    # b and sigma are started from least squares given the initial A
    E0 = Y - Y @ A0.T
    b0 = np.stack([np.linalg.lstsq(X[:, i], E0[:, i], rcond=None)[0] for i in range(P)])
    E0 = E0 - _local_effects(X, b0)
    s0 = np.log(E0.std(0) + 1e-12)
    if np.any(A0):  # restart from an earlier fit: minimize without the box in whitened coordinates (faster)
        fit = _whitened_fit(f, idx, A0, b0, s0, Y, X, maxiter)
        if np.abs(fit[0]).max() < 1:
            return fit
    theta0 = np.concatenate([A0[idx], b0.ravel(), s0])
    res = minimize(f, theta0, jac=True, method="L-BFGS-B",
                   bounds=[(-1.0, 1.0)] * na + [(None, None)] * (nb + P), options=dict(maxiter=maxiter))
    A = np.zeros((P, P))
    A[idx] = res.x[:na]
    return A, res.x[na:na + nb].reshape(P, K), np.exp(res.x[na + nb:]), float(res.fun)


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
    theta0 = np.concatenate([A0[idx], b0.ravel(), s0])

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

    res = minimize(g, np.r_[np.zeros(n), s0], jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxcor=20))
    theta = to_theta(res.x)
    A = np.zeros((P, P))
    A[idx] = theta[:na]
    return A, theta[na:n].reshape(P, K), np.exp(theta[n:]), float(res.fun)


def is_sub_gaussian(Y, X, support):
    """Sign of the excess kurtosis of the disturbances: True if it is negative on average over the locations.

    The disturbances are estimated by :func:`quasi_ml` with G = log cosh on ``support``.
    This is a practical rule; the consistency proof takes the sign as known.
    """
    A, b, _, _ = quasi_ml(Y, X, support, None, sub_gaussian=False)
    E = Y - Y @ A.T - _local_effects(X, b)
    return bool(np.mean((E / E.std(0)) ** 4) - 3 < 0)


def prune_bic(A0, Y, X, sub_gaussian=False, n_thresholds=15, n_refine=12):
    """Subset of the support of A0 chosen by BIC along a threshold path.

    For thresholds at quantiles of |a_ij| (and refined around the best one),
    the elements above the threshold are refitted by :func:`quasi_ml` and the
    support minimizing 2 N nll + k log N (k: number of elements) is returned
    together with its fit.
    """
    N, P = Y.shape
    S0 = (A0 != 0) & ~np.eye(P, dtype=bool)
    vals = np.abs(A0[S0])
    if len(vals) == 0:
        return A0
    fits = {}

    def evaluate(t, A_prev):
        S = S0 & (np.abs(A0) > t)
        A, _, _, nll = quasi_ml(Y, X, S, np.where(A_prev != 0, A_prev, A0) * S, sub_gaussian, maxiter=500)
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


def _candidates(Y, X, masks, sub_gaussian):
    """Quasi-ML fit on each mask (started from A = 0) and its BIC subset."""
    P = Y.shape[1]
    out = {}
    for d, M in masks.items():
        A = quasi_ml(Y, X, M, None, sub_gaussian)[0]
        if np.abs(A).max() >= 1 - 1e-6:  # the box is reached: Assumption 3 cannot be met with these data
            A = np.zeros((P, P))
            out[(d, "all")], out[(d, "bic")] = A, A
            continue
        out[(d, "all")] = A
        out[(d, "bic")] = prune_bic(A, Y, X, sub_gaussian) if np.any(A) else A
    return out


def _heldout_nll(train, valid, A, sub_gaussian):
    """Held-out quasi-negative-log-likelihood of the support of A, with A, b and sigma fitted on ``train``."""
    A, b, sig, _ = quasi_ml(*train, A != 0, A, sub_gaussian)
    sign, logdet = np.linalg.slogdet(np.eye(len(A)) - A)
    if sign <= 0:
        return np.inf
    Y, X = valid
    G, _ = _G((Y - Y @ A.T - _local_effects(X, b)) / sig, sub_gaussian)
    return float(-logdet + np.log(sig).sum() + G.mean(0).sum())


def select_support(Y, X, coords=None, cv_folds=3, samples_per_candidate=12.0, max_radii=5, sub_gaussian=None):
    """Estimate A from the centered Y and X, choosing the support by blocked cross-validation.

    Candidate supports: for each distance d of :func:`candidate_radii` (all pairs
    if ``coords`` is None), all pairs within d and the subset of them chosen by
    :func:`prune_bic`. Each candidate is fitted to all blocks but one and scored by
    the quasi-negative-log-likelihood of the held-out block. If ``sub_gaussian`` is
    None, the function G is chosen once by :func:`is_sub_gaussian` with the smallest d.
    The best candidate is refitted to all samples. Returns a dict with ``adjacency``,
    ``radius``, ``support``, ``scores`` and ``sub_gaussian``.
    """
    N, P = Y.shape
    if coords is None:
        masks = {None: ~np.eye(P, dtype=bool)}
    else:
        radii = candidate_radii(coords, N, samples_per_candidate, max_radii)
        if len(radii) == 0:
            warnings.warn("Too few samples for the smallest distance: A is set to zero.")
            return {"adjacency": np.zeros((P, P)), "radius": None, "support": None, "scores": {},
                    "sub_gaussian": bool(sub_gaussian)}
        masks = {float(d): neighbor_mask(coords, d) for d in radii}
    sub = is_sub_gaussian(Y, X, next(iter(masks.values()))) if sub_gaussian is None else bool(sub_gaussian)
    blocks = np.array_split(np.arange(N), cv_folds)
    scores = {}
    for k in range(cv_folds):
        tr = np.concatenate([b for j, b in enumerate(blocks) if j != k])
        train, valid = (Y[tr], X[tr]), (Y[blocks[k]], X[blocks[k]])
        for c, A in _candidates(*train, masks, sub).items():
            scores.setdefault(c, []).append(_heldout_nll(train, valid, A, sub))
    scores = {c: float(np.mean(v)) for c, v in scores.items()}
    best = min(scores, key=scores.get)
    A = _candidates(Y, X, {best[0]: masks[best[0]]}, sub)[best]
    if not np.any(A):
        warnings.warn("The estimate of A is zero (the fit reached |a_ij| = 1 or no pair was selected).")
    return {"adjacency": A, "radius": best[0], "support": best[1], "scores": scores, "sub_gaussian": sub}
