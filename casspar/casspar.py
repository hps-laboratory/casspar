"""CASSPAR: Causal Structure Search for the Spatial Autoregressive Model (version 1.4.2).

Model, for every sample n:

    y = A y + X beta + alpha + e,    A = rho W,

where y has one element per location, X holds the covariates of all
locations, the disturbances e_i are mutually independent and non-Gaussian,
and A has a zero diagonal with sum_j |a_ij| < 1 for every row.

Estimation (see :class:`CASSPAR`):

1. Spatial structure. The disturbances e = (I - A) y - [x_i' b_i]_i are fitted by
   quasi-maximum likelihood jointly in A, the coefficients b_i of the covariates
   and the scales sigma_i, with A restricted to a candidate support.
   The candidate supports are (i) the pairs of locations within a distance d, for a few
   values of d, and sparse subsets of them, and (ii) supports without a
   distance limit from the adaptive Lasso, alone and joined with the nearest neighbors.
   The support is selected by blocked cross-validation of the held-out quasi-likelihood,
   and the selected one is fitted with a weak logarithmic barrier that keeps
   sum_j |a_ij| < 1 in every row. The same score decides
   whether the b_i are common to all locations (more accurate if the covariates have
   the same effect everywhere) or free (A does not depend on that assumption).
2. Coefficients. beta and alpha are estimated by least squares of (I - A) y
   on [1, X].

rho and W are reported as rho = max_i sum_j |a_ij| and W = A / rho; any
scalar normalization gives the same A, beta and predictions.
"""

import warnings

import numpy as np
from scipy.optimize import minimize
from sklearn.utils import check_array

__all__ = ["CASSPAR", "neighbor_mask", "candidate_radii", "quasi_ml", "is_sub_gaussian", "adaptive_support",
           "lasso_supports", "select_support", "barrier_ml"]


class CASSPAR:
    """Causal Structure Search for the Spatial Autoregressive Model.

    Parameters
    ----------
    coords : array-like, shape (n_locations, n_dims), optional
        Coordinates of the locations, used for the candidate supports that consist of
        the pairs within a distance d. Without them, these are replaced by all pairs.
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
    covariate_effects : {"auto", "common", "local"}, optional (default="auto")
        Coefficients of the covariates while A is estimated: common to all locations,
        or free at each location (``"local"``, version 1.1). ``"auto"`` fits both and keeps
        the one with the smaller cross-validation score. ``"common"`` is sensitive to small
        differences among the locations when the covariates explain most of the variance.
    long_range : bool, optional (default=True)
        Also try the supports of :func:`lasso_supports`, which have no distance limit. With
        ``False``, only pairs within a distance d are possible (as in version 1.3).
    barrier : float, optional (default=1.0)
        The final fit on the selected support minimizes the negative quasi-log-likelihood per sample minus
        (barrier / n_samples) sum_i log(1 - sum_j |a_ij|) (:func:`barrier_ml`). With 0, this step
        is omitted (version 1.4.1).

    Attributes
    ----------
    covariate_effects_ : str
        The choice used, ``"common"`` or ``"local"``. If it is ``"local"``, ``coef_`` is only
        an average over the locations.
    effects_scores_ : dict
        Cross-validation score of each choice.
    rho_ : float
        Largest absolute row sum of A (smaller than 1 with the barrier).
    rho_unconstrained_ : float
        Largest absolute row sum of the estimate on the same support without the barrier. A value of 1 or
        more (reported by a warning) contradicts the assumptions, e.g. because the disturbances of
        different locations are correlated. The barrier hides this in ``rho_``, so report both.
    """

    def __init__(self, coords=None, cv_folds=3, samples_per_candidate=12.0, max_radii=5, disturbances="auto",
                 covariate_effects="auto", long_range=True, barrier=1.0):
        if covariate_effects not in ("auto", "common", "local"):
            raise ValueError('covariate_effects must be "auto", "common" or "local".')
        if disturbances not in ("auto", "sub", "super"):
            raise ValueError('disturbances must be "auto", "sub" or "super".')
        if not (np.isfinite(barrier) and barrier >= 0):
            raise ValueError("barrier must be a nonnegative number.")
        self._coords = None if coords is None else np.asarray(coords, dtype=float)
        self._cv_folds = int(cv_folds)
        self._samples_per_candidate = float(samples_per_candidate)
        self._max_radii = int(max_radii)
        self._disturbances = disturbances
        self._covariate_effects = covariate_effects
        self._long_range = bool(long_range)
        self._barrier = float(barrier)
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
        self.rho_unconstrained_ = float(np.abs(A).sum(axis=1).max())
        if self._barrier > 0 and A.any():
            A = barrier_ml(Yc, Xc, A, sel["sub_gaussian"], self.covariate_effects_ == "common", self._barrier)
        coef, intercept = _coefficients(Y, X, A)
        self._A, self._coef, self._intercept, self._selection = A, coef, intercept, sel
        if self.rho_unconstrained_ >= 1:
            warnings.warn("Without the barrier, the largest absolute row sum of A is "
                          f"{self.rho_unconstrained_:.2f} >= 1: the assumptions may not hold "
                          "(e.g. spatially correlated disturbances), so A should be interpreted with care.")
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
        """Selected distance d (None if a Lasso support was selected, or without coordinates)."""
        return None if self._selection is None else self._selection["radius"]

    @property
    def support_type_(self):
        """Selected type of support: ``"all"`` pairs within d, their ``"sparse"`` subset, ``"lasso"`` or
        ``"lasso+near"`` (joined with the nearest neighbors)."""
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


def _effects(X, b):
    """x_i' b_i for b of length K (common to all locations) or P * K."""
    P, K = X.shape[1:]
    return X @ b if len(b) == K and P > 1 else _local_effects(X, b.reshape(P, K))


def _by_location(b, P, K):
    return np.tile(b, (P, 1)) if len(b) == K else b.reshape(P, K)


_REJECTED = 1e10  # value of the objective at inadmissible trial steps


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
        sign, logdet = np.linalg.slogdet(B)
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

    Keys: ``(d, "all")`` for the pairs within d and ``(d, "sparse")`` for the subset that
    :func:`adaptive_support` keeps of them; ``(c, "lasso")`` and ``(c, "lasso+near")`` for the
    Lasso support with multiplier c, alone and joined with the nearest neighbors ``near``.
    """
    def fit(S):
        return quasi_ml(Y, X, S, None, sub_gaussian, common=common)[0]

    out = {}
    for d, M in masks.items():
        if only is None or only in ((d, "all"), (d, "sparse")):
            A = fit(M)
            if only != (d, "sparse"):
                out[(d, "all")] = A
            if only != (d, "all"):
                out[(d, "sparse")] = fit(adaptive_support(Y, X, A, sub_gaussian, common))
    if multipliers and (only is None or "lasso" in only[1]):
        for c, S in lasso_supports(Y, X, multipliers, sub_gaussian, common).items():
            for key, T in (((c, "lasso"), S), ((c, "lasso+near"), None if near is None else S | near)):
                if T is not None and (only is None or only == key):
                    out[key] = fit(T)
    return out


def _residual_maker(X, common):
    """Function that removes the least-squares fit on the covariates from an (N, P) array."""
    if common:
        Q = np.linalg.qr(X.reshape(-1, X.shape[2]))[0]
        return lambda E: E - (Q @ (Q.T @ E.ravel())).reshape(E.shape)
    Q = np.linalg.qr(X.transpose(1, 0, 2))[0]  # (P, N, K)
    return lambda E: E - np.einsum("pnk,pk->np", Q, np.einsum("pnk,np->pk", Q, E))


def _penalized_ml(Y, residual, A0, s0, weights, sub_gaussian, maxiter=500, mu=0.0):
    """Minimize the negative quasi-log-likelihood plus sum w_ij |a_ij| over the pairs with a finite weight.

    With mu > 0, the barrier -mu sum_i log(1 - sum_j |a_ij|) is added (A0 must satisfy the constraint).

    The coefficients of the covariates are eliminated by least squares. Starts from A0 and the
    logarithms s0 of the scales, and returns both estimates.
    """
    N, P = Y.shape
    idx = np.where(np.isfinite(weights))
    m, w = len(idx[0]), weights[idx]
    row = idx[0]

    def f(z):  # A = U - V with U, V >= 0
        A = np.zeros((P, P))
        A[idx] = z[:m] - z[m:2 * m]
        B = np.eye(P) - A
        with np.errstate(all="ignore"):
            sign, logdet = np.linalg.slogdet(B)
            sig = np.exp(z[2 * m:])
            R = residual(Y @ B.T) / sig
            G, dG = _G(R, sub_gaussian)
            val = -logdet + z[2 * m:].sum() + G.mean(0).sum() + w @ (z[:m] + z[m:2 * m])
            q = w
            if mu > 0:
                room = 1.0 - np.bincount(row, z[:m] + z[m:2 * m], minlength=P)
                if room.min() <= 0:
                    return _REJECTED, np.zeros_like(z)
                val -= mu * np.log(room).sum()
                q = w + mu / room[row]
            if sign <= 0 or not np.isfinite(val):
                return _REJECTED, np.zeros_like(z)
            g = (np.linalg.inv(B).T - residual(dG / sig).T @ Y / N)[idx]
        return val, np.concatenate([g + q, q - g, 1.0 - (dG * R).mean(0)])

    a = A0[idx]
    res = _minimize(f, np.concatenate([np.maximum(a, 0), np.maximum(-a, 0), s0]),
                    bounds=[(0.0, 1.0)] * (2 * m) + [(None, None)] * P,
                    options=dict(maxiter=maxiter, maxcor=20, ftol=1e-10))
    A = np.zeros((P, P))
    A[idx] = res.x[:m] - res.x[m:2 * m]
    return np.where(np.abs(A) > 1e-6, A, 0.0), res.x[2 * m:]


def barrier_ml(Y, X, A, sub_gaussian=False, common=True, barrier=1.0):
    """Refit the nonzero elements of A with sum_j |a_ij| < 1 kept by a logarithmic barrier (proposed by R. Tanaka).

    Minimizes the negative quasi-log-likelihood per sample minus (barrier / N) sum_i log(1 - sum_j |a_ij|).
    The barrier has the total weight of a few samples, so it is negligible for large N if the true row sums
    are smaller than 1. Starts from A, with the rows whose absolute sum exceeds 0.95 scaled to 0.95, and restarts
    L-BFGS-B until the estimate no longer changes, because a single run can stop early near the barrier.
    Y and X must be centered at every location. Returns the new estimate of A.
    """
    N, P = Y.shape
    residual = _residual_maker(X, common)
    weights = np.where(A != 0, 0.0, np.inf)
    A = A * np.minimum(1.0, 0.95 / np.maximum(np.abs(A).sum(axis=1, keepdims=True), 1e-12))
    s = np.log(residual(Y - Y @ A.T).std(0) + 1e-12)
    for _ in range(100):
        previous = A
        A, s = _penalized_ml(Y, residual, A, s, weights, sub_gaussian, maxiter=5000, mu=barrier / N)
        if np.abs(A - previous).max() < 1e-4:
            return A
    warnings.warn("The fit with the barrier did not converge.")
    return A


def adaptive_support(Y, X, A, sub_gaussian=False, common=True, log_scales=None):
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
    return _penalized_ml(Y, residual, A, s0, weights, sub_gaussian)[0] != 0


def lasso_supports(Y, X, multipliers=(4.0, 2.0, 1.0, 0.5), sub_gaussian=False, common=True):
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
        A, s = _penalized_ml(Y, residual, A, s, off * c * np.sqrt(np.log(P) / N), sub_gaussian)
        out[c] = adaptive_support(Y, X, A, sub_gaussian, common, s)
    return out


def _heldout_nll(train, valid, A, sub_gaussian, common=True):
    """Held-out quasi-negative-log-likelihood of the support of A, with A, b and sigma fitted on ``train``."""
    A, b, sig, _ = quasi_ml(*train, A != 0, A, sub_gaussian, common=common)
    with np.errstate(all="ignore"):  # Accelerate (macOS) sets floating-point flags even for regular matrices
        sign, logdet = np.linalg.slogdet(np.eye(len(A)) - A)
    if sign <= 0:
        return np.inf
    Y, X = valid
    G, _ = _G((Y - Y @ A.T - _local_effects(X, b)) / sig, sub_gaussian)
    return float(-logdet + np.log(sig).sum() + G.mean(0).sum())


def select_support(Y, X, coords=None, cv_folds=3, samples_per_candidate=12.0, max_radii=5, sub_gaussian=None,
                   common=True, long_range=True):
    """Estimate A from the centered Y and X, choosing the support by blocked cross-validation.

    Candidate supports: for each distance d of :func:`candidate_radii` (all pairs
    if ``coords`` is None), all pairs within d and the subset of them kept by
    :func:`adaptive_support`; with ``long_range``, also those of :func:`lasso_supports`, alone and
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
