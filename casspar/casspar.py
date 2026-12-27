"""CASSPAR: Causal Structure Search for the Spatial Autoregressive Model (version 1.2).

Model, for every sample n:

    y = rho W y + X beta + alpha + e,

where y has one element per location, X holds the covariates of all
locations, the disturbances e_i are mutually independent and non-Gaussian,
and A = rho W has a zero diagonal with sum_j |a_ij| < 1 for every row.

Estimation (see :class:`CASSPAR`):

1. Fit all off-diagonal entries with a Lasso penalty selected by prediction
   error. For each A, pool locations to estimate beta and alpha by least squares.
2. Refit by adaptive Lasso on the nonzero entries of the first fit.
   A log barrier keeps the absolute row sums below one in both stages.

rho and W are reported as rho = max_i sum_j |a_ij| and W = A / rho; any
scalar normalization gives the same A, beta and predictions.
"""

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, cg
from sklearn.model_selection import KFold
from sklearn.utils import check_array

__all__ = ["CASSPAR"]

_GRID = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])


def _select(errors, grid=_GRID):
    """Largest penalty within one standard error of the best mean MSE."""
    means = errors.mean(axis=0)
    best = means.argmin()
    se = errors.std(axis=0, ddof=1) / np.sqrt(len(errors))
    return float(grid[means <= means[best] + se[best]].max())


class CASSPAR:
    """Causal Structure Search for the Spatial Autoregressive Model.

    Parameters
    ----------
    coords : array-like, shape (n_locations, n_dims), optional
        Coordinates for the preliminary disturbance fit only. Without them
        the preliminary fit uses all pairs. Neither Lasso stage limits distance.
    cv_folds : int, optional (default=3)
        Number of shuffled sample folds used to select the first-stage penalty.
    disturbances : {"auto", "sub", "super"}, optional (default="auto")
        Use a quartic contrast for negative excess kurtosis ("sub") or
        log cosh for positive excess kurtosis ("super"). The default estimates
        the sign separately on each training fold and on the full sample.
    random_state : int or None, optional (default=32)
        Seed for shuffling samples before cross-validation.
    lambda_grid : array-like of positive floats, optional
        First-stage candidates. Defaults to (0.25, 0.5, 1, 2, 4, 8).

    Attributes
    ----------
    lambda_ : float
        Largest candidate within one standard error of the minimum mean MSE.
    cv_scores_ : dict
        Mean validation MSE for each candidate.
    initial_adjacency_matrix_ : ndarray of shape (n_locations, n_locations)
        First-stage estimate on the full sample.
    disturbances_ : str
        Contrast selected on the full sample ("sub" or "super").
    converged_ : bool
        Whether all fits converged, including preliminary and validation fits.
    """

    def __init__(
        self, coords=None, cv_folds=3, *, disturbances="auto", random_state=32, lambda_grid=None
    ):
        if disturbances not in ("auto", "sub", "super"):
            raise ValueError("Expected auto, sub or super for disturbances.")
        grid = _GRID if lambda_grid is None else np.asarray(lambda_grid, dtype=float)
        if grid.ndim != 1 or not grid.size or not np.all(np.isfinite(grid) & (grid > 0)):
            raise ValueError("lambda_grid must be a nonempty vector of finite positive numbers.")
        self._grid = np.unique(grid)
        self._coords = coords
        self._cv_folds = cv_folds
        self._disturbances = disturbances
        self._random_state = random_state
        self._A = self._coef = self._intercept = None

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
        n, p = Y.shape
        if p < 2 or n < 4 or np.any(Y.std(0) == 0):
            raise ValueError("Need at least four samples and two nonconstant locations.")
        coords = self._coords
        if coords is not None:
            coords = check_array(coords, ensure_2d=False, dtype=float)
            if coords.ndim == 1:
                coords = coords[:, None]
            if len(coords) != p or len(np.unique(coords, axis=0)) != p:
                raise ValueError("Provide distinct coordinates for each location.")
        folds = KFold(self._cv_folds, shuffle=True, random_state=self._random_state)
        # Unit off-diagonal weights give ordinary Lasso in the first stage.
        initial = 1 - np.eye(p)
        errors = []
        converged = True
        for train, test in folds.split(Y):
            y, x = Y[train], X[train]
            if np.any(y.std(0) == 0):
                raise ValueError("Constant response in a training fold.")
            # Keep validation responses out of contrast selection.
            sub, ok = _detect(y, x, coords, self._disturbances)
            converged &= ok
            row = []
            for strength in self._grid:
                A, b, alpha, ok = _solve(y, x, initial, strength, sub)
                converged &= ok
                pred = np.linalg.solve(np.eye(p) - A, (X[test] @ b + alpha).T).T
                row.append(np.mean((Y[test] - pred) ** 2))
            errors.append(row)
        scores = np.asarray(errors)
        strength = _select(scores, self._grid)
        sub, ok = _detect(Y, X, coords, self._disturbances)
        # Refit on all samples before forming reciprocal adaptive weights.
        pilot, _, _, first = _solve(Y, X, initial, strength, sub)
        A, b, alpha, second = _solve(Y, X, pilot, np.log(n) / n, sub)
        self._A, self._coef, self._intercept = A, b, alpha
        self.initial_adjacency_matrix_ = pilot
        self.lambda_ = strength
        self.cv_scores_ = dict(zip(self._grid, scores.mean(0)))
        self.disturbances_ = "sub" if sub else "super"
        self.converged_ = bool(converged and ok and first and second)
        if not self.converged_:
            warnings.warn(
                "At least one fit did not converge. Check estimates and CV scores.",
                RuntimeWarning,
                stacklevel=2,
            )
        return self

    def predict(self, X):
        """Predict Y from X with the reduced form y = (I - A)^{-1} (X beta + alpha).

        Parameters
        ----------
        X : array-like, shape (n_samples, n_locations, n_covariates)
            Covariates in the same order as in fit.

        Returns
        -------
        ndarray of shape (n_samples, n_locations)
            Predicted responses.
        """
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


def _check_data(Y, X):
    Y = check_array(Y, dtype=float)
    X = check_array(X, dtype=float, allow_nd=True)
    if X.ndim != 3:
        raise ValueError("X must be a 3D array of shape (n_samples, n_locations, n_covariates).")
    if X.shape[:2] != Y.shape:
        raise ValueError("The first two dimensions of X must match the shape of Y.")
    return Y, X


# Disturbance selection by average excess kurtosis


def _neighbor_mask(coords, radius):
    """Pairs (i, j), i != j, with ||coords_i - coords_j|| <= radius."""
    coords = np.asarray(coords, dtype=float)
    if coords.ndim == 1:
        coords = coords[:, np.newaxis]
    D = np.linalg.norm(coords[:, np.newaxis] - coords[np.newaxis], axis=2)
    return (D > 0) & (D <= radius * (1 + 1e-9))


def _G(U, sub_gaussian):
    """-log density (up to a constant) and its derivative."""
    if sub_gaussian:
        U2 = U * U
        return 0.25 * U2 * U2, U2 * U
    return np.logaddexp(U, -U), np.tanh(U)


def _local_effects(X, b):
    """x_i' b_i for every sample and location."""
    return np.einsum("npk,pk->np", X, b)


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
        sign, logdet = np.linalg.slogdet(B)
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
        support = _neighbor_mask(coords, radius)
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


def _fit(Y, X, initial, strength, sub, history, limit=80000, tol=3e-5):
    """Use reciprocal initial magnitudes as weights and freeze initial zeros."""
    n, p = Y.shape
    v = Y / Y.std()
    D = np.column_stack([np.ones(n * p), X.reshape(n * p, -1)])
    rank = np.linalg.matrix_rank(D)
    if rank < D.shape[1]:
        Q = np.linalg.svd(D, full_matrices=False)[0][:, :rank]
    else:
        Q = np.linalg.qr(D)[0]

    def out(e):
        """Remove the pooled intercept and covariate effects."""
        return e - (Q @ (Q.T @ e.ravel())).reshape(e.shape)

    e0 = out(v)
    if np.any(np.linalg.norm(e0, axis=0) < 1e-12):
        raise ValueError("Each location needs positive residual variance.")
    s0 = _scale(e0)
    scale = (lambda e: (e**4).mean(0) ** 0.25) if sub else _scale
    mu = 1 / np.sqrt(n)
    off = initial != 0
    penalties = np.zeros_like(initial)
    # Zero pilot entries are excluded from the optimization altogether.
    penalties[off] = strength / abs(initial[off])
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
        sign, logdet = np.linalg.slogdet(B)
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
    b = np.linalg.lstsq(D, (Y - Y @ A.T).ravel(), rcond=None)[0]

    return A, b[1:], b[0], ok


def _solve(Y, X, initial, strength, sub):
    """Retry with different L-BFGS memory sizes if stationarity fails."""
    for history in (30, 12, 45, 7):
        result = _fit(Y, X, initial, strength, sub, history)
        if result[-1]:
            break
    return result
