"""
Python implementation of CASSPAR (Causal Structure Search for the
Spatial Autoregressive Model).
"""

import numbers

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import FastICA
from sklearn.model_selection import KFold
from sklearn.utils import check_array, resample

from lingam.hsic import hsic_test_gamma

from ._fast_lingam import FastDirectLiNGAM


class CASSPAR:
    """Implementation of CASSPAR Algorithm

    CASSPAR estimates the spatial autoregressive (SAR) model

    .. math::

        y_t = \\rho W y_t + X_t \\beta + \\alpha + \\varepsilon_t,
        \\quad t = 1, \\dots, T,

    where the spatial weight matrix :math:`W` is unknown. It is estimated
    from the data in two steps:

    1. **Step 1**: the covariates are partialled out through the reduced form
       of the SAR model (``residualize=True``): Y is regressed on the
       covariates of *all* locations, and the residual
       :math:`r_t = (I - \\rho W)^{-1} \\varepsilon_t` satisfies
       :math:`r_t = \\rho W r_t + \\varepsilon_t` whatever the spatial
       dependence of X. :math:`\\rho W` is then estimated from the residuals by

       * ``method="dag"``: DirectLiNGAM (W is assumed to be a DAG), or
       * ``method="ica"``: ICA, where the permutation and the scaling of the
         unmixing matrix are fixed by the diagonal dominance of
         :math:`I - \\rho W` (W may be symmetric or cyclic).

       The estimate is then optionally row-standardized and divided by its
       largest singular value.
    2. **Step 2**: :math:`\\rho`, :math:`\\beta` and :math:`\\alpha` are
       estimated by two-stage least squares (2SLS) with the instruments
       :math:`[X, \\tilde{W}X, \\dots, \\tilde{W}^L X]`. By default
       (``n_splits=None``), :math:`\\tilde{W}` is the W estimated from all
       samples; the instruments are then exogenous asymptotically, which is
       sufficient for consistency. With ``n_splits >= 2`` the spatial lag
       and the instruments of each sample are built with a W estimated from
       the other folds (sample splitting), so that the instruments are
       exogenous in finite samples, at the cost of estimating W from fewer
       samples (less accurate in the numerical example of the paper).

    Use :func:`diagnose` to choose between ``method="dag"`` and
    ``method="ica"``: the paper adopts ``"dag"`` when the acyclicity index
    ``kappa`` is below 0.05 and ``"ica"`` otherwise.

    ``CASSPAR(residualize=False, n_splits=None)`` reproduces version 0.1
    (DirectLiNGAM applied to Y itself, 2SLS without sample splitting).

    Notes
    -----
    Center (or standardize) Y and X before fitting. The instruments
    are centered in the first stage of 2SLS, so with non-centered data the
    intercept absorbs the mean of the spatial lag and ``intercept_`` is biased.
    """

    def __init__(
        self,
        n_lags=10,
        method="dag",
        residualize=True,
        ridge_alpha=0.0,
        n_splits=None,
        prune_threshold="auto",
        row_standardize=True,
        spectral_norm_normalize=True,
        n_bootstrap=None,
        n_jobs=None,
        random_state=None,
    ):
        """Construct a CASSPAR model.

        Parameters
        ----------
        n_lags : int, optional (default=10)
            Maximum power ``L`` of the spatial lags of X used as instruments
            in Step 2, i.e. ``[X, WX, ..., W^L X]``.
        method : {"dag", "ica"}, optional (default="dag")
            Estimator of Step 1. ``"dag"`` uses DirectLiNGAM and assumes that W
            is a DAG. ``"ica"`` uses ICA and only assumes that
            ``I - rho W`` is strictly diagonally dominant by rows.
        residualize : bool, optional (default=True)
            Whether to partial out the covariates of all locations from Y
            before Step 1. Requires ``n_samples > n_locations * n_covariates``
            unless ``ridge_alpha > 0``.
        ridge_alpha : float, optional (default=0.0)
            Ridge penalty (per sample) of the regression used to partial out
            the covariates.
        n_splits : int or None, optional (default=None)
            Number of folds of the sample splitting in Step 2. If ``None`` or
            ``<= 1`` (default, ``V = 1`` in the paper), the W estimated from
            all samples is also used in Step 2.
        prune_threshold : float, "auto" or None, optional (default="auto")
            Only for ``method="ica"``. Elements of the estimate of ``rho W``
            whose absolute value is below the threshold are set to zero.
            ``"auto"`` uses three times the robust standard deviation (MAD) of
            the off-diagonal elements, which assumes that ``W`` is sparse.
        row_standardize : bool, optional (default=True)
            Whether to row-standardize the W estimated in Step 1.
        spectral_norm_normalize : bool, optional (default=True)
            Whether to divide the W estimated in Step 1 by its largest singular value.
        n_bootstrap : int, optional (default=None)
            Number of bootstrap samples used to estimate W in Step 1.
            If ``None`` or ``<= 1``, DirectLiNGAM is fitted once to all samples.
            Otherwise, W is the element-wise median of the bootstrap estimates.
        n_jobs : int, optional (default=None)
            Number of jobs for the bootstrap estimation of W.
            ``None`` means 1 and ``-1`` means using all processors.
        random_state : int, optional (default=None)
            ``random_state`` is the seed used by the random number generator.
        """
        if not isinstance(n_lags, (numbers.Integral, np.integer)) or n_lags < 0:
            raise ValueError("n_lags must be a non-negative integer.")
        if n_bootstrap is not None and not isinstance(n_bootstrap, (numbers.Integral, np.integer)):
            raise ValueError("n_bootstrap must be None or an integer.")
        if method not in ("dag", "ica"):
            raise ValueError("method must be 'dag' or 'ica'.")
        if n_splits is not None and not isinstance(n_splits, (numbers.Integral, np.integer)):
            raise ValueError("n_splits must be None or an integer.")

        self._n_lags = n_lags
        self._method = method
        self._residualize = residualize
        self._ridge_alpha = ridge_alpha
        self._n_splits = n_splits
        self._prune_threshold = prune_threshold
        self._row_standardize = row_standardize
        self._spectral_norm_normalize = spectral_norm_normalize
        self._n_bootstrap = n_bootstrap
        self._n_jobs = n_jobs
        self._random_state = random_state

        self._causal_order = None
        self._adjacency_matrix = None
        self._spatial_weight_matrix = None
        self._bootstrap_adjacency_matrices = None
        self._rho = None
        self._coef = None
        self._intercept = None

    def fit(self, Y, X):
        """Fit the model to Y and X.

        Parameters
        ----------
        Y : array-like, shape (n_samples, n_locations)
            Target variable, where ``n_samples`` is the number of samples
            (e.g. time points) and ``n_locations`` is the number of locations.
        X : array-like, shape (n_samples, n_locations, n_covariates)
            Covariates, where ``n_covariates`` is the number of covariates.

        Returns
        -------
        self : object
            Returns the instance itself.
        """
        Y, X = self._check_data(Y, X)

        # Step 1: estimate rho W from all samples
        causal_order, adjacency_matrix, bootstrap_adjacency_matrices = self._estimate_adjacency(Y, X)
        W = self._normalize(adjacency_matrix)

        # Step 2: estimate rho, beta and alpha by 2SLS (with sample splitting)
        if self._n_splits is None or self._n_splits <= 1:
            coef, rho, intercept = _two_stage_least_squares(Y, X, W, n_lags=self._n_lags)
        else:
            folds, W_folds = [], []
            splitter = KFold(n_splits=self._n_splits, shuffle=True, random_state=self._random_state)
            for train_idx, test_idx in splitter.split(Y):
                _, A_fold, _ = self._estimate_adjacency(Y[train_idx], X[train_idx])
                folds.append(test_idx)
                W_folds.append(self._normalize(A_fold))
            coef, rho, intercept = _two_stage_least_squares(
                Y, X, W_folds, n_lags=self._n_lags, folds=folds
            )

        # Commit the fitted state only after all estimation steps succeed.
        self._causal_order = causal_order
        self._adjacency_matrix = adjacency_matrix
        self._bootstrap_adjacency_matrices = bootstrap_adjacency_matrices
        self._spatial_weight_matrix = W
        self._coef, self._rho, self._intercept = coef, rho, intercept
        return self

    def predict(self, X):
        """Predict Y from X with the reduced form
        :math:`y_t = (I - \\rho W)^{-1} (X_t \\beta + \\alpha)`.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_locations, n_covariates)
            Covariates.

        Returns
        -------
        Y_pred : array-like, shape (n_samples, n_locations)
            Predicted values of Y.
        """
        if self._coef is None:
            raise ValueError("This CASSPAR instance is not fitted yet. Call 'fit' first.")
        X = check_array(X, allow_nd=True)
        if X.ndim != 3 or X.shape[1:] != (self._spatial_weight_matrix.shape[0], self._coef.shape[0]):
            raise ValueError("X must have shape (n_samples, n_locations, n_covariates) used in fit.")

        n_locations = self._spatial_weight_matrix.shape[0]
        A = np.eye(n_locations) - self._rho * self._spatial_weight_matrix
        try:
            A_inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            A_inv = np.linalg.pinv(A)
        return (X @ self._coef + self._intercept) @ A_inv.T

    def _check_data(self, Y, X):
        Y = check_array(Y)
        X = check_array(X, allow_nd=True)
        if X.ndim != 3:
            raise ValueError("X must be a 3D array of shape (n_samples, n_locations, n_covariates).")
        if X.shape[:2] != Y.shape:
            raise ValueError("The first two dimensions of X must match the shape of Y.")
        return Y, X

    def _estimate_adjacency(self, Y, X):
        """Step 1: estimate ``rho W`` from (Y, X).

        Returns the causal order (``None`` unless a single DirectLiNGAM fit),
        the estimate and the bootstrap estimates (or ``None``).
        """
        R = _residualize(Y, X, self._ridge_alpha) if self._residualize else Y
        if self._n_bootstrap is None or self._n_bootstrap <= 1:
            causal_order, adjacency_matrix = self._fit_adjacency(R, self._random_state)
            return causal_order, adjacency_matrix, None
        W_samples = self._bootstrap_W(R)
        return None, np.median(W_samples, axis=0), W_samples

    def _fit_adjacency(self, R, seed):
        if self._method == "dag":
            # same result as lingam.DirectLiNGAM(measure="pwling"), vectorized
            model = FastDirectLiNGAM(random_state=seed)
            model.fit(R)
            return model.causal_order_, model.adjacency_matrix_
        return None, _ica_adjacency(R, prune_threshold=self._prune_threshold, random_state=seed)

    def _normalize(self, adjacency_matrix):
        W = adjacency_matrix
        if self._row_standardize:
            W = _row_standardize(W)
        if self._spectral_norm_normalize:
            W = _spectral_norm_normalize(W)
        return W

    def _bootstrap_W(self, Y):
        """Fit Step 1 to bootstrap resamples of Y (or of its residuals) and return the estimates."""
        seeds = np.random.RandomState(self._random_state).randint(
            0, np.iinfo(np.int32).max, size=self._n_bootstrap
        )
        index = np.arange(Y.shape[0])

        def _fit_one(seed):
            Y_resampled, _ = resample(Y, index, random_state=seed)
            return self._fit_adjacency(Y_resampled, seed)[1]

        W_samples = Parallel(n_jobs=self._n_jobs)(delayed(_fit_one)(seed) for seed in seeds)
        return np.asarray(W_samples)

    @property
    def causal_order_(self):
        """Causal order of the locations estimated in Step 1.

        Returns
        -------
        causal_order_ : array-like, shape (n_locations)
            The causal order of the locations. ``None`` when W is estimated by bootstrapping.
        """
        return self._causal_order

    @property
    def adjacency_matrix_(self):
        """Estimate of ``rho W`` in Step 1 (before normalization).

        Returns
        -------
        adjacency_matrix_ : array-like, shape (n_locations, n_locations)
            The element ``[i, j]`` is the effect of location ``j`` on location ``i``.
            When ``n_bootstrap > 1``, the element-wise median of the bootstrap estimates.
        """
        return self._adjacency_matrix

    @property
    def spatial_weight_matrix_(self):
        """Spatial weight matrix used in Step 2 (after normalization).

        Returns
        -------
        spatial_weight_matrix_ : array-like, shape (n_locations, n_locations)
            ``adjacency_matrix_`` after row-standardization and normalization
            by its largest singular value (if enabled).
        """
        return self._spatial_weight_matrix

    @property
    def bootstrap_adjacency_matrices_(self):
        """Bootstrap estimates of W in Step 1.

        Returns
        -------
        bootstrap_adjacency_matrices_ : array-like, shape (n_bootstrap, n_locations, n_locations)
            ``None`` when ``n_bootstrap`` is ``None`` or ``<= 1``.
        """
        return self._bootstrap_adjacency_matrices

    @property
    def rho_(self):
        """Estimated spatial autoregressive coefficient.

        Returns
        -------
        rho_ : float
        """
        return self._rho

    @property
    def coef_(self):
        """Estimated regression coefficients of the covariates.

        Returns
        -------
        coef_ : array-like, shape (n_covariates)
        """
        return self._coef

    @property
    def intercept_(self):
        """Estimated intercept.

        Returns
        -------
        intercept_ : float
        """
        return self._intercept


def _row_standardize(W):
    """Divide each row of W by its sum (rows summing to zero are left unchanged)."""
    W = np.array(W, dtype=float)
    row_sums = W.sum(axis=1)
    row_sums[row_sums == 0] = 1
    return W / row_sums[:, np.newaxis]


def _spectral_norm_normalize(W, eps=1e-12):
    """Divide W by its largest singular value."""
    smax = np.linalg.svd(W, compute_uv=False)[0]
    return W / (smax + eps)


def _two_stage_least_squares(Y, X, W, n_lags=10, standardize=True, folds=None):
    """Estimate beta, rho and alpha of the SAR model by 2SLS.

    The spatial lag ``S = W y`` is projected onto the instruments
    ``[X, WX, ..., W^L X]`` (first stage). beta is obtained by regressing
    y on X after partialling out the projected lag (Frisch-Waugh-Lovell),
    and rho is the coefficient of the projected lag in the regression of
    y on ``[S_hat, X]`` (second stage).

    Parameters
    ----------
    Y : array-like, shape (n_samples, n_locations)
    X : array-like, shape (n_samples, n_locations, n_covariates)
    W : array-like, shape (n_locations, n_locations), or list of such arrays
        Spatial weight matrix. With ``folds``, ``W[f]`` is used for the
        samples ``folds[f]`` (sample splitting).
    n_lags : int
        Maximum power of W in the instruments.
    folds : list of array-like of int, optional
        Sample indices of each fold (a partition of the samples).
    standardize : bool
        Whether to standardize the columns of the instruments in the first stage.

    Returns
    -------
    coef : array-like, shape (n_covariates)
    rho : float
    intercept : float
    """
    T, N, K = X.shape
    if folds is None:
        folds, W = [np.arange(T)], [W]

    # spatial lag S = W y and lagged covariates [WX, W^2 X, ...], sample by sample
    S = np.empty((T, N))
    lags = np.empty((T, N, K * n_lags))
    for idx, W_f in zip(folds, W):
        S[idx] = Y[idx] @ W_f.T
        WX = X[idx]
        for lag in range(n_lags):
            WX = np.einsum("ij,tjk->tik", W_f, WX)
            lags[idx, :, lag * K:(lag + 1) * K] = WX
    S = S.reshape(-1, 1)
    y = Y.reshape(-1, 1)
    X_stack = X.reshape(T * N, K)
    X_stack = np.column_stack([np.ones((T * N, 1)), X_stack])

    # instruments Z = [X, WX, W^2 X, ...]
    Z = np.column_stack([X_stack, lags.reshape(T * N, -1)])

    if standardize:
        Zn = (Z - Z.mean(axis=0, keepdims=True)) / (Z.std(axis=0, keepdims=True) + 1e-12)
        Xn = (X_stack - X_stack.mean(0, keepdims=True)) / (X_stack.std(0, keepdims=True) + 1e-12)
    else:
        Zn, Xn = Z, X_stack

    # first stage: project S onto the column space of [Z, X]
    Q, _ = np.linalg.qr(np.column_stack([Zn, Xn]), mode="reduced")
    S_hat = Q @ (Q.T @ S)

    # partial out S_hat from y and X
    ss = float((S_hat.T @ S_hat).item())
    g_y = float((S_hat.T @ y).item() / ss) if ss > 0 else 0.0
    y_perp = y - S_hat * g_y
    X_perp = []
    for j in range(X_stack.shape[1]):
        xj = X_stack[:, [j]]
        g_x = float((S_hat.T @ xj).item() / ss) if ss > 0 else 0.0
        X_perp.append(xj - S_hat * g_x)
    X_perp = np.hstack(X_perp)

    # second stage: beta (and alpha) from the partialled regression
    Q_perp, R_perp = np.linalg.qr(X_perp, mode="reduced")
    coef = np.linalg.solve(R_perp, Q_perp.T @ y_perp).ravel()

    # second stage: rho from the regression of y on [S_hat, X]
    if ss > 0:
        Q_sx, R_sx = np.linalg.qr(np.column_stack([S_hat, X_stack]), mode="reduced")
        theta = np.linalg.lstsq(R_sx, Q_sx.T @ y, rcond=None)[0]
        rho = float(theta[0].item())
    else:  # W is zero (no spatial dependence was detected): the model reduces to a regression on X
        rho = 0.0

    intercept = float(coef[0])
    return coef[-K:], rho, intercept


def _residualize(Y, X, ridge_alpha=0.0):
    """Partial out the covariates of all locations from Y.

    From the reduced form ``y = (I - rho W)^{-1} (X beta + eps)``, each y_i
    depends linearly on the covariates of every location. Y is regressed on
    ``xi = vec(X)`` (``n_locations * n_covariates`` regressors) and the
    residual, an estimate of ``(I - rho W)^{-1} eps``, is returned.
    """
    n_samples = Y.shape[0]
    Xi = X.reshape(n_samples, -1)
    Xi = Xi - Xi.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    n_regressors = Xi.shape[1]
    if ridge_alpha > 0:
        G = Xi.T @ Xi + ridge_alpha * n_samples * np.eye(n_regressors)
        coef = np.linalg.solve(G, Xi.T @ Yc)
    else:
        if n_samples <= n_regressors + 1:
            raise ValueError(
                f"residualize=True needs n_samples > n_locations * n_covariates "
                f"({n_samples} <= {n_regressors}). Use more samples, ridge_alpha > 0, "
                f"or fewer splits."
            )
        coef = np.linalg.lstsq(Xi, Yc, rcond=None)[0]
    return Yc - Xi @ coef


def _ica_adjacency(R, prune_threshold="auto", random_state=None, max_iter=5000, tol=1e-7):
    """Estimate ``A = rho W`` of ``r = A r + eps`` without assuming acyclicity.

    ICA gives an unmixing matrix U (``eps = U r``) that estimates ``I - A`` up
    to the permutation and the scaling of its rows. If ``I - A`` is strictly
    diagonally dominant by rows, the row permutation that maximizes
    ``sum_i log |U[pi(i), i]|`` is the correct one; the scaling is fixed by
    the unit diagonal.
    """
    n_locations = R.shape[1]
    ica = FastICA(whiten="unit-variance", fun="logcosh", max_iter=max_iter, tol=tol,
                  random_state=random_state)
    ica.fit(R)
    U = ica.components_
    rows, cols = linear_sum_assignment(-np.log(np.abs(U) + 1e-300))
    B = np.zeros_like(U)
    B[cols] = U[rows]
    B = B / np.diag(B)[:, np.newaxis]
    A = np.eye(n_locations) - B
    np.fill_diagonal(A, 0.0)

    if prune_threshold == "auto":
        off = A[~np.eye(n_locations, dtype=bool)]
        mad = np.median(np.abs(off - np.median(off)))
        prune_threshold = 3.0 * 1.4826 * mad
    if prune_threshold:
        A[np.abs(A) < prune_threshold] = 0.0
    return A


def acyclicity_index(adjacency_matrix, causal_order):
    """Share of the squared weights of ``adjacency_matrix`` that contradict ``causal_order``.

    0 if the matrix is a DAG compatible with the order; large if the
    dependence is symmetric or cyclic.
    """
    A = np.asarray(adjacency_matrix, dtype=float)
    order = np.asarray(causal_order)
    A_perm = A[np.ix_(order, order)]
    total = float((A_perm ** 2).sum())
    return float((np.triu(A_perm, 1) ** 2).sum() / total) if total > 0 else 0.0


def _independence_rejection(E, alpha=0.05, max_samples=500, random_state=None):
    """Pairwise HSIC tests between the columns of E.

    Returns the proportion of pairs with p < alpha (about alpha under
    independence) and the proportion rejected after the Holm correction.
    """
    rng = np.random.RandomState(random_state)
    if max_samples is not None and E.shape[0] > max_samples:
        E = E[rng.choice(E.shape[0], size=max_samples, replace=False)]
    n_locations = E.shape[1]
    p_values = []
    for i in range(n_locations):
        for j in range(i + 1, n_locations):
            p_values.append(hsic_test_gamma(E[:, [i]], E[:, [j]])[1])
    p_values = np.sort(np.asarray(p_values))
    m = len(p_values)
    holm = p_values <= alpha / (m - np.arange(m))
    n_holm = m if holm.all() else int(np.argmin(holm))
    return float(np.mean(p_values < alpha)), n_holm / m


def diagnose(Y, X, residualize=True, ridge_alpha=0.0, prune_threshold="auto",
             alpha=0.05, max_samples=500, random_state=None):
    """Diagnostics for the acyclicity and the independence assumptions.

    Step 1 is run with both estimators. The acyclicity index is computed from
    the ICA estimate and the causal order of DirectLiNGAM, and the
    independence of the estimated errors ``(I - A_hat) r`` is tested for both.

    Returns
    -------
    result : dict
        ``kappa``: acyclicity index (close to 0 for a DAG).
        ``indep_dag``, ``indep_ica``: proportion of location pairs whose
        estimated errors are dependent at level ``alpha`` (about ``alpha``
        if the assumptions of the estimator hold).
        ``indep_holm_dag``, ``indep_holm_ica``: the same after the Holm correction.
        ``adjacency_dag``, ``adjacency_ica``, ``causal_order``.
    """
    Y = check_array(Y)
    X = check_array(X, allow_nd=True)
    R = _residualize(Y, X, ridge_alpha) if residualize else Y - Y.mean(axis=0, keepdims=True)
    dag = FastDirectLiNGAM(random_state=random_state).fit(R)
    A_dag = dag.adjacency_matrix_
    A_ica = _ica_adjacency(R, prune_threshold=prune_threshold, random_state=random_state)
    eye = np.eye(R.shape[1])
    result = {"kappa": acyclicity_index(A_ica, dag.causal_order_),
              "adjacency_dag": A_dag, "adjacency_ica": A_ica,
              "causal_order": dag.causal_order_}
    for name, A in (("dag", A_dag), ("ica", A_ica)):
        rate, rate_holm = _independence_rejection(
            R @ (eye - A).T, alpha=alpha, max_samples=max_samples, random_state=random_state)
        result[f"indep_{name}"] = rate
        result[f"indep_holm_{name}"] = rate_holm
    return result
