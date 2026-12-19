"""
Python implementation of CASSPAR (Causal Structure Search for the
Spatial Autoregressive Model).
"""

import numbers
import warnings

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment, minimize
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

       :math:`\\hat W` is obtained by row-standardizing the estimate of
       :math:`\\rho W` (rows estimated as zero are kept as zero).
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

    ``CASSPAR(residualize=False, spectral_norm_normalize=True)`` reproduces
    Step 1 of version 0.1 (DirectLiNGAM applied to Y itself).

    Notes
    -----
    The model has a common intercept, and the 2SLS handles non-centered data.
    Center Y and X location by location (``Y - Y.mean(axis=0)``) if their means
    differ by location for reasons not explained by the model. Do not scale Y
    location by location (e.g. ``StandardScaler`` on the columns of Y): this
    changes ``rho W`` into ``D^{-1} rho W D`` and makes beta location dependent.
    To scale, divide Y (and each covariate) by a single scalar pooled over the
    locations.
    """

    def __init__(
        self,
        n_lags=10,
        method="dag",
        residualize=True,
        ridge_alpha=0.0,
        n_splits=None,
        prune_threshold="bic",
        row_standardize=True,
        normalization=None,
        max_violation=0.1,
        spectral_norm_normalize=False,
        n_bootstrap=None,
        bootstrap_aggregate="prune_each",
        nonnegative=False,
        ebic_gamma=0.0,
        n_jobs=None,
        random_state=None,
        candidate_mask=None,
        coords=None,
        cv_folds=3,
        samples_per_candidate=50.0,
        max_radii=5,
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
            the covariates; the penalty is ``ridge_alpha * n_samples``. A fixed
            ``ridge_alpha > 0`` leaves part of the covariate effect in the
            residuals and makes Step 1 inconsistent (Proposition 4(i)); use it
            only when ``n_samples <= n_locations * n_covariates + 1``, with a
            value that decreases with ``n_samples`` (e.g. ``c / n_samples``).
        n_splits : int or None, optional (default=None)
            Number of folds of the sample splitting in Step 2. If ``None`` or
            ``<= 1`` (default, ``V = 1`` in the paper), the W estimated from
            all samples is also used in Step 2.
        prune_threshold : "bic", "auto", float or None, optional (default="bic")
            Only for ``method="ica"``. How small elements of the ICA estimate
            of ``rho W`` are set to zero. ``"bic"``: the support is chosen by
            BIC along a threshold path, each support being refitted by
            quasi-maximum likelihood (no sparsity assumption). ``"auto"``:
            threshold of three times the robust standard deviation (MAD) of
            the off-diagonal elements (version 0.2.0; assumes that more than
            half of them are zero, and removes everything otherwise). A float
            is used as the threshold; None disables pruning.
        row_standardize : bool, optional (default=True)
            Whether to row-standardize the W estimated in Step 1. Ignored when
            ``normalization`` is given.
        max_violation : float or None, optional (default=0.1)
            Failure check of CASSPAR-ICA without the locality constraint: if
            more than this proportion of the rows of the ICA estimate contain
            an element with ``|a_ij| >= 1`` (which contradicts Assumption 3),
            ICA is regarded as having failed and the estimate is set to zero.
            None disables the check (the BIC refit under ``|a_ij| <= 1`` still
            applies).
        normalization : {"auto", "row", "max_row", "none"}, optional (default=None)
            How ``rho W`` estimated in Step 1 is split into ``rho`` and ``W``.
            ``"row"``: each row is divided by its sum (the conventional SAR
            normalization; it imposes that all nonzero rows of ``rho W`` have
            the same sum and distorts structures whose rows differ in total
            weight, e.g. a location that receives many edges). ``"max_row"``:
            ``W`` is ``rho W`` divided by its largest absolute row sum, so that
            the largest absolute row sum of ``W`` is one and the relative sizes
            of the rows are kept; Assumption 3 then reads ``|rho| < 1``. When the
            true ``W`` is nonnegative and row-standardized, both give the same
            limit. ``"auto"``: step 2 is run with both, and the one whose
            structural residual ``y - rho W y - X beta`` has the smaller mean
            square on the samples used for the fit is adopted (both have the
            same number of step-2 parameters); the choice is stored in
            ``normalization_``. ``"none"``: ``rho W`` is used as it is. None
            follows ``row_standardize`` (``"auto"`` if True, ``"none"``
            otherwise; the default is therefore ``"auto"``).
        spectral_norm_normalize : bool, optional (default=False)
            Whether to divide the W estimated in Step 1 by its largest singular
            value after the row-standardization. With the default (False), W is
            nonnegative and row-standardized as in the paper, so that ``rho_`` is
            the common row sum of ``rho W`` (version 0.1 used True).
        n_bootstrap : int, optional (default=None)
            Number of bootstrap samples used to estimate W in Step 1.
            If ``None`` or ``<= 1``, DirectLiNGAM is fitted once to all samples.
            Otherwise, W is the element-wise median of the bootstrap estimates.
        bootstrap_aggregate : {"prune_each", "median_then_prune"}, optional
            Only with ``n_bootstrap > 1`` and ``method="ica"``. ``"prune_each"``
            (default): the support is selected in every bootstrap estimate and
            the pruned estimates are aggregated by the element-wise median.
            ``"median_then_prune"``: the unpruned ICA estimates (after the row
            assignment and the unit-diagonal normalization) are aggregated by
            the element-wise median first, and the support is then selected
            once from the median (with ``prune_threshold``; the BIC refit uses
            all residuals, and the failure check is applied to the median).
            Consistent if every bootstrap fit is (Proposition 4(vi)), but a
            bootstrap sample contains only about 63% distinct samples, and in
            the numerical examples the bootstrap ICA fits were much less
            accurate than the fit to all samples when ``n_samples`` was not
            large relative to ``n_locations``; neither aggregation improved on
            the single fit (experiments/tanaka_variants.py).
        nonnegative : bool, optional (default=False)
            If True, negative elements of the Step-1 estimate of ``rho W`` are
            set to zero. This is a sign restriction: it is consistent only if
            the true ``rho W`` is nonnegative, and then removes the negative
            estimation errors that otherwise inflate the absolute row sums
            (and hence ``rho_`` under ``"max_row"``).
        ebic_gamma : float, optional (default=0.0)
            Parameter of the extended BIC for ``prune_threshold="bic"``
            (0: BIC; larger values select sparser supports).
        n_jobs : int, optional (default=None)
            Number of jobs for the bootstrap estimation of W.
            ``None`` means 1 and ``-1`` means using all processors.
        random_state : int, optional (default=None)
            ``random_state`` is the seed used by the random number generator.
        candidate_mask : array-like of bool, shape (n_locations, n_locations), optional
            Only for ``method="ica"``. Locality constraint: ``rho W`` may be
            nonzero only where ``candidate_mask`` is True (e.g. pairs of
            locations within a distance; see :func:`neighbor_mask`). Then
            ``rho W`` is estimated by quasi-maximum likelihood of the ICA model
            restricted to the candidates (started from zero and from the ICA
            estimate), so that far fewer parameters are estimated, and the
            support is then chosen within the candidates. The candidates must
            contain the true neighbors. None (default) allows all pairs.
            ``"auto"``: the radius is chosen by cross-validation (needs
            ``coords``; see :func:`select_radius`). The chosen radius and the
            cross-validation scores are stored in ``locality_radius_`` and
            ``cv_scores_``.
        coords : array-like, shape (n_locations, n_dims), optional
            Coordinates of the locations, for ``candidate_mask="auto"``.
        cv_folds : int, optional (default=3)
            Number of contiguous blocks of the cross-validation of the radius.
        samples_per_candidate : float, optional (default=50)
            Radii are tried only if the mean number of candidates per location
            is at most ``n_samples / samples_per_candidate``.
        max_radii : int, optional (default=5)
            Maximum number of radii tried by the cross-validation.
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
        if normalization is None:
            normalization = "auto" if row_standardize else "none"
        if normalization not in ("auto", "row", "max_row", "none"):
            raise ValueError('normalization must be "auto", "row", "max_row" or "none".')
        self._normalization = normalization
        self._max_violation = 1.0 if max_violation is None else float(max_violation)
        self._normalization_used = None
        self._normalization_scores = None
        self._spectral_norm_normalize = spectral_norm_normalize
        self._n_bootstrap = n_bootstrap
        if bootstrap_aggregate not in ("prune_each", "median_then_prune"):
            raise ValueError('bootstrap_aggregate must be "prune_each" or "median_then_prune".')
        self._bootstrap_aggregate = bootstrap_aggregate
        self._nonnegative = bool(nonnegative)
        self._ebic_gamma = float(ebic_gamma)
        self._n_jobs = n_jobs
        self._random_state = random_state
        if isinstance(candidate_mask, str):
            if candidate_mask != "auto":
                raise ValueError('candidate_mask must be None, "auto" or a boolean matrix.')
            if coords is None:
                raise ValueError('candidate_mask="auto" needs coords.')
            self._candidate_mask = "auto"
        else:
            self._candidate_mask = None if candidate_mask is None else np.asarray(candidate_mask, dtype=bool)
        self._coords = None if coords is None else np.asarray(coords, dtype=float)
        self._cv_folds = cv_folds
        self._samples_per_candidate = samples_per_candidate
        self._max_radii = max_radii
        self._locality_radius = None
        self._cv_scores = None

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
        if self._normalization == "auto":
            scores = {}
            for kind in ("row", "max_row"):
                W_k = self._normalize(adjacency_matrix, kind)
                coef_k, rho_k, icpt_k = _two_stage_least_squares(Y, X, W_k, n_lags=self._n_lags)
                scores[kind] = _structural_mse(Y, X, W_k, coef_k, rho_k, icpt_k)
            # ties (e.g. a zero estimate, or W already normalized both ways) keep the SAR convention
            norm = "max_row" if scores["max_row"] < scores["row"] * (1 - 1e-9) else "row"
            self._normalization_scores = scores
        else:
            norm = self._normalization
        self._normalization_used = norm
        W = self._normalize(adjacency_matrix, norm)

        # Step 2: estimate rho, beta and alpha by 2SLS (with sample splitting)
        if self._n_splits is None or self._n_splits <= 1:
            coef, rho, intercept = _two_stage_least_squares(Y, X, W, n_lags=self._n_lags)
        else:
            folds, W_folds = [], []
            splitter = KFold(n_splits=self._n_splits, shuffle=True, random_state=self._random_state)
            for train_idx, test_idx in splitter.split(Y):
                _, A_fold, _ = self._estimate_adjacency(Y[train_idx], X[train_idx])
                folds.append(test_idx)
                W_folds.append(self._normalize(A_fold, norm))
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
            return causal_order, self._sign_restrict(adjacency_matrix), None
        if self._method == "ica" and self._bootstrap_aggregate == "median_then_prune":
            if self._candidate_mask is not None:
                raise ValueError('bootstrap_aggregate="median_then_prune" is not available with candidate_mask.')
            W_samples = self._bootstrap_W(R, prune=False)
            A_med = np.median(W_samples, axis=0)
            A = _prune(A_med, self._prune_threshold, R=R, random_state=self._random_state,
                       max_violation=self._max_violation, gamma=self._ebic_gamma)
            return None, self._sign_restrict(A), W_samples
        W_samples = self._bootstrap_W(R)
        return None, self._sign_restrict(np.median(W_samples, axis=0)), W_samples

    def _sign_restrict(self, A):
        if not self._nonnegative:
            return A
        return np.maximum(np.asarray(A, dtype=float), 0.0)

    def _fit_adjacency(self, R, seed, prune=True):
        if self._method == "dag":
            # same result as lingam.DirectLiNGAM(measure="pwling"), vectorized
            model = FastDirectLiNGAM(random_state=seed)
            model.fit(R)
            return model.causal_order_, model.adjacency_matrix_
        mask = self._candidate_mask
        if isinstance(mask, str):  # "auto": radius by cross-validation
            sel = select_radius(R, self._coords, cv_folds=self._cv_folds,
                                samples_per_candidate=self._samples_per_candidate,
                                max_radii=self._max_radii, random_state=seed)
            self._locality_radius, self._cv_scores = sel["radius"], sel["scores"]
            if sel["radius"] is None:  # too few samples for any radius
                return None, np.zeros((R.shape[1], R.shape[1]))
            return None, sel["adjacency"]
        return None, _ica_adjacency(R, prune_threshold=self._prune_threshold if prune else None,
                                    random_state=seed, candidate_mask=mask,
                                    max_violation=self._max_violation, gamma=self._ebic_gamma)

    def _normalize(self, adjacency_matrix, kind=None):
        kind = self._normalization if kind is None else kind
        W = adjacency_matrix
        if kind == "row":
            W = _row_standardize(W)
        elif kind == "max_row":
            W = _max_row_normalize(W)
        if self._spectral_norm_normalize:
            W = _spectral_norm_normalize(W)
        return W

    def _bootstrap_W(self, Y, prune=True):
        """Fit Step 1 to bootstrap resamples of Y (or of its residuals) and return the estimates."""
        seeds = np.random.RandomState(self._random_state).randint(
            0, np.iinfo(np.int32).max, size=self._n_bootstrap
        )
        index = np.arange(Y.shape[0])

        def _fit_one(seed):
            Y_resampled, _ = resample(Y, index, random_state=seed)
            return self._fit_adjacency(Y_resampled, seed, prune=prune)[1]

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
    def normalization_(self):
        """Normalization of rho W used in step 2 (``"row"``, ``"max_row"`` or ``"none"``)."""
        return self._normalization_used

    @property
    def normalization_scores_(self):
        """Mean square of the structural residual for each normalization (``normalization="auto"``)."""
        return self._normalization_scores

    @property
    def locality_radius_(self):
        """Radius chosen by cross-validation (``candidate_mask="auto"``; None if no radius was feasible)."""
        return self._locality_radius

    @property
    def cv_scores_(self):
        """Dict radius -> held-out quasi-negative-log-likelihood (``candidate_mask="auto"``)."""
        return self._cv_scores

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
            ``adjacency_matrix_`` after the normalization (``normalization``)
            and, if enabled, the division by its largest singular value.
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


def _structural_mse(Y, X, W, coef, rho, intercept):
    """Mean square of the structural residual y - rho W y - X beta - alpha of the SAR model."""
    resid = Y - rho * np.einsum("pq,nq->np", W, Y) - X @ np.asarray(coef) - intercept
    return float(np.mean(resid ** 2))


def _max_row_normalize(W):
    """Divide W by its largest absolute row sum (a zero matrix is left unchanged)."""
    W = np.array(W, dtype=float)
    m = np.abs(W).sum(axis=1).max() if W.size else 0.0
    return W / m if m > 0 else W


def _spectral_norm_normalize(W, eps=1e-12):
    """Divide W by its largest singular value."""
    smax = np.linalg.svd(W, compute_uv=False)[0]
    return W / (smax + eps)


def _two_stage_least_squares(Y, X, W, n_lags=10, folds=None, tol=1e-12):
    """Estimate beta, rho and alpha of the SAR model by 2SLS.

    First stage: the spatial lag ``S = W y`` is projected onto the column
    space of the instruments ``Z = [1, X, WX, ..., W^L X]`` by least squares.
    The projection is computed with an SVD-based least-squares solver, so it
    is well defined when Z is rank deficient (e.g. ``W^l = O`` for large l
    when W is a DAG). Second stage: y is regressed on ``[S_hat, 1, X]``.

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
    tol : float
        If the squared norm of the projected lag is at most ``tol`` times
        that of y (W estimated as zero), rho is set to 0 and beta and alpha
        are estimated by least squares.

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
    S = S.reshape(-1)
    y = Y.reshape(-1)
    X_stack = np.column_stack([np.ones(T * N), X.reshape(T * N, K)])

    # instruments Z = [1, X, WX, W^2 X, ...]; non-constant columns are scaled for conditioning
    Z = np.column_stack([X_stack, lags.reshape(T * N, -1)])
    scale = Z.std(axis=0)
    keep = np.r_[True, scale[1:] > 0]  # the constant, and the columns that are not identically zero
    Z = Z[:, keep] / np.r_[1.0, scale[1:][keep[1:]]]

    # first stage
    S_hat = Z @ np.linalg.lstsq(Z, S, rcond=None)[0]

    # second stage
    if S_hat @ S_hat > tol * (y @ y):
        theta = np.linalg.lstsq(np.column_stack([S_hat, X_stack]), y, rcond=None)[0]
        rho, alpha, coef = float(theta[0]), float(theta[1]), theta[2:]
    else:  # W is zero (no spatial dependence was detected): a regression on X
        theta = np.linalg.lstsq(X_stack, y, rcond=None)[0]
        rho, alpha, coef = 0.0, float(theta[0]), theta[1:]
    return coef, rho, alpha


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
                f"residualize=True needs n_samples > n_locations * n_covariates + 1 "
                f"({n_samples} <= {n_regressors + 1}). Use more samples, ridge_alpha > 0, "
                f"or fewer splits."
            )
        coef = np.linalg.lstsq(Xi, Yc, rcond=None)[0]
    return Yc - Xi @ coef


def _ica_adjacency(R, prune_threshold="auto", random_state=None, max_iter=5000, tol=1e-7,
                   candidate_mask=None, max_violation=0.1, gamma=0.0):
    """Estimate ``A = rho W`` of ``r = A r + eps`` without assuming acyclicity.

    ICA gives an unmixing matrix U (``eps = U r``) that estimates ``I - A`` up
    to the permutation and the scaling of its rows. If ``I - A`` is strictly
    diagonally dominant by rows, the row permutation that maximizes
    ``sum_i log |U[pi(i), i]|`` is the correct one; the scaling is fixed by
    the unit diagonal.

    With ``candidate_mask`` (locality constraint), A is refitted by quasi-ML
    restricted to the candidates (:func:`_local_quasi_ml`) before the
    support selection.
    """
    n_locations = R.shape[1]
    ica = FastICA(whiten="unit-variance", fun="logcosh", max_iter=max_iter, tol=tol,
                  random_state=random_state)
    ica.fit(R)
    U = ica.components_
    rows, cols = linear_sum_assignment(-np.log(np.abs(U) + 1e-300))
    B = np.zeros_like(U)
    B[cols] = U[rows]
    d = np.diag(B)
    if np.any(np.abs(d) < 1e-12):
        raise ValueError("ICA returned a degenerate unmixing matrix (zero diagonal after the assignment).")
    B = B / d[:, np.newaxis]
    A = np.eye(n_locations) - B
    np.fill_diagonal(A, 0.0)
    if candidate_mask is not None:
        A = _local_quasi_ml(R, A, candidate_mask)
        if not np.any(A):
            return A
    return _prune(A, prune_threshold, R=R, random_state=random_state, max_violation=max_violation,
                  gamma=gamma)


def neighbor_mask(coords, radius):
    """Candidate pairs for the locality constraint: locations within ``radius``.

    ``coords`` has shape (n_locations, n_dims). Returns a boolean matrix whose
    (i, j) element is True if ``0 < ||coords_i - coords_j|| <= radius``.
    """
    coords = np.asarray(coords, dtype=float)
    if coords.ndim == 1:
        coords = coords[:, np.newaxis]
    D = np.linalg.norm(coords[:, np.newaxis] - coords[np.newaxis], axis=2)
    return (D > 0) & (D <= radius * (1 + 1e-9))


def _local_quasi_ml(R, A_ica, candidate_mask, sub_gaussian=None):
    """Quasi-ML of A restricted to ``candidate_mask`` (locality constraint).

    Started from zero and from the ICA estimate (restricted to the candidates
    and clipped into the box ``|a_ij| <= 1``); the fit with the larger
    quasi-likelihood among those that do not reach the box is returned. As
    the ICA estimate is only a starting value, a failure of the unconstrained
    ICA (too few samples for the number of locations) does not matter here.
    If both fits reach the box, which contradicts Assumption 3, a zero matrix
    is returned with a warning.
    """
    P = R.shape[1]
    M = np.asarray(candidate_mask, dtype=bool)
    if M.shape != (P, P):
        raise ValueError(f"candidate_mask must have shape ({P}, {P}).")
    M = M & ~np.eye(P, dtype=bool)
    best = None
    for A_init in (np.zeros((P, P)), np.clip(A_ica * M, -0.99, 0.99)):
        E0 = R - R @ A_init.T
        sg = np.mean((E0 / E0.std(0)) ** 4) - 3 < 0 if sub_gaussian is None else sub_gaussian
        A, nll = _quasi_ml(R, M, A_init, sg, maxiter=2000)
        if np.abs(A).max() < 1 - 1e-6 and (best is None or nll < best[1]):
            best = (A, nll)
    if best is None:
        warnings.warn("The quasi-ML fit restricted to the candidates violates the diagonal dominance "
                      "(Assumption 3); the estimate is set to zero. More samples are needed.")
        return np.zeros((P, P))
    return best[0]


def _heldout_nll(R_train, R_valid, A, sub_gaussian):
    """Held-out quasi-negative-log-likelihood (10) of the support of A.

    A and the scales sigma are the quasi-ML estimates on ``R_train`` restricted
    to the support of ``A`` (and to the box ``|a_ij| <= 1``); the criterion is
    then evaluated on ``R_valid`` with these values and the same ``G``.
    """
    P = A.shape[0]
    S = (A != 0) & ~np.eye(P, dtype=bool)
    A, _, sig = _quasi_ml(R_train, S, A, sub_gaussian, return_scale=True)
    sign, logdet = np.linalg.slogdet(np.eye(P) - A)
    if sign <= 0:
        return np.inf
    U = (R_valid - R_valid @ A.T) / sig
    G = 0.25 * (U * U) ** 2 if sub_gaussian else np.logaddexp(U, -U)
    return float(-logdet + np.log(sig).sum() + G.mean(0).sum())


def candidate_radii(coords, n_samples, samples_per_candidate=50.0, max_radii=5):
    """Radii to try for the locality constraint.

    From the smallest radius that gives every location at least one candidate
    (``d_min``) to the largest one whose mean number of candidates per location
    is at most ``n_samples / samples_per_candidate`` (``d_max``), at the
    distinct inter-location distances (if there are more than ``max_radii``,
    the ``max_radii - 1`` smallest ones and ``d_max``). Returns an empty array
    if ``d_min > d_max`` (too few samples).
    """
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
    if len(levels) > max_radii:  # the smallest radii (finest resolution near d_min) and d_max
        levels = np.r_[levels[:max_radii - 1], levels[-1]]
    return levels


def select_radius(R, coords, cv_folds=3, samples_per_candidate=50.0, max_radii=5, random_state=None):
    """Choose the radius of the locality constraint by cross-validation.

    The residuals are split into ``cv_folds`` contiguous blocks (contiguous so
    that serially correlated samples do not leak between folds). For each
    radius from :func:`candidate_radii`, CASSPAR-ICA with the locality
    constraint is fitted to the other blocks and scored by the quasi-negative-
    log-likelihood of the held-out block; the radius with the smallest mean
    score is refitted to all samples. ICA is run once per fold (it is only a
    starting value). The function ``G`` of the quasi-likelihood is fixed for
    all folds and radii by the sign of the pooled excess kurtosis of ``R``
    (if all disturbances are sub-Gaussian, so is every element of ``R``), so
    that the held-out scores are comparable. Returns a dict with ``radius``
    (None if no radius is feasible, with a warning), ``scores`` and
    ``adjacency``.
    """
    N, P = R.shape
    # the cap refers to the final fit with all N samples (the factor was calibrated for it)
    radii = candidate_radii(coords, N, samples_per_candidate, max_radii)
    if len(radii) == 0:
        warnings.warn("Too few samples for the locality constraint: even the smallest radius gives more "
                      f"candidates per location than n_samples / {samples_per_candidate}. The estimate of "
                      "CASSPAR-ICA is set to zero; more samples are needed.")
        return {"radius": None, "scores": {}, "adjacency": np.zeros((P, P))}
    sub = bool(np.mean((R / R.std(0)) ** 4) - 3 < 0)

    def fit(R_, A_ica, r):
        A = _local_quasi_ml(R_, A_ica, neighbor_mask(coords, r), sub_gaussian=sub)
        return _prune_ebic(A, R_, sub_gaussian=sub) if np.any(A) else A

    blocks = np.array_split(np.arange(N), cv_folds)
    scores = {float(r): [] for r in radii}
    for k in range(cv_folds):
        tr = np.concatenate([b for j, b in enumerate(blocks) if j != k])
        R_tr, R_va = R[tr], R[blocks[k]]
        A_ica = _ica_adjacency(R_tr, prune_threshold=None, random_state=random_state)
        for r in radii:
            scores[float(r)].append(_heldout_nll(R_tr, R_va, fit(R_tr, A_ica, r), sub))
    mean = {r: float(np.mean(v)) for r, v in scores.items()}
    best = min(mean, key=mean.get)
    A = fit(R, _ica_adjacency(R, prune_threshold=None, random_state=random_state), best)
    return {"radius": best, "scores": mean, "adjacency": A}


def _prune(A, prune_threshold="auto", R=None, random_state=None, max_violation=0.1, gamma=0.0):
    """Set small elements of the ICA estimate to zero.

    ``"auto"``: threshold ``3 x 1.4826 x MAD`` of the off-diagonal elements
    (assumes that more than half of them are zero). ``"bic"``: support chosen
    along a threshold path by an extended BIC of the quasi-likelihood of the
    ICA model, each support being refitted by quasi-maximum likelihood
    (needs the residuals ``R``; see :func:`_prune_ebic`). A float is used as
    the threshold itself; None or 0 disables pruning.
    """
    A = np.array(A, dtype=float)
    if isinstance(prune_threshold, str) and prune_threshold == "bic":
        if R is None:
            raise ValueError('prune_threshold="bic" needs the residuals R.')
        return _prune_ebic(A, R, gamma=gamma, max_violation=max_violation)
    if isinstance(prune_threshold, str) and prune_threshold == "auto":
        off = A[~np.eye(A.shape[0], dtype=bool)]
        mad = np.median(np.abs(off - np.median(off)))
        prune_threshold = 3.0 * 1.4826 * mad
    if prune_threshold:
        A[np.abs(A) < prune_threshold] = 0.0
    return A


def _quasi_ml(R, support, A_init, sub_gaussian, maxiter=500, return_scale=False):
    """Quasi-ML of ``r = A r + e`` with ``A`` restricted to ``support`` (unit-diagonal ``I - A``).

    The density of ``e_i / sigma_i`` is proportional to ``exp(-u^4 / 4)``
    (sub-Gaussian) or ``1 / cosh(u)`` (super-Gaussian). Returns ``(A, nll)``,
    nll being the negative quasi-log-likelihood per sample.
    """
    T, P = R.shape
    idx = np.where(support)
    na = len(idx[0])
    def G_dG(U):  # value and derivative of -log density (products are much faster than u ** k)
        if sub_gaussian:
            U2 = U * U
            return 0.25 * U2 * U2, U2 * U
        return np.logaddexp(U, -U), np.tanh(U)

    def f(theta):
        Am = np.zeros((P, P))
        Am[idx] = theta[:na]
        s = theta[na:]
        sig = np.exp(s)
        B = np.eye(P) - Am
        sign, logdet = np.linalg.slogdet(B)
        if sign <= 0:
            return 1e10, np.zeros_like(theta)
        E = R - R @ Am.T
        U = E / sig
        G, dG = G_dG(U)
        val = -logdet + s.sum() + G.mean(0).sum()
        gA = np.linalg.inv(B).T - ((dG / sig).T @ R) / T
        gs = 1.0 - (dG * U).mean(0)
        return val, np.concatenate([gA[idx], gs])

    E0 = R - R @ A_init.T
    theta0 = np.concatenate([A_init[idx], np.log(E0.std(0) + 1e-12)])
    # Assumption 3 implies |a_ij| < 1. The box keeps the fit away from the degenerate directions
    # of the unit-diagonal parametrization (a row of A growing without bound).
    bounds = [(-1.0, 1.0)] * na + [(None, None)] * P
    theta0[:na] = np.clip(theta0[:na], -1.0, 1.0)
    res = minimize(f, theta0, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=maxiter))
    A = np.zeros((P, P))
    A[idx] = res.x[:na]
    if return_scale:  # quasi-ML scales sigma_i
        return A, float(res.fun), np.exp(res.x[na:])
    return A, float(res.fun)


def _prune_ebic(A0, R, gamma=0.0, n_thresholds=15, n_refine=12, max_violation=0.1, sub_gaussian=None):
    """Choose the support of A by an extended BIC along a threshold path.

    For thresholds at quantiles of the off-diagonal ``|A0|`` (from the
    largest to zero), the elements above the threshold are refitted by
    quasi-ML (:func:`_quasi_ml`, warm-started along the path), and the
    support minimizing ``2 N nll + k log N + 2 gamma log C(P(P-1), k)``
    (k: number of nonzero elements) is chosen: BIC for ``gamma = 0``
    (default), the extended BIC of Chen and Chen (2008) for ``gamma > 0``. The
    path is then refined between the neighbors of the chosen threshold.
    Unlike the MAD rule, this does not assume that most elements are zero.
    If more than ``max_violation`` of the rows of ``A0`` contain an element
    with ``|a_ij| >= 1``, which contradicts Assumption 3, ICA is considered
    to have failed and a zero matrix is returned with a warning.
    """
    from scipy.special import gammaln
    N, P = R.shape
    off = ~np.eye(P, dtype=bool)
    # Assumption 3 implies |a_ij| < 1. If many rows of the ICA estimate contain an element with
    # |a_ij| >= 1, ICA has failed (too few samples for P); the estimate is returned as zero.
    if np.mean((np.abs(A0) * off >= 1).any(axis=1)) > max_violation:
        warnings.warn("The ICA estimate violates the diagonal dominance (Assumption 3) in "
                      f"{np.mean((np.abs(A0) * off >= 1).any(axis=1)):.0%} of the rows; ICA is "
                      "considered to have failed and the estimate is set to zero. More samples are needed.")
        return np.zeros_like(A0)
    E0 = R - R @ A0.T
    if sub_gaussian is None:
        sub_gaussian = np.mean((E0 / E0.std(0)) ** 4) - 3 < 0
    p = P * (P - 1)
    abs_off = np.abs(A0[off])
    fits = {}

    def evaluate(t, A_prev):
        support = off & (np.abs(A0) > t)
        k = int(support.sum())
        if k == 0:
            A, nll = np.zeros_like(A0), _quasi_ml(R, support, np.zeros_like(A0), sub_gaussian)[1]
        else:
            A, nll = _quasi_ml(R, support, np.where(A_prev != 0, A_prev, A0) * support, sub_gaussian)
        logC = gammaln(p + 1) - gammaln(k + 1) - gammaln(p - k + 1)
        crit = 2 * N * nll + k * np.log(N) + 2 * gamma * logC
        # a fit on the boundary |a_ij| = 1 of the box violates Assumption 3 and is not selected
        fits[t] = (crit if np.abs(A).max() < 1 - 1e-6 else np.inf, A)
        return A

    coarse = np.unique(np.r_[0.0, np.quantile(abs_off, np.linspace(0, 1, n_thresholds + 1)[1:-1])])[::-1]
    A_prev = np.zeros_like(A0)
    for t in coarse:
        A_prev = evaluate(t, A_prev)
    if not np.isfinite([fits[t][0] for t in coarse]).any():
        warnings.warn("No refitted support satisfies Assumption 3; ICA is considered to have failed "
                      "and the estimate is set to zero. More samples are needed.")
        return np.zeros_like(A0)
    j = int(np.argmin([fits[t][0] for t in coarse]))
    hi = coarse[j - 1] if j > 0 else abs_off.max()
    lo = coarse[j + 1] if j + 1 < len(coarse) else 0.0
    between = np.sort(abs_off[(abs_off < hi) & (abs_off > lo)])[::-1]
    if len(between) > 0:
        A_prev = fits[coarse[j - 1]][1] if j > 0 else np.zeros_like(A0)
        picks = between[np.unique(np.linspace(0, len(between) - 1, min(n_refine, len(between))).astype(int))]
        for t in picks:  # threshold just below each picked value keeps it
            t = np.nextafter(t, -np.inf)
            if t not in fits:
                A_prev = evaluate(t, A_prev)
    return min(fits.values(), key=lambda v: v[0])[1]


def acyclicity_index(adjacency_matrix, causal_order):
    """Share of the squared weights of ``adjacency_matrix`` that contradict ``causal_order``.

    0 if the matrix is a DAG compatible with the order; large if the
    dependence is symmetric or cyclic. NaN if the matrix is zero (e.g. all
    elements of the ICA estimate were pruned), for which acyclicity cannot be
    assessed.
    """
    A = np.asarray(adjacency_matrix, dtype=float)
    order = np.asarray(causal_order)
    A_perm = A[np.ix_(order, order)]
    total = float((A_perm ** 2).sum())
    return float((np.triu(A_perm, 1) ** 2).sum() / total) if total > 0 else float("nan")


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


def diagnose(Y, X, residualize=True, ridge_alpha=0.0, prune_threshold="bic",
             alpha=0.05, max_samples=500, n_bootstrap=None, random_state=None,
             candidate_mask=None, coords=None):
    """Diagnostics for the acyclicity and the independence assumptions.

    Step 1 is run with both estimators. The acyclicity index is computed from
    the ICA estimate and the causal order of DirectLiNGAM, and the
    independence of the estimated errors ``(I - A_hat) r`` is tested for both.

    Rule of the paper: use ``method="dag"`` if ``kappa < 0.05`` and
    ``method="ica"`` otherwise. If ``kappa`` is NaN, all elements of the ICA
    estimate were pruned and acyclicity cannot be assessed from it; then
    ``kappa_unpruned`` (computed before pruning, which includes estimation
    noise) is a rough guide only, and more samples are needed.

    Parameters
    ----------
    n_bootstrap : int, optional
        If > 1, ``kappa`` is recomputed on this many bootstrap resamples of
        the residuals (both estimators are refitted), and the 2.5% and 97.5%
        percentiles are returned as ``kappa_ci``.

    Returns
    -------
    result : dict
        ``kappa``: acyclicity index (close to 0 for a DAG; NaN if the ICA
        estimate is zero).
        ``kappa_unpruned``: the same for the ICA estimate before pruning.
        ``n_nonzero_ica``: number of nonzero elements of the ICA estimate.
        ``indep_dag``, ``indep_ica``: proportion of location pairs whose
        estimated errors are dependent at level ``alpha`` (about ``alpha``
        if the assumptions of the estimator hold).
        ``indep_holm_dag``, ``indep_holm_ica``: the same after the Holm correction.
        ``kappa_ci`` (with ``n_bootstrap``): bootstrap percentile interval of ``kappa``.
        ``adjacency_dag``, ``adjacency_ica``, ``causal_order``.
    """
    Y = check_array(Y)
    X = check_array(X, allow_nd=True)
    R = _residualize(Y, X, ridge_alpha) if residualize else Y - Y.mean(axis=0, keepdims=True)

    if isinstance(candidate_mask, str) and candidate_mask == "auto":
        if coords is None:
            raise ValueError('candidate_mask="auto" needs coords.')
        r_sel = select_radius(R, coords, random_state=random_state)["radius"]
        candidate_mask = None if r_sel is None else neighbor_mask(coords, r_sel)

    def _kappas(R_, seed):
        dag_ = FastDirectLiNGAM(random_state=seed).fit(R_)
        A_raw = _ica_adjacency(R_, prune_threshold=None, random_state=seed,
                               candidate_mask=candidate_mask)
        A_ica_ = _prune(A_raw, prune_threshold, R=R_)
        return dag_, A_ica_, (acyclicity_index(A_ica_, dag_.causal_order_),
                              acyclicity_index(A_raw, dag_.causal_order_))

    dag, A_ica, (kappa, kappa_unpruned) = _kappas(R, random_state)
    A_dag = dag.adjacency_matrix_
    eye = np.eye(R.shape[1])
    result = {"kappa": kappa, "kappa_unpruned": kappa_unpruned,
              "n_nonzero_ica": int(np.count_nonzero(A_ica)),
              "adjacency_dag": A_dag, "adjacency_ica": A_ica,
              "causal_order": dag.causal_order_}
    for name, A in (("dag", A_dag), ("ica", A_ica)):
        rate, rate_holm = _independence_rejection(
            R @ (eye - A).T, alpha=alpha, max_samples=max_samples, random_state=random_state)
        result[f"indep_{name}"] = rate
        result[f"indep_holm_{name}"] = rate_holm
    if n_bootstrap is not None and n_bootstrap > 1:
        rng = np.random.RandomState(random_state)
        boot = []
        for _ in range(n_bootstrap):
            idx = rng.randint(0, R.shape[0], size=R.shape[0])
            boot.append(_kappas(R[idx], rng.randint(np.iinfo(np.int32).max))[2][0])
        boot = np.asarray(boot)
        result["kappa_bootstrap"] = boot
        result["kappa_ci"] = tuple(np.nanpercentile(boot, [2.5, 97.5])) if np.isfinite(boot).any() \
            else (float("nan"), float("nan"))
    return result
