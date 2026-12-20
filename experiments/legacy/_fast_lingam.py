"""Vectorized DirectLiNGAM (pairwise likelihood ratio measure, no prior knowledge).

``FastDirectLiNGAM`` gives the same causal order as ``lingam.DirectLiNGAM(measure="pwling")``
(up to floating-point rounding) but evaluates all pairs of the causal-order search at
once with NumPy instead of Python loops. The adjacency matrix is then estimated by the
method of the ``lingam`` package (adaptive lasso on the predecessors).
"""

import numpy as np
from sklearn.utils import check_array

from lingam import DirectLiNGAM

_K1, _K2, _GAMMA = 79.047, 7.4129, 0.37457
_H0 = (1 + np.log(2 * np.pi)) / 2


def _entropy(U):
    """Maximum-entropy approximation of the differential entropy, column-wise (axis 0)."""
    return (_H0 - _K1 * (np.mean(np.log(np.cosh(U)), axis=0) - _GAMMA) ** 2
            - _K2 * np.mean(U * np.exp(-(U ** 2) / 2), axis=0) ** 2)


def _search_causal_order(X, max_elements=4_000_000):
    """Index (within the columns of X) of the most exogenous variable."""
    n, m = X.shape
    if m == 1:
        return 0
    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    C = (Z.T @ Z) / n                      # C[i, j] = cov(z_i, z_j) (bias=True)
    H = _entropy(Z)                        # H[i] = entropy of z_i
    sd = np.sqrt(np.clip(1.0 - C ** 2, 1e-300, None))
    np.fill_diagonal(sd, 1.0)              # residual of z_i on itself is 0; avoids overflow (diagonal unused)
    Hr = np.empty((m, m))                  # Hr[i, j] = entropy of the standardized residual of z_i on z_j
    step = max(1, max_elements // (n * m))
    for start in range(0, m, step):
        i = np.arange(start, min(start + step, m))
        R = Z[:, i, None] - C[i, :][None] * Z[:, None, :]      # (n, |i|, m)
        R /= sd[i, :][None]
        Hr[i] = _entropy(R)
    diff = H[None, :] + Hr - H[:, None] - Hr.T                  # diff[i, j]
    np.fill_diagonal(diff, 0.0)
    M = (np.minimum(0.0, diff) ** 2).sum(axis=1)
    return int(np.argmin(M))


class FastDirectLiNGAM(DirectLiNGAM):
    """DirectLiNGAM with a vectorized causal-order search (``measure="pwling"`` only)."""

    def __init__(self, random_state=None):
        super().__init__(random_state=random_state, measure="pwling")

    def fit(self, X):
        X = check_array(X)
        n_features = X.shape[1]
        U = list(range(n_features))
        K = []
        X_ = np.copy(X)
        for _ in range(n_features):
            m = U[_search_causal_order(X_[:, U])]
            others = [i for i in U if i != m]
            if others:
                xm = X_[:, m]
                xc = X_[:, others]
                cov = ((xc - xc.mean(axis=0)) * (xm - xm.mean())[:, None]).mean(axis=0)
                X_[:, others] = xc - (cov / np.var(xm))[None, :] * xm[:, None]
            K.append(m)
            U = others
        self._causal_order = K
        return self._estimate_adjacency_matrix(X, prior_knowledge=None)
