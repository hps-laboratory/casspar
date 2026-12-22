# CASSPAR

This repository contains the implementation and the numerical example of the paper:

> "CASSPAR: Causal Structure Search for the Spatial Autoregressive Model and Its Application to the Injection Molding Process"

**CASSPAR** (Causal Structure Search for the Spatial Autoregressive Model) estimates the causal relationships among locations using the spatial autoregressive (SAR) model

$$
y^{[n]} = A y^{[n]} + X^{[n]} \beta + \alpha + e^{[n]}, \qquad A = \rho W, \qquad n = 1, \dots, N.
$$

$A$ (the spatial weight matrix scaled by $\rho$) is regarded as the weighted adjacency matrix of a causal graph, which may be cyclic, and it is estimated from data together with $\beta$.

## Method (version 1.1)

**Step 1: spatial structure.** The disturbances $e_i = y_i - \sum_j a_{ij} y_j - \gamma_i^\top x_i$ (all variables centered at each location) are fitted by quasi-maximum likelihood **jointly** in $A$, the coefficients $\gamma_i$ of the covariates of each location, and the scales $\sigma_i$:

$$
\min_{A,\Gamma,\sigma}\; -\log|\det(I-A)| + \sum_i \Bigl\{\log\sigma_i + \frac{1}{N}\sum_n G(e_i^{[n]}/\sigma_i)\Bigr\},
$$

with $|a_{ij}| \le 1$ and $A$ restricted to a candidate support, started from $A = 0$ (L-BFGS-B). $\gamma_i$ are nuisance parameters (true value $\beta$); they are not restricted to be equal.

- $G(u) = u^4/4$ for sub-Gaussian disturbances (negative excess kurtosis) and $\log\cosh u$ for super-Gaussian ones. The theory takes the sign as known (`disturbances="sub"` or `"super"`); by default (`"auto"`) it is estimated from the disturbances of a first fit with $\log\cosh$ on the smallest candidate support.
- With `coords`, the candidate supports are the pairs within a distance $d$ (locality), for at most 5 distances $d$ whose mean number of candidates per location is at most $N/50$, and, for each $d$, the subset chosen by BIC along a threshold path. The support is selected by 3-fold blocked cross-validation of the held-out quasi-likelihood. Without `coords`, the candidates are all pairs and their BIC subset.
- If the selected fit reaches $|a_{ij}| = 1$, which is impossible under Assumption 3 below, $\hat A = 0$ is returned with a warning.

Version 1.0 first regressed $y$ on the covariates of all locations (`n_locations * n_covariates` coefficients per location) and then estimated $A$ from the residuals. That needs $N > PK + 1$ and fails when $N$ is not much larger than $PK$, because the residuals have few degrees of freedom and become nearly Gaussian. The joint fit has only $K$ covariate coefficients per location.

**Step 2: coefficients.** $\beta$ and $\alpha$ are estimated by least squares of $(I - \hat A) y$ on $[1, X]$. No instruments are needed because $\hat A$ is consistent.

$\rho$ and $W$ are reported as $\hat\rho = \max_i \sum_j |\hat a_{ij}|$ and $\widehat W = \hat A / \hat\rho$; any other scalar normalization gives the same $\hat A$, $\hat\beta$ and predictions.

### Assumptions and theoretical results

1. The errors $e_i$ are mutually independent and non-Gaussian, with finite fourth moments.
2. The covariates are independent of the errors, with finite fourth moments, and the covariance matrix of the covariates of each location is positive definite.
3. Diagonal dominance: $a_{ii} = 0$ and $\sum_{j \ne i} |a_{ij}| < 1$ for every row. This follows from $|\rho| < 1$ and $\max_i \sum_j |w_{ij}| \le 1$ (e.g. a row-standardized $W$). $W$ may be cyclic or symmetric.

Proposition 1: $A$ and $\beta$ are identified. Proposition 2: if the excess kurtoses of the errors are all negative and $G(u)=u^4/4$, then $\hat A$ (including the selected support), $\hat\beta$, $\hat\rho$ and $\widehat W$ are consistent, without any condition on the quasi-likelihood; if they are all positive, consistency holds under the condition that the minimizers of the population quasi-likelihood separate the errors. The results concern the global minimizer and a known sign of the kurtosis. The proofs are in the Supplementary Material of the paper.

Spatially correlated or Gaussian errors violate Assumption 1, and $\hat A$ is then not consistent. Part of the error correlation is absorbed into $\hat A$, so it may not be visible in the residuals; `rho_` $\ge 1$ is a warning sign.

## Installation

With [uv](https://docs.astral.sh/uv/) (the versions in `uv.lock` are those used for the paper):

```bash
git clone https://github.com/hps-laboratory/casspar.git
cd casspar
uv sync --extra experiments
```

or with pip:

```bash
pip install -e ".[experiments]"
```

The library (`casspar/`) depends only on `numpy`, `scipy` and `scikit-learn`. The `experiments` extra adds the packages for the numerical example (including `lingam` for the baselines).

## Usage

```python
from casspar import CASSPAR

# Y: (n_samples, n_locations), X: (n_samples, n_locations, n_covariates)
# coords: (n_locations, n_dims) coordinates of the locations (optional)
model = CASSPAR(coords=coords).fit(Y, X)

model.adjacency_matrix_       # estimated A = rho W
model.coef_, model.intercept_ # estimated beta and alpha
model.rho_                    # max_i sum_j |a_ij|
model.spatial_weight_matrix_  # A / rho
model.locality_radius_        # selected distance d (None without coords)
model.support_type_           # "all" (all pairs within d) or "bic" (BIC subset)
model.disturbances_           # "sub" or "super" (sign of the kurtosis used for G)
model.predict(X_new)          # (I - A)^{-1} (X beta + alpha)
```

[examples/quickstart.py](examples/quickstart.py) fits a 5 × 5 grid with queen contiguity (cyclic) and spatially dependent covariates ($N = 2000$): the relative error of $\hat A$ is 0.077 (0.120 with version 1.0), and $\hat\beta = (1.255, -1.316, 6.379)$ against $\beta = (1.257, -1.321, 6.404)$.

## Numerical example (revised paper)

```bash
cd experiments
python monte_carlo.py revision --methods CASSPAR --n-jobs 2   # 4 types x P {9,25,49} x T {400,1000,2000} x X {indep, spatial}, 200 seeds
python monte_carlo.py large_t --methods CASSPAR --n-jobs 2    # P = 25, T = 6000
python merge_v1.py revision large_t                                  # add the baselines (LR, LiNGAM, CASSPAR-naive)
python make_paper.py                                                 # figures and table of the paper -> paper_v1/
```

`run_one.py` runs one setting. The baselines are LR (least squares of $y$ on $X$, pooled over locations), LiNGAM (DirectLiNGAM applied to $[X, y]$, pooled over locations) and CASSPAR-naive (version 0.1 of the first submission: DirectLiNGAM applied to $y$, then 2SLS; reproduced by `experiments/legacy`).

**The table and the figures in `experiments/paper_v1/` and `experiments/data_v1/` were computed with version 1.0 and have not been recomputed with version 1.1** (`merge_v1.py` and `make_paper.py` also read the version 1.0 results).

Results of version 1.0 (200 repetitions; median; spatially dependent covariates; relative error of $\hat A$ and MAE of $\hat\beta$):

| Setting | RE, CASSPAR-naive | RE, CASSPAR | MAE, LR | MAE, CASSPAR-naive | MAE, CASSPAR |
|---|---|---|---|---|---|
| Type 1 (spread from the center), $P=49$, $T=2000$ | 3.21 | 0.04 | 7.93 | 5.31 | 0.024 |
| Type 2 (left to right), $P=49$, $T=2000$ | 2.52 | 0.02 | 6.30 | 2.84 | 0.015 |
| Type 3 (queen, cyclic), $P=49$, $T=2000$ | 5.53 | 0.19 | 12.75 | 8.44 | 0.033 |
| Type 4 (flow + hub, cyclic), $P=49$, $T=2000$ | 5.12 | 0.11 | 2.06 | 1.65 | 0.022 |
| Type 3, $P=25$, $T=6000$ | 4.71 | 0.07 | 13.28 | 7.78 | 0.024 |

With $T \ge 1000$, the median MAE of $\hat\beta$ of CASSPAR 1.0 was 0.015–0.088 for all types and $P \in \{9, 25, 49\}$. Version 1.0 does not give a useful estimate with $P = 49$ and $T = 400$ ($N = 320$ training samples for $PK = 147$ covariates); then $\hat A = 0$ in most repetitions and $\hat\beta$ reduces to LR.

### Preliminary comparison on the same grid (version 1.1, only 3 seeds)

Spatially dependent covariates; medians of 200 seeds (1.0) and 3 seeds (1.1); all conditions in `experiments/data_v1_1/preliminary_revision.csv`.

| Setting | RE, 1.0 | RE, 1.1 | MAE of $\hat\beta$, 1.0 | MAE of $\hat\beta$, 1.1 |
|---|---|---|---|---|
| Type 1, $P=49$, $T=400$ | 1.00 | 0.020 | 5.060 | 0.004 |
| Type 1, $P=49$, $T=1000$ | 0.07 | 0.012 | 0.038 | 0.007 |
| Type 1, $P=49$, $T=2000$ | 0.04 | 0.011 | 0.024 | 0.003 |
| Type 2, $P=49$, $T=400$ | 1.00 | 0.009 | 5.166 | 0.005 |
| Type 2, $P=49$, $T=1000$ | 0.04 | 0.007 | 0.024 | 0.005 |
| Type 2, $P=49$, $T=2000$ | 0.02 | 0.004 | 0.015 | 0.002 |
| Type 3, $P=49$, $T=400$ | 1.00 | 0.198 | 12.663 | 0.019 |
| Type 3, $P=49$, $T=1000$ | 0.39 | 0.119 | 0.049 | 0.015 |
| Type 3, $P=49$, $T=2000$ | 0.19 | 0.092 | 0.033 | 0.007 |
| Type 4, $P=49$, $T=400$ | 1.00 | 0.225 | 0.752 | 0.043 |
| Type 4, $P=49$, $T=1000$ | 0.19 | 0.041 | 0.074 | 0.006 |
| Type 4, $P=49$, $T=2000$ | 0.11 | 0.021 | 0.022 | 0.004 |

### Small samples (version 1.1)

`python small_sample.py [--samples-per-candidate 12]`: $P=49$, $K=4$, $N=280$, sd($X\beta$)/sd($e$) = 0.5 and 1, 20 repetitions, median relative error of $\hat A$ (`experiments/data_v1_1/`):

| Type | `samples_per_candidate=50` (default) | `samples_per_candidate=12` |
|---|---|---|
| Type 1 | 0.08 / 0.07 | 0.08 / 0.07 |
| Type 2 | 0.04 / 0.03 | 0.04 / 0.03 |
| Type 3 | 1.00 / 0.91 | 0.35 / 0.33 |
| Type 4 | 0.20 / 0.19 | 0.19 / 0.20 |

With $N=280$, the bound $N/50$ admits only the 4 nearest neighbors, so structures with longer edges need a smaller `samples_per_candidate`.

The injection molding data of Section 4 of the paper are not included in this repository.

## Repository structure

```
casspar/              the library (casspar/casspar.py)
examples/             quickstart.py
experiments/          numerical example of the paper
experiments/legacy/   version 0.2 of the library, used only to reproduce CASSPAR-naive
```

See [CHANGELOG.md](CHANGELOG.md) for the changes from versions 0.1 and 0.2.

## License

[MIT](LICENSE)
