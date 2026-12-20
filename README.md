# CASSPAR

This repository contains the implementation and the numerical example of the paper:

> "CASSPAR: Causal Structure Search for the Spatial Autoregressive Model and Its Application to the Injection Molding Process"

**CASSPAR** (Causal Structure Search for the Spatial Autoregressive Model) estimates the causal relationships among locations using the spatial autoregressive (SAR) model

$$
y^{[n]} = A y^{[n]} + X^{[n]} \beta + \alpha + e^{[n]}, \qquad A = \rho W, \qquad n = 1, \dots, N.
$$

$A$ (the spatial weight matrix scaled by $\rho$) is regarded as the weighted adjacency matrix of a causal graph, which may be cyclic, and it is estimated from data together with $\beta$.

## Method (version 1.0)

**Step 1: residualization.** By the reduced form $y = \Pi\xi + r$, $r = (I-A)^{-1} e$, where $\xi$ stacks the covariates of all locations, $\Pi$ is estimated by least squares and the residual $\hat r = y - \hat\Pi \xi$ is computed. This removes the covariates whatever their spatial dependence. It requires `n_samples > n_locations * n_covariates + 1`.

**Step 2: spatial structure.** $r = A r + e$ is an ICA model with unmixing matrix $I - A$. $A$ is estimated by quasi-maximum likelihood, parameterized by $A$ itself, restricted to $|a_{ij}| \le 1$ and to a candidate support, and started from $A = 0$ (L-BFGS-B). The contrast is $\log\cosh$, or $u^4/4$ if the residuals are on average sub-Gaussian (negative excess kurtosis).

- With `coords`, the candidate supports are the pairs within a distance $d$ (locality), for at most 5 distances $d$ whose mean number of candidates per location is at most $N/50$, and, for each $d$, the subset chosen by BIC along a threshold path. The support is selected by 3-fold blocked cross-validation of the held-out quasi-likelihood. Without `coords`, the candidates are all pairs and their BIC subset.
- If the selected fit reaches $|a_{ij}| = 1$, which is impossible under Assumption 3 below, $\hat A = 0$ is returned with a warning (too few samples).

No FastICA, row assignment of the ICA solution, DAG assumption, or normalization choice is needed: under Assumption 3 every row-permuted ICA solution has an element of modulus greater than 1, and the box $|a_{ij}| \le 1$ excludes it (Proposition 1 of the paper).

**Step 3: coefficients.** $\beta$ and $\alpha$ are estimated by least squares of $(I - \hat A) y$ on $[1, X]$. No instruments are needed because $\hat A$ is consistent.

$\rho$ and $W$ are reported as $\hat\rho = \max_i \sum_j |\hat a_{ij}|$ and $\widehat W = \hat A / \hat\rho$; any other scalar normalization gives the same $\hat A$, $\hat\beta$ and predictions.

### Assumptions and theoretical results

1. The errors $e_i$ are mutually independent and non-Gaussian, with finite fourth moments.
2. The covariates are independent of the errors, with finite fourth moments and a positive definite covariance matrix.
3. Diagonal dominance: $a_{ii} = 0$ and $\sum_{j \ne i} |a_{ij}| < 1$ for every row. This follows from $|\rho| < 1$ and $\max_i \sum_j |w_{ij}| \le 1$ (e.g. a row-standardized $W$). $W$ may be cyclic or symmetric.

Proposition 1: $A$ and $\beta$ are identified. Proposition 2: under one condition on the population quasi-likelihood (its minimizers separate the errors), $\hat\Pi$, $\hat A$ (including the selected support), $\hat\beta$, $\hat\rho$ and $\widehat W$ are consistent. The proofs are in the Supplementary Material of the paper.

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
model.predict(X_new)          # (I - A)^{-1} (X beta + alpha)
```

[examples/quickstart.py](examples/quickstart.py) fits a 5 × 5 grid with queen contiguity (cyclic) and spatially dependent covariates ($N = 2000$): the relative error of $\hat A$ is 0.12, and $\hat\beta = (1.246, -1.308, 6.335)$ against $\beta = (1.257, -1.321, 6.404)$.

## Numerical example (revised paper)

```bash
cd experiments
python monte_carlo.py --grid revision --methods CASSPAR --n-jobs 2   # 4 types x P {9,25,49} x T {400,1000,2000} x X {indep, spatial}, 200 seeds
python monte_carlo.py --grid large_t --methods CASSPAR --n-jobs 2    # P = 25, T = 6000
python merge_v1.py revision large_t                                  # add the baselines (LR, LiNGAM, CASSPAR-naive)
python make_paper.py                                                 # figures and table of the paper -> paper_v1/
```

`run_one.py` runs one setting. The baselines are LR (least squares of $y$ on $X$, pooled over locations), LiNGAM (DirectLiNGAM applied to $[X, y]$, pooled over locations) and CASSPAR-naive (version 0.1 of the first submission: DirectLiNGAM applied to $y$, then 2SLS; reproduced by `experiments/legacy`).

Results (200 repetitions; median; spatially dependent covariates; relative error of $\hat A$ and MAE of $\hat\beta$):

| Setting | RE, CASSPAR-naive | RE, CASSPAR | MAE, LR | MAE, CASSPAR-naive | MAE, CASSPAR |
|---|---|---|---|---|---|
| Type 1 (spread from the center), $P=49$, $T=2000$ | 3.21 | 0.04 | 7.93 | 5.31 | 0.024 |
| Type 2 (left to right), $P=49$, $T=2000$ | 2.52 | 0.02 | 6.30 | 2.84 | 0.015 |
| Type 3 (queen, cyclic), $P=49$, $T=2000$ | 5.53 | 0.19 | 12.75 | 8.44 | 0.033 |
| Type 4 (flow + hub, cyclic), $P=49$, $T=2000$ | 5.12 | 0.11 | 2.06 | 1.65 | 0.022 |
| Type 3, $P=25$, $T=6000$ | 4.71 | 0.07 | 13.28 | 7.78 | 0.024 |

The residualized data, and hence $\hat A$, do not depend on the spatial dependence of the covariates. With $T \ge 1000$, the median MAE of $\hat\beta$ of CASSPAR was 0.015–0.088 for all types and $P \in \{9, 25, 49\}$. CASSPAR does not give a useful estimate with $P = 49$ and $T = 400$ ($N = 320$ training samples for $PK = 147$ covariates); then $\hat A = 0$ in most repetitions and $\hat\beta$ reduces to LR.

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
