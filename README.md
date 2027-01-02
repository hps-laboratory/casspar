# CASSPAR

This repository contains the implementation and the numerical example of the paper:

> "CASSPAR: Causal Structure Search for the Spatial Autoregressive Model and Its Application to the Injection Molding Process"

**CASSPAR** (Causal Structure Search for the Spatial Autoregressive Model) estimates the causal relationships among locations using the spatial autoregressive (SAR) model

$$
y^{[n]} = A y^{[n]} + X^{[n]} \beta + \alpha + e^{[n]}, \qquad A = \rho W, \qquad n = 1, \dots, N.
$$

$A$ (the spatial weight matrix scaled by $\rho$) is regarded as the weighted adjacency matrix of a causal graph, which may be cyclic, and it is estimated from data together with $\beta$.

## Method (version 1.4.2)

**Step 1: spatial structure.** The disturbances $e_i = y_i - \sum_j a_{ij} y_j - \gamma_i^\top x_i$ (all variables centered at each location) are fitted by quasi-maximum likelihood **jointly** in $A$, the coefficients $\gamma_i$ of the covariates of each location, and the scales $\sigma_i$:

$$
\min_{A,\Gamma,\sigma}\; -\log|\det(I-A)| + \sum_i \Bigl\{\log\sigma_i + \frac{1}{N}\sum_n G(e_i^{[n]}/\sigma_i)\Bigr\},
$$

with $|a_{ij}| \le 1$ and $A$ restricted to a candidate support, started from $A = 0$ (L-BFGS-B). $\gamma_i$ are nuisance parameters (true value $\beta$).

- $G(u) = u^4/4$ for sub-Gaussian disturbances (negative excess kurtosis) and $\log\cosh u$ for super-Gaussian ones. The theory takes the sign as known (`disturbances="sub"` or `"super"`); by default (`"auto"`) it is estimated from the disturbances of a first fit with $\log\cosh$ on the smallest candidate support.
- The candidate supports are of two kinds. (i) The pairs within a distance $d$, for at most 5 distances whose mean number of candidates per location is at most $N/12$ (without `coords`: all pairs), and, for each $d$, the subset of these pairs that remains after the second stage of the adaptive Lasso described next. (ii) Supports without a distance limit from the adaptive Lasso: for $\lambda = c\sqrt{\log P/N}$, $c \in \{4, 2, 1, 0.5\}$, the objective above plus $\lambda\sum|a_{ij}|$ is minimized over all pairs, followed by a second fit with the weights $\log(NP^2)/(N|\hat a_{ij}|)$; each support is tried alone and joined with the nearest neighbors. Every candidate is fitted without a penalty, and the support is selected by 3-fold blocked cross-validation of the held-out quasi-likelihood. The Lasso only proposes candidates; consistency requires that $\lambda \to 0$ as $N \to \infty$, which holds for this choice, while the multipliers $c$ are arbitrary. `long_range=False` leaves out (ii).
- `covariate_effects` decides whether the $\gamma_i$ are common to all locations (`"common"`) or free (`"local"`). By default (`"auto"`), both are fitted and the one with the smaller cross-validation score is kept (`covariate_effects_`). Common coefficients are more accurate if the covariates have the same effect everywhere, but small differences among the locations are absorbed into $\hat A$.
- The final fit on the selected support adds the barrier $-\frac{1}{N}\sum_i \log(1 - \sum_j |a_{ij}|)$ to the objective (proposed by R. Tanaka; version 1.5 uses the weight $1/\sqrt N$), so that Assumption 3 below holds for $\hat A$. Its weight tends to zero, so $\hat A$ remains consistent if the assumptions hold. The selection of the support is not affected. `barrier=0` omits this step (version 1.4.1).
- `rho_unconstrained_` is the largest absolute row sum before this step. A value of 1 or more contradicts Assumption 3 and gives a warning. It should be reported together with `rho_`, because the barrier hides the problem but does not remove its cause.

Version 1.0 first regressed $y$ on the covariates of all locations (`n_locations * n_covariates` coefficients per location) and then estimated $A$ from the residuals. That needs $N > PK + 1$ and fails when $N$ is not much larger than $PK$, because the residuals have few degrees of freedom and become nearly Gaussian. The joint fit has at most $K$ covariate coefficients per location.

**Step 2: coefficients.** $\beta$ and $\alpha$ are estimated by least squares of $(I - \hat A) y$ on $[1, X]$. No instruments are needed because $\hat A$ is consistent.

$\rho$ and $W$ are reported as $\hat\rho = \max_i \sum_j |\hat a_{ij}|$ and $\widehat W = \hat A / \hat\rho$; any other scalar normalization gives the same $\hat A$, $\hat\beta$ and predictions.

### Assumptions and theoretical results

1. The errors $e_i$ are mutually independent and non-Gaussian, with finite fourth moments.
2. The covariates are independent of the errors, with finite fourth moments, and the covariance matrix of the covariates of each location is positive definite.
3. Diagonal dominance: $a_{ii} = 0$ and $\sum_{j \ne i} |a_{ij}| < 1$ for every row. This follows from $|\rho| < 1$ and $\max_i \sum_j |w_{ij}| \le 1$ (e.g. a row-standardized $W$). $W$ may be cyclic or symmetric.

Proposition 1: $A$ and $\beta$ are identified. Proposition 2: if the excess kurtoses of the errors are all negative and $G(u)=u^4/4$, then $\hat A$ (including the selected support), $\hat\beta$, $\hat\rho$ and $\widehat W$ are consistent, without any condition on the quasi-likelihood; if they are all positive, consistency holds under the condition that the minimizers of the population quasi-likelihood separate the errors. The results concern the global minimizer and a known sign of the kurtosis. The proofs are in the Supplementary Material of the paper.

Spatially correlated or Gaussian errors violate Assumption 1, and $\hat A$ is then not consistent. Part of the error correlation is absorbed into $\hat A$, so it may not be visible in the residuals; `rho_unconstrained_` $\ge 1$ is a warning sign.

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
model.support_type_           # "all" (pairs within d), "sparse" (subset of them), "lasso" or "lasso+near" (joined with the nearest neighbors)
model.locality_radius_        # selected distance d (None if a Lasso support was selected)
model.covariate_effects_      # "common" or "local"
model.disturbances_           # "sub" or "super" (sign of the kurtosis used for G)
model.predict(X_new)          # (I - A)^{-1} (X beta + alpha)
```

[examples/quickstart.py](examples/quickstart.py) fits a 5 × 5 grid with queen contiguity (cyclic) and spatially dependent covariates ($N = 2000$): the relative error of $\hat A$ is 0.067, and $\hat\beta = (1.253, -1.315, 6.371)$ against $\beta = (1.257, -1.321, 6.404)$.

## Numerical example (revised paper)

```bash
bash run_mac.sh check     # test, a few minutes
bash run_mac.sh           # everything, 200 seeds (macOS or Linux)
bash run_mac.sh small     # only the small samples
bash run_mac.sh grid      # only the examples of the paper
```

`run_mac.sh` prepares the environment of `uv.lock` in `.venv`, runs the steps below in parallel, and packs the results into `casspar_v1.4.2_results.zip`. It can be interrupted; the same command resumes. 100 seeds (`SEEDS=100`) took 97 core hours with version 1.4.1 on a MacBook Air M4, i.e. about 24 hours with 4 parallel runs (small samples 24 core hours, the examples of the paper 73). The steps can also be run one by one:

```bash
cd experiments
python monte_carlo.py revision --n-jobs 8   # 4 types x P {9,25,49} x T {400,1000,2000} x X {indep, spatial}, 200 seeds
python monte_carlo.py large_t --n-jobs 8    # P = 25, T = 6000
python small_sample.py --n-seeds 200 --n-jobs 8               # P = 49, K = 4, few samples
python finalize.py revision large_t                           # aggregate -> data_v1_4_2/
python make_paper.py                                          # figures and table of the paper -> paper_v1_4_2/
```

The baselines are computed with the same seeds. They do not depend on the version of CASSPAR; `--methods CASSPAR` leaves them out, and `finalize.py` then takes their aggregates over 200 seeds from `data_v1/`.

`run_one.py` runs one setting. The baselines are LR (least squares of $y$ on $X$, pooled over locations), LiNGAM (DirectLiNGAM applied to $[X, y]$, pooled over locations) and CASSPAR-naive (version 0.1 of the first submission: DirectLiNGAM applied to $y$, then 2SLS; reproduced by `experiments/legacy`).

The results of version 1.4.2 have not been computed yet. Results of version 1.4.1 (100 repetitions, seeds 0-99, also for the baselines; medians; spatially dependent covariates; relative error of $\hat A$ and MAE of $\hat\beta$; all conditions in `experiments/data_v1_4_1/`, figures in `experiments/paper_v1_4_1/`):

| Setting | RE, CASSPAR-naive | RE, CASSPAR | MAE, LR | MAE, CASSPAR-naive | MAE, CASSPAR |
|---|---|---|---|---|---|
| Type 1 (spread from the center), $P=49$, $T=2000$ | 3.22 | 0.003 | 7.91 | 5.05 | 0.003 |
| Type 2 (left to right), $P=49$, $T=2000$ | 2.51 | 0.001 | 6.29 | 2.49 | 0.003 |
| Type 3 (queen, cyclic), $P=49$, $T=2000$ | 5.50 | 0.052 | 12.72 | 8.39 | 0.008 |
| Type 4 (flow + hub, cyclic), $P=49$, $T=2000$ | 5.11 | 0.012 | 2.06 | 1.65 | 0.003 |
| Type 3 (queen, cyclic), $P=25$, $T=6000$ | 4.61 | 0.029 | 13.28 | 7.89 | 0.006 |

CASSPAR has the smallest median RE and MAE in all 72 conditions of the revision grid. With $T=400$ and spatially dependent covariates, it missed at least one edge of Type 4 in 33 to 39% of the repetitions. For these results the baselines were recomputed with the same 100 seeds (`monte_carlo.py --methods LR,LiNGAM,CASSPAR-naive`) and aggregated together with CASSPAR; `finalize.py` alone would take their 200-seed aggregates from `data_v1/`. The results of versions 1.0 and 1.1 are kept in `experiments/data_v1/`, `paper_v1/`, `data_v1_1/` and `paper_v1_1/`.

### Common or location-specific coefficients

Computed with version 1.3: the true coefficients vary among the locations with a coefficient of variation $h$; median relative error of $\hat A$ over 8 repetitions, $P=49$ (`experiments/data_v1_3/heterogeneity.csv`):

| Setting | $h$ | common | local | auto |
|---|---|---|---|---|
| Type 4, sd($X\beta$)/sd($e$) = 10, $N=800$ | 0 | 0.023 | 0.030 | 0.023 |
| Type 4, sd($X\beta$)/sd($e$) = 10, $N=800$ | 0.05 | 0.333 | 0.029 | 0.029 |
| Type 4, sd($X\beta$)/sd($e$) = 10, $N=800$ | 0.1 | 0.541 | 0.029 | 0.029 |
| Type 4, sd($X\beta$)/sd($e$) = 10, $N=800$ | 0.2 | 0.754 | 0.031 | 0.031 |
| Type 4, sd($X\beta$)/sd($e$) = 10, $N=800$ | 0.4 | 1.311 | 0.030 | 0.030 |
| Type 3, sd($X\beta$)/sd($e$) = 10, $N=800$ | 0 | 0.090 | 0.125 | 0.090 |
| Type 3, sd($X\beta$)/sd($e$) = 10, $N=800$ | 0.05 | 0.213 | 0.125 | 0.125 |
| Type 3, sd($X\beta$)/sd($e$) = 10, $N=800$ | 0.1 | 0.472 | 0.124 | 0.124 |
| Type 3, sd($X\beta$)/sd($e$) = 10, $N=800$ | 0.2 | 1.013 | 0.122 | 0.122 |
| Type 3, sd($X\beta$)/sd($e$) = 10, $N=800$ | 0.4 | 1.160 | 0.118 | 0.118 |
| Type 4, sd($X\beta$)/sd($e$) = 1, $N=280$ | 0 | 0.186 | 0.196 | 0.186 |
| Type 4, sd($X\beta$)/sd($e$) = 1, $N=280$ | 0.05 | 0.197 | 0.196 | 0.197 |
| Type 4, sd($X\beta$)/sd($e$) = 1, $N=280$ | 0.1 | 0.227 | 0.195 | 0.212 |
| Type 4, sd($X\beta$)/sd($e$) = 1, $N=280$ | 0.2 | 0.356 | 0.191 | 0.191 |
| Type 4, sd($X\beta$)/sd($e$) = 1, $N=280$ | 0.4 | 0.589 | 0.191 | 0.191 |
| Type 3, sd($X\beta$)/sd($e$) = 1, $N=280$ | 0 | 0.305 | 0.325 | 0.305 |
| Type 3, sd($X\beta$)/sd($e$) = 1, $N=280$ | 0.05 | 0.309 | 0.325 | 0.309 |
| Type 3, sd($X\beta$)/sd($e$) = 1, $N=280$ | 0.1 | 0.316 | 0.326 | 0.316 |
| Type 3, sd($X\beta$)/sd($e$) = 1, $N=280$ | 0.2 | 0.340 | 0.328 | 0.328 |
| Type 3, sd($X\beta$)/sd($e$) = 1, $N=280$ | 0.4 | 0.454 | 0.330 | 0.330 |

With equal effects ($h=0$), `"common"` had a smaller median error than version 1.1 in all 36 conditions of the revision grid with spatially dependent covariates (10 repetitions; the median of the paired ratios was below 1 in 35 of them; `experiments/data_v1_3/common_vs_local.csv`).

### Small samples and sources that affect all locations

`python small_sample.py`: $P=49$, $K=4$, $N=280$. "Source" is one location that affects all others; the common factor decays from that location and violates Assumption 1. Median relative error of $\hat A$ and share of the source in $\sum|\hat a_{ij}|$ over 5 repetitions (`experiments/data_v1_4/preliminary.csv`); the 200 repetitions have not been computed yet:

| Structure | sd($X\beta$)/sd($e$) | RE, 1.4 | RE, 1.3 | RE, 1.2 + auto | share, true | share, 1.4 | share, 1.2 + auto |
|---|---|---|---|---|---|---|---|
| Type 1 | 1 | 0.06 | 0.06 | 0.12 | 0.02 | 0.02 | 0.02 |
| Type 2 | 1 | 0.02 | 0.02 | 0.06 | 0.02 | 0.02 | 0.02 |
| Type 3 | 1 | 0.30 | 0.30 | 0.76 | 0.02 | 0.02 | 0.02 |
| Type 3 | 10 | 0.16 | 0.16 | 0.55 | 0.02 | 0.02 | 0.02 |
| Type 4 | 1 | 0.15 | 0.17 | 0.35 | 0.02 | 0.02 | 0.02 |
| Source only | 1 | 0.05 | 1.00 | 0.13 | 1.00 | 1.00 | 1.00 |
| Type 3 and source, 50:50 | 1 | 0.38 | 0.95 | 0.54 | 0.51 | 0.61 | 0.95 |
| Type 3 and source, 50:50 | 10 | 0.26 | 1.40 | 0.38 | 0.51 | 0.51 | 0.60 |
| Type 3 and source, 75:25 | 1 | 0.62 | 0.74 | 0.76 | 0.26 | 0.29 | 0.53 |
| Type 3 + common factor | 1 | 0.63 | 0.58 | 1.30 | 0.02 | 0.05 | 0.57 |
| 50:50 + common factor | 1 | 0.56 | 1.14 | 0.84 | 0.51 | 0.51 | 0.88 |
| Type 3, coefficients vary (h = 0.4) | 1 | 0.32 | 0.32 | 0.79 | 0.02 | 0.02 | 0.02 |
| Type 3, coefficients vary (h = 0.1) | 10 | 0.21 | 0.21 | 0.66 | 0.02 | 0.02 | 0.02 |

The table was computed with version 1.4.0 and 4-5 seeds. Version 1.4.1 with 100 seeds (medians, `experiments/data_v1_4_1/small_sample.csv`; "within $d$" is `long_range=False`):

| Structure, $N=280$ | sd($X\beta$)/sd($e$) | RE, 1.4.1 | RE, within $d$ | share, true | share, 1.4.1 |
|---|---|---|---|---|---|
| Type 1 | 0.5 / 1 | 0.07 / 0.06 | 0.07 / 0.06 | 0.02 | 0.02 |
| Type 2 | 0.5 / 1 | 0.04 / 0.03 | 0.04 / 0.03 | 0.02 | 0.02 |
| Type 3 | 0.5 / 1 | 0.33 / 0.31 | 0.33 / 0.31 | 0.02 | 0.02 |
| Type 4 | 0.5 / 1 | 0.20 / 0.18 | 0.20 / 0.18 | 0.02 | 0.02 |
| Source only | 1 | 0.04 | 0.67 | 1.00 | 1.00 |
| Type 3 and source, 50:50 | 1 | 0.37 | 0.89 | 0.51 | 0.61 |
| Type 3 and source, 50:50 | 10 | 0.25 | 1.30 | 0.51 | 0.51 |
| Type 3 and source, 75:25 | 1 | 0.63 | 0.75 | 0.26 | 0.30 |
| Type 3 + common factor | 1 | 0.61 | 0.61 | 0.02 | 0.05 |
| 50:50 + common factor | 1 | 0.56 | 1.04 | 0.51 | 0.50 |

Compared with version 1.4.0 on the same 100 seeds, the median RE of Type 4 changed from 0.29 to 0.20 (ratio 0.5) and from 0.17 to 0.18 (ratio 1).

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
