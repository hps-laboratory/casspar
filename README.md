# CASSPAR

This repository contains the implementation and the numerical example of the paper:

> "CASSPAR: Causal Structure Search for the Spatial Autoregressive Model and Its Application to the Injection Molding Process"

**CASSPAR** (Causal Structure Search for the Spatial Autoregressive Model) estimates the causal relationships among locations using the spatial autoregressive (SAR) model

$$
y^{[n]} = \rho W y^{[n]} + X^{[n]} \beta + \alpha + e^{[n]}, \qquad n = 1, \dots, N.
$$

$A = \rho W$ (the spatial weight matrix scaled by $\rho$) is regarded as the weighted adjacency matrix of a causal graph, which may be cyclic, and it is estimated from data together with $\beta$.

## Method (version 1.5)

**Step 1. Estimate the spatial structure.** For each candidate matrix $A$, regress $(I-A)y$ on the covariates by least squares. Let $e_i$ denote the residual at location $i$. Estimate $A$ and the scales $\sigma_i$ by minimizing

$$
-\log|\det(I-A)|+\sum_i\left[\log\sigma_i+\frac{1}{N}\sum_n G(e_i^{[n]}/\sigma_i)\right]
-\frac{1}{\sqrt N}\sum_i\log\left(1-\sum_j |a_{ij}|\right)+\lambda\sum_{i\ne j}|a_{ij}|.
$$

The diagonal entries of $A$ are fixed at zero. A log barrier keeps the sum of the absolute weights in each row below one.

$G(u) = u^4/4$ for sub-Gaussian disturbances (negative excess kurtosis) and $\log\cosh u$ for super-Gaussian ones. The theory takes the sign as known (`disturbances="sub"` or `"super"`); by default (`"auto"`) it is estimated from the disturbances of a first fit with $\log\cosh$.

**Step 1-1. Lasso.** Use Lasso to select connections among all ordered pairs of distinct locations. Cross-validation selects a multiplier from a fixed grid. The penalty $\lambda$ is this multiplier times the zero-solution threshold divided by $\sqrt{N}$. If the threshold stays bounded in probability, $\lambda$ tends to zero in probability as $N$ grows.

**Step 1-2. Post-Lasso.** Re-estimate the weights of the connections selected in Step 1-1.

**Step 2: coefficients.** $\beta$ and $\alpha$ are estimated by least squares of $(I - \hat A) y$ on $[1, X]$.

**Step 3.** $\rho$ and $W$ are reported as $\hat\rho = \max_i \sum_j |\hat a_{ij}|$ and $\widehat W = \hat A / \hat\rho$; any other scalar normalization gives the same $\hat A$, $\hat\beta$ and predictions.

### Assumptions and theoretical results

1. The errors $e_i$ are mutually independent and non-Gaussian, with finite fourth moments.
2. The covariates are independent of the errors, with finite fourth moments, and the covariance matrix of the covariates of each location is positive definite.
3. Diagonal dominance: $a_{ii} = 0$ and $\sum_{j \ne i} |a_{ij}| < 1$ for every row. This follows from $|\rho| < 1$ and $\max_i \sum_j |w_{ij}| \le 1$ (e.g. a row-standardized $W$). $W$ may be cyclic or symmetric.

Proposition 1: $A$ and $\beta$ are identified.

Spatially correlated or Gaussian errors violate Assumption 1, and $\hat A$ is then not consistent. Part of the error correlation is absorbed into $\hat A$, so it may not be visible in the residuals.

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

The library (`casspar/`) depends only on `numpy`, `scipy`, `joblib` and `scikit-learn`. The `experiments` extra adds the packages for the numerical example (including `lingam` for the baselines).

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
model.lambda_                 # full-data Lasso penalty
model.lambda_multiplier_      # chosen from lambda_multipliers
model.converged_              # includes pilot fits and cross-validation
model.covariate_effects_      # "common" or "local"
model.disturbances_           # "sub" or "super" (sign of the kurtosis used for G)
model.predict(X_new)          # (I - A)^{-1} (X beta + alpha)
```

[examples/quickstart.py](examples/quickstart.py) fits a 5 × 5 grid with queen contiguity (cyclic) and spatially dependent covariates ($N = 2000$).

The `covariate_effects` option controls how Step 1 estimates $A$.

- `"common"` (default) uses the same regression coefficients at all locations.
- `"local"` allows the coefficients to vary by location.
- `"auto"` compares these options by quasi-likelihood on held-out samples. Only this option adds an outer round of blocked cross-validation. Each training split repeats Steps 1-1 and 1-2.

For comparison, `long_range=False` runs the version 1.4.0 distance-only estimator without the log barrier.

## Numerical example (revised paper)

```bash
bash run_mac.sh check     # test, a few minutes
bash run_mac.sh           # everything, 200 seeds (macOS or Linux)
bash run_mac.sh small     # only the small samples
bash run_mac.sh grid      # only the examples of the paper
```

`run_mac.sh` prepares the environment of `uv.lock` in `.venv`, runs the steps below in parallel, and packs the results into `casspar_v1.5_results.zip`. It can be interrupted; the same command resumes. The default is 200 seeds. To run a three-seed pilot, run `SEEDS=3 bash run_mac.sh` in a clean checkout, or use:

```bash
cd experiments
python monte_carlo.py revision --n-seeds 3 --n-jobs 8
python monte_carlo.py large_t --n-seeds 3 --n-jobs 8
python small_sample.py --n-seeds 3 --n-jobs 8
python finalize.py revision large_t
python make_paper.py --n-jobs 4
```

`run_one.py` runs one setting. The baselines are LR (least squares of $y$ on $X$, pooled over locations), LiNGAM (DirectLiNGAM applied to $[X, y]$, pooled over locations) and CASSPAR-naive (version 0.1 of the first submission: DirectLiNGAM applied to $y$, then 2SLS; reproduced by `experiments/legacy`).

### Preliminary results (version 1.5)

The tables report medians over three runs per setting for version 1.5. **RE** measures the relative error of $\hat A$ using the Frobenius norm. **MAE** measures the mean absolute error of $\hat\beta$. Lower values are better for both.

[Figures and tables](experiments/paper_v1_5/) · [Main results](experiments/data_v1_5/revision/) · [Large samples](experiments/data_v1_5/large_t/) · [Small samples](experiments/data_v1_5/small_sample.csv)

**Spatially dependent covariates.** The training set contains 80% of the $T$ samples. CASSPAR uses common coefficients. All methods in a row use the same runs.

| Setting | Runs | RE, naive | RE, CASSPAR | MAE, LR | MAE, naive | MAE, CASSPAR |
|---|---:|---:|---:|---:|---:|---:|
| Type 1, $P=49$, $T=2000$ | 3 | 2.177 | 0.039 | 4.026 | 1.521 | 0.032 |
| Type 2, $P=49$, $T=2000$ | 3 | 1.786 | 0.014 | 3.218 | 0.979 | 0.013 |
| Type 3, $P=49$, $T=2000$ | 3 | 4.528 | 0.121 | 6.436 | 3.976 | 0.118 |
| Type 4, $P=49$, $T=2000$ | 3 | 3.358 | 0.051 | 1.042 | 0.896 | 0.022 |
| Type 3, $P=25$, $T=6000$ | 3 | 3.453 | 0.059 | 6.644 | 3.519 | 0.052 |

### Common or location-specific coefficients

These simulations use $P=49$ locations. The coefficient of variation $h$ measures how much the true coefficients vary across locations. At $h=0$, all locations have the same coefficients. The signal-to-noise ratio is $\mathrm{SNR}=\mathrm{sd}(X\beta)/\mathrm{sd}(e)$. The last three columns report RE for each `covariate_effects` option.

| Structure | SNR | $N$ | $h$ | Runs | Common (default) | Local | Auto |
|---|---:|---:|---:|---:|---:|---:|---:|
| Type 4 | 10 | 800 | 0 | 3 | 0.069 | 0.087 | 0.069 |
| Type 4 | 10 | 800 | 0.05 | 3 | 0.141 | 0.087 | 0.087 |
| Type 4 | 10 | 800 | 0.1 | 3 | 0.295 | 0.087 | 0.087 |
| Type 4 | 10 | 800 | 0.2 | 3 | 0.780 | 0.088 | 0.088 |
| Type 4 | 10 | 800 | 0.4 | 3 | 1.417 | 0.090 | 0.090 |
| Type 3 | 10 | 800 | 0 | 3 | 0.165 | 0.195 | 0.165 |
| Type 3 | 10 | 800 | 0.05 | 3 | 0.201 | 0.194 | 0.194 |
| Type 3 | 10 | 800 | 0.1 | 3 | 0.443 | 0.194 | 0.194 |
| Type 3 | 10 | 800 | 0.2 | 3 | 0.817 | 0.197 | 0.197 |
| Type 3 | 10 | 800 | 0.4 | 3 | 1.253 | 0.189 | 0.189 |
| Type 4 | 1 | 280 | 0 | 3 | 0.258 | 0.282 | 0.258 |
| Type 4 | 1 | 280 | 0.05 | 3 | 0.253 | 0.289 | 0.253 |
| Type 4 | 1 | 280 | 0.1 | 3 | 0.267 | 0.289 | 0.267 |
| Type 4 | 1 | 280 | 0.2 | 3 | 0.326 | 0.288 | 0.326 |
| Type 4 | 1 | 280 | 0.4 | 3 | 0.472 | 0.276 | 0.276 |
| Type 3 | 1 | 280 | 0 | 3 | 0.397 | 0.432 | 0.397 |
| Type 3 | 1 | 280 | 0.05 | 3 | 0.397 | 0.437 | 0.397 |
| Type 3 | 1 | 280 | 0.1 | 3 | 0.408 | 0.438 | 0.408 |
| Type 3 | 1 | 280 | 0.2 | 3 | 0.422 | 0.437 | 0.422 |
| Type 3 | 1 | 280 | 0.4 | 3 | 0.548 | 0.448 | 0.448 |

### Small samples and sources that affect all locations

These simulations use $P=49$ locations, $K=4$ covariates and $N=280$ samples. **Type 3** connects neighboring locations. A **source** is one location that affects all others. A 75:25 mixture gives 75% weight to Type 3 and 25% to the source.

**Source share** is the fraction of the total absolute weight in $A$ that falls in the source column. Adding a common factor to the errors makes them dependent across locations, violating Assumption 1.

[Version 1.4.1](experiments/data_v1_4_1/preliminary.csv) selects common or location-specific coefficients automatically (five runs). Version 1.5 uses common coefficients (three runs). A dash marks a setting missing from the 1.4.1 results.

| Structure | SNR | Runs, 1.5 | RE, 1.4.1 | RE, 1.5 | True share | Share, 1.4.1 | Share, 1.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Type 1 | 1 | 3 | 0.062 | 0.159 | 0.021 | 0.021 | 0.021 |
| Type 2 | 1 | 3 | 0.024 | 0.092 | 0.024 | 0.024 | 0.025 |
| Type 3 | 1 | 3 | 0.304 | 0.397 | 0.020 | 0.019 | 0.020 |
| Type 4 | 0.5 | 3 | 0.192 | 0.222 | 0.022 | 0.022 | 0.025 |
| Type 4 | 1 | 3 | 0.186 | 0.258 | 0.022 | 0.023 | 0.021 |
| Type 3 | 10 | 3 | — | 0.304 | 0.020 | — | 0.019 |
| Source only | 1 | 3 | 0.047 | 0.349 | 1.000 | 1.000 | 0.745 |
| Type 3 and source, 50:50 | 1 | 3 | 0.377 | 0.373 | 0.505 | 0.609 | 0.462 |
| Type 3 and source, 50:50 | 10 | 3 | 0.260 | 0.295 | 0.505 | 0.509 | 0.465 |
| Type 3 and source, 75:25 | 1 | 3 | 0.618 | 0.475 | 0.262 | 0.290 | 0.220 |
| Type 3 + common factor | 1 | 3 | 0.630 | 0.867 | 0.020 | 0.051 | 0.123 |
| 50:50 + common factor | 1 | 3 | 0.565 | 0.492 | 0.505 | 0.514 | 0.482 |

For the 50:50 mixture at SNR 1, version 1.5 recovered 70% of the true neighboring edges and 100% of the true distant edges. Of the estimated edges, 50% were true edges. The row-sum constraint does not rule out a spurious source when disturbances share a common factor.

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
