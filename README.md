# CASSPAR

This repository contains the implementation and the numerical example of the paper:

> "CASSPAR: Causal Structure Search for the Spatial Autoregressive Model and Its Application to the Injection Molding Process"

**CASSPAR** (Causal Structure Search for the Spatial Autoregressive Model) estimates the causal relationships among locations using the spatial autoregressive (SAR) model

$$
y^{[n]} = \rho W y^{[n]} + X^{[n]} \beta + \alpha + e^{[n]}, \qquad n = 1, \dots, N.
$$

The spatial weight matrix $W$ describes a directed graph that may be cyclic.

## Method (version 1.2)

**Step 1. Estimate the spatial structure.** Write $A=\rho W$. For the disturbances

$$
e_i^{[n]}(A)=y_i^{[n]}-\sum_{j\ne i}a_{ij}y_j^{[n]}-x_i^{[n]\top}\beta(A)-\alpha(A),
$$

estimate $A$ and the scales $\sigma_i$ by penalized quasi-maximum likelihood. For each trial $A$, compute the common coefficients $\beta(A)$ and $\alpha(A)$ by pooled least squares as in Step 3. With $a_{ii}=0$ and $r_i=\sum_{j\ne i}|a_{ij}|<1$, solve

$$
\min_{A,\,\sigma_i>0}\; -\log|\det(I-A)| +
\sum_i\left\{\log\sigma_i+\frac{1}{N}\sum_n G\!\left(\frac{e_i^{[n]}(A)}{\sigma_i}\right)
-\frac{\log(1-r_i)}{\sqrt N}\right\}
+\lambda\sum_{i\ne j}\omega_{ij}|a_{ij}|.
$$

$G(u)=u^4/4$ for sub-Gaussian disturbances (negative excess kurtosis) and $\log\cosh u$ for super-Gaussian ones. The sign can be specified with `disturbances="sub"` or `"super"`. By default (`"auto"`), it is estimated from the disturbances of a preliminary fit with $\log\cosh$.

**Step 1-1. Lasso.** Set $\omega_{ij}=1$ for all off-diagonal pairs. Select $\lambda$ from the candidate values by cross-validation and refit on the full sample to obtain $\hat A^{(1)}$.

**Step 1-2. Adaptive Lasso.** Refit with $\lambda=\log(N)/N$ and $\omega_{ij}=1/|\hat a_{ij}^{(1)}|$ for nonzero entries of $\hat A^{(1)}$. Keep the remaining entries fixed at zero.

**Step 2. Estimate the coefficients.** Estimate $\beta$ and $\alpha$ by least squares of $(I-\hat A)y$ on $[1,X]$, pooling samples and locations.

**Step 3. Recover $\rho$ and $W$.** Report $\hat\rho=\max_i\sum_j|\hat a_{ij}|$ and $\widehat W=\hat A/\hat\rho$ when $\hat\rho>0$. Otherwise return a zero matrix.

### Assumptions and theoretical results

1. The errors $e_i$ are mutually independent and non-Gaussian, with finite fourth moments.
2. The covariates are independent of the errors, with finite fourth moments, and the covariance matrix of the covariates of each location is positive definite.
3. Diagonal dominance: $a_{ii} = 0$ and $\sum_{j \ne i} |a_{ij}| < 1$ for every row. This follows from $|\rho| < 1$ and $\max_i \sum_j |w_{ij}| \le 1$ (e.g. a row-standardized $W$). $W$ may be cyclic or symmetric.

Proposition 1: $A$ and $\beta$ are identified. Consistency of the two-stage penalized estimator requires separate analysis.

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
model = CASSPAR().fit(Y, X)

model.adjacency_matrix_       # estimated A = rho W
model.coef_, model.intercept_ # estimated beta and alpha
model.rho_                    # max_i sum_j |a_ij|
model.spatial_weight_matrix_  # A / rho
model.lambda_                 # selected Lasso penalty
model.converged_              # includes cross-validation and disturbance selection
model.disturbances_           # "sub" or "super" (sign of the kurtosis used for G)
model.predict(X_new)          # (I - A)^{-1} (X beta + alpha)
```

Use `lambda_grid` to specify the candidate Lasso penalties.

[examples/quickstart.py](examples/quickstart.py) fits a 5 × 5 grid with queen contiguity (cyclic) and spatially dependent covariates ($N = 2000$): the relative error of $\hat A$ is 0.084, and $\hat\beta = (1.281, -1.343, 6.511)$ against $\beta = (1.257, -1.321, 6.404)$.

## Numerical example (revised paper)

```bash
bash run_mac.sh check     # test
bash run_mac.sh           # everything, 200 seeds (macOS or Linux)
```

`run_mac.sh` prepares the environment of `uv.lock` in `.venv`, runs the steps below in parallel, and packs the results into `casspar_v1.2_results.zip`. It can be interrupted; the same command resumes. The steps can also be run one by one:

```bash
cd experiments
python monte_carlo.py revision --methods CASSPAR --n-jobs 8   # 4 types x P {9,25,49} x T {400,1000,2000} x X {indep, spatial}, 200 seeds
python monte_carlo.py large_t --methods CASSPAR --n-jobs 8    # P = 25, T = 6000
python small_sample.py --n-seeds 200 --n-jobs 8               # P = 49, K = 4, N = 280
python finalize.py revision large_t                           # aggregate, add the baselines of data_v1 -> data_v1_2/
python make_paper.py                                          # figures and table of the paper -> paper_v1_2/
```

The baselines do not depend on the version of CASSPAR; their aggregates over the same 200 data sets are taken from `data_v1/`. `monte_carlo.py` without `--methods` recomputes them.

`run_one.py` runs one setting. The baselines are LR (least squares of $y$ on $X$, pooled over locations), LiNGAM (DirectLiNGAM applied to $[X, y]$, pooled over locations) and CASSPAR-naive (version 0.1 of the first submission: DirectLiNGAM applied to $y$, then 2SLS; reproduced by `experiments/legacy`).

### Preliminary results (version 1.2)

The [preliminary CSVs](experiments/data_v1_2/) use seeds 0–2 for all methods. To reproduce them from `experiments/`:

```bash
for grid in revision large_t; do
    python monte_carlo.py "$grid" --n-seeds 3 --n-jobs 8 --tag preview
    python aggregate.py "results/v1_2_${grid}_preview" --out "data_v1_2/$grid"
done
python make_paper.py
```

The table shows medians for spatially dependent covariates. RE measures relative error in $\hat A$ and MAE measures error in $\hat\beta$.

| Setting | RE, CASSPAR-naive | RE, CASSPAR | MAE, LR | MAE, CASSPAR-naive | MAE, CASSPAR |
|---|---|---|---|---|---|
| Type 1 (spread from the center), $P=49$, $T=2000$ | 2.18 | 0.010 | 4.03 | 1.52 | 0.006 |
| Type 2 (left to right), $P=49$, $T=2000$ | 1.79 | 0.002 | 3.22 | 0.98 | 0.003 |
| Type 3 (queen, cyclic), $P=49$, $T=2000$ | 4.53 | 0.146 | 6.44 | 3.98 | 0.072 |
| Type 4 (flow + hub, cyclic), $P=49$, $T=2000$ | 3.36 | 0.025 | 1.04 | 0.90 | 0.006 |
| Type 3 (queen, cyclic), $P=25$, $T=6000$ | 3.45 | 0.053 | 6.64 | 3.52 | 0.030 |

The injection molding data of Section 4 of the paper are not included in this repository.

## Repository structure

```
casspar/              the library (casspar/casspar.py)
examples/             quickstart.py
experiments/          numerical example of the paper
experiments/legacy/   version 0.2 of the library, used only to reproduce CASSPAR-naive
```

See [CHANGELOG.md](CHANGELOG.md) for the version history.

## License

[MIT](LICENSE)
