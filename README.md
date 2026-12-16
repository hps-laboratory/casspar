# CASSPAR

This repository contains the implementation and the numerical example of the paper:

> "CASSPAR: Causal Structure Search for the Spatial Autoregressive Model and Its Application to the Injection Molding Process"

**CASSPAR** (Causal Structure Search for the Spatial Autoregressive Model) estimates the causal relationships among locations using the spatial autoregressive (SAR) model:

$$
y^{[n]} = \rho W y^{[n]} + X^{[n]} \beta + e^{[n]}, \qquad n = 1, \dots, N.
$$

The spatial weight matrix $W$ is regarded as the adjacency matrix of a causal graph, and it is estimated directly from data together with $\rho$ and $\beta$.

## Method (version 0.2)

**Step 1 (phase 1 of the paper): estimation of $A = \rho W$.**
The covariates of *all* locations are partialled out through the reduced form of the SAR model,

$$
y = \Pi \xi + r, \qquad \Pi = (I - A)^{-1} \otimes \beta^\top, \qquad r = (I - A)^{-1} e,
$$

where $\xi$ stacks the covariates of all locations. $\Pi$ is estimated by least squares, and the residual satisfies $r = A r + e$ **whatever the spatial dependence of $X$**. $A$ is then estimated from the residuals by

- `method="dag"` (**CASSPAR-DAG**): [DirectLiNGAM](https://github.com/cdt15/lingam), which assumes that $W$ is a directed acyclic graph (DAG), or
- `method="ica"` (**CASSPAR-ICA**): FastICA (log-cosh contrast). The permutation of the rows of the unmixing matrix is fixed by the linear assignment that maximizes $\sum_i \log|u_{\pi(i) i}|$, and the scaling by the unit diagonal of $I - A$. $W$ may be symmetric or cyclic. The support of the estimate is then selected by BIC along a threshold path, each candidate support being refitted by quasi-maximum likelihood of the ICA model under $|a_{ij}| \le 1$ (`prune_threshold="bic"`); a support whose fit reaches this bound is not selected; this does not assume that $W$ is sparse. If more than 10% of the rows of the ICA estimate contain an element with $|a_{ij}| \ge 1$ (impossible under the diagonal dominance below), ICA is regarded as having failed (too few samples) and the estimate is set to zero with a warning.
- **Locality constraint** (`candidate_mask`, CASSPAR-ICA only): if $\rho W$ can be nonzero only between nearby locations, give the candidate pairs (e.g. `neighbor_mask(coords, radius)`). Then $\rho W$ is estimated by quasi-maximum likelihood restricted to the candidates, started from zero and from the ICA estimate, and the support is selected within the candidates. The ICA estimate is only a starting value, so the method also works when the unconstrained ICA fails. The candidates must contain the true neighbors. With `candidate_mask="auto"` and `coords`, the radius is chosen by 3-fold cross-validation (contiguous blocks) of the held-out quasi-likelihood among the inter-location distances whose mean number of candidates per location is at most $N/50$ ($N$: number of samples) (`select_radius`, `candidate_radii`); if even the smallest radius exceeds this, the estimate is set to zero with a warning (too few samples). Under finite fourth moments and the conditions of the consistency of CASSPAR-ICA, the selected radius contains the true neighbors with probability tending to one (Proposition S1 of the Supplementary Material of the paper).

$\widehat W$ is obtained from $\widehat A$ by one of two normalizations (`normalization`): row-standardization (rows estimated as zero are kept as zero), for which $\rho$ is the common row sum of $A$, or division by the largest absolute row sum, for which $\rho = \max_i \sum_j |a_{ij}|$ and the relative sizes of the rows are kept. By default (`"auto"`) Step 2 is run with both and the one with the smaller mean square of the structural residuals is adopted. Row-standardization changes the model when the rows of $A$ have different sums, e.g. at a location that receives the effects of many locations (Kelejian & Prucha, 2010). (Version 0.1 also divided $\widehat W$ by its largest singular value; this is available as `spectral_norm_normalize=True` but is not used in the paper.)

**Step 2 (phase 2): estimation of $\rho$ and $\beta$** by two-stage least squares (2SLS) with the instruments $[1, X, \widehat W X, \dots, \widehat W^L X]$. Both stages use an SVD-based least-squares solver, so the estimator is well defined when the instruments are linearly dependent (e.g. $\widehat W^\ell = O$ beyond the longest path of a DAG). By default (`n_splits=None`, $V = 1$ in the paper) the $\widehat W$ estimated from all samples is used. With `n_splits >= 2`, the spatial lag and the instruments of each sample are built with a $\widehat W$ estimated from the other folds, so that the instruments are exogenous in finite samples; this was less accurate in the numerical example because each $\widehat W$ is estimated from fewer samples.

### Assumptions and theoretical results

1. The errors $e$ are non-Gaussian and mutually independent across locations.
   $W$ has a zero diagonal, so that $a_{ii} = 0$.
2. The covariates are independent of the errors, have finite second moments and a positive definite covariance matrix, and `n_samples > n_locations * n_covariates + 1` (needed to partial them out after centering; otherwise use `ridge_alpha > 0`).
3. CASSPAR-ICA (diagonal dominance): $\sum_{j \ne i} |a_{ij}| < 1$ for every row, i.e., $I - A$ is strictly diagonally dominant by rows. This follows from $|\rho| < 1$ and $\max_i \sum_j |w_{ij}| \le 1$ (a nonnegative row-standardized $W$, or $W$ divided by its largest absolute row sum). (Stability in the usual sense, $\lim_t A^t = 0$, is not sufficient when cycles intersect.)
4. CASSPAR-DAG (acyclicity): $W$ is a DAG.

Under these assumptions the paper shows that $A$ and $\beta$ are identified for a DAG (Proposition 1) and, without acyclicity, under the stability condition (Proposition 2; the diagonal dominance removes the permutation indeterminacy of ICA, which refines Lacerda et al., 2008). Proposition 3 gives the validity of the IV stage, and Proposition 4 the consistency of Step 1, including the residualization, the row assignment and the pruning, under conditions on DirectLiNGAM and FastICA taken from the literature. The proofs are in the Supplementary Material of the paper.

### Choosing between CASSPAR-DAG and CASSPAR-ICA

`casspar.diagnose(Y, X)` fits both estimators and returns

- `kappa`: the acyclicity index, i.e., the share of the squared elements of the ICA estimate that contradict the causal order of DirectLiNGAM. It is close to 0 for a DAG. **The paper adopts CASSPAR-DAG when `kappa < 0.05` and CASSPAR-ICA otherwise.** `kappa` is NaN when all elements of the ICA estimate are pruned (small `n_locations`, or few samples relative to `n_locations`); acyclicity then cannot be assessed, and `kappa_unpruned` (before pruning, including estimation noise) is only a rough guide. `n_nonzero_ica` is the number of nonzero elements of the ICA estimate.
- `kappa_ci` (with `n_bootstrap=B`): bootstrap percentile interval of `kappa` (both estimators are refitted on resampled residuals).
- `indep_dag`, `indep_ica`: the proportion of location pairs whose estimated errors are dependent by the HSIC test at the 5% level (about 0.05 under independence). This test has low power against a wrong acyclicity assumption, so use it to check the independence of the errors rather than to choose the estimator.

Version 0.1 (the first submission of the paper: DirectLiNGAM applied to $Y$ itself, called **CASSPAR-naive** in the revised paper) is reproduced by `CASSPAR(residualize=False)`. It is biased when the covariates are spatially dependent.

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

The library itself (`casspar/`) depends only on `numpy`, `scipy`, `scikit-learn` and `lingam`. The `experiments` extra adds the packages for the numerical example and the notebooks.

## Usage

See [examples/CASSPAR.ipynb](examples/CASSPAR.ipynb) for a tutorial (DAG and symmetric spatial structures, diagnostics).

```python
from casspar import CASSPAR, diagnose

d = diagnose(Y, X)                  # Y: (n_samples, n_locations), X: (n_samples, n_locations, n_covariates)
method = "dag" if d["kappa"] < 0.05 else "ica"

model = CASSPAR(method=method, random_state=0)
model.fit(Y, X)

model.adjacency_matrix_             # estimated rho W
model.spatial_weight_matrix_        # estimated W
model.rho_, model.coef_             # estimated rho and beta
model.predict(X_new)                # (I - rho W)^{-1} X beta

# locality constraint for CASSPAR-ICA: rho W may be nonzero only within a distance of 2
from casspar import neighbor_mask
model = CASSPAR(method="ica", candidate_mask=neighbor_mask(coords, 2.0)).fit(Y, X)   # coords: (n_locations, 2)
# radius chosen by cross-validation
model = CASSPAR(method="ica", candidate_mask="auto", coords=coords).fit(Y, X)
model.locality_radius_, model.cv_scores_
```

The model has a common intercept, and non-centered data are handled. If the means differ by location for reasons not explained by the model, center Y and X location by location (`Y - Y.mean(axis=0)`). **Do not scale Y location by location** (e.g. `StandardScaler` on the columns of Y): this changes $\rho W$ into $D^{-1} \rho W D$ and makes $\beta$ location dependent. To scale, divide Y and each covariate by a single standard deviation pooled over the samples and locations, as in the numerical example.

| Major parameter | Default | Description |
|---|---|---|
| `method` | `"dag"` | `"dag"`: DirectLiNGAM, `"ica"`: ICA without the acyclicity assumption |
| `residualize` | True | Partial out the covariates of all locations before Step 1 (`False`: version 0.1) |
| `ridge_alpha` | 0.0 | Ridge penalty of the partialling-out regression (for small samples) |
| `n_splits` | None | Number of folds of the sample splitting in Step 2 (`None`: no splitting, $V = 1$) |
| `row_standardize` | True | Row-standardize the estimate of $\rho W$ to obtain $\widehat W$ |
| `spectral_norm_normalize` | False | Also divide $\widehat W$ by its largest singular value (version 0.1) |
| `prune_threshold` | `"bic"` | Support selection of the ICA estimate (`"bic"`: BIC with quasi-ML refits; `"auto"`: threshold $3 \times 1.4826 \times$ MAD of version 0.2.0, which assumes that more than half of the elements are zero) |
| `normalization` | "auto" | How rho W is split into rho and W: `"row"` (row-standardization), `"max_row"` (divide by the largest absolute row sum; keeps rows that receive many edges), `"auto"` (the one with the smaller structural residual in step 2) |
| `max_violation` | 0.1 | Failure check of CASSPAR-ICA (proportion of rows of the ICA estimate with an element of absolute value at least 1); None disables it |
| `candidate_mask` | None | Locality constraint of CASSPAR-ICA: boolean matrix of the pairs $(i, j)$ for which $\rho w_{ij}$ may be nonzero (see `neighbor_mask`), or `"auto"` (radius by cross-validation; needs `coords`) |
| `coords`, `cv_folds`, `samples_per_candidate`, `max_radii` | None, 3, 50, 5 | Settings of `candidate_mask="auto"` |
| `n_lags` | 10 | Maximum power $L$ of $\widehat{W}$ in the instruments |
| `n_bootstrap` | None | If > 1, $\widehat{W}$ is the median of the Step 1 estimates on bootstrap samples |
| `random_state` | | Passed to DirectLiNGAM and FastICA |

| Attribute | Description |
|---|---|
| `adjacency_matrix_` | Estimate of $\rho W$ (the quantity identified in Step 1) |
| `spatial_weight_matrix_` | $\widehat{W}$ after normalization (used in Step 2) |
| `causal_order_` | Causal order of the locations (`method="dag"` only) |
| `rho_`, `coef_`, `intercept_` | Estimated $\rho$, $\beta$ and intercept |

## Numerical example (revised paper, version 0.2)

[experiments/numerical_example.ipynb](experiments/numerical_example.ipynb) shows the results of the revised numerical example. It compares `LR`, `LiNGAM`, `CASSPAR-v0.1` (CASSPAR-naive in the paper), `CASSPAR-DAG` and `CASSPAR-ICA` on four spatial structures (Type 1: spread from the center, DAG; Type 2: flow from left to right, DAG; Type 3: queen adjacency, symmetric/cyclic; Type 4: flow from left to right with weight 0.4 plus a hub at the lower-left corner that receives the effects of all locations within distance 2.5, cyclic and not row-standardized), with covariates that are independent over locations (`x_spatial=0`) or spatially smoothed (`x_spatial=1.5`).

```bash
cd experiments
python run_norm.py revision            # P=9,25,49; T=400,1000,2000; Types 1-4; both X settings (14,400 runs, 200 seeds)
python run_norm.py revision --only CASSPAR-ICA-cv --x-spatial 1.5 --tag cv   # CASSPAR-ICA (local), 7,200 runs
python run_norm.py large_t && python run_norm.py large_t --only CASSPAR-ICA-cv --x-spatial 1.5 --tag cv   # P=25, T=6000
python run_norm.py diagnostics         # acyclicity index and independence tests (P=25, T=2000/6000)
python run_norm.py splitting           # Step 2 with (V=2) and without (V=1) splitting, P=49 (50 seeds)
python merge_norm.py revision large_t splitting   # merge the CV variant and aggregate -> data_v3/<grid>
python phase2_both.py revision && python compare_normalization.py   # Step 2 with both normalizations from the saved Step-1 estimates
python make_paper_v2.py                # figures and tables of Section 3 of the paper -> paper_v3/
```

The full grids take many hours (about a day on two cores). Results are appended to `results/norm_<grid>/results.jsonl` run by run, so an interrupted run resumes where it stopped; the Step-1 estimates are saved in `results/norm_<grid>/A/`. The aggregated results (200 seeds; splitting: 50 seeds) are bundled in `experiments/data_v3/`, so the figures can be regenerated without running the simulation. For the diagnostics grid, only Type 4 was run with this version; the diagnostics of Types 1-3 do not depend on the normalization and are taken from the previous run (`results/mc_diagnostics_bic`). The results of the earlier version with row-standardization only are kept in `data_v2/`.

The grids `revision`, `large_t` and `diagnostics` use Step 2 without sample splitting ($V = 1$). The grid `splitting` runs Step 2 with two-fold splitting (columns without suffix) and without splitting (columns `*_nosplit`, the same $\widehat W$) for Supplementary Table S2.

Main results (medians over 200 seeds, `normalization="auto"`):

- With spatially dependent covariates, the relative error of $\widehat{\rho W}$ of CASSPAR-naive is 2.2–5.9 (worse than estimating zero), whereas CASSPAR-DAG and CASSPAR-ICA are as accurate as with independent covariates (medians differ by at most 0.01).
- For the cyclic Type 3, only CASSPAR-ICA recovers $W$: its relative error is 0.64, 0.27, 0.14 ($P = 9$) and 1.00, 0.60, 0.26 ($P = 25$) for $T = 400$, 1,000, 2,000, and 0.08 for $P = 25$, $T = 6000$. A value of 1.00 means that the failure check set $\widehat A$ to zero (more samples needed); this happens with $P \ge 25$, $T = 400$ and with $P = 49$, $T = 1000$.
- Type 4 (rows of different sums): with spatially dependent covariates and $T = 2000$, the MAE of $\widehat\beta$ of CASSPAR-ICA is 0.030 ($P = 25$) and 0.058 ($P = 49$), against 0.141 and 0.233 with row-standardization of the same $\widehat A$ and about 2.07 for LR. The auto choice picked the normalization with the smaller error in 98% of the runs without a tie.
- For Types 1-3 with spatially dependent covariates, the auto choice mostly keeps row-standardization; with independent covariates it often picks the max-row-sum normalization, but the two give nearly the same error there (median differences at most 0.005 for Types 1, 2 and 4 with $P \ge 25$, $T \ge 1000$). Under the max-row-sum normalization $\widehat\rho$ estimates the largest absolute row sum of $\rho W$ and is biased upward by the estimation error (e.g., 0.87 for Type 2, $P = 49$, $T = 1000$, independent covariates); $\widehat\rho \widehat W$ and $\widehat\beta$ are not affected by the scale.
- The rule `kappa < 0.05` chose the correct estimator in all 1,200 data sets of Types 1-3 in the diagnostics grid, but chose CASSPAR-DAG for all 400 data sets of the cyclic Type 4 (kappa at most 0.022), whose cycle has small weights; the MAE of $\widehat\beta$ was then 0.18 (DAG) instead of 0.03 (ICA) for $T = 2000$.
- CASSPAR-ICA (local) for Type 4 gives a relative error of 0.21 with $P = 49$, $T = 1000$ (CASSPAR-ICA fails), although the bound $N/50$ admits only $d \le 2$ and excludes the long edges into the hub (true edges up to 2.5).

| File | Content |
|---|---|
| `simulation.py` | Data generating process (four spatial structures, covariates from a random DAG, optional spatial smoothing) |
| `run_one.py` | One run: data generation, LR / LiNGAM / CASSPAR variants, evaluation, diagnostics |
| `monte_carlo.py` | All conditions and seeds of a grid (resumable) |
| `aggregate.py` | Median, IQR, mean and standard deviation over seeds |
| `run_norm.py`, `merge_norm.py` | Grids of the current version (normalization auto, Types 1-4), resumable |
| `phase2_both.py`, `compare_normalization.py` | Step 2 with both normalizations from the saved Step-1 estimates |
| `make_paper_v2.py`, `make_supp_S1.py` | Figures and tables of the revised paper (`paper_v3/`) |
| `make_revision_figures.py`, `summarize_revision.py` | All metrics (`figures_v2/`, `data_v2/SUMMARY.md`) |
| `plotting.py` | Plotting functions |
| `make_figures.py`, `data/` | Figures and results of the first submission (version 0.1) |

### First submission (version 0.1)

`experiments/data/` and `make_figures.py` reproduce the figures of the first submission:

```bash
python make_figures.py                      # PDF files in experiments/figures/ from experiments/data/
```

## Implementation notes

Step 1 uses `casspar._fast_lingam.FastDirectLiNGAM`, a vectorized DirectLiNGAM that gives the same causal order and adjacency matrix as `lingam.DirectLiNGAM(measure="pwling")` and is about 10 times faster.

## Repository structure

```
casspar/        the library (casspar/casspar.py, casspar/_fast_lingam.py)
examples/       tutorial notebook
experiments/    numerical example of the paper
```

## Relation to lingam

CASSPAR builds on the [lingam](https://github.com/cdt15/lingam) package and follows its conventions: fitted attributes are properties with a trailing underscore, and `random_state` is used as in DirectLiNGAM.

## License

[MIT](LICENSE)
