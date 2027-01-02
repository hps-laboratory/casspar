# Changelog

## 1.4.2 (unreleased)

- The estimate on the selected support is fitted again with a logarithmic barrier on the absolute row sums (`barrier_ml`), started from the estimate without it, so that `rho_` < 1 (Assumption 3). The barrier was proposed by R. Tanaka (versions 1.2 and 1.5); here its weight is 1 / N instead of 1 / sqrt(N), and it is used only in the final fit, so the selected support is that of 1.4.1. `barrier=0` gives 1.4.1.
- New `rho_unconstrained_`: the largest absolute row sum without the barrier. The warning is based on it. The simulation scripts record it.
- `run_mac.sh` also computes the baselines, with the same seeds.

Why: for the injection-molding data, R. Tanaka reported rho = 6.56 and 3.75 with 1.4 (2027-01-01). In a check with the same idea and a slightly different treatment of the intercept (P = 49, N = 280, 14 conditions, 3 seeds), the median RE of A was the same as with 1.4.1 or slightly smaller without a common factor in the disturbances, and smaller with one (Type 3 + factor 0.64 to 0.53; 50:50 + factor 0.57 to 0.53). The barrier does not remove the cause of rho >= 1. Whether the injection-molding data show the concentration near the boss with 1.4.2 has not been checked.

Comparison with 1.5.0 (same data): 1.4.1 has the smaller median RE of A in all 72 conditions of the revision grid (3 seeds), by a factor of 1.04 to 12, mainly because 1.5.0 keeps many false edges. 1.5.0 is better for the 75:25 mixture with a source and for the 50:50 mixture with a common factor. With a strong common factor that spreads from one location and no source in A, 1.5.0 attributes 95% of the weights to that location (true share 2%) with rho = 0.65, whereas 1.4.1 gives 7% and rho > 1 (5 seeds).

## 1.4.1 (unreleased)

- For every candidate distance d, the second stage of the adaptive Lasso is also applied to the fit on M_d; the pairs it keeps are a further candidate (`support_type_` "sparse", new function `adaptive_support`). It replaces the BIC subsets, which 1.4.0 had removed.
- The floating-point warnings that numpy with Accelerate (macOS) raises in `slogdet` for regular matrices are suppressed.
- README: consistency requires lambda -> 0 (it was stated that it does not depend on lambda).

Why: without the BIC subsets, the error of Type 4 with weak covariate effects increased (P = 49, N = 280, sd(X beta) / sd(e) = 0.5: median RE of A over 10 seeds 0.19 in 1.3, 0.29 in 1.4.0, 0.19 in 1.4.1). This condition had not been checked for 1.4.0.

Check against 1.4.0: seed 0 of the 36 conditions of the revision grid with spatially dependent covariates gives the same A (common coefficients); of the 24 small-sample conditions (5 seeds) only Type 4 with N = 280 changes by more than 0.01. There the median RE falls for sd ratio 0.5 (0.28 to 0.19) and h = 0.4 (0.29 to 0.19), but rises for ratio 1, h = 0 (0.15 to 0.19) and h = 0.1 (0.19 to 0.21; the mean falls from 0.22 to 0.21).

Recomputed with 100 seeds (2027-01-01; `data_v1_4_1/`, `paper_v1_4_1/`; 10,400 runs without errors; baselines with the same seeds): the median RE of A and MAE of beta are smaller than those of all baselines in all 72 conditions. Type 4, N = 280, compared with 1.4.0 on the same seeds: median RE 0.29 to 0.20 (ratio 0.5), 0.17 to 0.18 (ratio 1).

## 1.4.0 (unreleased; based on 1.3.0)

Combines the distance-limited candidates of 1.3 with the adaptive Lasso without a distance limit, which R. Tanaka proposed for 1.2.0.

- New candidate supports: `lasso_supports` (adaptive Lasso over all pairs, four values of lambda proportional to sqrt(log P / N)), alone and joined with the nearest neighbors. All candidates are fitted without a penalty and compared by the held-out quasi-likelihood. `long_range=False` leaves them out.
- The second Lasso stage uses log(N P^2) / N instead of log(N) / N, because P (P - 1) pairs are searched. With log(N) / N, one to five false edges remained for T = 2,000 and doubled or tripled the error of Types 1 and 2.
- The BIC subsets (`prune_bic`) are removed. In 13 small-sample conditions the estimates with and without them were almost always identical, and they took about two thirds of the time. (Corrected in 1.4.1: Type 4 with sd(X beta) / sd(e) = 0.5 was not among these conditions and became worse.)
- The estimate is no longer replaced by zero if |a_ij| = 1 is reached; `rho_` >= 1 gives a warning instead (requested by R. Tanaka).
- `small_sample.py` has new scenarios (a source that affects all locations, common factor, varying coefficients), replaces `covariate_effects.py`, and resumes after an interruption.

Why: R. Tanaka reported (2026-12-28) that 1.3 does not show the concentration near the boss in the injection-molding data. With a source that affects all locations, 1.3 cannot represent the distant edges (RE 0.95 for a 50:50 mixture with Type 3), whereas 1.2 finds them but misses most of the edges between neighbors (0.54) and overstates the share of the source; 1.4 gives 0.38 (5 seeds; `experiments/data_v1_4/preliminary.csv`).

## 1.3.0 (unreleased; based on 1.1.0, not on 1.2.0)

- New option `covariate_effects`: the coefficients of the covariates in the A step are common to all locations (`"common"`, proposed by R. Tanaka for 1.2.0), free at each location (`"local"`, version 1.1), or chosen by the cross-validation score (`"auto"`, default).

Preliminary check (spatially dependent covariates): `"common"` reduced the median RE of A in all 36 conditions of the revision grid (10 seeds). If the true coefficients vary by 5% among the locations and sd(X beta) / sd(e) = 10, its RE rises from 0.02 to 0.33 (Type 4, P = 49, N = 800, 8 seeds), whereas `"local"` is unaffected; the cross-validation score chose `"local"` in all of these runs. The results in `data_v1_1/` are those of version 1.1. The scripts now write to `data_v1_3/` and `paper_v1_3/`; the 200 seeds have not been recomputed. New `experiments/covariate_effects.py`.

If the disturbances share a common factor, all versions report a false source location, and the choice between common and local coefficients does not prevent it; `rho_` >= 1 is a warning sign.

## 1.1.0 (2026-12-22): joint quasi-likelihood instead of the residualization

- A, location-specific coefficients gamma_i of the covariates (nuisance) and the scales are estimated jointly by quasi-ML of e = (I - A) y - [gamma_i' x_i]_i. The regression of y on the covariates of all locations (`residualize`, N > PK + 1) is removed. Everything else is unchanged: |a_ij| <= 1, start from A = 0, candidate supports M_d and their BIC subsets, 3-fold blocked cross-validation, A = 0 if the box is reached, beta by least squares of (I - A) y.
- The function G was chosen from the kurtosis of the residualized y. It is now chosen from the kurtosis of the estimated disturbances (`disturbances="auto"`), or given by the user (`"sub"`, `"super"`), as assumed in the theory.
- `quasi_ml`, `prune_bic` and `select_support` take (Y, X); new `is_sub_gaussian`, `disturbances_`.
- The bound on the candidate distances is |M_d| / P <= N / 12 (`samples_per_candidate=12`; it was 50).
- Refits that start from an earlier estimate (BIC path, cross-validation) are minimized in whitened coordinates, and in the box only if the result leaves it. A fit is 4-6 times faster and RE agrees to about four decimals.
- `run_mac.sh` recomputes the numerical example; `finalize.py` replaces `merge_v1.py`.
- New `experiments/small_sample.py`; `monte_carlo.py` has `--x-spatial` and writes to `results/v1_1_<grid>`.

Why: R. Tanaka reported (2026-12-22) that version 1.0 returned A = 0 for the injection-molding data (N = 250-300, P = 49, K = 4, so PK = 196). With so few degrees of freedom the residuals become nearly Gaussian (excess kurtosis about -0.1 instead of -1.2 for uniform disturbances) and the fit runs into |a_ij| = 1.

Small samples (`small_sample.py`, P = 49, K = 4, N = 280, sd(X beta) / sd(e) = 0.5 and 1, 20 seeds; version 1.0 gave A = 0 in the median of all of these conditions in a check with 6 seeds):
- Median RE of A: Type 1 0.08 / 0.07, Type 2 0.04 / 0.03, Type 4 0.20 / 0.19.
- Type 3 failed with the bound N / 50, 1.00 / 0.91: it admits only d = 1, but the edges extend to sqrt(2). With N / 12 it is 0.35 / 0.33 and the other types are unchanged.

Paper results recomputed with 200 seeds (2026-12-26; `data_v1_1/`, `paper_v1_1/`; 16,000 runs without errors): the median RE of A and MAE of beta are smaller than those of version 1.0 and of all baselines in all 72 conditions of the revision grid. A = 0 was never returned, and the sign of the kurtosis was wrong in 4 runs.

## 1.0.0 (2026-12-20): simplified algorithm

One estimator, no options except the coordinates of the locations and the cross-validation settings.

1. Residualization by least squares (needs N > PK + 1).
2. Quasi-ML of r = A r + e with |a_ij| <= 1, started from A = 0, on the candidate supports M_d (pairs within distance d) and their BIC subsets; the support is chosen by 3-fold blocked cross-validation of the held-out quasi-likelihood.
3. beta by least squares of (I - A) y on [1, X]. rho = max_i sum_j |a_ij| and W = A / rho are reported.

Removed (git history and `experiments/legacy/casspar_v02.py` keep them): CASSPAR-DAG (DirectLiNGAM + adaptive Lasso), FastICA with the row assignment and unit-diagonal normalization, the failure check (`max_violation`), the acyclicity index kappa and the estimator choice, the HSIC diagnostics (`diagnose`), the MAD threshold, EBIC, ridge residualization, bootstrap aggregation, the nonnegativity restriction, sample splitting, 2SLS with spatial-lag instruments, and the choice between row-standardization and the max-row-sum normalization. The package no longer depends on `lingam` (only the experiments do).

Why (pilot, 10 seeds, spatially dependent covariates, Types 1-4, P = 9-49, T = 400-6000):
- Starting the quasi-ML from FastICA gave the same median RE as starting from zero in 27 of 28 conditions (the remaining one was better from zero) and took about 5 times longer, so FastICA, the row assignment and the failure check are unnecessary. The bound |a_ij| <= 1 already excludes the permuted ICA solutions (Proposition 1).
- BIC pruning within M_d helped for the sparse Types 1, 2 and 4 (e.g. Type 2, P = 25, T = 1000: RE 0.077 -> 0.048) but hurt the dense Type 3 (0.246 -> 0.453, true edges of 0.0875 were removed). Letting the cross-validation choose between M_d and its BIC subset took the better of the two in every condition (BIC subset for Types 1, 2, 4; M_d for Type 3).
- Least squares of (I - A) y on X gave a smaller or similar beta error than 2SLS in most conditions (e.g. Type 3, P = 49, T = 1000: 0.042 vs 0.824) and needs no instruments and no normalization.
- The new estimator also handles the acyclic Types 1 and 2, so the estimator choice by kappa (which failed for Type 4) is unnecessary.

Full numerical example (`monte_carlo.py --grid revision|large_t`, 200 seeds; aggregates in `experiments/data_v1/`, figures and table in `experiments/paper_v1/`):
- RE of A is the same with spatially independent and spatially dependent covariates (medians agree to two decimals).
- Median RE with T = 1000 / 2000: Type 1 P = 49: 0.07 / 0.04; Type 2 P = 49: 0.04 / 0.02; Type 3 P = 25: 0.24 / 0.14, P = 49: 0.39 / 0.19; Type 4 P = 49: 0.19 / 0.11. P = 25, T = 6000: 0.02, 0.01, 0.07, 0.04 (Types 1-4).
- Median MAE of beta (spatially dependent covariates) 0.015-0.088 for all types and P with T >= 1000; LR and LiNGAM 2.06-15.63, CASSPAR-naive 1.23-11.34.
- Failure: P = 49, T = 400 (N = 320, PK = 147): A = 0 in 51-99.5% of the repetitions.

## 0.2.0 (revision of the paper)

### Validation of the procedure used for the injection-molding data (R. Tanaka, Slack 2026-12-19)

- New options of `CASSPAR`: `bootstrap_aggregate="median_then_prune"` (median of the unpruned bootstrap ICA estimates, then one support selection), `nonnegative=True` (negative elements of the Step-1 estimate set to zero; a sign restriction), `ebic_gamma` (extended BIC). Defaults unchanged. The docstring of `ridge_alpha` now states that a fixed per-sample penalty makes Step 1 inconsistent.
- `experiments/tanaka_variants.py` compares the variants on the same data sets and ICA fits (Types 1-4, x_spatial 1.5, P = 25 with T = 1000/2000/6000 and P = 49 with T = 1000/2000; 20 seeds, 10 for P = 49, T = 1000). Summary in `data_v3/tanaka_variants.csv`, Supplementary Table S3 (`paper_v3/tab_variants.tex`).
- Findings: the nonnegativity restriction never increased the error of A (0 of 360 data sets; it is a projection) but increased the beta error for Type 3; the MAD threshold was worse than BIC in all 20 conditions; the bootstrap median improved RE by at most 0.002 and failed when N was not large relative to P (P = 49, T = 2000: RE 0.93-1.00 vs 0.03-0.48); ridge with alpha = 1e-2 biased all conditions with T >= 2000. With P = 49 and T = 1000 (800 training samples, the regime of the injection-molding data) no variant recovered W.

### Type 4 and recomputation with `normalization="auto"`

- New spatial structure Type 4 (`W_type="hub"`) in `simulation.py`: flow from left to right with weight 0.4 plus a hub at the lower-left corner that receives equal weights (sum one) from all locations within distance 2.5; cyclic (two-cycle between the hub and its right neighbor) and not row-standardized (largest row sum one).
- All grids recomputed with `normalization="auto"` and Types 1-4 (`run_norm.py`, `merge_norm.py`; aggregates in `data_v3/`, figures and tables in `paper_v3/`). `run_one` records the chosen normalization (`norm_<method>`) and both structural residuals, and saves the Step-1 estimates (`save_A`); `phase2_both.py` recomputes Step 2 with both normalizations and `compare_normalization.py` summarizes them (`data_v3/revision/normalization_compare.csv`). Diagnostics: only Type 4 recomputed (independent of the normalization). Splitting grid: 50 seeds.
- Findings: Type 4 with spatially dependent covariates, P = 25 / 49, T = 2000: MAE of beta of CASSPAR-ICA 0.030 / 0.058 with auto vs 0.141 / 0.233 with row-standardization. The auto choice is unreliable when the two normalizations are close (34-100% correct with independent covariates, negligible loss) and with few samples (Type 4, P = 49, T = 1000, CASSPAR-ICA-cv: 0.113 vs 0.087 with row). kappa < 0.05 chose CASSPAR-DAG for the cyclic Type 4 in all data sets (kappa <= 0.022).

### Normalization of rho W (following the discussion with R. Tanaka, 2026-12-15)

- New option `normalization` of `CASSPAR`: `"row"` (row-standardization, the SAR convention), `"max_row"` (divide rho W by its largest absolute row sum, so that the largest absolute row sum of W is one and Assumption 3 reads |rho| < 1; keeps the relative sizes of the rows), `"auto"` (default: step 2 is run with both, and the one with the smaller mean square of the structural residual y - rho W y - X beta - alpha on the fitted samples is adopted; ties, e.g. a zero estimate, keep `"row"`), `"none"`. The choice is in `normalization_`, the residuals in `normalization_scores_`. Motivation: in the injection-molding data, a location that receives many edges is weakened by the row-standardization.
- Exploratory study (`experiments/normalization/norm_study.py`, 20 seeds, spatially dependent covariates): with a structure whose rows differ in total weight (Type 4: chain with row sum 0.4 plus a hub with row sum 1), `max_row` reduced the MAE of beta from 0.162 to 0.021 (P = 25, T = 2000, CASSPAR-ICA); with the row-standardized Types 1-3, `row` was better (e.g. Type 1, P = 25, T = 1000, CASSPAR-DAG: 0.016 vs 0.086). The structural-residual criterion chose the normalization with the smaller beta error in every case without a tie (ties: ICA failed, both estimates zero).
- New option `max_violation` (default 0.1; None disables) for the failure check of CASSPAR-ICA without the locality constraint.

### Locality constraint of CASSPAR-ICA

- New option `candidate_mask` of `CASSPAR` and `diagnose` (and helper `neighbor_mask(coords, radius)`): rho W may be nonzero only for the candidate pairs. rho W is estimated by quasi-ML restricted to the candidates, started from zero and from the ICA estimate (the better admissible fit is kept), and the support is then selected by BIC within the candidates. The ICA estimate is only a starting value, so the failure check is not applied. Default None (unchanged behavior).
- Experiments: variant `CASSPAR-ICA-local` (radius 2 grid units; true neighbors within sqrt 2), added to the revision and large_t grids by `add_local.py` (200 seeds). Medians with spatially dependent covariates: P = 49, T = 1000: relative error 0.08 / 0.07 / 0.65 for Types 1-3 (CASSPAR-ICA: 1.00, failed); Type 3, P = 25: 0.45 / 0.22 for T = 1000 / 2000 (0.59 / 0.26); P = 49, T = 2000: 0.30 (0.47). No useful estimate with T = 400 and P >= 25. MAE of beta for Type 2 increases slightly (P = 25, T = 1000: 0.044 vs 0.017).
- `candidate_mask="auto"` (with `coords`): the radius is chosen by K-fold cross-validation (contiguous blocks, K = 3) of the held-out quasi-likelihood, among the distinct inter-location distances from the smallest radius giving every location a candidate to the largest one with at most N / 50 candidates per location (N: all samples, for which the factor was calibrated) (`candidate_radii`, `select_radius`). ICA is run once per fold. If no radius is feasible, the estimate is set to zero with a warning. Chosen radius in `locality_radius_`, scores in `cv_scores_`.
- Experiments: variant `CASSPAR-ICA-cv` (`candidate_mask="auto"`) for the revision grid with spatially dependent covariates (200 seeds; `add_local.py revision 2 --cv --x-spatial 1.5`, merged into `results/mc_revision_final`). In the paper, "CASSPAR-ICA (local)" is this variant. Medians: P = 49, T = 1000: 0.08 / 0.06 / 0.62 for Types 1-3; P = 25, T = 400: 0.18 / 0.12 for Types 1-2 (CASSPAR-DAG 0.48 / 0.38; fixed d = 2: 0.94 / 0.30); Type 3, P = 25: 0.45 / 0.23 for T = 1000 / 2000; P = 49, T = 2000: 0.32. For Type 3 the chosen radius contained the true neighbors in every repetition except T = 400 with P >= 25.
- Cross-validation score corrected to match the paper and its consistency proof (Supplementary Material, Proposition S1): the held-out quasi-likelihood now uses the quasi-ML scales of the training blocks (it used the standard deviations of the training residuals), and `G` is fixed for all folds and radii by the sign of the pooled excess kurtosis of the residuals. `_quasi_ml(..., return_scale=True)` returns the scales. The CASSPAR-ICA-cv results were recomputed (the previous ones are kept in `results/mc_revision_cv_stdscale`).
- An exploratory check showed that removing the failure check of the unconstrained ICA does not help (most estimates still end at zero through the box constraint; the others are mostly worse than zero).

### Support selection of CASSPAR-ICA
- `prune_threshold` now defaults to `"bic"`: the support of the ICA estimate is chosen by BIC along a threshold path, each candidate support being refitted by quasi-maximum likelihood of the ICA model (`_prune_ebic`, `_quasi_ml`). The MAD threshold (`"auto"`) assumed that more than half of the off-diagonal elements are zero and removed every element of a dense W (e.g. Type 3 with P = 9). If more than 10% of the rows of the ICA estimate contain an element with |a_ij| >= 1, which contradicts the diagonal dominance, ICA is regarded as having failed and the estimate is set to zero with a warning. `diagnose` uses the same rule.
- The quasi-ML refit is bounded to |a_ij| <= 1 (implied by Assumption 3). Without the bound, the unit-diagonal parametrization let a row of A grow without limit, and 2.3% of the runs of the revision grid (mostly Type 3 with P = 9) gave diverged estimates (relative error > 3). A support whose fit reaches the bound is not selected; if none remains, the estimate is set to zero with a warning.
- Results (medians, 200 seeds): relative error of CASSPAR-ICA for Type 3 with P = 25 is 1.00 / 0.60 / 0.26 / 0.08 for T = 400 / 1000 / 2000 / 6000 (MAD pruning: 1.00 / 0.84 / 0.50 / 0.10); with P = 9 it is 0.64 / 0.27 / 0.14 (MAD: 1.00, every element removed). rho_hat of CASSPAR-ICA for Type 3 is 0.63-0.70 whenever ICA did not fail (MAD: at most 0.52). The rule kappa < 0.05 chose the correct estimator in all 1,200 data sets of the diagnostics grid.
- Experiments: `run_one(only=...)` and `rerun_ica.py` recompute CASSPAR-ICA in stored results; `experiments/sample_size/` holds the exploratory comparisons of estimators and pruning rules.

### Corrections after an external review
- `spectral_norm_normalize` now defaults to False: W is nonnegative and row-standardized as in the paper, and `rho_` is the common row sum of `rho W`. Dividing by the largest singular value made `rho_` depend on the noise of the estimated W (upward bias). The true W of the simulation is now row-standardized only, and all grids were rerun.
- 2SLS rewritten with an SVD-based least-squares solver and a constant column in the instruments: the previous version projected onto a rank-deficient QR basis, dropped the constant from the first stage (biased intercept and rho for non-centered data) and could fail with `LinAlgError`.
- `acyclicity_index` returns NaN (not 0) for a zero matrix, so that a fully pruned ICA estimate is no longer classified as a DAG. `diagnose` also returns `kappa_unpruned`, `n_nonzero_ica` and, with `n_bootstrap`, a bootstrap interval `kappa_ci`.
- Error message of the residualization corrected (`n_samples > n_locations * n_covariates + 1`); guard against a degenerate ICA unmixing matrix.
- Experiments: sample splitting is compared in a separate grid (`splitting`); the other grids use V = 1.

### Method
- Step 1 partials out the covariates of all locations through the reduced form of the SAR model (`residualize=True`, default). The residual `r = (I - rho W)^{-1} e` satisfies `r = rho W r + e` whatever the spatial dependence of X, so that the assumptions of LiNGAM hold. Version 0.1 applied DirectLiNGAM to Y itself, which is biased when X is spatially dependent.
- New estimator `method="ica"` (CASSPAR-ICA) for symmetric or cyclic W: FastICA, row permutation by linear assignment (justified by the strict diagonal dominance of `I - rho W`), unit-diagonal scaling and MAD-based pruning (`prune_threshold`).
- New `diagnose()` and `acyclicity_index()`: acyclicity index `kappa` (rule: `method="dag"` if `kappa < 0.05`) and HSIC tests of the estimated errors.
- Step 2 supports sample splitting (`n_splits`). The default is `n_splits=None` (no splitting), as in the revised paper, because splitting was less accurate in the numerical example.
- `ridge_alpha` for the partialling-out regression with few samples.
- 2SLS uses `lstsq`; `rho` is set to 0 when the estimated W is zero.

### Implementation
- `casspar._fast_lingam.FastDirectLiNGAM`: vectorized DirectLiNGAM (same result as `lingam.DirectLiNGAM(measure="pwling")`, about 10 times faster).

### Experiments
- Spatially dependent covariates (`x_spatial`), grids `revision`, `large_t` and `diagnostics` (200 seeds), aggregated results in `experiments/data_v2/`.
- `make_paper_v2.py` and `make_supp_S1.py` produce the figures and tables of the revised paper (`experiments/paper_v2/`).
- `examples/CASSPAR.ipynb` covers CASSPAR-ICA and the diagnostics.

## 0.1.0
- Initial version (first submission of the paper).
