# Changelog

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
