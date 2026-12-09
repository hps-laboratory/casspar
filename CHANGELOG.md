# Changelog

## 0.2.0 (revision of the paper)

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
