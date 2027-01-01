"""
CASSPAR: Causal Structure Search for the Spatial Autoregressive Model.
"""

from .casspar import (CASSPAR, adaptive_support, candidate_radii, is_sub_gaussian, lasso_supports, neighbor_mask, quasi_ml,
                      select_support)

__all__ = ["CASSPAR", "candidate_radii", "neighbor_mask", "adaptive_support", "lasso_supports", "quasi_ml", "is_sub_gaussian",
           "select_support"]

__version__ = "1.5.0"
