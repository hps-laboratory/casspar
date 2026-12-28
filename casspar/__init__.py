"""
CASSPAR: Causal Structure Search for the Spatial Autoregressive Model.
"""

from .casspar import CASSPAR, candidate_radii, is_sub_gaussian, neighbor_mask, lasso_supports, quasi_ml, select_support

__all__ = ["CASSPAR", "candidate_radii", "neighbor_mask", "lasso_supports", "quasi_ml", "is_sub_gaussian",
           "select_support"]

__version__ = "1.4.0"
