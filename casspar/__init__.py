"""
CASSPAR: Causal Structure Search for the Spatial Autoregressive Model.
"""

from .casspar import CASSPAR, candidate_radii, is_sub_gaussian, neighbor_mask, prune_bic, quasi_ml, select_support

__all__ = ["CASSPAR", "candidate_radii", "neighbor_mask", "prune_bic", "quasi_ml", "is_sub_gaussian",
           "select_support"]

__version__ = "1.1.0"
