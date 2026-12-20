"""
CASSPAR: Causal Structure Search for the Spatial Autoregressive Model.
"""

from .casspar import CASSPAR, candidate_radii, neighbor_mask, prune_bic, quasi_ml, residualize, select_support

__all__ = ["CASSPAR", "candidate_radii", "neighbor_mask", "prune_bic", "quasi_ml", "residualize", "select_support"]

__version__ = "1.0.0"
