"""
CASSPAR: Causal Structure Search for the Spatial Autoregressive Model.
"""

from .casspar import CASSPAR, acyclicity_index, diagnose, neighbor_mask, select_radius, candidate_radii

__all__ = ["CASSPAR", "acyclicity_index", "diagnose", "neighbor_mask", "select_radius", "candidate_radii"]

__version__ = "0.2.0"
