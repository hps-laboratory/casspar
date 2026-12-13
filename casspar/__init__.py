"""
CASSPAR: Causal Structure Search for the Spatial Autoregressive Model.
"""

from .casspar import CASSPAR, acyclicity_index, diagnose, neighbor_mask

__all__ = ["CASSPAR", "acyclicity_index", "diagnose", "neighbor_mask"]

__version__ = "0.2.0"
