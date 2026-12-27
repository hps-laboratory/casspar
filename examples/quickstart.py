"""Minimal example of CASSPAR: a 5 x 5 grid with queen contiguity (cyclic), spatially dependent covariates."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import simulation as sim  # noqa: E402
from casspar import CASSPAR  # noqa: E402

cfg = sim.SimulationConfig(grid_size=5, W_type="queen", T=2000, K=3, rho=0.7, x_spatial=1.5)
W = sim.make_W(cfg)
beta = sim.make_beta(0, scale=10.0)[:3]
Y, X, _ = sim.simulate(cfg, W, beta, seed=0)  # Y: (T, P), X: (T, P, K)
coords = np.array([(i, j) for i in range(5) for j in range(5)], dtype=float)

model = CASSPAR(coords=coords).fit(Y, X)
A = model.adjacency_matrix_
off = ~np.eye(25, dtype=bool)
print("relative error of A:", np.linalg.norm((A - 0.7 * W)[off]) / np.linalg.norm(0.7 * W[off]))
print("beta (true):", np.round(beta, 3))
print("beta (est.):", np.round(model.coef_, 3))
print("rho = max row sum of |A|:", round(model.rho_, 3))
print("selected lambda:", model.lambda_, "| converged:", model.converged_)
