"""Supplementary Fig. S1 of the revised paper: true W of Type 3 (cyclic) and its estimates
by CASSPAR-DAG and CASSPAR-ICA for different numbers of samples T
(P = 25, spatially dependent explanatory variables, single run: data seed 0, estimation seed 42)."""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import plotting  # noqa: E402
from run_one import run_one  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent / "paper_v2"
T_LIST = (400, 1000, 2000, 6000)
METHODS = {"CASSPAR-DAG": "CASSPAR-DAG", "CASSPAR-ICA": "CASSPAR-ICA"}

runs = {T: run_one(W_type="queen", P=25, T=T, seed=None, x_spatial=1.5, n_splits=None,
                   return_arrays=True) for T in T_LIST}
plotting.use_paper_style()
fig, axes = plt.subplots(len(METHODS), len(T_LIST) + 1, figsize=(4.2 * (len(T_LIST) + 1), 3.6 * len(METHODS)))
rows = []
for i, m in enumerate(METHODS):
    plotting.plot_W_heatmap(runs[T_LIST[0]]["W_true"], axes[i, 0])
    axes[i, 0].set_title("True $\\boldsymbol{W}$", fontsize=14)
    axes[i, 0].set_ylabel(METHODS[m], fontsize=14)
    for j, T in enumerate(T_LIST, start=1):
        r = runs[T]
        plotting.plot_W_heatmap(r["W_hat"][m], axes[i, j])
        axes[i, j].set_title(f"$T = {T:,}$".replace(",", "{,}"), fontsize=14)
        rows.append({"method": m, "T": T, "A_relerr": r[f"A_relerr_{m}"], "rho_hat": r[f"rho_hat_{m}"]})
fig.tight_layout()
fig.savefig(OUT / "W_vs_T.pdf", bbox_inches="tight")
pd.DataFrame(rows).to_csv(OUT / "W_vs_T.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
