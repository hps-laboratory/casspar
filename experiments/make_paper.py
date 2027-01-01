"""Figures and LaTeX table bodies of Section 3 and Supplementary Fig. S1 (version 1.5).

Usage::

    python make_paper.py        # after monte_carlo.py (revision, large_t) and finalize.py

Writes to ``paper_v1_5``.
"""

import argparse
import warnings
from joblib import Parallel, delayed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import plotting  # noqa: E402
import simulation as sim  # noqa: E402
from run_one import run_one  # noqa: E402
from simulation import W_TYPES  # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data_v1_5", HERE / "paper_v1_5"
TYPES = tuple(plotting.W_TYPE_LABELS[w] for w in W_TYPES)
X_NAME = {0.0: "Xindep", 1.5: "Xspatial"}


def _style(fig, ylabel, ylim):
    for ax in fig.axes:
        title = ax.get_title()
        if title.startswith("P="):
            p, t = title.replace("W_type=", "").split(", ")
            ax.set_title(f"$P = {p[2:]}$, Type {t}")
        if ax.get_ylabel():
            ax.set_ylabel(ylabel)
        if ax.get_xlabel():
            ax.set_xlabel("Number of generated samples $T$")
        for line in list(ax.lines):
            if len(set(line.get_ydata())) == 1 and line.get_ydata()[0] == 0.0:
                line.remove()
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
    return fig


def figures():
    plotting.use_paper_style()
    relerr = pd.read_csv(DATA / "revision" / "relerr_A.csv")
    beta = pd.read_csv(DATA / "revision" / "mae_beta.csv")
    for xs, name in X_NAME.items():
        fig = plotting.plot_mae(relerr[relerr["x_spatial"] == xs], methods=["CASSPAR-naive", "CASSPAR"], sharey="col")
        _style(fig, r"$\mathrm{RE}_{\widehat{\boldsymbol{A}}}$", (5e-4, 20)).savefig(OUT / f"relerr_{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        fig = plotting.plot_mae(beta[beta["x_spatial"] == xs], methods=["LR", "LiNGAM", "CASSPAR-naive", "CASSPAR"],
                                sharey="col", band=None)
        _style(fig, r"MAE of $\widehat{\boldsymbol{\beta}}$", (5e-4, 30)).savefig(OUT / f"beta_{name}.pdf",
                                                                               bbox_inches="tight")
        plt.close(fig)


def true_W():
    plotting.use_paper_style()
    Ws = {w: sim.make_W(sim.SimulationConfig(grid_size=7, W_type=w)) for w in W_TYPES}
    fig, axes = plt.subplots(2, len(W_TYPES), figsize=(4.2 * len(W_TYPES), 8.4))
    for c, w in enumerate(W_TYPES):
        plotting.plot_W_arrows(Ws[w], axes[0, c])
        axes[0, c].set_title(plotting.W_TYPE_LABELS[w])
        plotting.plot_W_heatmap(Ws[w], axes[1, c])
    fig.tight_layout()
    fig.savefig(OUT / "W_true.pdf", bbox_inches="tight")
    plt.close(fig)


def single_runs(n_jobs=1):
    """Fig. 4(b): A_hat / 0.7 from one data set (P = 49, T = 2000, spatially dependent covariates)."""
    plotting.use_paper_style()
    estimates = Parallel(n_jobs=n_jobs)(
        delayed(run_one)(W_type=w, P=49, T=2000, seed=None, x_spatial=1.5, return_arrays=True, compare_effects=False)
        for w in W_TYPES)
    runs = dict(zip(W_TYPES, estimates))
    rows = []
    for m, tag in (("CASSPAR-naive", "naive"), ("CASSPAR", "CASSPAR")):
        fig = plotting.plot_W_types({w: r["A_hat"][m] / 0.7 for w, r in runs.items()})
        fig.savefig(OUT / f"W_estimated_{tag}.pdf", bbox_inches="tight")
        plt.close(fig)
        rows.append({"method": m, **{plotting.W_TYPE_LABELS[w]: r[f"A_relerr_{m}"] for w, r in runs.items()}})
    pd.DataFrame(rows).to_csv(OUT / "single_run_relerr.csv", index=False)


def fig_S1(n_jobs=1):
    """Type 3, P = 25, spatially dependent covariates, one data set: CASSPAR for several T."""
    plotting.use_paper_style()
    Ts = (400, 1000, 2000, 6000)
    W = sim.make_W(sim.SimulationConfig(grid_size=5, W_type="queen"))
    fig, axes = plt.subplots(1, len(Ts) + 1, figsize=(4.0 * (len(Ts) + 1), 3.8))
    plotting.plot_W_heatmap(W, axes[0])
    axes[0].set_title("True $W$")
    rows = []
    estimates = Parallel(n_jobs=n_jobs)(
        delayed(run_one)(W_type="queen", P=25, T=T, seed=None, x_spatial=1.5,
                         methods=("CASSPAR",), return_arrays=True, compare_effects=False) for T in Ts)
    for ax, T, r in zip(axes[1:], Ts, estimates):
        plotting.plot_W_heatmap(r["A_hat"]["CASSPAR"] / 0.7, ax)
        ax.set_title(f"$T = {T:,}$")
        rows.append({"T": T, "RE": r["A_relerr_CASSPAR"], "radius": r["radius_CASSPAR"], "support": r["support_CASSPAR"]})
    fig.tight_layout()
    fig.savefig(OUT / "W_vs_T.pdf", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / "W_vs_T.csv", index=False)


def tab_large():
    a = pd.read_csv(DATA / "large_t" / "relerr_A.csv")
    b = pd.read_csv(DATA / "large_t" / "mae_beta.csv")
    lines = []
    for xs, name in ((0.0, "Independent"), (1.5, "Spatially dependent")):
        for i, tp in enumerate(TYPES):
            def g(df, m, d):
                q = df[(df.x_spatial == xs) & (df.type == tp) & (df.method == m)]
                return f"{float(q['median'].iloc[0]):.{d}f}" if len(q) else "--"
            cells = [name if i == 0 else "", tp, g(a, "CASSPAR-naive", 3), g(a, "CASSPAR", 3)]
            cells += [g(b, m, 3) for m in ("LR", "LiNGAM", "CASSPAR-naive", "CASSPAR")]
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\hline")
    (OUT / "tab_large.tex").write_text("\n".join(lines[:-1]) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    true_W()
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-jobs", type=int, default=1)
    n_jobs = parser.parse_args().n_jobs
    single_runs(n_jobs)
    fig_S1(n_jobs)
    if (DATA / "large_t").exists():
        tab_large()
    figures()
    print("saved ->", OUT)
