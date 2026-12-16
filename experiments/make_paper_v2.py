"""Figures and LaTeX tables of Section 3 of the revised paper (version 0.2 results, 200 seeds).

Usage::

    python experiments/make_paper_v2.py      # after the revision / large_t / diagnostics / splitting grids

Writes PDF figures and ``.tex`` table bodies to ``experiments/paper_v2``. Step 2 of
CASSPAR-DAG / CASSPAR-ICA is reported *without* sample splitting (V = 1), the
default of the paper; the splitting grid compares it with V = 2 (Supplementary
Table S2).
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import plotting  # noqa: E402
from run_one import run_one  # noqa: E402
from simulation import W_TYPES  # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data_v3", HERE / "paper_v3"  # v3: normalization chosen in phase 2, Type 4 added
TYPES = tuple(plotting.W_TYPE_LABELS[w] for w in W_TYPES)
CASSPAR = ["CASSPAR-v0.1", "CASSPAR-DAG", "CASSPAR-ICA"]
LABEL = {"CASSPAR-v0.1": "CASSPAR-naive",  # in the paper: DirectLiNGAM applied directly to y
         "CASSPAR-ICA-cv": "CASSPAR-ICA (local)"}  # locality radius chosen by cross-validation
PAPER = [LABEL.get(m, m) for m in CASSPAR]
# curves in Figs. 4b-6; CASSPAR-ICA (local) was run with the spatially dependent covariates only
PAPER_FIG = {0.0: PAPER, 1.5: PAPER + [LABEL["CASSPAR-ICA-cv"]]}


def _relabel(df):
    return df.assign(method=df["method"].replace(LABEL))
X_NAME = {0.0: "Xindep", 1.5: "Xspatial"}


def _style(fig, ylabel, log=False):
    for ax in fig.axes:
        title = ax.get_title()
        if title.startswith("P="):
            p, t = title.replace("W_type=", "").split(", ")
            ax.set_title(f"$P = {p[2:]}$, Type {t}")
        if ax.get_ylabel():
            ax.set_ylabel(ylabel)
        if ax.get_xlabel():
            ax.set_xlabel("Number of generated samples $T$")
        if log:  # the zero line drawn by plot_mae is meaningless on a log axis
            for line in list(ax.lines):
                if len(set(line.get_ydata())) == 1 and line.get_ydata()[0] == 0.0:
                    line.remove()
            ax.set_yscale("log")
            ax.set_ylim(2e-3, 30)
    return fig


def figures():
    plotting.use_paper_style()
    relerr = pd.read_csv(DATA / "revision" / "relerr_A.csv")
    beta = pd.read_csv(DATA / "revision" / "mae_beta.csv")
    beta = beta[beta["method"].isin(["LR", "LiNGAM", "CASSPAR-v0.1", "CASSPAR-DAG_nosplit", "CASSPAR-ICA_nosplit",
                                     "CASSPAR-ICA-cv_nosplit"])]
    beta = beta.assign(method=beta["method"].str.replace("_nosplit", "", regex=False))
    for xs, name in X_NAME.items():
        fig = plotting.plot_mae(_relabel(relerr[relerr["x_spatial"] == xs]), methods=PAPER_FIG[xs], sharey="col")
        _style(fig, r"$\mathrm{RE}_{\widehat{\boldsymbol{A}}}$").savefig(OUT / f"relerr_{name}.pdf", bbox_inches="tight")
        plt.close(fig)
        fig = plotting.plot_mae(_relabel(beta[beta["x_spatial"] == xs]), methods=["LR", "LiNGAM"] + PAPER_FIG[xs], sharey="col",
                                band=None)
        _style(fig, r"MAE of $\widehat{\boldsymbol{\beta}}$", log=True).savefig(OUT / f"beta_{name}.pdf", bbox_inches="tight")
        plt.close(fig)


def single_runs():
    plotting.use_paper_style()
    # single runs (P = 49, T = 2000, covariates independent over locations)
    runs = {w: run_one(W_type=w, P=49, T=2000, seed=None, return_arrays=True) for w in W_TYPES}
    rows = []
    for m in CASSPAR:
        fig = plotting.plot_W_types({w: r["W_hat"][m] for w, r in runs.items()})
        fig.savefig(OUT / f"W_estimated_{LABEL.get(m, m).split('-')[1]}.pdf", bbox_inches="tight")
        plt.close(fig)
        rows.append({"method": LABEL.get(m, m), **{plotting.W_TYPE_LABELS[w]: r[f"A_relerr_{m}"] for w, r in runs.items()}})
    pd.DataFrame(rows).to_csv(OUT / "single_run_relerr.csv", index=False)


def true_W():
    """Fig. 4(a): spatial structures (arrows, top) and their W (heatmaps, bottom) for P = 49."""
    import simulation as sim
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


def _fmt(v, d=3):
    return f"{v:.{d}f}"


def tables():
    # diagnostics
    d = pd.read_csv(DATA / "diagnostics" / "diagnostics.csv").set_index(["type", "T", "method"])
    lines = []
    for (tp, T) in sorted({(a, b) for a, b, _ in d.index}):
        k = d.loc[(tp, T, "kappa")] if (tp, T, "kappa") in d.index else None
        und = 100 * d.loc[(tp, T, "kappa_undefined"), "mean"]
        dag = 100 * d.loc[(tp, T, "dag_chosen"), "mean"] if (tp, T, "dag_chosen") in d.index else float("nan")
        kap = f"{_fmt(k['median'])} [{_fmt(k['q25'])}, {_fmt(k['q75'])}]" if (tp, T, "kappa") in d.index else "--"
        lines.append(f"{tp} & {T:,}".replace(",", "{,}") + f" & {kap} & {und:.1f} & {dag:.1f} & "
                     f"{100 * d.loc[(tp, T, 'indep_dag'), 'median']:.1f} & "
                     f"{100 * d.loc[(tp, T, 'indep_ica'), 'median']:.1f} \\\\")
    (OUT / "tab_diagnostics.tex").write_text("\n".join(lines) + "\n")
    # sample splitting (P = 49, grid "splitting": no suffix = V = 2, _nosplit = V = 1)
    lines = []
    if (DATA / "splitting" / "mae_beta.csv").exists():
        b = pd.read_csv(DATA / "splitting" / "mae_beta.csv")
        r = pd.read_csv(DATA / "splitting" / "rho_hat.csv")
        for xs in (0.0, 1.5):
            for tp in TYPES:
                for T in (1000, 2000):
                    def g(df, m):
                        q = df[(df.x_spatial == xs) & (df.P == 49) & (df.type == tp) & (df["T"] == T) & (df.method == m)]
                        return float(q["median"].iloc[0])
                    cells = [tp if T == 1000 else "", f"{T:,}".replace(",", "{,}")]
                    for m in ("CASSPAR-DAG", "CASSPAR-ICA"):
                        cells += [_fmt(g(b, m + "_nosplit")), _fmt(g(b, m)), _fmt(g(r, m + "_nosplit"), 2), _fmt(g(r, m), 2)]
                    lines.append(" & ".join(cells) + " \\\\")
            lines.append("\\hline")
        (OUT / "tab_splitting.tex").write_text("\n".join(lines[:-1]) + "\n")
    # large sample size (P = 25, T = 6000)
    a = pd.read_csv(DATA / "large_t" / "relerr_A.csv")
    bl = pd.read_csv(DATA / "large_t" / "mae_beta.csv")
    lines = []
    for xs, name in ((0.0, "Independent"), (1.5, "Spatially dependent")):
        for i, tp in enumerate(TYPES):
            def g(df, m):
                q = df[(df.x_spatial == xs) & (df.type == tp) & (df.method == m)]
                return float(q["median"].iloc[0])
            cells = [name if i == 0 else "", tp]
            cells += [_fmt(g(a, m), 2) for m in CASSPAR]
            cells += [_fmt(g(bl, m)) for m in ("LR", "CASSPAR-v0.1", "CASSPAR-DAG_nosplit", "CASSPAR-ICA_nosplit")]
            lines.append(" & ".join(cells) + " \\\\")
        lines.append("\\hline")
    (OUT / "tab_large.tex").write_text("\n".join(lines[:-1]) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    true_W()
    tables()
    figures()
    single_runs()
    print("saved ->", OUT)
