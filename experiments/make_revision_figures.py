"""Figures and tables of the revised numerical example (version 0.2).

Usage::

    python experiments/monte_carlo.py --grid revision --n-jobs -1
    python experiments/monte_carlo.py --grid large_t --n-jobs -1
    python experiments/monte_carlo.py --grid diagnostics --n-jobs -1
    python experiments/make_revision_figures.py

Reads the aggregated CSV files in ``experiments/data_v2/<grid>`` (or
``experiments/results/mc_<grid>`` with ``--results``) and writes PDF/PNG files
to ``experiments/figures_v2`` and Markdown tables to ``experiments/data_v2``.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

try:
    from . import plotting  # noqa: E402
except ImportError:
    import plotting  # noqa: E402

HERE = Path(__file__).resolve().parent
CASSPAR = ["CASSPAR-v0.1", "CASSPAR-DAG", "CASSPAR-ICA"]
FIGURES = {  # CSV -> (name, y label, keyword arguments of plotting.plot_mae)
    "relerr_A.csv": ("A_relerr", "Relative error of $\\rho W$", dict(methods=CASSPAR, sharey="col")),
    "mae_W.csv": ("W_MAE", "MAE of $W$", dict(methods=CASSPAR, sharey="col")),
    "mae_beta.csv": ("beta_MAE", "MAE of $\\beta$",
                     dict(methods=["LR", "LiNGAM"] + CASSPAR, sharey="col")),
    "mae_y.csv": ("y_MAE", "MAE of $y$", dict(methods=["LR", "LiNGAM"] + CASSPAR, sharey="col")),
}
X_LABEL = {0.0: "Xindep", 1.5: "Xspatial"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=HERE / "data_v2")
    parser.add_argument("--out", type=Path, default=HERE / "figures_v2")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plotting.use_paper_style()

    data = args.data / "revision"
    for fname, (name, ylabel, kwargs) in FIGURES.items():
        if not (data / fname).exists():
            continue
        df = pd.read_csv(data / fname)
        for xs, sub in df.groupby("x_spatial"):
            fig = plotting.plot_mae(sub, **kwargs)
            for ax in fig.axes:
                if ax.get_ylabel():
                    ax.set_ylabel(ylabel)
            stem = f"{name}_{X_LABEL.get(xs, f'xs{xs}')}"
            fig.savefig(args.out / f"{stem}.pdf", bbox_inches="tight")
            fig.savefig(args.out / f"{stem}.png", dpi=130, bbox_inches="tight")
            plt.close(fig)
            print(f"saved -> {args.out / stem}.pdf")


if __name__ == "__main__":
    main()
