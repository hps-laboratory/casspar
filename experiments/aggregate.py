"""Aggregate the Monte Carlo results over seeds into the CSV files used for the figures.

``monte_carlo.py`` runs this at the end, so it is only needed to re-aggregate
existing results (e.g. after changing the summary statistics).

Usage::

    python experiments/aggregate.py experiments/results/mc --out experiments/data

Writes ``mae_beta.csv``, ``mae_W.csv`` and ``mae_y.csv`` with the columns
``x_spatial, P, type, T, method, n_seed, mean, std, median, q25, q75``.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .monte_carlo import load_results
    from .run_one import METHODS
    from .simulation import W_TYPE_LABELS
except ImportError:
    from monte_carlo import load_results
    from run_one import METHODS
    from simulation import W_TYPE_LABELS

# CSV file -> (metric prefix, methods)
_CASSPAR = tuple(m for m in METHODS if m.startswith("CASSPAR"))
_NEW = tuple(m for m in _CASSPAR if m != "CASSPAR-v0.1")
METRICS = {
    "mae_beta.csv": ("beta_MAE", METHODS + tuple(f"{m}_nosplit" for m in _NEW)),
    "mae_W.csv": ("W_MAE", _CASSPAR),
    "mae_A.csv": ("A_MAE", _CASSPAR),
    "relerr_A.csv": ("A_relerr", _CASSPAR),
    "relerr_rhoW.csv": ("rhoW_relerr", _CASSPAR),
    "rho_hat.csv": ("rho_hat", _CASSPAR + tuple(f"{m}_nosplit" for m in _NEW)),
    "mae_y.csv": ("y_MAE", METHODS),
    "max_row_chosen.csv": ("maxrow", _CASSPAR),  # share of runs in which the max-row-sum normalization was chosen
    "diagnostics.csv": ("", ("kappa", "kappa_unpruned", "n_nonzero_ica", "kappa_undefined", "dag_chosen",
                             "indep_dag", "indep_ica", "indep_holm_dag", "indep_holm_ica")),
}


def summarize(values):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    return dict(
        n_seed=len(v),
        mean=float(np.mean(v)),
        std=float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
        median=float(np.median(v)),
        q25=float(np.percentile(v, 25)),
        q75=float(np.percentile(v, 75)),
    )


def aggregate(df, prefix, methods):
    """Collapse the seeds of a results DataFrame into summary statistics (long format)."""
    records = []
    if "x_spatial" not in df:
        df = df.assign(x_spatial=0.0)
    for (xs, P, W_type, T), g in df.groupby(["x_spatial", "P", "W_type", "T"]):
        for m in methods:
            col = f"{prefix}_{m}" if prefix else m
            if col in g and g[col].notna().any():
                records.append(dict(x_spatial=float(xs), P=int(P), type=W_TYPE_LABELS[W_type], T=int(T),
                                    method=m, **summarize(g[col])))
    if not records:
        return pd.DataFrame()
    return (pd.DataFrame(records).sort_values(["x_spatial", "P", "type", "method", "T"])
            .reset_index(drop=True))


def aggregate_results(results_dir, out_dir=None):
    """Read ``<results_dir>/results.jsonl`` and write the summary CSV files to ``out_dir``."""
    out = Path(out_dir or results_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_results(results_dir)
    if "kappa" in df:  # decision rule of the paper: CASSPAR-DAG if kappa < 0.05 (undefined if kappa is NaN)
        df = df.assign(kappa_undefined=df["kappa"].isna().astype(float),
                       dag_chosen=np.where(df["kappa"].isna(), np.nan, (df["kappa"] < 0.05).astype(float)))
    for m in _CASSPAR:  # normalization chosen in phase 2 ("row" / "max_row") -> indicator
        if f"norm_{m}" in df:
            df[f"maxrow_{m}"] = np.where(df[f"norm_{m}"].isna(), np.nan, (df[f"norm_{m}"] == "max_row").astype(float))
    for fname, (prefix, methods) in METRICS.items():
        table = aggregate(df, prefix, methods)
        if len(table):
            table.to_csv(out / fname, index=False)
            print(f"saved -> {out / fname}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path, help="directory containing results.jsonl")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: results_dir)")
    args = parser.parse_args()
    aggregate_results(args.results_dir, args.out)


if __name__ == "__main__":
    main()
