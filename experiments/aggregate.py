"""Aggregate Monte Carlo results over seeds.

Usage::

    python aggregate.py results/v1_5_revision --out data_v1_5/revision

Writes ``relerr_A.csv``, ``relerr_W.csv``, ``mae_beta.csv``, ``mae_y.csv``, ``rho_hat.csv``, ``nnz.csv`` and
``support.csv`` with the columns ``x_spatial, P, type, T, method, n_seed, mean, std, median, q25, q75``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_one import METHODS
from simulation import W_TYPE_LABELS

EFFECTS = ("CASSPAR-common", "CASSPAR-local", "CASSPAR-auto")
METRICS = {
    "relerr_W.csv": ("W_relerr", ("CASSPAR-naive", "CASSPAR") + EFFECTS),
    "relerr_A.csv": ("A_relerr", ("CASSPAR-naive", "CASSPAR") + EFFECTS),
    "mae_beta.csv": ("beta_MAE", METHODS + EFFECTS),
    "mae_y.csv": ("y_MAE", METHODS + EFFECTS),
    "rho_hat.csv": ("rho_hat", ("CASSPAR-naive", "CASSPAR")),
    "nnz.csv": ("nnz", ("CASSPAR",) + EFFECTS),
    "support.csv": ("", ("converged_CASSPAR", "lambda_CASSPAR", "radius_CASSPAR", "lasso_CASSPAR", "zero_CASSPAR", "sub_CASSPAR", "common_CASSPAR")),
}


def load_results(results_dir):
    rows = [json.loads(line) for line in (Path(results_dir) / "results.jsonl").read_text().splitlines() if line.strip()]
    # Early pilot rows stored the auto winner under the unqualified name.
    # Use only saved fixed-mode metrics. Never infer missing parameters.
    for row in rows:
        if "effects_CASSPAR-auto" in row or "W_relerr_CASSPAR-common" not in row:
            continue
        winner = row["effects_CASSPAR"]
        row["effects_CASSPAR-auto"] = winner
        row["effects_CASSPAR"] = "common"
        for metric in ("A_relerr", "W_relerr", "beta_MAE", "y_MAE", "nnz", "rho_hat", "lambda"):
            key = metric + "_CASSPAR"
            row[key + "-auto"] = row.get(key)
            if winner != "common":
                row[key] = row.get(key + "-common")
    df = pd.DataFrame(rows)
    return df[df.get("status", "ok") == "ok"] if "status" in df else df


def summarize(values):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    return dict(n_seed=len(v), mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
                median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)))


def aggregate(df, prefix, methods):
    records = []
    for (xs, P, W_type, T), g in df.groupby(["x_spatial", "P", "W_type", "T"]):
        for m in methods:
            col = f"{prefix}_{m}" if prefix else m
            if col in g and g[col].notna().any():
                records.append(dict(x_spatial=float(xs), P=int(P), type=W_TYPE_LABELS[W_type], T=int(T), method=m,
                                    **summarize(g[col])))
    return pd.DataFrame(records)


def aggregate_results(results_dir, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_results(results_dir)
    if "support_CASSPAR" in df:
        df["lasso_CASSPAR"] = df["support_CASSPAR"].str.startswith("lasso").astype(float)
        df["sub_CASSPAR"] = (df["disturbances_CASSPAR"] == "sub").astype(float)
        df["zero_CASSPAR"] = (df["nnz_CASSPAR"] == 0).astype(float)
    if "effects_CASSPAR-auto" in df:
        df["common_CASSPAR"] = (df["effects_CASSPAR-auto"] == "common").astype(float)
    for fname, (prefix, methods) in METRICS.items():
        table = aggregate(df, prefix, methods)
        if len(table):
            table.to_csv(out / fname, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    aggregate_results(a.results_dir, a.out)
