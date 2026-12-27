"""Aggregate Monte Carlo results over seeds.

Usage::

    python aggregate.py results/v1_3_revision --out data_v1_3/revision

Writes ``relerr_A.csv``, ``mae_beta.csv``, ``mae_y.csv``, ``rho_hat.csv``, ``nnz.csv`` and
``support.csv`` with the columns ``x_spatial, P, type, T, method, n_seed, mean, std, median, q25, q75``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_one import METHODS
from simulation import W_TYPE_LABELS

EFFECTS = ("CASSPAR-common", "CASSPAR-local")  # common / location-specific covariate coefficients
METRICS = {
    "relerr_A.csv": ("A_relerr", ("CASSPAR-naive", "CASSPAR") + EFFECTS),
    "mae_beta.csv": ("beta_MAE", METHODS + EFFECTS),
    "mae_y.csv": ("y_MAE", METHODS),
    "rho_hat.csv": ("rho_hat", ("CASSPAR-naive", "CASSPAR")),
    "nnz.csv": ("nnz", ("CASSPAR",)),
    "support.csv": ("", ("radius_CASSPAR", "bic_CASSPAR", "zero_CASSPAR", "sub_CASSPAR", "common_CASSPAR")),
}


def load_results(results_dir):
    rows = [json.loads(line) for line in (Path(results_dir) / "results.jsonl").read_text().splitlines() if line.strip()]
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
        df["bic_CASSPAR"] = np.where(df["support_CASSPAR"].isna(), np.nan, (df["support_CASSPAR"] == "bic").astype(float))
        df["sub_CASSPAR"] = (df["disturbances_CASSPAR"] == "sub").astype(float)
        df["zero_CASSPAR"] = (df["nnz_CASSPAR"] == 0).astype(float)
    if "effects_CASSPAR" in df:
        df["common_CASSPAR"] = (df["effects_CASSPAR"] == "common").astype(float)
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
