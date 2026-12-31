"""Aggregate the CASSPAR runs of version 1.4.1 and add the baselines.

LR, LiNGAM and CASSPAR-naive (version 0.1) do not depend on the version of CASSPAR. Their aggregates over the
same 200 data sets are taken from ``data_v1`` unless they were recomputed with ``monte_carlo.py --methods``.
Writes ``data_v1_4_1/<grid>/*.csv``.

Usage: python finalize.py revision large_t
"""
import sys
from pathlib import Path

import pandas as pd

from aggregate import aggregate_results, load_results

HERE = Path(__file__).resolve().parent
KEYS = ["x_spatial", "P", "type", "T"]


def finalize(grid):
    src, out = HERE / "results" / f"v1_4_1_{grid}", HERE / "data_v1_4_1" / grid
    n_all = sum(1 for line in (src / "results.jsonl").read_text().splitlines() if line.strip())
    df = load_results(src)
    aggregate_results(src, out)
    for f in ("relerr_A.csv", "mae_beta.csv", "mae_y.csv", "rho_hat.csv"):
        new, old = pd.read_csv(out / f), pd.read_csv(HERE / "data_v1" / grid / f)
        old = old[(old.method != "CASSPAR") & ~old.method.isin(new.method)]
        old = old.merge(new[KEYS].drop_duplicates(), on=KEYS)
        pd.concat([new, old]).sort_values(KEYS + ["method"], kind="stable").to_csv(out / f, index=False)
    n = df.groupby(["W_type", "P", "T", "x_spatial"]).size()
    print(f"{grid}: {len(df)} runs ({n_all - len(df)} errors), {n.min()}-{n.max()} seeds per condition -> {out}")


if __name__ == "__main__":
    for g in sys.argv[1:] or ("revision", "large_t"):
        finalize(g)
