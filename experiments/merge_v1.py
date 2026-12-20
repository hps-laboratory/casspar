"""Merge the version 1.0 runs with the baselines of the earlier runs (same data sets and seeds).

LR, LiNGAM and CASSPAR-naive (version 0.1 with row-standardization) do not depend on the changes of
version 1.0 and are taken from the earlier runs: Types 1-3 from ``mc_revision_final`` / ``mc_large_t_bic``,
LR and LiNGAM of Type 4 from ``norm_revision_final`` / ``norm_large_t_final``, and CASSPAR-naive of Type 4
from ``v1_<grid>_naive_hub`` (recomputed, because the earlier Type-4 runs chose the normalization).
Writes ``results/v1_final_<grid>/results.jsonl`` and aggregates to ``data_v1/<grid>``.

Usage: python merge_v1.py revision large_t
"""
import json
import sys
from pathlib import Path

from aggregate import aggregate_results

HERE = Path(__file__).resolve().parent / "results"
BASE = {"revision": ("mc_revision_final", "norm_revision_final"), "large_t": ("mc_large_t_bic", "norm_large_t_final")}
KEEP = ("beta_MAE_", "y_MAE_", "rho_hat_", "A_relerr_")


def key(r):
    return (r["W_type"], int(r["P"]), int(r["T"]), float(r["x_spatial"]), int(r["seed"]))


def read(name):
    p = HERE / name / "results.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def baseline(r, methods):
    out = {}
    for m_old, m_new in methods:
        for k in KEEP:
            if f"{k}{m_old}" in r:
                out[f"{k}{m_new}"] = r[f"{k}{m_old}"]
    return out


for grid in sys.argv[1:]:
    rows = {}
    for r in read(f"v1_{grid}"):
        if r.get("status") == "ok":
            rows[key(r)] = r
    old13, old4 = BASE[grid]
    for r in read(old13):
        if key(r) in rows and r["W_type"] != "hub":
            rows[key(r)].update(baseline(r, [("LR", "LR"), ("LiNGAM", "LiNGAM"), ("CASSPAR-v0.1", "CASSPAR-naive")]))
    for r in read(old4):
        if key(r) in rows and r["W_type"] == "hub":
            rows[key(r)].update(baseline(r, [("LR", "LR"), ("LiNGAM", "LiNGAM")]))
    for r in read(f"v1_{grid}_naive_hub"):
        if key(r) in rows and r.get("status") == "ok":
            rows[key(r)].update({k: v for k, v in r.items() if k.endswith("CASSPAR-naive")})
    out = HERE / f"v1_final_{grid}"
    out.mkdir(exist_ok=True)
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
    aggregate_results(out, Path(__file__).resolve().parent / "data_v1" / grid)
    print(grid, len(rows), "runs")
