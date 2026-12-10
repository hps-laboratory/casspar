"""Write ``data_v2/SUMMARY.md``: tables of the revised numerical example (medians over seeds).

Usage::

    python experiments/summarize_revision.py     # after monte_carlo.py --grid revision / large_t / diagnostics
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data_v2"
X_NAME = {0.0: "X independent over locations", 1.5: "X spatially dependent"}


def md_table(df, digits=3):
    df = df.reset_index()
    fmt = lambda v: f"{v:.{digits}f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def pivot(path, index, methods=None, value="median"):
    df = pd.read_csv(path)
    if methods:
        df = df[df["method"].isin(methods)]
    table = df.pivot_table(index=index, columns="method", values=value)
    return table[[m for m in (methods or table.columns) if m in table.columns]]


def main():
    out = ["# Revised numerical example (version 0.2): summary",
           "",
           "Medians over seeds. `rho W` is the quantity identified in Step 1; its relative error is",
           "`||A_hat - rho W||_F / ||rho W||_F` over the off-diagonal elements (1.0 = as bad as estimating zero).",
           "beta is on the original scale (true beta ~ N(0, 10^2)).", ""]
    rev, large, diag = DATA / "revision", DATA / "large_t", DATA / "diagnostics"
    casspar = ["CASSPAR-v0.1", "CASSPAR-DAG", "CASSPAR-ICA"]
    if (rev / "relerr_A.csv").exists():
        n = int(pd.read_csv(rev / "relerr_A.csv")["n_seed"].max())
        out += [f"## 1. Main grid ({n} seeds)", ""]
        for xs, name in X_NAME.items():
            for fname, title, methods, digits in (
                ("relerr_A.csv", "Relative error of rho W", casspar, 2),
                ("mae_beta.csv", "MAE of beta",
                 ["LR", "LiNGAM", "CASSPAR-v0.1", "CASSPAR-DAG", "CASSPAR-ICA"], 3),
                ("rho_hat.csv", "Estimated rho (true: 0.7)", casspar, 2),
            ):
                df = pd.read_csv(rev / fname)
                df = df[df["x_spatial"] == xs]
                if df.empty:
                    continue
                table = df[df["method"].isin(methods)].pivot_table(
                    index=["type", "P", "T"], columns="method", values="median")
                out += [f"### {title} — {name}", "",
                        md_table(table[[m for m in methods if m in table.columns]], digits), ""]
    if (large / "relerr_A.csv").exists():
        n = int(pd.read_csv(large / "relerr_A.csv")["n_seed"].max())
        out += [f"## 2. Large sample size (P = 25, T = 6000, {n} seeds)", ""]
        for fname, title, digits in (("relerr_A.csv", "Relative error of rho W", 2),
                                     ("mae_beta.csv", "MAE of beta", 3), ("rho_hat.csv", "Estimated rho (true: 0.7)", 3)):
            df = pd.read_csv(large / fname)
            df["X"] = df["x_spatial"].map(X_NAME)
            df = df[~df["method"].str.endswith("_nosplit")]
            out += [f"### {title}", "", md_table(df.pivot_table(index=["X", "type"], columns="method", values="median"), digits), ""]
    if (diag / "diagnostics.csv").exists():
        df = pd.read_csv(diag / "diagnostics.csv")
        n = int(df["n_seed"].max())
        out += [f"## 3. Diagnostics (P = 25, X spatially dependent, {n} seeds)", "",
                "`kappa`: acyclicity index (median [25%, 75%]). `indep_*`: proportion of location pairs whose",
                "estimated errors are dependent at the 5% level (HSIC, 500 samples; 0.05 is expected under independence).", ""]
        rows = []
        for (tp, T), g in df.groupby(["type", "T"]):
            g = g.set_index("method")
            k = g.loc["kappa"]
            rows.append({"type": tp, "T": T, "kappa": f"{k['median']:.3f} [{k['q25']:.3f}, {k['q75']:.3f}]",
                         "kappa undefined": float(g.loc["kappa_undefined", "mean"]),
                         "DAG chosen (kappa < 0.05)": float(g.loc["dag_chosen", "mean"]),
                         "indep (DAG)": float(g.loc["indep_dag", "median"]),
                         "indep (ICA)": float(g.loc["indep_ica", "median"])})
        out += [md_table(pd.DataFrame(rows).set_index("type")), ""]
    split = DATA / "splitting"
    if (split / "mae_beta.csv").exists():
        n = int(pd.read_csv(split / "mae_beta.csv")["n_seed"].max())
        out += [f"## 4. Sample splitting in Step 2 (P = 49, {n} seeds)", "",
                "No suffix: V = 2 (two-fold splitting); `_nosplit`: V = 1 (same W, the default).", ""]
        methods = ["CASSPAR-DAG_nosplit", "CASSPAR-DAG", "CASSPAR-ICA_nosplit", "CASSPAR-ICA"]
        for fname, title, digits in (("mae_beta.csv", "MAE of beta", 3), ("rho_hat.csv", "Estimated rho (true: 0.7)", 2)):
            df = pd.read_csv(split / fname)
            df["X"] = df["x_spatial"].map(X_NAME)
            t = df[df["method"].isin(methods)].pivot_table(index=["X", "type", "T"], columns="method", values="median")
            out += [f"### {title}", "", md_table(t[[m for m in methods if m in t.columns]], digits), ""]
    (DATA / "SUMMARY.md").write_text("\n".join(out))
    print(f"saved -> {DATA / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
