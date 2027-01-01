"""Read-only progress and numerical checks for the v1.5 experiment files."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "experiments" / "results"


def check(grid, n_conditions):
    path = ROOT / f"v1_5_{grid}" / "results.jsonl"
    if not path.exists():
        print(f"{grid}: not started")
        return 0
    seen = set()
    common = failed = 0
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            print("Incomplete record, possibly still being written")
            continue
        if grid == "small_sample":
            metrics = [f"{key}_{mode}" for key in ("RE", "Werr", "beta_MAE_rel")
                       for mode in ("auto", "common", "local")]
            common += row.get("common_chosen_auto", 0)
            rho = row.get("rho_common")
            ok = row.get("converged")
        else:
            metrics = [f"{key}_{mode}" for key in ("A_relerr", "W_relerr", "beta_MAE")
                       for mode in ("CASSPAR", "CASSPAR-common", "CASSPAR-local")]
            common += row.get("effects_CASSPAR-auto", row.get("effects_CASSPAR")) == "common"
            rho = row.get("rho_hat_CASSPAR")
            ok = row.get("converged_CASSPAR")
        if (row["run_id"] in seen or row.get("status") != "ok" or not ok
                or rho is None or not 0 <= rho < 1
                or any(row.get(key) is None or not math.isfinite(row[key]) for key in metrics)):
            print("Check:", row["run_id"], row.get("error") or row.get("error_CASSPAR", "numerical check"))
            failed += 1
        seen.add(row["run_id"])
    print(f"{grid}: {len(seen)} records ({n_conditions} per seed), "
          f"{common:.0f} auto choices of common, {failed} failed checks")
    return failed


if __name__ == "__main__":
    failures = sum(check(g, n) for g, n in [("revision", 72), ("large_t", 8), ("small_sample", 33)])
    raise SystemExit(int(failures > 0))
