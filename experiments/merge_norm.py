"""Merge results/norm_<grid> and results/norm_<grid>_cv (CASSPAR-ICA-cv columns) and aggregate to data_v3/<grid>."""
import json, sys
from pathlib import Path
from aggregate import aggregate_results
HERE = Path(__file__).resolve().parent
for grid in sys.argv[1:]:
    base = HERE / "results" / f"norm_{grid}"
    rows = {}
    for l in (base / "results.jsonl").read_text().splitlines():
        r = json.loads(l); rows[r["run_id"]] = r
    cv = HERE / "results" / f"norm_{grid}_cv" / "results.jsonl"
    if cv.exists():
        for l in cv.read_text().splitlines():
            r = json.loads(l)
            if r["run_id"] in rows and r.get("status") == "ok":
                rows[r["run_id"]].update({k: v for k, v in r.items() if "CASSPAR-ICA-cv" in k})
    out = HERE / "results" / f"norm_{grid}_final"; out.mkdir(exist_ok=True)
    (out / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
    aggregate_results(out, HERE / "data_v3" / grid)
