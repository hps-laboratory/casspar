#!/bin/bash
# Recompute the numerical example of the paper with CASSPAR 1.4.2 (macOS or Linux).
#
#   bash run_mac.sh            all steps: 200 seeds
#   bash run_mac.sh grid       only the examples of the paper (revision grid and T = 6000)
#   bash run_mac.sh small      only the small samples (near + source structures, common factor, varying coefficients)
#   bash run_mac.sh check      a test of a few minutes that everything works
#   JOBS=6 bash run_mac.sh     number of parallel runs (default: number of performance cores)
#   SEEDS=50 bash run_mac.sh   fewer seeds; can be increased later, finished runs are kept
#
# It can be stopped with Ctrl-C at any time; the same command resumes where it stopped.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
MODE="${1:-all}"
SEEDS="${SEEDS:-200}"
JOBS="${JOBS:-$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu 2>/dev/null || nproc)}"

# environment (.venv): uv installs Python 3.12 and the package versions of uv.lock
if ! command -v uv >/dev/null 2>&1; then
    if [ ! -x .uv/bin/uv ]; then
        echo "== installing uv into .uv (used only in this folder)"
        python3 -m venv .uv && .uv/bin/pip install -q uv
    fi
    PATH="$PWD/.uv/bin:$PATH"
fi
echo "== preparing the Python environment"
uv sync -q --frozen --python 3.12 --extra experiments
PY="$PWD/.venv/bin/python"
export PYTHONPATH="$PWD"   # find casspar in this folder even if macOS hides the files of the editable install
cd experiments
"$PY" -c "import casspar, numpy, scipy, platform; print('CASSPAR', casspar.__version__, '| numpy', numpy.__version__, '| scipy', scipy.__version__, '|', platform.platform())"

RUN=()
if command -v caffeinate >/dev/null 2>&1; then RUN=(caffeinate -i); fi   # keeps the Mac awake
run() { ${RUN[@]+"${RUN[@]}"} "$PY" "$@"; }

case "$MODE" in all|grid|small|check) ;; *) echo "unknown option: $MODE"; exit 1 ;; esac
if [ "$MODE" = check ]; then
    run monte_carlo.py check --n-seeds 5 --n-jobs "$JOBS" --methods LR,LiNGAM,CASSPAR-naive,CASSPAR
    "$PY" -c "
from aggregate import load_results
d = load_results('results/v1_4_2_check')
print(d.groupby('W_type')[['A_relerr_CASSPAR', 'beta_MAE_CASSPAR', 'beta_MAE_LR', 'elapsed_s']].median().round(3))
assert len(d) == 20, 'some runs failed: see results/v1_4_2_check/results.jsonl'
print('OK')"
    exit 0
fi

if [ "$MODE" != grid ]; then
    echo "== small samples (P = 49, K = 4)"
    run small_sample.py --n-seeds "$SEEDS" --n-jobs "$JOBS"
fi
if [ "$MODE" != small ]; then
    echo "== revision grid"
    run monte_carlo.py revision --methods LR,LiNGAM,CASSPAR-naive,CASSPAR --n-seeds "$SEEDS" --n-jobs "$JOBS"
    echo "== T = 6000"
    run monte_carlo.py large_t --methods LR,LiNGAM,CASSPAR-naive,CASSPAR --n-seeds "$SEEDS" --n-jobs "$JOBS"
    echo "== tables and figures"
    "$PY" finalize.py revision large_t
    run make_paper.py
fi
ZIP="$PWD/../casspar_v1.4.2_results.zip"
rm -f "$ZIP"
"$PY" - "$ZIP" <<'PY'
import sys, zipfile
from pathlib import Path
with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_DEFLATED) as z:
    for d in ("results/v1_4_2_small_sample", "results/v1_4_2_revision", "results/v1_4_2_large_t", "data_v1_4_2", "paper_v1_4_2"):
        for p in sorted(Path(d).rglob("*")):
            if p.is_file():
                z.write(p)
PY
echo "== finished: casspar_v1.4.2_results.zip"
