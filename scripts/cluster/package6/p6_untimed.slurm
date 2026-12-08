#!/bin/bash
# Package 6, items 1, 2 and 5: the logged (untimed) runs, eight processes at 3 threads each, after the
# references (afterany). Expected 1.65 h (the longest process).
# Submit: through scripts/cluster/package6/submit_p6.sh
# lilq-resources: cpu-mem   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6-untimed
#SBATCH --time=02:15:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
LILQ_WALL_S=8100   # the walltime, in seconds
# until_end <command...>: the command, stopped 5 min before the walltime if still running. It
# keeps every iterate it wrote (the drivers write after each one); the job goes on.
# With no time left it skips the command and says so (timeout 0 would mean no limit).
until_end() { local left=$((LILQ_WALL_S - SECONDS - 300))
    (( left > 0 )) || { echo "NOT RUN, NO TIME LEFT: $*"; return 0; }
    timeout "${left}s" "$@" || echo "STOPPED OR FAILED (exit $?): $*"; }
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in p6_checks p6_1_bratu_type p6_2_bl_gravity30 p6_3_estimate p6_4_ladders p6_5_reuse; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name untimed
# Eight processes side by side, 3 threads each (24 in all): item 1's logged runs (two processes), item
# 2's runs (one process per family: P = 1,600 and 2,304 are the longest runs), item 5's three problems
# (two). Then item 1's constants (they read the runs of both item 1 processes) and the figure's field,
# at 24 threads.
pids=()
until_end python experiments/p6_1_bratu_type.py runs --out "$PKG" --ratios 10 & pids+=($!)
until_end python experiments/p6_1_bratu_type.py runs --out "$PKG" --ratios 5 20 & pids+=($!)
for family in bl_sine_gravity30 bl_cheb_gravity30 bl_sine_viscous bl_cheb_viscous; do
    until_end python experiments/p6_2_bl_gravity30.py runs --out "$PKG" --package5 "$RESULTS/package5" --reference-dir "$RESULTS/package2_stage2/reference" --family "$family" & pids+=($!)
done
( until_end python experiments/p6_5_reuse.py run --problem pb --out "$PKG"; until_end python experiments/p6_5_reuse.py run --problem bratu_type --out "$PKG" ) & pids+=($!)
until_end python experiments/p6_5_reuse.py run --problem bl --out "$PKG" & pids+=($!)
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ $failed == 0 ]] && echo "UNTIMED RUNS DONE" || echo "UNTIMED RUNS: A PROCESS FAILED (see above); the constants go on"
export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24
until_end python experiments/p6_1_bratu_type.py constants --out "$PKG"
until_end python experiments/p6_1_bratu_type.py plot --out "$PKG"
