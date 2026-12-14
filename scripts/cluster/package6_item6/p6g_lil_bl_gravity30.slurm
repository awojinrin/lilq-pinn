#!/bin/bash
# Package 6, item 6 (8.3): the LiL trf and LiL-N runs of bl_gravity30 (12 runs), one at a time on a whole CPU
# node (48 threads), each to its test or the 1,200 s safeguard. Upper bound 4.23 h.
# Submit: through scripts/cluster/package6_item6/submit_p6g.sh
# lilq-resources: timed-cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6g-lil-bl-gravity30
#SBATCH --time=04:45:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
LILQ_WALL_S=17100   # the walltime, in seconds
# until_end <command...>: the command, stopped 5 min before the walltime if still running. It
# keeps the runs that finished: a run writes its records when it ends, so the one in progress is
# lost (a resubmitted job runs it again and skips the finished ones). The job goes on.
# With no time left it skips the command and says so (timeout 0 would mean no limit).
until_end() { local left=$((LILQ_WALL_S - SECONDS - 300))
    (( left > 0 )) || { echo "NOT RUN, NO TIME LEFT: $*"; return 0; }
    timeout "${left}s" "$@" || echo "STOPPED OR FAILED (exit $?): $*"; }
export OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=48 MKL_NUM_THREADS=48
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in p6_6_jobs p6_6_networks p6_6_lil p6_checks; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name lil_bl_gravity30
until_end python experiments/p6_6_jobs.py --require-openmp module lil --bench bl_gravity30 --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference"
