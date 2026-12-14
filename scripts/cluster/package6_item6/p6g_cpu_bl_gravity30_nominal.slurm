#!/bin/bash
# Package 6, item 6 (8.4), seed 0: bl_gravity30 at the nominal weight on the CPU (20 runs: L-BFGS, Adam then
# L-BFGS and NiL-Q up to 1,024 parameters, L-BFGS at P = 2,500 and on the deep network, the trf cross-check
# at every size), one at a time on a whole CPU node (48 threads). Upper bound 7.03 h.
# Submit: through scripts/cluster/package6_item6/submit_p6g.sh
# lilq-resources: timed-cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6g-cpu-bl-gravity30-nominal
#SBATCH --time=07:45:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
LILQ_WALL_S=27900   # the walltime, in seconds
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
python experiments/p4_checks.py provenance --out "$PKG" --name cpu_bl_gravity30_nominal
until_end python experiments/p6_6_jobs.py --require-openmp module net --bench bl_gravity30 --weight nominal --device cpu --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference"
