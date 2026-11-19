#!/bin/bash
# Package 5, Addendum 3, the estimate stage (Section 7, step 2), on one whole CPU node (48 threads):
# Levenberg-Marquardt, burgers, seed 0 of the 8 configurations, one at a time. Walltime: the worst case, every run to
# the 3,600 s safeguard (8.99 h), x 1.1.
# Submit: through scripts/cluster/package5/submit_a3_estimate.sh
# lilq-resources: timed-cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-a3e-burgers-lm-cpu
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
LILQ_WALL_S=36000   # the walltime, in seconds
# until_end <command...>: the command, stopped 5 min before the walltime if still running. It
# keeps the runs that finished: a run writes its records when it ends, so the one in progress is
# lost (a resubmitted job runs it again and skips the finished ones). The job goes on.
# With no time left it skips the command and says so (timeout 0 would mean no limit).
until_end() { local left=$((LILQ_WALL_S - SECONDS - 300))
    (( left > 0 )) || { echo "NOT RUN, NO TIME LEFT: $*"; return 0; }
    timeout "${left}s" "$@" || echo "STOPPED OR FAILED (exit $?): $*"; }
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in a3_networks a3_lil a3_checks; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name cpu-burgers-lm
# Seed 0 of every configuration (8: P = 25, 100, 225, 400, 625, 2500, 4900, 8x20), one run at a time
until_end python experiments/a3_networks.py run --bench burgers --methods lm --seeds 0 --device cpu --tag cpu-burgers-lm --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module
