#!/bin/bash
# Package 6 on one whole node (48 threads): item 4's ladders, each run to its last level, every
# level and every direct solve timed clean. Expected 1.24 h.
# Submit: through scripts/cluster/package6/submit_p6.sh
# lilq-resources: timed-cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6-timed-b
#SBATCH --time=01:45:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
LILQ_WALL_S=6300   # the walltime, in seconds
# until_end <command...>: the command, stopped 5 min before the walltime if still running. It
# keeps the runs that finished: a run writes its records when it ends, so the one in progress is
# lost (a resubmitted job runs it again and skips the finished ones). The job goes on.
# With no time left it skips the command and says so (timeout 0 would mean no limit).
until_end() { local left=$((LILQ_WALL_S - SECONDS - 300))
    (( left > 0 )) || { echo "NOT RUN, NO TIME LEFT: $*"; return 0; }
    timeout "${left}s" "$@" || echo "STOPPED OR FAILED (exit $?): $*"; }
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in p6_checks p6_1_bratu_type p6_2_bl_gravity30 p6_3_estimate p6_4_ladders p6_5_reuse; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name timed_b
# One step at a time on the whole node (48 threads): every clean time by the protocol (warm-up,
# median of three, logging off). A step stopped at the walltime keeps what it wrote; a resubmitted
# job skips the finished ones.
until_end python experiments/p6_4_ladders.py run --group bratu_type --out "$PKG" --package5 "$RESULTS/package5" --reference-dir "$RESULTS/package2_stage2/reference"
until_end python experiments/p6_4_ladders.py run --group burgers --out "$PKG" --package5 "$RESULTS/package5" --reference-dir "$RESULTS/package2_stage2/reference"
until_end python experiments/p6_4_ladders.py run --group pb_cheb --out "$PKG" --package5 "$RESULTS/package5" --reference-dir "$RESULTS/package2_stage2/reference"
until_end python experiments/p6_4_ladders.py run --group pb_rf --out "$PKG" --package5 "$RESULTS/package5" --reference-dir "$RESULTS/package2_stage2/reference"
until_end python experiments/p6_4_ladders.py run --group kovasznay --out "$PKG" --package5 "$RESULTS/package5" --reference-dir "$RESULTS/package2_stage2/reference"
until_end python experiments/p6_4_ladders.py run --group bl_viscous --out "$PKG" --package5 "$RESULTS/package5" --reference-dir "$RESULTS/package2_stage2/reference"
until_end python experiments/p6_4_ladders.py run --group bl_gravity30 --out "$PKG" --package5 "$RESULTS/package5" --reference-dir "$RESULTS/package2_stage2/reference"
