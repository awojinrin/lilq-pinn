#!/bin/bash
# Package 6, LiL-Q at the larger gravity sizes (the reply to the gravity rows, 15 December 2026, Section 2):
# item 2's protocol at p = 56 and 64 (bl_sine_gravity30, weight 10^4) on one whole CPU node (48 threads): the logged
# runs (K_max = 60), the clean timings (setup_s recorded), the summary. Expected 2.74 h.
# Submit: through scripts/cluster/package6/submit_p6x.sh
# lilq-resources: timed-cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6x-runs
#SBATCH --time=03:45:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
LILQ_WALL_S=13500   # the walltime, in seconds
# until_end <command...>: the command, stopped 5 min before the walltime if still running. It
# keeps the runs that finished: a run writes its records when it ends, so the one in progress is
# lost (a resubmitted job runs it again and skips the finished ones). The job goes on.
# With no time left it skips the command and says so (timeout 0 would mean no limit).
until_end() { local left=$((LILQ_WALL_S - SECONDS - 300))
    (( left > 0 )) || { echo "NOT RUN, NO TIME LEFT: $*"; return 0; }
    timeout "${left}s" "$@" || echo "STOPPED OR FAILED (exit $?): $*"; }
# The OpenMP library each driver loads: the GCC module's, as Package 1's runs (DECISIONS.md, 17 November 2026)
for m in p6_2_bl_gravity30; do
    python -c "import sys; sys.path.insert(0, '.'); import experiments.$m; from lilq.provenance import require_openmp; require_openmp('module')"
done
python experiments/p4_checks.py provenance --out "$PKG" --name runs
# One step at a time on the whole node (48 threads). A step stopped at the walltime keeps what it wrote; a
# resubmitted job skips the finished runs.
until_end python experiments/p6_2_bl_gravity30.py runs --out "$PKG" --family bl_sine_gravity30 --P 3136 4096
until_end python experiments/p6_2_bl_gravity30.py time --out "$PKG" --family bl_sine_gravity30 --P 3136 4096
until_end python experiments/p6_2_bl_gravity30.py summarize --out "$PKG"
