#!/bin/bash
# Package 6, item 3: Beltrami B1 -> B2 and B2 -> B3 on one whole node (48 threads, 360 GB; B3 peaks at
# about 80 GB), from Package 5 item 1's stored coefficients. Expected 1.43 h.
# Submit: through scripts/cluster/package6/submit_p6.sh
# lilq-resources: timed-cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6-beltrami
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
LILQ_WALL_S=7200   # the walltime, in seconds
# until_end <command...>: the command, stopped 5 min before the walltime if still running. It
# keeps the runs that finished: a run writes its records when it ends, so the one in progress is
# lost (a resubmitted job runs it again and skips the finished ones). The job goes on.
# With no time left it skips the command and says so (timeout 0 would mean no limit).
until_end() { local left=$((LILQ_WALL_S - SECONDS - 300))
    (( left > 0 )) || { echo "NOT RUN, NO TIME LEFT: $*"; return 0; }
    timeout "${left}s" "$@" || echo "STOPPED OR FAILED (exit $?): $*"; }
python experiments/p4_checks.py provenance --out "$PKG" --name beltrami
until_end python experiments/p6_3_estimate.py run --group beltrami --out "$PKG" --package5 "$RESULTS/package5"
