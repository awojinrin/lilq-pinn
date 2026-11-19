#!/bin/bash
# Package 5, Addendum 3, the estimate stage, on one whole CPU node (48 threads): checks S3 and S4, then the
# LiL runs of 3.1 (Section 7, step 1).
# Submit: through scripts/cluster/package5/submit_a3_estimate.sh
# lilq-resources: timed-cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-a3e-checks
#SBATCH --time=01:15:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
LILQ_WALL_S=4500   # the walltime, in seconds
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
python experiments/p4_checks.py provenance --out "$PKG" --name checks
# Checks S3 (one run per problem) and S4 (every Poisson-Boltzmann size and the deep network's points).
# Section 7: a check that fails stops the work, so this job stops and the network runs (afterok) never start
timeout 30m python experiments/a3_checks.py s3s4 --out "$PKG" --require-openmp module     || { echo "CHECK S3 OR S4 FAILED OR STOPPED: STOPPING (Section 7; the network runs will not start)"; exit 1; }
# The LiL runs of 3.1: trf at its defaults and LiL-N on the three problems, LiL-Q at Buckley-Leverett's
# two new sizes (the other LiL-Q rows are reused)
for bench in burgers bl pb; do
    until_end python experiments/a3_lil.py run --bench "$bench" --tag cpu-lil --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" --require-openmp module
done
