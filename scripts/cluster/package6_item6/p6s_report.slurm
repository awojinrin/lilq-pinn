#!/bin/bash
# Package 6, item 6, the seed-0 stage: after the jobs (afterany). The pairing check, then sacct,
# su_per_job.csv and results/package6_item6_seed0.tar.gz (scripts/cluster/package2/stage_report.py).
# Submit: through scripts/cluster/package6_item6/submit_p6s.sh
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6s-report
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
python experiments/p4_checks.py provenance --out "$PKG" --name report
# Each step under its own time limit, so that a stall cannot cost the tarball. The measures of 8.6 (the
# error in the norm of X, the validation residual), exits.csv and the tables are made at the assembly on
# the laptop, from the saved exit states.
timeout 5m python experiments/p6_6_jobs.py pairing --out "$PKG" || echo "PAIRING FAILED OR STOPPED (exit $?)"
timeout 15m python scripts/cluster/package2/stage_report.py --stage p6s --results "$RESULTS" \
    || echo "REPORT FAILED OR STOPPED (exit $?)"
