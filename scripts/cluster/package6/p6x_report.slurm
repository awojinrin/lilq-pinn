#!/bin/bash
# Package 6, LiL-Q at the larger gravity sizes: after the runs (afterany). sacct, su_per_job.csv and
# results/package6_lilq_sizes.tar.gz.
# Submit: through scripts/cluster/package6/submit_p6x.sh
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6x-report
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
python experiments/p4_checks.py provenance --out "$PKG" --name report
timeout 15m python scripts/cluster/package2/stage_report.py --stage p6x --results "$RESULTS" \
    || echo "REPORT FAILED OR STOPPED (exit $?)"
