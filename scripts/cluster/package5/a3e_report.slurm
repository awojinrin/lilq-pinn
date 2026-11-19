#!/bin/bash
# Package 5, Addendum 3, the estimate stage: after the jobs (afterany). The pairing check, exits.csv (the errors
# from the saved solutions), the SU estimate of the whole addendum (Section 7, step 3), then sacct,
# su_per_job.csv and results/package5_a3_estimate.tar.gz.
# Submit: through scripts/cluster/package5/submit_a3_estimate.sh
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-a3e-report
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
# Each step under its own time limit, so that a stall cannot cost the tarball
timeout 5m python experiments/a3_networks.py pairing --out "$PKG" || echo "PAIRING FAILED OR STOPPED (exit $?)"
timeout 10m python experiments/a3_errors.py --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" || echo "EXITS FAILED OR STOPPED (exit $?)"
timeout 5m python experiments/a3_estimate.py --out "$PKG" || echo "ESTIMATE FAILED OR STOPPED (exit $?)"
timeout 15m python scripts/cluster/package2/stage_report.py --stage a3e --results "$RESULTS" \
    || echo "REPORT FAILED OR STOPPED (exit $?)"
