#!/bin/bash
# Package 5, Addendum 3, the remaining runs: after the jobs (afterany). The pairing check, exits.csv (the
# errors from the saved solutions), then sacct, su_per_job.csv and results/package5_a3_full.tar.gz. The
# addendum's tables and checks S1 to S6 are assembled on the laptop from both stages
# (a3_checks.py assemble --roots package5_a3_estimate package5_a3_full).
# Submit: through scripts/cluster/package5/submit_a3_full.sh
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-a3f-report
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
# Each step under its own time limit, so that a stall cannot cost the tarball
timeout 5m python experiments/a3_networks.py pairing --out "$PKG" || echo "PAIRING FAILED OR STOPPED (exit $?)"
timeout 10m python experiments/a3_errors.py --out "$PKG" --reference-dir "$RESULTS/package2_stage2/reference" || echo "EXITS FAILED OR STOPPED (exit $?)"
timeout 15m python scripts/cluster/package2/stage_report.py --stage a3f --results "$RESULTS" \
    || echo "REPORT FAILED OR STOPPED (exit $?)"
