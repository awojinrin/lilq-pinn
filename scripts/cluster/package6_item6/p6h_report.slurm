#!/bin/bash
# Package 6, item 6, the one-hidden-layer set: after the jobs (afterany). The pairing checks, then sacct,
# su_per_job.csv and results/package6_item6_onehidden.tar.gz.
# lilq-resources: cpu   (applied by scripts/cluster/sbatch.sh from the cluster profile)
#SBATCH --job-name=lilq-p6h-report
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x.%j.out

source scripts/cluster/env.sh
set -euo pipefail
python experiments/p4_checks.py provenance --out "$PKG" --name report
# Each step under its own time limit, so that a stall cannot cost the tarball. The errors (L2, H2) and the
# measures of 8.6 are made at the assembly on the laptop, from the saved exit states.
timeout 5m python experiments/p6_6_jobs.py rf-pairing --check-item P6_6/rf/gpu_0of4 --out "$PKG" || echo "PAIRING FAILED OR STOPPED (exit $?): P6_6/rf/gpu_0of4"
timeout 5m python experiments/p6_6_jobs.py rf-pairing --check-item P6_6/rf/gpu_2of4 --out "$PKG" || echo "PAIRING FAILED OR STOPPED (exit $?): P6_6/rf/gpu_2of4"
timeout 15m python scripts/cluster/package2/stage_report.py --stage p6h --results "$RESULTS" \
    || echo "REPORT FAILED OR STOPPED (exit $?)"
